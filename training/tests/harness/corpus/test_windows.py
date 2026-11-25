"""Window assembly, cut-instruction handling, sampling filters, shard IO and record verification."""
from __future__ import annotations

import hashlib
import random

import numpy as np
import pytest

from harness.corpus.labels import FT_NOT_CODE, load_identity_image, load_scrambled_image
from harness.corpus.windows import (
    RECORD_FIELDS, Chunk, ShardWriter, WindowSampler, assemble_record, head_rows, load_shard,
    verify_record, write_npz,
)
from harness.scrambler.image import CodeMap, transform_image
from harness.scrambler.isa import FORMATS, INSTRUCTIONS, decode_instruction, encode_instruction
from harness.scrambler.mapping import build_mapping, mapping_to_json

BASE = 0x12000
DIRECT = {"B", "J", "CB_BRANCH", "CJ"}
ALL_REGS = tuple(range(32))


def _values(spec, rng):
    fmt = FORMATS[spec.format_id]
    for _ in range(2000):
        values = {}
        for fs in fmt.fields:
            if fs.name in spec.fixed_values:
                values[fs.name] = spec.fixed_values[fs.name]
                continue
            w = len(fs.positions)
            if fs.kind == "register":
                v = rng.choice(fs.register_domain)
            elif fs.kind == "immediate":
                lo, hi = ((-(1 << (w - 1)), (1 << (w - 1)) - 1) if fs.signed else (0, (1 << w) - 1))
                v = rng.randint(lo, hi) << fs.implicit_low
            else:
                v = rng.randrange(1 << w)
            values[fs.name] = v
        if spec.format_id in DIRECT or spec.spec_id == "auipc":
            values["imm"] = 0
        try:
            data = encode_instruction(spec.spec_id, values)
        except ValueError:
            continue
        if decode_instruction(data, 0, len(data)).spec_id == spec.spec_id:
            return data
    raise AssertionError(spec.spec_id)


def _source(seed=0):
    rng = random.Random(seed)
    code, relocs = b"", []
    specs = list(INSTRUCTIONS) * 2
    rng.shuffle(specs)
    for spec in specs:
        if spec.spec_id == "auipc":
            relocs.append({"offset": len(code), "kind": "pcrel_hi", "target": BASE + len(code)})
        code += _values(spec, rng)
    end = len(code)
    pad = (-end) % 16
    data = code + bytes(pad) + bytes(rng.randrange(256) for _ in range(64))
    sections = [{"start": 0, "end": end, "alignment": 2, "kind": "code"}]
    if pad:
        sections.append({"start": end, "end": end + pad, "alignment": 2, "kind": "zero"})
    sections.append({"start": end + pad, "end": len(data), "alignment": 16, "kind": "data"})
    cm = CodeMap(((0, end),), base_address=BASE, relocations=tuple(relocs), sections=tuple(sections),
                 extras={"relocation_format": "ad-relocations/2", "relocations_complete": True,
                         "alignments_complete": True, "alignment_sites": [],
                         "image_sha256": hashlib.sha256(data).hexdigest()})
    return data, cm


def _loaded(tmp_path, seed, level, randomize):
    data, cm = _source(seed)
    if level is None:
        (tmp_path / "a.bin").write_bytes(data)
        (tmp_path / "a.ranges.json").write_text(
            '{"code_ranges": [[0, %d]], "base_address": %d}' % (cm.code_ranges[0][1], BASE))
        return load_identity_image(tmp_path / "a.bin", tmp_path / "a.ranges.json")
    mapping = build_mapping(seed, level=level, randomize=randomize, used_registers=ALL_REGS)
    result = transform_image(data, mapping, cm)
    text = mapping_to_json(
        mapping, input_info={"size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        output_info={"size": len(result.data), "sha256": hashlib.sha256(result.data).hexdigest()},
        code_ranges=result.code_ranges, input_code_ranges=result.input_code_ranges, image=result.image)
    (tmp_path / "a.bin").write_bytes(result.data)
    (tmp_path / "a.json").write_text(text)
    return load_scrambled_image(tmp_path / "a.bin", tmp_path / "a.json")


META = {"level": 3, "seed": 1, "scrambler_level": 4, "randomize": True, "image_id": 0, "encoding_id": 0}
ENC_META = {"dir": "x", "level": 3, "seed": 1, "scrambler_level": 4, "randomize": True}


@pytest.fixture(scope="module")
def randomized(tmp_path_factory):
    # Seed 1 level 4 randomized: big-endian parcels and 16/32/48/64-bit instructions.
    loaded = _loaded(tmp_path_factory.mktemp("r"), 1, 4, True)
    assert loaded.encoding.parcel_endian == "big"
    assert set(loaded.labels.length[loaded.labels.start == 1].tolist()) == {1, 2, 3, 4}
    return loaded


def _brute_head(lab, offset):
    r0 = offset // 2
    # Walk back to the start row of the instruction covering r0 using start/length only.
    for back in range(0, 4):
        r = r0 - back
        if r < 0:
            break
        if lab.start[r]:
            return max(0, int(r) + int(lab.length[r]) - r0) if back else 0
    return 0


def test_cut_instructions_head_rows_and_verify(randomized):
    lab = randomized.labels
    window = 32
    seen_heads = set()
    overrun = 0
    for off in range(0, len(lab.data) - window + 1, 8):
        rec = assemble_record(lab, [Chunk(off, window)], max_chunks=1, meta=META)
        head = int(rec["head_rows"][0])
        assert head == _brute_head(lab, off)
        seen_heads.add(head)
        assert not rec["start"][:head].any()
        # Bits keep true labels: the record is the exact slice of the whole-image labels.
        assert (rec["field_type"] == lab.field_type[off * 8:(off + window) * 8]).all()
        last = np.flatnonzero(rec["start"])
        if len(last) and last[-1] + rec["length"][last[-1]] > window // 2:
            overrun += 1
            r = int(last[-1])
            assert rec["length"][r] == lab.length[off // 2 + r]  # true length kept
        assert verify_record(rec, window_bytes=window, align=8, max_chunks=1, encoding_meta=ENC_META,
                             image=randomized) == []
    assert seen_heads == {0, 1, 2, 3}
    assert overrun


def test_multi_chunk_record(randomized):
    lab = randomized.labels
    chunks = [Chunk(10 * 8, 16), Chunk(3 * 8, 8), Chunk(20 * 8, 40)]
    rec = assemble_record(lab, chunks, max_chunks=4, meta=META)
    assert rec["bytes"].tobytes() == lab.data[80:96] + lab.data[24:32] + lab.data[160:200]
    assert rec["chunk_id"].tolist() == [0] * 8 + [1] * 4 + [2] * 20
    assert rec["offset"].tolist() == [80, 24, 160, -1]
    assert rec["head_rows"].tolist() == [head_rows(lab, c) for c in chunks] + [0]
    assert verify_record(rec, window_bytes=64, align=8, max_chunks=4, encoding_meta=ENC_META,
                         image=randomized) == []
    with pytest.raises(ValueError):
        assemble_record(lab, chunks, max_chunks=2, meta=META)


@pytest.mark.parametrize("corrupt,expect", [
    (lambda r: r["field_id"].__setitem__(np.flatnonzero(r["field_id"] >= 0)[5], 9), "labels disagree"),
    (lambda r: r["bytes"].__setitem__(3, r["bytes"][3] ^ 0x10), "bytes differ"),
    (lambda r: r["length"].__setitem__(np.flatnonzero(r["start"])[1], 4), ""),
    (lambda r: r["instr_class"].__setitem__(np.flatnonzero(r["start"])[1], 85), ""),
    (lambda r: r["head_rows"].__setitem__(0, 3), ""),
    (lambda r: r["level"].__setitem__((), 1), "disagrees with encoding"),
    (lambda r: r["start"].__setitem__(np.flatnonzero(r["start"])[2], 0), ""),
])
def test_verify_record_detects_corruption(randomized, corrupt, expect):
    lab = randomized.labels
    rec = assemble_record(lab, [Chunk(64, 64)], max_chunks=1, meta=META)
    rec = {k: np.array(v) for k, v in rec.items()}
    assert verify_record(rec, window_bytes=64, align=8, max_chunks=1, encoding_meta=ENC_META, image=randomized) == []
    corrupt(rec)
    errors = verify_record(rec, window_bytes=64, align=8, max_chunks=1, encoding_meta=ENC_META, image=randomized)
    assert errors and any(expect in e for e in errors), errors


@pytest.mark.parametrize("level,randomize", [(None, False), (0, False), (1, False), (3, False), (2, True)])
def test_every_window_verifies(tmp_path, level, randomize):
    loaded = _loaded(tmp_path, 1, level, randomize)
    meta_enc = {"dir": "x", "level": 0, "seed": -1, "scrambler_level": -1, "randomize": randomize}
    meta = {**{k: meta_enc[k] for k in ("level", "seed", "scrambler_level", "randomize")},
            "image_id": 0, "encoding_id": 0}
    lab = loaded.labels
    for off in range(0, len(lab.data) - 24 + 1, 8):
        rec = assemble_record(lab, [Chunk(off, 24)], max_chunks=1, meta=meta)
        assert verify_record(rec, window_bytes=24, align=8, max_chunks=1, encoding_meta=meta_enc,
                             image=loaded) == []


def test_sampler_excluded_and_filters(randomized):
    lab = randomized.labels
    size = len(lab.data)
    code_end = int(np.flatnonzero(lab.cover >= 0)[-1] + 1) * 2
    s = WindowSampler(lab, excluded=[(40, 56)], origin_excluded=[], window_bytes=32, align=8, min_code_frac=1.0)
    cands = s.candidates(32)
    assert all(o + 32 <= 40 or o >= 56 for o in cands) and (cands % 8 == 0).all()
    assert 0 in cands and 8 in cands and 16 not in cands and 56 in cands
    wins, stats = s.stride(8)
    offs = [w[0].offset for w in wins]
    assert all(o + 32 <= code_end for o in offs)  # min_code_frac 1.0 keeps all-code windows only
    assert stats["excluded_range"] == 5 and stats["low_code"] > 0
    # Origin filter: windows with more than half of their code rows from excluded-origin bytes.
    s2 = WindowSampler(lab, excluded=[], origin_excluded=[(0, 100)], window_bytes=32, align=8, min_code_frac=0)
    wins, stats = s2.stride(8)
    offs = [w[0].offset for w in wins]
    assert 0 not in offs and 72 not in offs and 88 in offs and stats["excluded_origin"] == 11
    assert size >= 200


def test_sampler_random_is_deterministic_and_distinct(randomized):
    lab = randomized.labels
    s = WindowSampler(lab, excluded=[(0, 16)], origin_excluded=[], window_bytes=64, align=8, min_code_frac=0.5)
    a, _ = s.sample(np.random.default_rng([1, 2]), 40, 3)
    b, _ = s.sample(np.random.default_rng([1, 2]), 40, 3)
    assert a == b and len(a) == 40
    assert len({tuple(w) for w in a}) == 40
    assert {len(w) for w in a} == {1, 2, 3}
    for w in a:
        assert sum(c.size for c in w) == 64
        assert all(c.offset % 8 == 0 and c.size % 8 == 0 and c.offset >= 16 for c in w)
    small = WindowSampler(lab, excluded=[], origin_excluded=[], window_bytes=len(lab.data) + 8, align=8,
                          min_code_frac=0)
    assert small.sample(np.random.default_rng(0), 3, 1)[0] == []


def test_shards_are_byte_reproducible_and_loadable(tmp_path, randomized):
    lab = randomized.labels
    recs = [assemble_record(lab, [Chunk(8 * i, 32)], max_chunks=2, meta=META) for i in range(5)]
    for d in ("a", "b"):
        w = ShardWriter(tmp_path / d, 2, 32, 2)
        for r in recs:
            w.add(r)
        w.flush()
        assert w.shards == ["shard-00000.npz", "shard-00001.npz", "shard-00002.npz"]
    for name in ("shard-00000.npz", "shard-00001.npz", "shard-00002.npz"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    shard = load_shard(tmp_path / "a" / "shard-00002.npz")
    fields = RECORD_FIELDS(32, 2)
    assert set(shard) == set(fields)
    for name, (dtype, shape) in fields.items():
        assert shard[name].dtype == np.dtype(dtype) and shard[name].shape == (1, *shape)
    assert (shard["bytes"][0] == recs[4]["bytes"]).all()
    write_npz(tmp_path / "x.npz", {"z": np.arange(3)})
    with np.load(tmp_path / "x.npz") as z:
        assert z["z"].tolist() == [0, 1, 2]


def test_not_code_rows(randomized):
    lab = randomized.labels
    tail = (len(lab.data) // 8) * 8 - 32
    rec = assemble_record(lab, [Chunk(tail, 32)], max_chunks=1, meta=META)
    assert (rec["field_type"] == FT_NOT_CODE).all() and (rec["field_id"] == -1).all()
    assert not rec["start"].any() and (rec["instr_class"] == -1).all()
