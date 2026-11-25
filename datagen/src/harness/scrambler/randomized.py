"""Seeded tagged ISA geometry, canonical numeric domains and finite placement solvers.

The source ISA remains immutable. Randomized fields carry their complete codebooks and
bit transforms in FormatLayout; no parallel Unit representation or ELF dependency exists.
"""
from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

from .isa import FORMATS, INSTRUCTIONS, INSTRUCTION_BY_ID, field_code, field_value
from .layout import FieldPlacement, FormatLayout, fixed_constraints, placement_bits, scatter_field, scatter_positions
from .layout import _subtract_all, _check_disjoint
from .rng import SeedStream

if TYPE_CHECKING:
    from .mapping import Mapping

C_NOP_ID = "c.nop"
C_EBREAK_ID = "c.ebreak"
PADDING_SPEC = "padding.nop"
EXTRA_FORMATS = {C_NOP_ID: "C_NOP", C_EBREAK_ID: "C_EBREAK", PADDING_SPEC: "PADDING_NOP"}
FORMAT_IDS = (*FORMATS, *EXTRA_FORMATS.values())
LENGTHS = (16, 32, 48, 64)
PCREL_FORMATS = frozenset({"B", "J", "CB_BRANCH", "CJ"})


def format_id_for_spec(spec_id: str) -> str:
    if spec_id in EXTRA_FORMATS:
        return EXTRA_FORMATS[spec_id]
    return INSTRUCTION_BY_ID[spec_id].format_id


def register_entries(mapping: Mapping) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(mapping.register_codes.items()))


def selector_entries(mapping: Mapping, fid: str, name: str) -> tuple[tuple[int, int], ...]:
    return tuple((value, code) for value, code in enumerate(mapping.formats[fid].fields[name].codebook)
                 if code >= 0)


def _enabled(registers):
    selected = set(registers)
    return tuple(spec for spec in INSTRUCTIONS if set(spec.implicit_registers) <= selected
                 and all(value in selected for name, value in spec.fixed_values.items()
                         if any(fs.name == name and fs.kind == "register" for fs in FORMATS[spec.format_id].fields)))


def enabled_specs(mapping: Mapping):
    return _enabled(mapping.registers)


def _registers(seed, used):
    names = sorted(set(used) | {0})
    minimum = max(8, len(names))
    count = minimum + SeedStream(seed, "v2:register-count").randbelow(65 - minimum)
    names.extend(n for n in range(64) if n not in names)
    selected = tuple(sorted(names[:count]))
    codes = SeedStream(seed, "v2:register-codes").shuffle(range(count))
    return selected, dict(zip(selected, codes))


def numeric_code(fs, width: int, value: int, pcrel: bool) -> int:
    """Canonical stored numeric bits; only PC-relative operands gain semantic range."""
    if type(value) is not int:
        raise ValueError(f"{fs.name} must be an integer")
    if pcrel:
        if value % (1 << fs.implicit_low):
            raise ValueError(f"{fs.name} must preserve {fs.implicit_low} implicit low bits")
        raw = value >> fs.implicit_low
        if not -(1 << (width - 1)) <= raw < 1 << (width - 1):
            raise ValueError(f"{fs.name}={value} exceeds its signed {width}-bit allocation")
        return raw & ((1 << width) - 1)
    raw = field_code(fs, value)
    source_width = len(fs.positions)
    if fs.signed and raw >> (source_width - 1):
        raw |= ((1 << width) - 1) ^ ((1 << source_width) - 1)
    return raw


def numeric_value(fs, width: int, raw: int, pcrel: bool) -> int:
    if pcrel:
        value = raw - (1 << width) if raw >> (width - 1) else raw
        return value << fs.implicit_low
    value = field_value(fs, raw & ((1 << len(fs.positions)) - 1))
    if numeric_code(fs, width, value, False) != raw:
        raise ValueError(f"{fs.name} has noncanonical extension bits")
    return value


def _field_templates(seed, registers, codes):
    templates = {}
    register_book = tuple(codes.get(n, -1) for n in range(max(registers) + 1))
    for fid, source in FORMATS.items():
        fields = {}
        for fs in source.fields:
            if fs.name == "quadrant":
                continue
            if fs.kind == "register":
                width, mask, book, order = (len(registers) - 1).bit_length(), 0, register_book, None
            elif fs.kind == "selector":
                values = sorted({spec.fixed_values[fs.name] for spec in INSTRUCTIONS if spec.format_id == fid})
                width = max(1, (len(values) - 1).bit_length()) + SeedStream(
                    seed, f"v2:selector-width:{fid}:{fs.name}").randbelow(3)
                outputs = SeedStream(seed, f"v2:selector-codes:{fid}:{fs.name}").shuffle(range(1 << width))
                assigned = dict(zip(values, outputs))
                book = tuple(assigned.get(value, -1) for value in range(max(values) + 1))
                mask, order = 0, None
            elif fs.kind == "immediate":
                width = len(fs.positions) + (2 if fid in PCREL_FORMATS and fs.name == "imm" else 0)
                width += SeedStream(seed, f"v2:imm-width:{fid}:{fs.name}").randbelow(5)
                stream = SeedStream(seed, f"v2:imm-bits:{fid}:{fs.name}")
                order, mask, book = tuple(stream.shuffle(range(width))), stream.randbelow(1 << width), ()
            else:
                width, mask, book, order = len(fs.positions), 0, (), None
            fields[fs.name] = (width, mask, book, tuple(range(width)) if order is None else order)
        templates[fid] = fields
    templates.update({fid: {} for fid in EXTRA_FORMATS.values()})
    return templates


def _individual(seed, fid, length, fields, source_order=False):
    """Finite DFS over contiguous nonnumeric runs; numerics fill remaining positions."""
    if source_order:
        ordered = sorted(FORMATS[fid].fields, key=lambda fs: (min(fs.positions), fs.name))
        cursor, placed = 7, {}
        for fs in ordered:
            if fs.name in fields:
                width = fields[fs.name][0]
                placed[fs.name] = tuple(range(cursor, cursor + width))
                cursor += width
        return placed
    source = {fs.name: fs for fs in FORMATS[fid].fields}
    nonnumeric = sorted((name for name in fields if source[name].kind != "immediate"),
                        key=lambda name: (-fields[name][0], name))
    starts = {name: SeedStream(seed, f"v2:rand-start:{fid}:{name}").shuffle(
        range(7, length - fields[name][0] + 1)) for name in nonnumeric}
    chosen = {}

    def search(index, used):
        if index == len(nonnumeric):
            return True
        name = nonnumeric[index]
        width = fields[name][0]
        for start in starts[name]:
            mask = ((1 << width) - 1) << start
            if used & mask:
                continue
            chosen[name] = tuple(range(start, start + width))
            if search(index + 1, used | mask):
                return True
        chosen.pop(name, None)
        return False

    if not search(0, 0x7f):
        raise ValueError(f"no contiguous {length}-bit packing for {fid}")
    return _fill_numeric(fid, length, fields, chosen)


def _fill_numeric(fid, length, fields, positions):
    taken = {bit for bits in positions.values() for bit in bits} | set(range(7))
    free = iter(bit for bit in range(length) if bit not in taken)
    for fs in FORMATS[fid].fields:
        if fs.name in fields and fs.name not in positions:
            positions[fs.name] = tuple(next(free) for _ in range(fields[fs.name][0]))
    return positions


def _shared(seed, length, fids, templates):
    """Graph-constrained shared-start DFS; only co-occurring fields prohibit overlap."""
    uses = {}
    for fid in fids:
        for fs in FORMATS[fid].fields:
            if fs.name in templates[fid] and fs.kind != "immediate":
                uses.setdefault(fs.name, {})[fid] = templates[fid][fs.name][0]
    names = sorted(uses, key=lambda name: (-max(uses[name].values()), name))
    starts = {name: SeedStream(seed, f"v2:shared-start:{length}:{name}").shuffle(
        range(7, length - max(uses[name].values()) + 1)) for name in names}
    # --- randomized port (native-work/C): the same DFS in C++, or None (the search below runs) ---
    native = _native_shared(fids, names, starts, uses)
    if native is not None:
        found, native_starts, native_blocking = native
        if not found:
            return None, set(native_blocking) or set(fids)
        chosen = dict(zip(names, native_starts))
        positions = {}
        for fid in fids:
            placed = {name: tuple(range(chosen[name], chosen[name] + widths[fid]))
                      for name, widths in uses.items() if fid in widths}
            positions[fid] = _fill_numeric(fid, length, templates[fid], placed)
        return positions, set()
    # --- end randomized port ---
    occupancy = {fid: 0x7f for fid in fids}
    chosen, blocking = {}, set()

    def search(index):
        if index == len(names):
            return True
        name = names[index]
        for start in starts[name]:
            masks = {fid: ((1 << width) - 1) << start for fid, width in uses[name].items()}
            collisions = {fid for fid, mask in masks.items() if occupancy[fid] & mask}
            if collisions:
                blocking.update(collisions)
                continue
            chosen[name] = start
            for fid, mask in masks.items():
                occupancy[fid] |= mask
            if search(index + 1):
                return True
            for fid, mask in masks.items():
                occupancy[fid] ^= mask
        chosen.pop(name, None)
        return False

    if not search(0):
        return None, blocking or set(fids)
    positions = {}
    for fid in fids:
        placed = {name: tuple(range(chosen[name], chosen[name] + widths[fid]))
                  for name, widths in uses.items() if fid in widths}
        positions[fid] = _fill_numeric(fid, length, templates[fid], placed)
    return positions, set()


def _native_shared(fids, names, starts, uses):
    """randomized port: ``_shared``'s DFS in C++ as (found, starts, blocking fids), or None."""
    from . import backend
    engine = backend.engine()
    if engine is None or not hasattr(engine, "randomized_shared_search"):
        return None
    index = {fid: i for i, fid in enumerate(fids)}
    got = engine.randomized_shared_search(
        len(fids), [(list(starts[name]), [(index[fid], width) for fid, width in uses[name].items()])
                    for name in names])
    if got is None:
        backend.note_fallback()
        return None
    found, chosen, blocking = got
    return found, chosen, [fids[i] for i in blocking]


def _placements(seed, level, templates):
    """Choose deterministic per-format lengths and placements, not per occurrence.

    Draw an initial feasible length per format. Level 2 shares nonnumeric starts
    within each length class; a failed search promotes the lexicographically first
    promotable blocking format to its next feasible length. If promotion stalls,
    try unvisited feasible assignments in ``FORMAT_IDS`` Cartesian order.
    Payload widths stay fixed throughout; only output lengths change. This search
    order is part of reproducibility because mapping loading rebuilds the geometry.
    """
    feasible = {}
    lengths = {}
    for fid, fields in templates.items():
        capacity = 7 + sum(field[0] for field in fields.values())
        sizes = [length for length in LENGTHS if capacity <= length]
        if not sizes:
            raise ValueError(f"{fid} needs {capacity} bits, exceeding 64-bit capacity")
        feasible[fid] = sizes if fields else [16]
        lengths[fid] = feasible[fid][SeedStream(seed, f"v2:format-length:{fid}").randbelow(len(feasible[fid]))]
    if level != 2:
        return lengths, {fid: _individual(seed, fid, lengths[fid], fields, level == 1) if fields else {}
                         for fid, fields in templates.items()}
    visited = set()

    def attempt(current):
        signature = tuple(current[fid] for fid in FORMAT_IDS)
        if signature in visited:
            return None, set()
        visited.add(signature)
        positions = {fid: {} for fid in EXTRA_FORMATS.values()}
        for length in LENGTHS:
            fids = [fid for fid in FORMATS if current[fid] == length]
            if not fids:
                continue
            packed, blocking = _shared(seed, length, fids, templates)
            if packed is None:
                return None, blocking
            positions.update(packed)
        return positions, set()

    while True:
        positions, blocking = attempt(lengths)
        if positions is not None:
            return lengths, positions
        promotable = sorted(fid for fid in blocking if lengths[fid] < feasible[fid][-1])
        if not promotable:
            break
        fid = promotable[0]
        lengths[fid] = next(size for size in feasible[fid] if size > lengths[fid])
    # Exhaust remaining length assignments in finite lexicographic order, never shrinking widths.
    for sizes in product(*(feasible[fid] for fid in FORMAT_IDS)):
        lengths = dict(zip(FORMAT_IDS, sizes))
        positions, _ = attempt(lengths)
        if positions is not None:
            return lengths, positions
    raise ValueError("no level-2 shared placement exists at any feasible format lengths")


def _constraint(fp, mask, value):
    placed_mask = placed_value = 0
    for index, position in enumerate(fp.positions):
        if mask >> index & 1:
            placed_mask |= 1 << position
            placed_value |= (((value ^ fp.mask) >> index) & 1) << position
    return placed_mask, placed_value


def _join(cubes, alternatives):
    return [(m | n, v | w) for m, v in cubes for n, w in alternatives if not (v ^ w) & m & n]


def _valid_register_codes(fp, count):
    # Prefix cubes tile [0,N) without enumerating register tuples.
    start, cubes = 0, []
    while start < count:
        size = 1 << ((count - start).bit_length() - 1)
        while start % size:
            size >>= 1
        mask = ((1 << fp.width) - 1) ^ (size - 1)
        cubes.append(_constraint(fp, mask, start))
        start += size
    return cubes


def _encoded(fs, fp, value, fid):
    if fs.kind == "immediate":
        return numeric_code(fs, fp.width, value, fid in PCREL_FORMATS and fs.name == "imm")
    if fs.kind == "register":
        if type(value) is not int or not 0 <= value < len(fp.codebook) or fp.codebook[value] < 0:
            raise ValueError(f"unselected register {value}")
        return value
    return field_code(fs, value)


def _patterns(formats, codes, specs):
    raw, fixed_sets, groups = {}, {}, {}
    for spec in specs:
        fid = format_id_for_spec(spec.spec_id)
        layout = formats[fid]
        fixed = fixed_constraints(spec)
        cubes = [(layout.fixed_mask, layout.fixed_value)]
        fields = {fs.name: fs for fs in FORMATS[spec.format_id].fields}
        for name, fp in layout.fields.items():
            fs = fields[name]
            if name in fixed:
                encoded = _encoded(fs, fp, fixed[name], spec.format_id)
                cubes = _join(cubes, [(placement_bits(fp), scatter_field(fp, encoded))])
            elif fs.kind == "register":
                cubes = _join(cubes, _valid_register_codes(fp, len(codes)))
            elif fs.kind == "immediate" and spec.format_id not in PCREL_FORMATS:
                source_width = len(fs.positions)
                if fp.width > source_width:
                    mask = ((1 << fp.width) - 1) ^ ((1 << source_width) - 1)
                    alternatives = [_constraint(fp, mask, 0)]
                    if fs.signed:
                        mask |= 1 << (source_width - 1)
                        alternatives = [_constraint(fp, mask, 0), _constraint(fp, mask, mask)]
                    cubes = _join(cubes, alternatives)
        forbidden = [(name, 0) for name in spec.nonzero_fields]
        forbidden += [(name, value) for name, values in spec.excluded_values.items() for value in values]
        for name, value in forbidden:
            if name not in layout.fields:
                continue
            fp = layout.fields[name]
            try:
                encoded = _encoded(fields[name], fp, value, spec.format_id)
                cut = (placement_bits(fp), scatter_field(fp, encoded))
            except ValueError:
                continue
            cubes = _subtract_all(cubes, cut)
        raw[spec.spec_id] = cubes
        fixed_sets[spec.spec_id] = frozenset(fixed.items())
        groups.setdefault(fid, []).append(spec.spec_id)
    patterns = {}
    for spec in specs:
        cubes = raw[spec.spec_id]
        for other in groups[format_id_for_spec(spec.spec_id)]:
            if fixed_sets[spec.spec_id] < fixed_sets[other]:
                for cut in raw[other]:
                    cubes = _subtract_all(cubes, cut)
        if not cubes:
            raise ValueError(f"empty randomized constructor domain for {spec.spec_id}")
        patterns[spec.spec_id] = tuple(cubes)
    padding = formats["PADDING_NOP"]
    patterns[PADDING_SPEC] = ((padding.fixed_mask, padding.fixed_value),)
    _check_disjoint(patterns, formats, {sid: format_id_for_spec(sid) for sid in patterns})
    return patterns


def patterns_for_mapping(mapping: Mapping):
    return _patterns(mapping.formats, mapping.register_codes, enabled_specs(mapping))


def build_components(seed: int, level: int, used_registers: tuple[int, ...]) -> dict:
    registers, codes = _registers(seed, used_registers)
    templates = _field_templates(seed, registers, codes)
    lengths, positions = _placements(seed, level, templates)
    length_values = SeedStream(seed, "v2:length-codes").shuffle(LENGTHS)
    tags = dict(zip(FORMAT_IDS, SeedStream(seed, "v2:format-tags").shuffle(range(32))))
    layouts = {}
    for fid, fields in templates.items():
        placements = {}
        for name, (width, mask, book, order) in fields.items():
            destination = positions[fid][name]
            fp = FieldPlacement(width, tuple(destination[i] for i in order), mask, book)
            placements[name] = fp
        if level == 4 and placements:
            numeric = {fs.name for fs in FORMATS[fid].fields if fs.kind == "immediate"}
            scattered = scatter_positions(
                seed, fid, lengths[fid], {name: fp.positions for name, fp in placements.items()},
                numeric, tuple(range(7)), {},
            )
            placements = {name: FieldPlacement(fp.width, scattered[name], fp.mask, fp.codebook)
                          for name, fp in placements.items()}
        used = sum(placement_bits(fp) for fp in placements.values())
        fixed_mask = ((1 << lengths[fid]) - 1) ^ used
        fixed_value = length_values.index(lengths[fid]) | (tags[fid] << 2)
        layouts[fid] = FormatLayout(fid, lengths[fid], placements, fixed_mask, fixed_value)
    patterns = _patterns(layouts, codes, _enabled(registers))
    dispatch = {"length": {"field": "tags", "positions": [0, 1],
                           "codes": [[code, length] for code, length in enumerate(length_values)]},
                "formats": {"positions": [2, 3, 4, 5, 6], "codes": [[fid, tags[fid]] for fid in FORMAT_IDS]},
                "patterns": {sid: [[mask, value] for mask, value in cubes] for sid, cubes in patterns.items()}}
    return dict(registers=registers, register_codes=codes, formats=layouts, dispatch=dispatch, patterns=patterns)
