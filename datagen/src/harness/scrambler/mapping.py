"""Scrambled RV32IMC ISA mapping: deterministic construction, validation and JSON I/O.

Pipeline role:
    ``build_mapping`` draws ordinary value/bit units from versioned ``SeedStream`` labels,
    expands them into source-format layouts and compiles constructor dispatch cubes.
    Randomized mappings instead use ``randomized.build_components``; their complete ISA
    lives in the layouts and dispatch record, with no duplicate units.
    ``mapping_to_json``/``mapping_from_json`` write and read only ``ad-scrambler-mapping/2``
    and validate the complete document (ISA geometry plus file, range and image metadata).
    Ordinary unit references must match the canonical shared dispatch/register groups,
    so loading cannot silently split one register domain into independent codebooks.
    Ordinary field positions use ``layout.format_bit_maps``: identity below level 2,
    a global block permutation per length at level 2, per-format unpinned moves at
    level 3, and shared-dispatch/independent-payload scattering at level 4.
    Loading rebuilds ordinary maps from seed/level and randomized tagged geometry
    from seed/level/used_registers; randomized layouts do not use those source-bit maps.

Ordinary unit sharing (dispatch safety):
    - ``quadrant``: one map for every format; it permutes the compressed codes 0..2 and keeps
      3, so the low two output bits still give the instruction length.
    - Full five-bit register fields share ``registers`` (its table is ``register_codes``);
      compact three-bit x8..x15 fields share the separate ``registers.compact`` map. Both
      name the same architectural registers.
    - Every other field shares one unit across the formats of one length that have a field
      with the same name, kind and source bits, unless each constructor pair of two formats
      is told apart by an earlier dispatch selector (``quadrant`` < ``opcode`` < ``funct3``
      < later selectors and operands). This yields one 32-bit ``opcode`` map, ``funct3``
      maps per 32-bit opcode group and per compressed quadrant, and one ``funct2`` map in
      compressed quadrant 1 / funct3 4, while selectors read after dispatch may differ per
      format. Units are named ``<first format>.<field>`` of their group.
    - Immediates, and selector/reserved fields wider than eight bits, use bit units (stored
      bit order plus inversion mask); narrower selector/reserved fields use value codebooks.

Instruction-parcel byte order:
    ``parcel_endian`` is ``little`` at level 0. Levels >= 1 draw it once per seed as
    ``("little", "big")[SeedStream(seed, "v2:geometry:parcel-endian").randbelow(2)]``; the
    order applies inside every 16-bit parcel, never to a whole instruction, and does not
    move logical bits. Loading recomputes the selection from the document's seed and level.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal, Sequence, get_args
from typing import Mapping as ReadOnly

from . import backend
from .functions import BIT_FUNCTIONS, VALUE_FUNCTIONS, build_bits, build_value
from .isa import FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS, FieldSpec
from .layout import (
    LENGTH_FIELD,
    FieldPlacement,
    FormatLayout,
    LayoutPolicy,
    build_layouts,
    compile_patterns,
    field_domain_size,
    fixed_constraints,
    format_bit_maps,
    length_codes,
    resolve_policy,
)
from .rng import SeedStream

__all__ = [
    "MAPPING_FORMAT",
    "Mapping",
    "Unit",
    "build_mapping",
    "language_id",
    "mapping_from_json",
    "mapping_to_json",
    "validate_request",
]

MAPPING_FORMAT = "ad-scrambler-mapping/2"
ISA_NAME = "RV32IMC"
FULL_REGISTERS: tuple[int, ...] = tuple(range(32))
LANGUAGE_PREFIX = "ADScrambled:LE:32:v2-"
COMPACT_REGISTERS: tuple[int, ...] = tuple(range(8, 16))

ParcelEndian = Literal["little", "big"]
_PARCEL_ENDIANS: tuple[ParcelEndian, ...] = get_args(ParcelEndian)
PARCEL_ENDIAN_LABEL = "v2:geometry:parcel-endian"

QUADRANT_UNIT = "quadrant"
QUADRANT_FUNCTION = "quadrant"

_REGISTER_UNITS = {FULL_REGISTERS: "registers", COMPACT_REGISTERS: "registers.compact"}
_REGISTER_PURPOSES = {"registers": "registers", "registers.compact": "compact-registers"}
_MAX_CODEBOOK_WIDTH = 8
_DISPATCH_RANK = {LENGTH_FIELD: 0, "opcode": 1, "funct3": 2}
_LATE_RANK = len(_DISPATCH_RANK)
_SHA256 = re.compile(r"[0-9a-f]{64}")

_DOCUMENT_KEYS = frozenset({
    "format", "seed", "level", "randomize", "isa", "language_id", "parcel_endian", "registers",
    "used_registers", "dispatch", "formats", "units", "input", "output", "code_ranges",
    "input_code_ranges", "image",
})
_IMAGE_KEYS = frozenset({
    "base_address", "input_code_ranges", "code_ranges", "instructions", "segments", "padding",
    "relocation_patches",
})
_INSTRUCTION_KEYS = frozenset({"input_offset", "output_offset", "input_length", "output_length", "spec_id"})
_SEGMENT_KEYS = frozenset({"input_start", "output_start", "size", "kind"})


@dataclass(frozen=True)
class Unit:
    """Seeded value substitution or bit unit shared by one group of source fields.

    Attributes:
        name: ``quadrant``, ``registers``, ``registers.compact`` or ``<format>.<field>``.
        kind: ``value`` (codebook ``table``) or ``bits`` (stored bit ``order`` plus ``mask``).
        function: Producing catalog function (``functions.VALUE_FUNCTIONS``,
            ``functions.BIT_FUNCTIONS`` or ``quadrant``).
        params: JSON-compatible function parameters.
        width: Source field width in bits.
        fields: ``(format_id, field)`` placements derived from this unit, canonical order.
        table: Value units: ``table[encoded]`` is the output code.
        order: Bit units: stored bit ``i`` occupies source field slot ``order[i]``.
        mask: Bit units: inversion mask of stored bits.
    """

    name: str
    kind: str
    function: str
    params: dict[str, Any]
    width: int
    fields: tuple[tuple[str, str], ...]
    table: tuple[int, ...] = ()
    order: tuple[int, ...] = ()
    mask: int = 0


@dataclass(frozen=True)
class Mapping:
    """A validated scrambled-ISA mapping.

    Attributes:
        seed: Non-negative seed of the deterministic draws.
        level: Runtime level (one of ``layout.SUPPORTED_LEVELS``).
        randomize: Randomized geometry flag.
        parcel_endian: Byte order inside 16-bit instruction parcels: ``little`` at level 0,
            seed-selected at level >= 1.
        used_registers: Sorted corpus registers including x0 when randomized; empty otherwise.
        registers: Selected architectural registers.
        register_codes: Architectural register -> stored register code.
        dispatch: ``length`` predicate and per-constructor ``patterns`` (JSON shape).
        formats: Format ID -> output layout, including randomized fixed-only forms.
        units: Ordinary value/bit units; empty for randomized geometry.
        derived: Cache of derived lookup tables; not part of the mapping's identity.
    """

    seed: int
    level: int
    randomize: bool
    parcel_endian: ParcelEndian
    used_registers: tuple[int, ...]
    registers: tuple[int, ...]
    register_codes: dict[int, int]
    dispatch: dict[str, Any]
    formats: dict[str, FormatLayout]
    units: dict[str, Unit]
    derived: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)


def _int(value: Any, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _same_json(a: Any, b: Any) -> bool:
    native = backend.engine()
    if native is not None:
        same = native.same_json(a, b)  # None outside its exact JSON domain (floats, odd keys)
        if same is not None:
            return same
    return _canonical(a) == _canonical(b)


def _field_spec(fid: Any, fname: Any) -> FieldSpec:
    src = FORMATS.get(fid) if isinstance(fid, str) else None
    if src is not None:
        for fs in src.fields:
            if fs.name == fname:
                return fs
    raise ValueError(f"unknown source field {fid}.{fname}")


def _dispatch_context(spec_id: str) -> dict[str, tuple[tuple[int, ...], int]]:
    """Fixed values of the early dispatch selectors of one constructor, with their bits."""
    spec = INSTRUCTION_BY_ID[spec_id]
    fixed = fixed_constraints(spec)
    return {
        fs.name: (tuple(fs.positions), fixed[fs.name])
        for fs in FORMATS[spec.format_id].fields
        if fs.kind == "selector" and fs.name in _DISPATCH_RANK and fs.name in fixed
    }


def _distinguished(a: dict[str, tuple[tuple[int, ...], int]], b: dict[str, tuple[tuple[int, ...], int]], rank: int) -> bool:
    """Whether two constructors differ in a shared dispatch selector ranked before ``rank``."""
    for name, (positions, value) in a.items():
        other = b.get(name)
        if _DISPATCH_RANK[name] < rank and other is not None and other[0] == positions and other[1] != value:
            return True
    return False


def _confusable_groups(fids: list[str], rank: int, contexts: dict[str, list[dict]]) -> list[list[str]]:
    parent = {fid: fid for fid in fids}

    def find(fid: str) -> str:
        while parent[fid] != fid:
            parent[fid] = parent[parent[fid]]
            fid = parent[fid]
        return fid

    for i, x in enumerate(fids):
        for y in fids[i + 1:]:
            if find(x) != find(y) and any(
                not _distinguished(a, b, rank) for a in contexts[x] for b in contexts[y]
            ):
                parent[find(y)] = find(x)
    groups: dict[str, list[str]] = {}
    for fid in fids:
        groups.setdefault(find(fid), []).append(fid)
    return list(groups.values())


@lru_cache(maxsize=None)
def _unit_uses() -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """Unit names with the ``(format, field)`` placements each unit drives, canonical order."""
    uses: dict[str, list[tuple[str, str]]] = {}
    keyed: dict[tuple[Any, ...], list[str]] = {}
    for fid, src in FORMATS.items():
        for fs in src.fields:
            if fs.name == LENGTH_FIELD:
                uses.setdefault(QUADRANT_UNIT, []).append((fid, fs.name))
            elif fs.kind == "register":
                name = _REGISTER_UNITS.get(tuple(fs.register_domain))
                if name is None:
                    raise ValueError(f"format {fid} field {fs.name}: unsupported register domain")
                uses.setdefault(name, []).append((fid, fs.name))
            else:
                key = (src.length_bits, fs.name, fs.kind, tuple(fs.positions), fs.signed, fs.implicit_low)
                keyed.setdefault(key, []).append(fid)
    contexts: dict[str, list[dict]] = {fid: [] for fid in FORMATS}
    for spec in INSTRUCTIONS:
        contexts[spec.format_id].append(_dispatch_context(spec.spec_id))
    for (_, fname, kind, *_), fids in keyed.items():
        rank = _DISPATCH_RANK.get(fname, _LATE_RANK) if kind == "selector" else _LATE_RANK
        for group in _confusable_groups(fids, rank, contexts):
            uses[f"{group[0]}.{fname}"] = [(fid, fname) for fid in group]
    return tuple((name, tuple(entries)) for name, entries in uses.items())


def _build_unit(seed: int, name: str, uses: tuple[tuple[str, str], ...]) -> Unit:
    fid, fname = uses[0]
    fs = _field_spec(fid, fname)
    width = len(fs.positions)
    if name == QUADRANT_UNIT:
        table = (*SeedStream(seed, "v2:quadrant").shuffle(range(3)), 3)
        return Unit(name=name, kind="value", function=QUADRANT_FUNCTION, params={}, width=width,
                    fields=uses, table=table)
    if name in _REGISTER_PURPOSES:
        purpose = _REGISTER_PURPOSES[name]
        function_label, params_label = f"v2:{purpose}-function", f"v2:{purpose}-params"
    else:
        function_label, params_label = f"v2:unit-function:{fid}:{fname}", f"v2:unit-params:{fid}:{fname}"
    function_stream = SeedStream(seed, function_label)
    params_stream = SeedStream(seed, params_label)
    if fs.kind == "immediate" or (fs.kind != "register" and width > _MAX_CODEBOOK_WIDTH):
        function = BIT_FUNCTIONS[function_stream.randbelow(len(BIT_FUNCTIONS))]
        order, mask, params = build_bits(function, width, params_stream)
        return Unit(name=name, kind="bits", function=function, params=params, width=width,
                    fields=uses, order=tuple(order), mask=mask)
    function = VALUE_FUNCTIONS[function_stream.randbelow(len(VALUE_FUNCTIONS))]
    table, params = build_value(function, width, params_stream)
    return Unit(name=name, kind="value", function=function, params=params, width=width,
                fields=uses, table=tuple(table))


def _build_units(seed: int) -> dict[str, Unit]:
    """``_build_unit`` for every unit of ``_unit_uses()``, natively when available."""
    native = backend.engine()
    if native is not None:
        built = native.ordinary_units(seed)
        if built is not None:
            return {
                name: Unit(name, kind, function, params, width, uses, table, order, mask)
                for (name, uses), (kind, function, params, width, table, order, mask) in zip(_unit_uses(), built)
            }
        backend.note_fallback()
    return {name: _build_unit(seed, name, uses) for name, uses in _unit_uses()}


def _unit_layouts(units: dict[str, Unit], bit_maps: ReadOnly[str, tuple[int, ...]]) -> dict[str, FormatLayout]:
    """Place every unit's fields through the bit maps and assemble the format layouts."""
    native = backend.engine()
    if native is not None:
        formats = native.ordinary_formats(units, bit_maps)
        if formats is not None:
            return formats
        backend.note_fallback()
    placements: dict[str, dict[str, FieldPlacement]] = {fid: {} for fid in FORMATS}
    for unit in units.values():
        for fid, name in unit.fields:
            placements[fid][name] = _placement(unit, _field_spec(fid, name), bit_maps[fid])
    return build_layouts(placements)


def _placement(unit: Unit, fs: FieldSpec, bit_map: tuple[int, ...]) -> FieldPlacement:
    positions = tuple(bit_map[pos] for pos in fs.positions)
    if unit.kind == "value":
        return FieldPlacement(width=len(positions), positions=positions, codebook=unit.table)
    return FieldPlacement(
        width=len(positions), positions=tuple(positions[slot] for slot in unit.order), mask=unit.mask
    )



def _parcel_endian(seed: int, level: int) -> ParcelEndian:
    """Instruction-parcel byte order of a supported level: little at 0, seed-selected above."""
    if level == 0:
        return "little"
    return _PARCEL_ENDIANS[SeedStream(seed, PARCEL_ENDIAN_LABEL).randbelow(len(_PARCEL_ENDIANS))]




def validate_request(level: int, randomize: bool) -> LayoutPolicy:
    """Check a requested level/randomization pair and return the level's placement policy.

    Raises:
        ValueError: If the level is not a supported integer, ``randomize`` is not a boolean,
            or randomized geometry is requested where it is unavailable.
    """
    policy = resolve_policy(level)
    if not isinstance(randomize, bool):
        raise ValueError(f"randomize must be a boolean, got {randomize!r}")
    if randomize and level == 0:
        raise ValueError("--randomize requires --level >= 1")
    return policy


def build_mapping(
    seed: int,
    *,
    level: int,
    randomize: bool = False,
    used_registers: Sequence[int] = (),
) -> Mapping:
    """Build a validated scrambled-ISA mapping.

    ``used_registers`` must contain architectural integers 0..31 in every mode.
    Ordinary geometry ignores the validated sequence; randomized geometry uses its sorted
    union with x0 to select the architecture and all subsequent geometry.

    Raises:
        ValueError: On an invalid seed, request or used-register sequence.
    """
    _int(seed, "seed", minimum=0)
    policy = validate_request(level, randomize)
    if not isinstance(used_registers, Sequence) or isinstance(used_registers, (str, bytes)):
        raise ValueError("used_registers must be a sequence of integers")
    for reg in used_registers:
        if not 0 <= _int(reg, "used_registers entry") < 32:
            raise ValueError(f"used_registers must be architectural numbers 0..31, got {reg!r}")

    if randomize:
        from .randomized import build_components

        used = tuple(sorted({0, *used_registers}))
        components = build_components(seed, level, used)
        registers = components["registers"]
        register_codes = components["register_codes"]
        formats = components["formats"]
        dispatch = components["dispatch"]
        units = {}
    else:
        components = None
        used = ()
        units = _build_units(seed)
        bit_maps = format_bit_maps(policy, seed)
        formats = _unit_layouts(units, bit_maps)
        patterns = compile_patterns(formats)
        full = units["registers"].table
        registers = FULL_REGISTERS
        register_codes = {arch: full[index] for index, arch in enumerate(FULL_REGISTERS)}
        dispatch = _dispatch_record(formats, patterns)

    mapping = Mapping(
        seed=seed,
        level=level,
        randomize=randomize,
        parcel_endian=_parcel_endian(seed, level),
        used_registers=used,
        registers=registers,
        register_codes=register_codes,
        dispatch=dispatch,
        formats=formats,
        units=units,
    )
    # build_components is a pure function of (seed, level, used_registers) (SeedStream draws
    # and the immutable ISA tables only), and the validation below would recompute it for
    # exactly these arguments, so it reuses this build's result instead of a second build.
    _validate_mapping(mapping, _components=components)
    return mapping


def _validate_unit(unit: Unit) -> None:
    label = f"unit {unit.name}"
    width = _int(unit.width, f"{label} width", minimum=1)
    if not isinstance(unit.params, dict) or not isinstance(unit.function, str):
        raise ValueError(f"{label}: function must be a name and params an object")
    if unit.kind == "value":
        size = 1 << width
        table = unit.table
        if unit.order or unit.mask:
            raise ValueError(f"{label}: value unit carries bit-unit order/mask")
        if not isinstance(table, tuple) or len(table) != size:
            raise ValueError(f"{label}: table needs {size} entries")
        for code in table:
            _int(code, f"{label} table entry")
        if sorted(table) != list(range(size)):
            raise ValueError(f"{label}: table is not a permutation of 0..{size - 1}")
        if unit.function == QUADRANT_FUNCTION:
            ok = width == 2 and unit.params == {} and table[3] == 3
        elif unit.function in ("xor", "add"):
            k = unit.params.get("k")
            ok = (
                set(unit.params) == {"k"}
                and not isinstance(k, bool)
                and isinstance(k, int)
                and 1 <= k < size
                and table == tuple((v ^ k) if unit.function == "xor" else (v + k) % size for v in range(size))
            )
        elif unit.function == "permute":
            ok = unit.params == {}
        else:
            raise ValueError(f"{label}: unknown value function {unit.function!r}")
    elif unit.kind == "bits":
        order = unit.order
        if unit.table:
            raise ValueError(f"{label}: bit unit carries a value table")
        if not isinstance(order, tuple) or len(order) != width:
            raise ValueError(f"{label}: order needs {width} entries")
        for slot in order:
            _int(slot, f"{label} order entry")
        if sorted(order) != list(range(width)):
            raise ValueError(f"{label}: order is not a permutation of 0..{width - 1}")
        mask = _int(unit.mask, f"{label} mask", minimum=0)
        if mask >> width:
            raise ValueError(f"{label}: mask exceeds {width} bits")
        if unit.function == "bit_permute":
            ok = mask == 0 and _same_json(unit.params, {"order": list(order)})
        elif unit.function == "bit_reverse":
            ok = mask == 0 and order == tuple(reversed(range(width))) and unit.params == {}
        elif unit.function == "bit_xor":
            ok = mask >= 1 and order == tuple(range(width)) and _same_json(unit.params, {"mask": mask})
        else:
            raise ValueError(f"{label}: unknown bit function {unit.function!r}")
    else:
        raise ValueError(f"{label}: unknown kind {unit.kind!r}")
    if not ok:
        raise ValueError(f"{label}: data does not match function {unit.function} and its params")


def _validate_units(
    units: Any, formats: dict[str, FormatLayout], bit_maps: ReadOnly[str, tuple[int, ...]]
) -> None:
    native = backend.engine()
    if native is not None:
        if native.check_ordinary_units(units, formats, bit_maps):
            return  # the native check passes exactly when the code below completes
        backend.note_fallback()
    expected = dict(_unit_uses())
    if not isinstance(units, dict) or set(units) != set(expected):
        raise ValueError("units must cover exactly the source dispatch and operand groups")
    for name, uses in expected.items():
        unit = units[name]
        if not isinstance(unit, Unit) or unit.name != name:
            raise ValueError(f"unit {name!r} is malformed")
        if unit.fields != uses:
            raise ValueError(f"unit {name}: fields differ from its canonical shared group")
        source_fields = [_field_spec(fid, fname) for fid, fname in uses]
        if _int(unit.width, f"unit {name} width") != len(source_fields[0].positions):
            raise ValueError(f"unit {name}: width differs from its source fields")
        _validate_unit(unit)
        if name == QUADRANT_UNIT and (
            unit.kind != "value" or unit.function != QUADRANT_FUNCTION
        ):
            raise ValueError("unit quadrant must use the length-safe quadrant function")
        if name != QUADRANT_UNIT and unit.function == QUADRANT_FUNCTION:
            raise ValueError(f"unit {name}: quadrant function is reserved for the length selector")
        for (fid, fname), fs in zip(uses, source_fields):
            if len(fs.positions) != unit.width:
                raise ValueError(f"unit {name}: width differs from field {fid}.{fname}")
            if fs.kind == "immediate" and unit.kind != "bits":
                raise ValueError(f"unit {name}: numeric field {fid}.{fname} needs a bit unit")
            if fs.kind == "register" and unit.kind != "value":
                raise ValueError(f"unit {name}: register field {fid}.{fname} needs a value unit")
            if unit.kind == "value" and len(unit.table) != field_domain_size(fs):
                raise ValueError(f"unit {name}: table size differs from field {fid}.{fname} domain")
            if formats[fid].fields[fname] != _placement(unit, fs, bit_maps[fid]):
                raise ValueError(f"format {fid} field {fname}: placement differs from unit {name}")


def _dispatch_record(
    formats: dict[str, FormatLayout], patterns: dict[str, tuple[tuple[int, int], ...]]
) -> dict[str, Any]:
    return {
        "length": {
            "field": LENGTH_FIELD,
            "positions": [0, 1],
            "codes": [[code, length] for code, length in sorted(length_codes(formats).items())],
        },
        "patterns": {spec_id: [list(cube) for cube in cubes] for spec_id, cubes in patterns.items()},
    }


def _validate_mapping(mapping: Mapping, *, _components: dict | None = None) -> None:
    """Validate the actual ISA and cache its recomputed constructor patterns.

    ``_components`` is only for ``build_mapping``: the ``build_components`` result it just
    computed for this mapping's own seed, level and used_registers.
    """
    _int(mapping.seed, "seed", minimum=0)
    policy = validate_request(mapping.level, mapping.randomize)
    if mapping.parcel_endian != _parcel_endian(mapping.seed, mapping.level):
        raise ValueError("parcel_endian differs from the seed-selected instruction-parcel order")
    if not isinstance(mapping.used_registers, tuple):
        raise ValueError("used_registers must be a tuple of architectural numbers 0..31")
    for reg in mapping.used_registers:
        if not 0 <= _int(reg, "used_registers entry") < 32:
            raise ValueError("used_registers must be architectural numbers 0..31")
    if not isinstance(mapping.registers, tuple):
        raise ValueError("registers must be a tuple of architectural numbers")
    for reg in mapping.registers:
        _int(reg, "registers entry")
    if not isinstance(mapping.register_codes, dict):
        raise ValueError("register_codes must be a register-to-code object")
    for reg, code in mapping.register_codes.items():
        _int(reg, "register_codes register")
        _int(code, "register_codes code")
    if not isinstance(mapping.dispatch, dict):
        raise ValueError("dispatch must be an object")
    if not isinstance(mapping.formats, dict) or not all(
        isinstance(fid, str) and isinstance(layout, FormatLayout) for fid, layout in mapping.formats.items()
    ):
        raise ValueError("formats must be a dict of str -> FormatLayout")
    if not isinstance(mapping.units, dict):
        raise ValueError("units must be an object")

    if mapping.randomize:
        from .randomized import build_components

        if mapping.used_registers != tuple(sorted({0, *mapping.used_registers})):
            raise ValueError("randomized used_registers must be sorted, unique and include x0")
        expected = _components
        if expected is None:
            expected = build_components(mapping.seed, mapping.level, mapping.used_registers)
        if not _same_json(mapping.registers, expected["registers"]):
            raise ValueError("randomized registers differ from the seed and used_registers")
        if not _same_json(mapping.register_codes, expected["register_codes"]):
            raise ValueError("randomized register_codes differ from the seed and used_registers")
        if mapping.formats != expected["formats"] or not _same_json(
            _formats_record(mapping.formats), _formats_record(expected["formats"])
        ):
            raise ValueError("randomized format placements differ from the seed and used_registers")
        if not _same_json(mapping.dispatch, expected["dispatch"]):
            raise ValueError("randomized dispatch differs from the seed and used_registers")
        if mapping.units != {}:
            raise ValueError("randomized units must be empty")
        patterns = expected["patterns"]
    else:
        if mapping.used_registers:
            raise ValueError("used_registers must be empty in non-randomized mode")
        if mapping.registers != FULL_REGISTERS:
            raise ValueError("non-randomized registers must be the full x0..x31 architecture")
        if set(mapping.register_codes) != set(FULL_REGISTERS) or sorted(mapping.register_codes.values()) != list(FULL_REGISTERS):
            raise ValueError("register_codes must bijectively map x0..x31 to codes 0..31")
        patterns = compile_patterns(mapping.formats)
        full = tuple(mapping.register_codes[arch] for arch in FULL_REGISTERS)
        for fid, src in FORMATS.items():
            for fs in src.fields:
                if fs.kind == "register" and fs.register_domain == FULL_REGISTERS:
                    if mapping.formats[fid].fields[fs.name].codebook != full:
                        raise ValueError(f"format {fid} field {fs.name}: register codebook differs from register_codes")
        _validate_units(mapping.units, mapping.formats, format_bit_maps(policy, mapping.seed))
        if not _same_json(mapping.dispatch, _dispatch_record(mapping.formats, patterns)):
            raise ValueError("dispatch differs from the actual layouts and constructor patterns")
    mapping.derived["patterns"] = patterns


def _registers_record(mapping: Mapping) -> dict[str, Any]:
    """Serialize the actual register architecture and code assignment."""
    return {
        "selected": list(mapping.registers),
        "codes": [[arch, mapping.register_codes[arch]] for arch in mapping.registers],
    }


def _formats_record(formats: dict[str, FormatLayout]) -> dict[str, Any]:
    """Serialize formats for the language ID."""
    return {
        fid: {
            "length_bits": layout.length_bits,
            "fixed_mask": layout.fixed_mask,
            "fixed_value": layout.fixed_value,
            "fields": {
                name: {
                    "width": fp.width,
                    "positions": list(fp.positions),
                    "mask": fp.mask,
                    "codebook": list(fp.codebook) if fp.codebook else [],
                }
                for name, fp in layout.fields.items()
            },
        }
        for fid, layout in formats.items()
    }


def _units_record(units: dict[str, Unit]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for name, unit in units.items():
        item: dict[str, Any] = {
            "kind": unit.kind,
            "function": unit.function,
            "params": unit.params,
            "width": unit.width,
            "fields": [list(use) for use in unit.fields],
        }
        if unit.kind == "value":
            item["table"] = list(unit.table)
        else:
            item["order"] = list(unit.order)
            item["mask"] = unit.mask
        record[name] = item
    return record


def language_id(mapping: Mapping) -> str:
    """Return the SLEIGH language ID: SHA-256 of the mapping's canonical ISA-only metadata.

    The digest covers the ISA name, parcel byte order, register assignment, dispatch and
    format layouts; seed, file names, hashes and image addresses do not contribute.
    """
    payload = {
        "isa": ISA_NAME,
        "parcel_endian": mapping.parcel_endian,
        "registers": _registers_record(mapping),
        "dispatch": mapping.dispatch,
        "formats": _formats_record(mapping.formats),
    }
    native = backend.engine()
    if native is not None:
        digest = native.canonical_sha256(payload)
        if digest is not NotImplemented:
            return LANGUAGE_PREFIX + digest
        backend.note_fallback()  # _canonical below raises or encodes what the writer skips
    return LANGUAGE_PREFIX + hashlib.sha256(_canonical(payload)).hexdigest()


def _range_rows(label: str, ranges: Any) -> list[list[Any]]:
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, (list, tuple)):
        raise ValueError(f"{label} must be a sequence of (start, end) pairs")
    rows = []
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{label} entry {item!r} must be a (start, end) pair")
        rows.append(list(item))
    return rows


def mapping_to_json(
    mapping: Mapping,
    *,
    input_info: dict[str, Any],
    output_info: dict[str, Any],
    code_ranges: Sequence[tuple[int, int]] | Sequence[Sequence[int]],
    input_code_ranges: Sequence[tuple[int, int]] | Sequence[Sequence[int]],
    image: dict[str, Any],
) -> str:
    """Serialize a mapping with its file, range and image metadata as ``ad-scrambler-mapping/2``.

    Args:
        mapping: Validated mapping.
        input_info: Input file metadata: ``sha256`` (64 lowercase hex digits) and ``size`` (non-negative
            integer bytes).
        output_info: Output file metadata: same keys as ``input_info``.
        code_ranges: Output code ranges: non-empty list of ``[start, end]`` integer pairs.
        input_code_ranges: Input code ranges: same shape as ``code_ranges``.
        image: Image metadata: ``base_address`` (non-negative integer), ``input_code_ranges``,
            ``code_ranges``, ``instructions``, ``segments``, ``padding`` and ``relocation_patches``.

    Returns:
        Canonical JSON text.

    Raises:
        ValueError: On invalid arguments or a mapping that does not survive serialization.
    """
    if not isinstance(mapping, Mapping):
        raise ValueError("mapping must be a Mapping")
    _validate_mapping(mapping)
    document = {
        "format": MAPPING_FORMAT,
        "seed": mapping.seed,
        "level": mapping.level,
        "randomize": mapping.randomize,
        "isa": ISA_NAME,
        "language_id": language_id(mapping),
        "parcel_endian": mapping.parcel_endian,
        "used_registers": list(mapping.used_registers),
        "registers": _registers_record(mapping),
        "dispatch": mapping.dispatch,
        "formats": _formats_record(mapping.formats),
        "units": _units_record(mapping.units),
        "input": input_info,
        "output": output_info,
        "code_ranges": _range_rows("code_ranges", code_ranges),
        "input_code_ranges": _range_rows("input_code_ranges", input_code_ranges),
        "image": image,
    }
    native = backend.engine()
    if native is not None:
        try:
            text = native.dumps_indent2(document)
        except ValueError:
            text = NotImplemented  # json.dumps below raises and words the same error
        if text is not NotImplemented:
            text += "\n"
            # A document of exact dict/list/str/int/float/bool/None (no tuples) is what
            # json.loads(text) would rebuild, with the same types, so it is validated in
            # place; parsing the text back is what mapping_from_json(text) would add.
            if native.is_pure_json(document):
                if _mapping_from_document(document) != mapping:
                    raise ValueError("mapping does not survive serialization")
                return text
            if mapping_from_json(text) != mapping:
                raise ValueError("mapping does not survive serialization")
            return text
        backend.note_fallback()
    try:
        text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mapping metadata is not serializable: {exc}") from exc
    if mapping_from_json(text) != mapping:
        raise ValueError("mapping does not survive serialization")
    return text


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON number {name}")


def _object(value: Any, label: str, keys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if set(value) != set(keys):
        missing = sorted(set(keys) - set(value))
        extra = sorted(set(value) - set(keys))
        raise ValueError(f"{label} keys invalid (missing {missing}, unexpected {extra})")
    return value


def _int_list(value: Any, label: str) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list of integers")
    return [_int(item, f"{label} entry") for item in value]


def _registers_from(record: Any) -> tuple[tuple[int, ...], dict[int, int]]:
    record = _object(record, "registers", {"selected", "codes"})
    selected = _int_list(record["selected"], "registers.selected")
    rows = record["codes"]
    if not isinstance(rows, list):
        raise ValueError("registers.codes must be a list of [register, code] pairs")
    codes: dict[int, int] = {}
    order: list[int] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"registers.codes entry {row!r} must be [register, code]")
        arch = _int(row[0], "registers.codes register")
        if arch in codes:
            raise ValueError(f"registers.codes repeats x{arch}")
        codes[arch] = _int(row[1], f"registers.codes x{arch} code")
        order.append(arch)
    if order != selected:
        raise ValueError("registers.codes must list each selected register once, in order")
    return tuple(selected), codes


def _formats_from(record: Any, randomize: bool) -> dict[str, FormatLayout]:
    field_names = {
        fid: tuple(fs.name for fs in src.fields if not randomize or fs.name != LENGTH_FIELD)
        for fid, src in FORMATS.items()
    }
    if randomize:
        field_names.update({fid: () for fid in ("C_NOP", "C_EBREAK", "PADDING_NOP")})
    record = _object(record, "formats", set(field_names))
    formats: dict[str, FormatLayout] = {}
    for fid, names in field_names.items():
        item = _object(record[fid], f"formats.{fid}", {"length_bits", "fixed_mask", "fixed_value", "fields"})
        fields_record = _object(item["fields"], f"formats.{fid}.fields", set(names))
        fields: dict[str, FieldPlacement] = {}
        for name in names:
            label = f"formats.{fid}.fields.{name}"
            entry = _object(fields_record[name], label, {"width", "positions", "mask", "codebook"})
            fields[name] = FieldPlacement(
                width=_int(entry["width"], f"{label}.width"),
                positions=tuple(_int_list(entry["positions"], f"{label}.positions")),
                mask=_int(entry["mask"], f"{label}.mask"),
                codebook=tuple(_int_list(entry["codebook"], f"{label}.codebook")),
            )
        formats[fid] = FormatLayout(
            name=fid,
            length_bits=_int(item["length_bits"], f"formats.{fid}.length_bits"),
            fields=fields,
            fixed_mask=_int(item["fixed_mask"], f"formats.{fid}.fixed_mask"),
            fixed_value=_int(item["fixed_value"], f"formats.{fid}.fixed_value"),
        )
    return formats


def _units_from(record: Any) -> dict[str, Unit]:
    if not isinstance(record, dict):
        raise ValueError("units must be an object")
    units: dict[str, Unit] = {}
    for name, item in record.items():
        label = f"units.{name}"
        kind = item.get("kind") if isinstance(item, dict) else None
        if kind == "value":
            item = _object(item, label, {"kind", "function", "params", "width", "table", "fields"})
        elif kind == "bits":
            item = _object(item, label, {"kind", "function", "params", "width", "order", "mask", "fields"})
        else:
            raise ValueError(f"{label}.kind must be 'value' or 'bits'")
        uses = item["fields"]
        if not isinstance(uses, list) or not all(
            isinstance(use, list) and len(use) == 2 and all(isinstance(part, str) for part in use) for use in uses
        ):
            raise ValueError(f"{label}.fields must be a list of [format, field] pairs")
        units[name] = Unit(
            name=name,
            kind=kind,
            function=item["function"],
            params=item["params"],
            width=_int(item["width"], f"{label}.width"),
            fields=tuple((use[0], use[1]) for use in uses),
            table=tuple(_int_list(item["table"], f"{label}.table")) if kind == "value" else (),
            order=tuple(_int_list(item["order"], f"{label}.order")) if kind == "bits" else (),
            mask=_int(item["mask"], f"{label}.mask") if kind == "bits" else 0,
        )
    return units


def _file_info(record: Any, label: str) -> int:
    record = _object(record, label, {"sha256", "size"})
    digest = record["sha256"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError(f"{label}.sha256 must be 64 lowercase hex digits")
    return _int(record["size"], f"{label}.size", minimum=0)


def _ranges_from(rows: Any, label: str, size: int) -> list[tuple[int, int]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must be a non-empty list of [start, end] pairs")
    ranges: list[tuple[int, int]] = []
    previous_end = 0
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"{label} entry {row!r} must be [start, end]")
        start = _int(row[0], f"{label} start")
        end = _int(row[1], f"{label} end")
        if start % 2 or end % 2 or not previous_end <= start < end <= size:
            raise ValueError(
                f"{label} entry [{start}, {end}] must be even, sorted, disjoint, nonempty and within {size} bytes"
            )
        previous_end = end
        ranges.append((start, end))
    return ranges


def _validate_image(
    image: Any,
    input_size: int,
    output_size: int,
    input_ranges: list[tuple[int, int]],
    output_ranges: list[tuple[int, int]],
) -> None:
    """Validate the non-random (length-preserving) image map against the ranges and sizes."""
    image = _object(image, "image", _IMAGE_KEYS)
    base = _int(image["base_address"], "image.base_address", minimum=0)
    if base + max(input_size, output_size) > 1 << 32:
        raise ValueError("image does not fit the 32-bit address space at its base address")
    if not _same_json(image["input_code_ranges"], [list(r) for r in input_ranges]):
        raise ValueError("image.input_code_ranges differs from input_code_ranges")
    if not _same_json(image["code_ranges"], [list(r) for r in output_ranges]):
        raise ValueError("image.code_ranges differs from code_ranges")
    if input_size != output_size or input_ranges != output_ranges:
        raise ValueError("non-random output must preserve the image size and code ranges")
    for key in ("padding", "relocation_patches"):
        if image[key] != [] or not isinstance(image[key], list):
            raise ValueError(f"image.{key} must be empty without randomized geometry")

    records = image["instructions"]
    if not isinstance(records, list):
        raise ValueError("image.instructions must be a list")
    index = 0
    native = backend.engine()
    if native is not None and native.check_ordinary_records(records, input_ranges):
        # The native check passes exactly when the loop below completes without raising.
        index = len(records)
        checked_ranges: list[tuple[int, int]] = []
    else:
        if native is not None:
            backend.note_fallback()
        checked_ranges = input_ranges
    for start, end in checked_ranges:
        pos = start
        while pos < end:
            if index >= len(records):
                raise ValueError(f"image.instructions ends before code offset 0x{pos:x}")
            label = f"image.instructions[{index}]"
            record = _object(records[index], label, _INSTRUCTION_KEYS)
            index += 1
            values = {key: _int(record[key], f"{label}.{key}") for key in _INSTRUCTION_KEYS - {"spec_id"}}
            spec = INSTRUCTION_BY_ID.get(record["spec_id"]) if isinstance(record["spec_id"], str) else None
            if spec is None:
                raise ValueError(f"{label}.spec_id {record['spec_id']!r} is not a source constructor")
            length = FORMATS[spec.format_id].length_bits // 8
            if values["input_offset"] != pos or values["output_offset"] != pos:
                raise ValueError(f"{label} must start at offset 0x{pos:x}")
            if values["input_length"] != length or values["output_length"] != length:
                raise ValueError(f"{label} lengths must be {length} bytes for {spec.spec_id}")
            pos += length
        if pos != end:
            raise ValueError(f"image.instructions cross the end of code range [0x{start:x}, 0x{end:x})")
    if index != len(records):
        raise ValueError("image.instructions has records outside the code ranges")

    segments = image["segments"]
    if not isinstance(segments, list):
        raise ValueError("image.segments must be a list")
    pos = 0
    next_code = 0
    for i, segment in enumerate(segments):
        label = f"image.segments[{i}]"
        segment = _object(segment, label, _SEGMENT_KEYS)
        start = _int(segment["input_start"], f"{label}.input_start")
        size = _int(segment["size"], f"{label}.size", minimum=1)
        if start != pos or _int(segment["output_start"], f"{label}.output_start") != pos:
            raise ValueError(f"{label} must start at offset 0x{pos:x}")
        if segment["kind"] == "code":
            if next_code >= len(input_ranges) or input_ranges[next_code] != (pos, pos + size):
                raise ValueError(f"{label} does not match the next code range")
            next_code += 1
        elif segment["kind"] == "data":
            if next_code < len(input_ranges) and pos + size > input_ranges[next_code][0]:
                raise ValueError(f"{label} overlaps a code range")
        else:
            raise ValueError(f"{label}.kind must be 'code' or 'data'")
        pos += size
    if pos != input_size or next_code != len(input_ranges):
        raise ValueError("image.segments must tile the whole image with one segment per code range")


def _mapping_from_document(document: Any) -> Mapping:
    """Load and validate a mapping document."""
    if not isinstance(document, dict):
        raise ValueError("mapping JSON must be an object")
    if document.get("format") != MAPPING_FORMAT:
        raise ValueError(f"unsupported mapping format {document.get('format')!r}; expected {MAPPING_FORMAT!r}")
    _object(document, "mapping", _DOCUMENT_KEYS)
    if document["isa"] != ISA_NAME:
        raise ValueError(f"unsupported isa {document['isa']!r}")
    if not isinstance(document["randomize"], bool):
        raise ValueError("randomize must be a boolean")
    if document["parcel_endian"] not in _PARCEL_ENDIANS:
        raise ValueError(f"parcel_endian {document['parcel_endian']!r} is not a parcel byte order")
    registers, register_codes = _registers_from(document["registers"])
    used_registers = tuple(_int_list(document["used_registers"], "used_registers"))
    mapping = Mapping(
        seed=_int(document["seed"], "seed", minimum=0),
        level=_int(document["level"], "level"),
        randomize=document["randomize"],
        parcel_endian=document["parcel_endian"],
        used_registers=used_registers,
        registers=registers,
        register_codes=register_codes,
        dispatch=document["dispatch"],
        formats=_formats_from(document["formats"], document["randomize"]),
        units=_units_from(document["units"]),
    )
    _validate_mapping(mapping)
    if document["language_id"] != language_id(mapping):
        raise ValueError("language_id does not match the mapping's ISA metadata")
    input_size = _file_info(document["input"], "input")
    output_size = _file_info(document["output"], "output")
    input_ranges = _ranges_from(document["input_code_ranges"], "input_code_ranges", input_size)
    output_ranges = _ranges_from(document["code_ranges"], "code_ranges", output_size)
    if mapping.randomize:
        from . import image
        image.validate_image_metadata(
            document["image"],
            input_size=input_size,
            output_size=output_size,
            input_ranges=input_ranges,
            output_ranges=output_ranges,
            mapping=mapping,
        )
    else:
        _validate_image(document["image"], input_size, output_size, input_ranges, output_ranges)
    return mapping


def mapping_from_json(text: str) -> Mapping:
    """Load and validate an ``ad-scrambler-mapping/2`` document.

    Validates the whole document: exact keys, integer (non-boolean) numbers, the supported
    level, the parcel byte order recomputed from seed and level, unit functions and tables,
    layouts, codebook injections, the length predicate, dispatch cubes and ambiguity,
    register codes, language ID, file sizes/hashes, code ranges and the image map.

    Raises:
        ValueError: If the text is not a valid current-format mapping document.
    """
    if not isinstance(text, str):
        raise ValueError("mapping JSON must be text")
    try:
        document = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid mapping JSON: {exc}") from exc
    return _mapping_from_document(document)
