"""Instruction-format geometry, placement policies and constructor dispatch cubes.

Placement model:
    A :class:`FormatLayout` places source payload fields in the scrambled instruction.
    Each :class:`FieldPlacement` substitutes an input through ``codebook`` (empty means
    identity), XORs it with ``mask``, then stores bit ``i`` at logical output bit
    ``positions[i]``. Ordinary register inputs index ``FieldSpec.register_domain``;
    randomized register inputs are architectural register numbers. Immediate inputs are
    encoded payloads ``semantic >> implicit_low``; selectors and reserved payloads are
    raw integers. Sparse codebooks use ``-1`` for unassigned inputs, never emitted codes.
    Logical bit ``p`` is bit ``p`` of the instruction integer whose 16-bit parcel ``k``
    holds bits ``16k .. 16k+15``.

Ordinary policies:
    :class:`LayoutPolicy` carries the placement passes (global move, per-format move,
    scatter) and :func:`resolve_policy` maps a runtime level to its policy. Only levels in
    :data:`SUPPORTED_LEVELS` resolve. :func:`format_bit_maps` turns a policy and seed into one
    source-bit -> output-bit map per source format. Levels 0 and 1 use the identity map:
    every field stays inside its own source bits (values and immediate bit units still
    scramble). Level 1 differs only in the mapping's seed-selected instruction-parcel byte
    order, which never changes logical bit positions. Level 2 applies one global block
    permutation per instruction length (:data:`GLOBAL_BLOCKS`) to every format of that
    length: whole source blocks move after the pinned length bits 0,1, keeping their
    internal bit order, so contiguous opcode/funct/register fields stay contiguous and
    fields sharing source bits share destination bits. Level 3 then moves each format's
    unpinned fields independently (:func:`pinned_fields` keeps the dispatch discriminants
    at their level 2 positions), searching deterministically and backtracking. Level 4
    scatters multibit nonnumeric fields genuinely noncontiguously; dispatch pins use one
    shared scatter per length and each format places its remaining bits independently.

Ordinary dispatch:
    :func:`compile_patterns` turns each source constructor's finite-domain constraints
    (fixed values, nonzero fields, excluded values) into logical-output ``(mask, value)``
    match cubes through the actual codebooks, masks and positions. A forbidden value is
    removed by cube subtraction, splitting on each constrained bit the cube leaves free in
    ascending bit order. A constructor whose fixed values strictly contain those of another
    constructor of the same format is a specialization (HINT, no-op or special form): its
    cubes are subtracted from the general constructor. Any remaining overlap between
    constructors of one length, and any cube that does not fix a length code of its own
    format's length in the low two bits, rejects the geometry. SLEIGH emission and the
    scrambled decoder consume these same cubes.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterator
from typing import Mapping as ReadOnly

from . import backend
from .isa import (
    FORMATS,
    INSTRUCTION_BY_ID,
    INSTRUCTIONS,
    FieldSpec,
    FormatSpec,
    InstructionSpec,
    field_code,
    field_value,
)
from .rng import SeedStream

if TYPE_CHECKING:
    from .mapping import Mapping

__all__ = [
    "FieldPlacement",
    "FormatLayout",
    "GLOBAL_BLOCKS",
    "LayoutPolicy",
    "LENGTH_FIELD",
    "SUPPORTED_LEVELS",
    "build_layouts",
    "compile_patterns",
    "constructor_pattern_table",
    "constructor_patterns",
    "decode_field",
    "encode_field",
    "fixed_constraints",
    "format_bit_maps",
    "gather_field",
    "global_bit_map",
    "length_codes",
    "pinned_fields",
    "placement_bits",
    "resolve_policy",
    "scatter_field",
    "validate_layouts",
]

Cube = tuple[int, int]

# Source field holding the first-parcel length code; source value 3 marks a 32-bit instruction.
LENGTH_FIELD = "quadrant"
LENGTH_POSITIONS: tuple[int, ...] = (0, 1)
_WIDE_CODE = 3
_FIELD_KINDS = frozenset({"selector", "register", "immediate", "reserved"})


@dataclass(frozen=True)
class FieldPlacement:
    """Output placement of one source field.

    Attributes:
        width: Stored output width in bits.
        positions: ``positions[i]`` is the logical output bit holding stored bit ``i``.
        mask: Bit ``i`` inverts stored bit ``i``.
        codebook: Input -> stored code before XOR; empty means identity, ``-1`` an
            unassigned input. Ordinary register inputs are source-domain indices;
            randomized register inputs are architectural register numbers.
    """

    width: int
    positions: tuple[int, ...]
    mask: int = 0
    codebook: tuple[int, ...] = ()


@dataclass(frozen=True)
class FormatLayout:
    """Output layout of a source format or randomized fixed-only form.

    Attributes:
        name: Source format ID or randomized ``C_NOP``, ``C_EBREAK``, ``PADDING_NOP``.
        length_bits: Output instruction length in bits.
        fields: Source payload placements keyed by field name. Ordinary geometry covers
            every source field; randomized geometry replaces ``quadrant`` with fixed
            length/format tags, and fixed-only forms may have no fields.
        fixed_mask: Output bits not owned by any field.
        fixed_value: Required values of ``fixed_mask`` bits.
    """

    name: str
    length_bits: int
    fields: dict[str, FieldPlacement]
    fixed_mask: int = 0
    fixed_value: int = 0


@dataclass(frozen=True)
class LayoutPolicy:
    """Placement passes applied on top of the base (source-position) placement."""

    global_move: bool = False
    per_format_move: bool = False
    scatter: bool = False


# Levels whose complete pipeline is implemented, with their placement policy. Level 1 keeps
# the level 0 placement; its parcel byte order is drawn by ``mapping.build_mapping``.
_POLICIES: dict[int, LayoutPolicy] = {
    0: LayoutPolicy(),
    1: LayoutPolicy(),
    2: LayoutPolicy(global_move=True),
    3: LayoutPolicy(global_move=True, per_format_move=True),
    4: LayoutPolicy(global_move=True, per_format_move=True, scatter=True),
}
SUPPORTED_LEVELS: tuple[int, ...] = tuple(_POLICIES)

# Inclusive source bit blocks moved as units by the level 2 global pass, per length in bits.
# Bits 0,1 (the length code) are pinned and precede every block.
GLOBAL_BLOCKS: dict[int, tuple[tuple[int, int], ...]] = {
    16: ((2, 6), (7, 11), (12, 12), (13, 15)),
    32: ((2, 6), (7, 11), (12, 14), (15, 19), (20, 24), (25, 31)),
}


def resolve_policy(level: int) -> LayoutPolicy:
    """Return the placement policy of a runtime level.

    Raises:
        ValueError: If ``level`` is not an integer (booleans rejected) or not supported.
    """
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(f"level must be an integer, got {level!r}")
    policy = _POLICIES.get(level)
    if policy is None:
        supported = ", ".join(str(lvl) for lvl in SUPPORTED_LEVELS)
        raise ValueError(f"unsupported level {level}; supported levels: {supported}")
    return policy


def _block_bit_map(length: int, order: tuple[int, ...]) -> tuple[int, ...]:
    bit_map = list(range(length))
    start = len(LENGTH_POSITIONS)
    for index in order:
        lo, hi = GLOBAL_BLOCKS[length][index]
        for offset in range(hi - lo + 1):
            bit_map[lo + offset] = start + offset
        start += hi - lo + 1
    return tuple(bit_map)


def _global_orders(seed: int, length: int) -> list[tuple[int, ...]]:
    """Candidate block orders of one length, starting at the seed-selected order.

    Raises:
        ValueError: If ``length`` has no global block partition.
    """
    blocks = GLOBAL_BLOCKS.get(length)
    if blocks is None:
        raise ValueError(f"no global block partition for {length}-bit instructions")
    orders = list(permutations(range(len(blocks))))
    moving = [
        order
        for order in orders
        if all(_block_bit_map(length, order)[lo] != lo for lo, _ in blocks)
    ]
    pool = moving or orders
    first = SeedStream(seed, f"v2:global-block:{length}").randbelow(len(pool))
    return pool[first:] + pool[:first]


def global_bit_map(seed: int, length: int) -> tuple[int, ...]:
    """Return the level 2 source-bit -> output-bit map shared by every ``length``-bit format.

    Block orders are enumerated lexicographically; the seed selects among the orders that
    move every block start (all orders if none does). Blocks are laid out contiguously
    after the pinned length bits, each keeping its internal bit order.

    Raises:
        ValueError: If ``length`` has no global block partition.
    """
    return _block_bit_map(length, _global_orders(seed, length)[0])


# Dispatch discriminants the level 3 per-format pass keeps at their level 2 positions: they
# tell formats apart before any moved operand is read.
_PINNED_FIELDS: dict[int, frozenset[str]] = {
    16: frozenset({LENGTH_FIELD, "funct3", "funct2"}),
    32: frozenset({LENGTH_FIELD, "opcode", "funct3"}),
}
_FORMAT_PINS: dict[str, frozenset[str]] = {
    "CI_LUI": frozenset({"rd"}),
    "CI_ADDI16SP": frozenset({"rd"}),
}
# Register fields of which at least one must sit elsewhere than in R, per format.
_DISTINCT_FROM_R: dict[str, tuple[str, ...]] = {"I": ("rd", "rs1"), "S": ("rs1", "rs2")}


def pinned_fields(fid: str) -> frozenset[str]:
    """Fields of a format that the level 3 per-format pass leaves at level 2 positions."""
    src = FORMATS[fid]
    pins = _PINNED_FIELDS[src.length_bits] | _FORMAT_PINS.get(fid, frozenset())
    return pins & {fs.name for fs in src.fields}


def _separated(a: InstructionSpec, b: InstructionSpec) -> bool:
    """Whether a pinned field shared at identical source bits tells ``a`` and ``b`` apart."""
    fields_a = {fs.name: fs for fs in FORMATS[a.format_id].fields}
    fields_b = {fs.name: fs for fs in FORMATS[b.format_id].fields}
    for name in sorted(pinned_fields(a.format_id) & pinned_fields(b.format_id)):
        if tuple(fields_a[name].positions) != tuple(fields_b[name].positions):
            continue
        va, vb = a.fixed_values.get(name), b.fixed_values.get(name)
        if va is not None and vb is not None and va != vb:
            return True
        if va is not None and va in b.excluded_values.get(name, ()):
            return True
        if vb is not None and vb in a.excluded_values.get(name, ()):
            return True
        if (va == 0 and name in b.nonzero_fields) or (vb == 0 and name in a.nonzero_fields):
            return True
    return False


def _require_pinned_dispatch(length: int) -> None:
    """Reject a source table whose formats the pinned fields cannot tell apart.

    Raises:
        ValueError: Naming the first constructor pair no pinned field separates.
    """
    specs = [spec for spec in INSTRUCTIONS if FORMATS[spec.format_id].length_bits == length]
    for i, a in enumerate(specs):
        for b in specs[i + 1:]:
            if a.format_id != b.format_id and not _separated(a, b):
                raise ValueError(
                    f"per-format placement cannot keep {a.spec_id} ({a.format_id}, fixed {a.fixed_values}) "
                    f"apart from {b.spec_id} ({b.format_id}, fixed {b.fixed_values}): no pinned field "
                    f"{sorted(pinned_fields(a.format_id) & pinned_fields(b.format_id))} distinguishes them"
                )


def _format_candidates(seed: int, fid: str, base: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """Per-format source-bit -> output-bit maps over the level 2 map ``base``, in search order.

    Pinned fields keep their ``base`` positions. Movable nonnumeric fields are placed widest
    first, then by name, as contiguous ascending runs at seed-shuffled free starts; numeric
    fields then fill the remaining bits ascending in format-field and logical-bit order.
    Maps equal to ``base`` come last, only if no other map exists.
    """
    src = FORMATS[fid]
    length = src.length_bits
    pins = pinned_fields(fid)
    fixed: dict[int, int] = {}
    used = 0
    for fs in src.fields:
        if fs.name in pins:
            for pos in fs.positions:
                fixed[pos] = base[pos]
                used |= 1 << base[pos]
    movable = sorted(
        (fs for fs in src.fields if fs.name not in pins and fs.kind != "immediate"),
        key=lambda fs: (-len(fs.positions), fs.name),
    )
    numeric = [fs for fs in src.fields if fs.name not in pins and fs.kind == "immediate"]
    starts = {
        fs.name: SeedStream(seed, f"v2:per-format-start:{fid}:{fs.name}").shuffle(
            range(length - len(fs.positions) + 1)
        )
        for fs in movable
    }

    def complete(assigned: dict[int, int], taken: int) -> tuple[int, ...]:
        free = iter(bit for bit in range(length) if not taken >> bit & 1)
        result = dict(assigned)
        for fs in numeric:
            for pos in fs.positions:
                result[pos] = next(free)
        return tuple(result[pos] for pos in range(length))

    def place(index: int, assigned: dict[int, int], taken: int) -> Iterator[tuple[int, ...]]:
        if index == len(movable):
            yield complete(assigned, taken)
            return
        fs = movable[index]
        run = (1 << len(fs.positions)) - 1
        for start in starts[fs.name]:
            if taken & (run << start):
                continue
            moved = dict(assigned)
            moved.update({pos: start + i for i, pos in enumerate(fs.positions)})
            yield from place(index + 1, moved, taken | (run << start))

    saw_base = moved_any = False
    for candidate in place(0, fixed, used):
        if candidate == base:
            saw_base = True
            continue
        moved_any = True
        yield candidate
    if saw_base and not moved_any:
        yield base


def _distinct_from_r(fid: str, chosen: dict[str, tuple[int, ...]]) -> bool:
    names = _DISTINCT_FROM_R.get(fid)
    if names is None:
        return True
    fields = {fs.name: fs for fs in FORMATS[fid].fields}
    return any(
        any(chosen[fid][pos] != chosen["R"][pos] for pos in fields[name].positions) for name in names
    )


def _per_format_maps(seed: int, length: int) -> dict[str, tuple[int, ...]]:
    """Level 3 per-format maps of one length, backtracking formats then global block orders.

    Raises:
        ValueError: If no global order admits a legal per-format assignment.
    """
    _require_pinned_dispatch(length)
    fids = [fid for fid, src in FORMATS.items() if src.length_bits == length]
    for order in _global_orders(seed, length):
        base = _block_bit_map(length, order)
        chosen: dict[str, tuple[int, ...]] = {}

        def search(
            index: int,
            base: tuple[int, ...] = base,
            chosen: dict[str, tuple[int, ...]] = chosen,
        ) -> bool:
            if index == len(fids):
                return True
            fid = fids[index]
            for candidate in _format_candidates(seed, fid, base):
                chosen[fid] = candidate
                if _distinct_from_r(fid, chosen) and search(index + 1):
                    return True
            chosen.pop(fid, None)
            return False

        if search(0):
            return dict(chosen)
    raise ValueError(
        f"no {length}-bit per-format placement keeps pins {dict(_PINNED_FIELDS)} / {dict(_FORMAT_PINS)} "
        f"and moves R registers relative to {dict(_DISTINCT_FROM_R)} under any global block order"
    )


@lru_cache(maxsize=64)
def format_bit_maps(policy: LayoutPolicy, seed: int) -> ReadOnly[str, tuple[int, ...]]:
    """Return the source-bit -> output-bit map of every source format.

    Identity without a global move; a shared global block map at level 2; per-format
    placement at level 3; and shared-dispatch/per-format-payload scatter at level 4. The
    result is cached and read-only.

    Raises:
        ValueError: If the policy requests an invalid pass combination or no legal
            placement/scatter exists.
    """
    if (policy.per_format_move and not policy.global_move) or (policy.scatter and not policy.per_format_move):
        raise ValueError(f"placement policy {policy} is not provided by any supported level")
    native = backend.engine()
    if native is not None:
        built = native.ordinary_bit_maps(policy.global_move, policy.per_format_move, policy.scatter, seed)
        if built is not None:
            return MappingProxyType(dict(zip(FORMATS, built)))
        backend.note_fallback()  # the reference below raises or computes the same maps
    maps: dict[str, tuple[int, ...]] = {}
    for length in sorted({src.length_bits for src in FORMATS.values()}):
        if policy.per_format_move:
            maps.update(_per_format_maps(seed, length))
            continue
        bit_map = global_bit_map(seed, length) if policy.global_move else tuple(range(length))
        maps.update({fid: bit_map for fid, src in FORMATS.items() if src.length_bits == length})
    if policy.scatter:
        maps = _scatter_format_maps(seed, maps)
    return MappingProxyType({fid: maps[fid] for fid in FORMATS})


def _noncontiguous(positions: tuple[int, ...]) -> bool:
    return len(positions) > 1 and sorted(positions) != list(range(min(positions), min(positions) + len(positions)))


def scatter_positions(
    seed: int, fid: str, length: int, fields: dict[str, tuple[int, ...]],
    numeric: set[str], reserved: tuple[int, ...], pins: dict[str, tuple[int, ...]],
) -> dict[str, tuple[int, ...]]:
    """Seeded finite destination search with genuine noncontiguity for multibit nonnumerics.

    Pins are already shared/scattered dispatch vectors. All other nonnumeric fields take
    disjoint subsets in seeded destination order; numerics receive remaining bits. This
    changes positions only, never codebooks, inversion masks or numeric value-bit order.
    """
    chosen = dict(pins)
    used = sum(1 << bit for bit in reserved)
    for name, positions in pins.items():
        mask = sum(1 << bit for bit in positions)
        if used & mask or len(positions) != len(fields[name]):
            raise ValueError(f"scatter {fid}.{name}: pinned fields overlap reserved bits or each other")
        used |= mask
    available = SeedStream(seed, f"v2:scatter:{fid}").shuffle(
        bit for bit in range(length) if bit not in reserved
    )
    names = sorted((name for name in fields if name not in pins and name not in numeric),
                   key=lambda name: (-len(fields[name]), name))

    def search(index: int, taken: int) -> bool:
        if index == len(names):
            return True
        name = names[index]
        width = len(fields[name])
        free = [bit for bit in available if not taken >> bit & 1]
        for vector in combinations(free, width):
            if width > 1 and not _noncontiguous(vector):
                continue
            chosen[name] = vector
            if search(index + 1, taken | sum(1 << bit for bit in vector)):
                return True
        chosen.pop(name, None)
        return False

    if not search(0, used):
        raise ValueError(f"no genuinely scattered {length}-bit assignment for {fid} around pins {pins}")
    taken = {bit for vector in chosen.values() for bit in vector}
    free = iter(bit for bit in available if bit not in taken)
    for name in fields:
        if name not in chosen:
            chosen[name] = tuple(next(free) for _ in fields[name])
    return chosen


def _scatter_format_maps(seed: int, maps: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Scatter shared dispatch once per length, then each format's remaining payload."""
    dispatch = {}
    for length in sorted(GLOBAL_BLOCKS):
        free = list(range(2, length))
        interleave = free[::2] + free[1::2]
        candidates = [tuple(range(2)) + tuple(order[start:] + order[:start])
                      for order in (interleave, interleave[::-1]) for start in range(len(order))]
        pinned_vectors = {
            tuple(maps[fid][bit] for bit in fs.positions)
            for fid, source in FORMATS.items() if source.length_bits == length
            for fs in source.fields if fs.name in pinned_fields(fid) and fs.name != LENGTH_FIELD
            and len(fs.positions) > 1
        }
        for permutation in SeedStream(seed, f"v2:scatter-dispatch:{length}").shuffle(candidates):
            if all(_noncontiguous(tuple(permutation[bit] for bit in vector)) for vector in pinned_vectors):
                dispatch[length] = permutation
                break
        else:
            raise ValueError(f"no {length}-bit shared dispatch scatter for pinned vectors {pinned_vectors}")
    result = {}
    for fid, source in FORMATS.items():
        fields = {fs.name: tuple(maps[fid][bit] for bit in fs.positions)
                  for fs in source.fields if fs.name != LENGTH_FIELD}
        pins = {name: tuple(dispatch[source.length_bits][bit] for bit in fields[name])
                for name in pinned_fields(fid) if name != LENGTH_FIELD}
        numeric = {fs.name for fs in source.fields if fs.kind == "immediate"}
        placed = scatter_positions(seed, fid, source.length_bits, fields, numeric, (0, 1), pins)
        bit_map = list(range(source.length_bits))
        for fs in source.fields:
            if fs.name in placed:
                for bit, destination in zip(fs.positions, placed[fs.name]):
                    bit_map[bit] = destination
        result[fid] = tuple(bit_map)
    return result


def build_layouts(placements: dict[str, dict[str, FieldPlacement]]) -> dict[str, FormatLayout]:
    """Assemble one FormatLayout per source format, in canonical ``FORMATS`` order.

    Args:
        placements: Final placement of every source field.
    """
    return {
        fid: FormatLayout(
            name=fid,
            length_bits=src.length_bits,
            fields={fs.name: placements[fid][fs.name] for fs in src.fields},
        )
        for fid, src in FORMATS.items()
    }


def _require_int(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return value


def field_domain_size(fs: FieldSpec) -> int:
    """Number of source encoded values of a field (register-domain size for registers)."""
    if fs.kind == "register":
        return len(fs.register_domain)
    return 1 << len(fs.positions)


def _encoded_or_none(fs: FieldSpec, value: Any) -> int | None:
    """Source encoded value of a semantic field value, or None outside the field domain."""
    _require_int(f"field {fs.name!r} value", value)
    try:
        return field_code(fs, value)
    except ValueError:
        return None


def encode_field(fs: FieldSpec, value: int) -> int:
    """Convert a semantic field value to its source encoded value.

    Registers map an architectural number to its ``register_domain`` index; immediates drop
    ``implicit_low`` zero bits and keep ``width`` two's-complement (signed) or unsigned bits;
    selectors and reserved payload are raw integers.

    Raises:
        ValueError: If the value is not an integer or lies outside the field's domain.
    """
    return field_code(fs, value)


def decode_field(fs: FieldSpec, encoded: int) -> int:
    """Convert a source encoded field value to its semantic value (inverse of encode_field)."""
    return field_value(fs, encoded)


def placement_bits(fp: FieldPlacement) -> int:
    """Logical output bit mask occupied by a placement."""
    bits = 0
    for pos in fp.positions:
        bits |= 1 << pos
    return bits


def scatter_field(fp: FieldPlacement, encoded: int) -> int:
    """Logical output bits of a source encoded value under a placement.

    Raises:
        ValueError: If the encoded value is not an integer in the source domain.
    """
    domain_size = len(fp.codebook) if fp.codebook else 1 << fp.width
    if not 0 <= _require_int("encoded field value", encoded) < domain_size:
        raise ValueError(f"encoded field value {encoded} is outside [0, {domain_size})")
    if fp.codebook and fp.codebook[encoded] < 0:
        raise ValueError(f"encoded field value {encoded} is not assigned")
    stored = (fp.codebook[encoded] if fp.codebook else encoded) ^ fp.mask
    word = 0
    for i, pos in enumerate(fp.positions):
        if stored >> i & 1:
            word |= 1 << pos
    return word


def gather_field(fp: FieldPlacement, word: int) -> int:
    """Source encoded value stored by a placement in a logical output word.

    Raises:
        ValueError: If the stored code is not in the placement's codebook.
    """
    if _require_int("logical instruction word", word) < 0:
        raise ValueError("logical instruction word must be non-negative")
    stored = 0
    for i, pos in enumerate(fp.positions):
        stored |= (word >> pos & 1) << i
    code = stored ^ fp.mask
    if not fp.codebook:
        return code
    try:
        return fp.codebook.index(code)
    except ValueError:
        raise ValueError(f"field code {code} is not assigned") from None


def fixed_constraints(spec: InstructionSpec) -> dict[str, int]:
    """Fixed semantic field values of a constructor, including the implied 32-bit length code."""
    fixed = dict(spec.fixed_values)
    src = FORMATS[spec.format_id]
    if src.length_bits == 32 and any(fs.name == LENGTH_FIELD for fs in src.fields):
        if fixed.setdefault(LENGTH_FIELD, _WIDE_CODE) != _WIDE_CODE:
            raise ValueError(
                f"constructor {spec.spec_id}: 32-bit {LENGTH_FIELD} must be {_WIDE_CODE}, "
                f"got {fixed[LENGTH_FIELD]}"
            )
    return fixed


def _validate_layout(fid: str, src: FormatSpec, layout: Any) -> None:
    if not isinstance(layout, FormatLayout):
        raise ValueError(f"format {fid}: layout must be a FormatLayout")
    if layout.name != fid:
        raise ValueError(f"format {fid}: layout is named {layout.name!r}")
    length = _require_int(f"format {fid} length_bits", layout.length_bits)
    if length != src.length_bits:
        raise ValueError(
            f"format {fid}: output length {length} differs from source length {src.length_bits}"
        )
    full = (1 << length) - 1
    fixed_mask = _require_int(f"format {fid} fixed_mask", layout.fixed_mask)
    fixed_value = _require_int(f"format {fid} fixed_value", layout.fixed_value)
    if fixed_mask < 0 or fixed_mask & ~full or fixed_value < 0 or fixed_value & ~fixed_mask:
        raise ValueError(f"format {fid}: fixed bits mask 0x{fixed_mask:x} value 0x{fixed_value:x} invalid")
    if not isinstance(layout.fields, dict) or set(layout.fields) != {fs.name for fs in src.fields}:
        raise ValueError(f"format {fid}: placements must cover exactly the source fields")
    used = fixed_mask
    for fs in src.fields:
        label = f"format {fid} field {fs.name}"
        if fs.kind not in _FIELD_KINDS:
            raise ValueError(f"{label}: unknown source field kind {fs.kind!r}")
        fp = layout.fields[fs.name]
        if not isinstance(fp, FieldPlacement):
            raise ValueError(f"{label}: placement must be a FieldPlacement")
        width = len(fs.positions)
        if _require_int(f"{label} width", fp.width) != width:
            raise ValueError(f"{label}: width {fp.width} differs from source width {width}")
        if not isinstance(fp.positions, tuple) or len(fp.positions) != width:
            raise ValueError(f"{label}: needs exactly {width} positions")
        bits = 0
        for pos in fp.positions:
            if not 0 <= _require_int(f"{label} position", pos) < length:
                raise ValueError(f"{label}: position {pos} outside {length}-bit instruction")
            if bits >> pos & 1:
                raise ValueError(f"{label}: position {pos} repeated")
            bits |= 1 << pos
        if bits & used:
            raise ValueError(f"{label}: positions overlap another field or fixed bits")
        used |= bits
        if not 0 <= _require_int(f"{label} mask", fp.mask) < (1 << width):
            raise ValueError(f"{label}: mask 0x{fp.mask:x} exceeds {width} bits")
        if not isinstance(fp.codebook, tuple):
            raise ValueError(f"{label}: codebook must be a tuple")
        if fp.codebook:
            if fs.kind == "immediate":
                raise ValueError(f"{label}: numeric field cannot use a value codebook")
            if len(fp.codebook) != field_domain_size(fs):
                raise ValueError(f"{label}: codebook needs {field_domain_size(fs)} entries")
            for code in fp.codebook:
                if not 0 <= _require_int(f"{label} code", code) < (1 << width):
                    raise ValueError(f"{label}: code {code} exceeds {width} bits")
            if len(set(fp.codebook)) != len(fp.codebook):
                raise ValueError(f"{label}: codebook is not injective")
        elif field_domain_size(fs) > (1 << width):
            raise ValueError(f"{label}: identity codebook cannot hold the register domain")
    if used != full:
        raise ValueError(f"format {fid}: bits 0x{full & ~used:x} have no field or fixed value")


def length_codes(formats: dict[str, FormatLayout]) -> dict[int, int]:
    """Return the first-parcel length predicate: output low-two-bit code -> length in bits.

    The length field must have one placement shared by every format, stay at logical bits
    0 and 1, permute the compressed source codes 0..2 among themselves and keep 3 (32-bit).

    Raises:
        ValueError: If the length field placement violates these rules.
    """
    shared: FieldPlacement | None = None
    for fid, src in FORMATS.items():
        fs = next((f for f in src.fields if f.name == LENGTH_FIELD), None)
        if fs is None or fs.kind != "selector" or tuple(fs.positions) != LENGTH_POSITIONS:
            raise ValueError(f"format {fid}: source {LENGTH_FIELD} selector must occupy bits 0,1")
        fp = formats[fid].fields[LENGTH_FIELD]
        if shared is None:
            shared = fp
        elif fp != shared:
            raise ValueError(f"format {fid}: {LENGTH_FIELD} placement differs from other formats")
    if shared is None or shared.positions != LENGTH_POSITIONS:
        raise ValueError(f"{LENGTH_FIELD} must stay at logical bits 0,1")
    codes = [(shared.codebook[q] if shared.codebook else q) ^ shared.mask for q in range(4)]
    if codes[_WIDE_CODE] != _WIDE_CODE or sorted(codes[:_WIDE_CODE]) != [0, 1, 2]:
        raise ValueError(f"{LENGTH_FIELD} map must permute 0..2 and keep 3, got {codes}")
    return {code: 32 if q == _WIDE_CODE else 16 for q, code in sorted(enumerate(codes), key=lambda x: x[1])}


def validate_layouts(formats: Any) -> None:
    """Validate every format layout's geometry, widths, masks, codebooks and length predicate.

    Raises:
        ValueError: On any invalid or missing layout.
    """
    if not isinstance(formats, dict) or set(formats) != set(FORMATS):
        raise ValueError("layouts must cover exactly the source formats")
    for fid, src in FORMATS.items():
        _validate_layout(fid, src, formats[fid])
    length_codes(formats)


def _overlaps(a: Cube, b: Cube) -> bool:
    return not ((a[1] ^ b[1]) & a[0] & b[0])


def _subtract(cube: Cube, cut: Cube) -> list[Cube]:
    """Disjoint cubes covering ``cube`` minus ``cut``."""
    if not _overlaps(cube, cut):
        return [cube]
    mask, value = cube
    cut_mask, cut_value = cut
    pieces: list[Cube] = []
    free = cut_mask & ~mask
    while free:
        bit = free & -free
        pieces.append((mask | bit, (value & ~bit) | (~cut_value & bit)))
        mask |= bit
        value = (value & ~bit) | (cut_value & bit)
        free &= free - 1
    return pieces


def _subtract_all(cubes: list[Cube], cut: Cube) -> list[Cube]:
    out: list[Cube] = []
    for cube in cubes:
        out.extend(_subtract(cube, cut))
    return out


def _constraint_cubes(spec: InstructionSpec, layout: FormatLayout, fixed: dict[str, int]) -> list[Cube]:
    src = FORMATS[spec.format_id]
    fields = {fs.name: fs for fs in src.fields}
    forbidden = [(name, 0) for name in spec.nonzero_fields]
    for name, values in spec.excluded_values.items():
        forbidden.extend((name, value) for value in values)
    for name in [*fixed, *(name for name, _ in forbidden)]:
        if name not in fields:
            raise ValueError(f"constructor {spec.spec_id}: unknown field {name!r} of format {src.name}")
    mask, value = layout.fixed_mask, layout.fixed_value
    for name, semantic in fixed.items():
        encoded = _encoded_or_none(fields[name], semantic)
        if encoded is None:
            raise ValueError(f"constructor {spec.spec_id}: fixed {name}={semantic} outside field domain")
        fp = layout.fields[name]
        mask |= placement_bits(fp)
        value |= scatter_field(fp, encoded)
    cubes = [(mask, value)]
    for name, semantic in forbidden:
        if name in fixed:
            if fixed[name] == semantic:
                raise ValueError(f"constructor {spec.spec_id}: fixed {name}={semantic} is forbidden")
            continue
        encoded = _encoded_or_none(fields[name], semantic)
        if encoded is None:
            continue
        fp = layout.fields[name]
        cubes = _subtract_all(cubes, (placement_bits(fp), scatter_field(fp, encoded)))
    if not cubes:
        raise ValueError(f"constructor {spec.spec_id} has an empty encoding domain")
    return cubes


def _check_disjoint(
    patterns: dict[str, tuple[Cube, ...]],
    formats: dict[str, FormatLayout],
    format_ids: dict[str, str] | None = None,
) -> None:
    native = backend.engine()
    if native is not None and hasattr(native, "randomized_cubes_disjoint"):
        # Same per-spec lookups, in the same order, as the reference loop below (so lookup
        # errors are unchanged); the extension only answers "disjoint" (True). On an overlap
        # (False) or an input it cannot represent (None) the reference runs and raises.
        groups = []
        for spec_id, cubes in patterns.items():
            fid = format_ids[spec_id] if format_ids is not None else INSTRUCTION_BY_ID[spec_id].format_id
            groups.append((formats[fid].length_bits, cubes))
        verdict = native.randomized_cubes_disjoint(groups)
        if verdict is True:
            return
        if verdict is None:
            backend.note_fallback()
    by_length: dict[int, list[tuple[str, int, int]]] = {}
    for spec_id, cubes in patterns.items():
        fid = format_ids[spec_id] if format_ids is not None else INSTRUCTION_BY_ID[spec_id].format_id
        length = formats[fid].length_bits
        by_length.setdefault(length, []).extend((spec_id, m, v) for m, v in cubes)
    for length, entries in by_length.items():
        common = (1 << length) - 1
        for _, mask, _ in entries:
            common &= mask
        buckets: dict[int, list[tuple[str, int, int]]] = {}
        for entry in entries:
            buckets.setdefault(entry[2] & common, []).append(entry)
        for bucket in buckets.values():
            for i in range(len(bucket)):
                id_a, mask_a, value_a = bucket[i]
                for j in range(i + 1, len(bucket)):
                    id_b, mask_b, value_b = bucket[j]
                    if not ((value_a ^ value_b) & mask_a & mask_b):
                        raise ValueError(
                            f"ambiguous constructors {id_a} and {id_b}: cubes "
                            f"(0x{mask_a:x}, 0x{value_a:x}) and (0x{mask_b:x}, 0x{value_b:x}) overlap"
                        )


def compile_patterns(formats: dict[str, FormatLayout]) -> dict[str, tuple[Cube, ...]]:
    """Validate layouts and compile every source constructor into disjoint match cubes.

    Returns:
        ``spec_id -> ((mask, value), ...)`` over logical output bits, in ``INSTRUCTIONS``
        order; the cubes of all constructors of one output length are pairwise disjoint.

    Raises:
        ValueError: On invalid geometry, unrepresentable or contradictory constraints, a
            constructor without encodings, a cube without its length code, or ambiguity.
    """
    native = backend.engine()
    if native is not None:
        patterns = native.compile_ordinary_patterns(formats)
        if patterns is not None:
            return patterns
        backend.note_fallback()  # the reference below raises the exact error
    validate_layouts(formats)
    lengths = length_codes(formats)
    if len(INSTRUCTION_BY_ID) != len(INSTRUCTIONS):
        raise ValueError("source constructor IDs are not unique")
    raw: dict[str, list[Cube]] = {}
    fixed_sets: dict[str, frozenset[tuple[str, int]]] = {}
    by_format: dict[str, list[str]] = {}
    for spec in INSTRUCTIONS:
        fixed = fixed_constraints(spec)
        fixed_sets[spec.spec_id] = frozenset(fixed.items())
        raw[spec.spec_id] = _constraint_cubes(spec, formats[spec.format_id], fixed)
        by_format.setdefault(spec.format_id, []).append(spec.spec_id)
    patterns: dict[str, tuple[Cube, ...]] = {}
    for spec in INSTRUCTIONS:
        cubes = raw[spec.spec_id]
        general = fixed_sets[spec.spec_id]
        for other in by_format[spec.format_id]:
            if general < fixed_sets[other]:
                for cut in raw[other]:
                    cubes = _subtract_all(cubes, cut)
        if not cubes:
            raise ValueError(f"constructor {spec.spec_id} is shadowed by its specializations")
        length = formats[spec.format_id].length_bits
        for mask, value in cubes:
            if mask & 3 != 3 or lengths[value & 3] != length:
                raise ValueError(f"constructor {spec.spec_id}: cube does not fix a {length}-bit length code")
        patterns[spec.spec_id] = tuple(cubes)
    _check_disjoint(patterns, formats)
    return patterns


def constructor_pattern_table(mapping: Mapping) -> dict[str, tuple[Cube, ...]]:
    """Return the validated match cubes of every constructor of a mapping (cached)."""
    table = mapping.derived.get("patterns")
    if table is None:
        if mapping.randomize:
            from .randomized import patterns_for_mapping
            table = patterns_for_mapping(mapping)
        else:
            table = compile_patterns(mapping.formats)
        mapping.derived["patterns"] = table
    return table


def constructor_patterns(mapping: Mapping, spec: InstructionSpec) -> tuple[Cube, ...]:
    """Return the disjoint logical-output ``(mask, value)`` cubes matching one constructor.

    Raises:
        ValueError: If ``spec`` is not a source constructor.
    """
    if not isinstance(spec, InstructionSpec) or INSTRUCTION_BY_ID.get(spec.spec_id) != spec:
        raise ValueError(f"unknown constructor {spec!r}")
    return constructor_pattern_table(mapping)[spec.spec_id]
