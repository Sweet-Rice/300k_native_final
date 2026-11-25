"""Flatten the Python ISA and mapping tables into the plain tuples ``_native`` loads.

The C++ core has no ISA or mapping knowledge of its own: ``configure`` hands it
``isa.FORMATS`` / ``isa.INSTRUCTIONS`` / ``isa._BUCKETS`` once, and ``codec`` hands it
one mapping's layouts plus the dispatch table ``transform._decoder`` builds, so the
Python modules stay the single definition of both. Tuple shapes are documented next to
``configure_isa`` and ``make_codec`` in ``native/module.cpp``.
"""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

from . import isa
from .layout import fixed_constraints

if TYPE_CHECKING:
    from .mapping import Mapping

_KINDS = {"selector": 0, "register": 1, "immediate": 2, "reserved": 3}
_FORMAT_INDEX = {fid: index for index, fid in enumerate(isa.FORMATS)}
SPEC_INDEX = {spec.spec_id: index for index, spec in enumerate(isa.INSTRUCTIONS)}
_PCREL_FORMATS = frozenset({"B", "J", "CB_BRANCH", "CJ"})  # randomized.PCREL_FORMATS


def _field_index(spec: isa.InstructionSpec) -> dict[str, int]:
    return {fs.name: i for i, fs in enumerate(isa.FORMATS[spec.format_id].fields)}


def configure(native: ModuleType) -> None:
    """Load the source ISA tables into the extension."""
    from .randomized import PADDING_SPEC

    formats = tuple(
        (
            fid,
            fmt.length_bits,
            tuple(
                (fs.name, _KINDS[fs.kind], tuple(fs.positions), fs.signed, fs.implicit_low,
                 tuple(fs.register_domain))
                for fs in fmt.fields
            ),
        )
        for fid, fmt in isa.FORMATS.items()
    )
    specs = []
    for spec in isa.INSTRUCTIONS:
        index = _field_index(spec)
        specs.append((
            spec.spec_id,
            _FORMAT_INDEX[spec.format_id],
            tuple((index[name], value) for name, value in spec.fixed_values.items()),
            tuple((index[name], value) for name, value in fixed_constraints(spec).items()),
            tuple(index[name] for name in spec.nonzero_fields),
            tuple((index[name], tuple(values)) for name, values in spec.excluded_values.items()),
            tuple(spec.implicit_registers),
            spec.format_id in _PCREL_FORMATS,
        ))
    buckets = tuple(
        (length_bits, key, tuple((m.mask, m.value, SPEC_INDEX[m.spec.spec_id]) for m in entries))
        for (length_bits, key), entries in isa._BUCKETS.items()
    )
    masks = (isa._COMMON_MASKS.get(16, 0), isa._COMMON_MASKS.get(32, 0))
    native.configure_isa(formats, tuple(specs), masks, buckets, isa.DecodedInstruction,
                         dict(SPEC_INDEX), PADDING_SPEC)
    configure_ordinary(native)


def _ordinary_units() -> tuple | None:
    """mapping._build_unit's stream labels and unit kind per unit, ``_unit_uses()`` order."""
    from . import mapping

    try:
        uses = mapping._unit_uses()
    except Exception:  # the reference raises on every build; never take the native path
        return None
    units = []
    for name, entries in uses:
        fid, fname = entries[0]
        fs = mapping._field_spec(fid, fname)
        width = len(fs.positions)
        if name == mapping.QUADRANT_UNIT:
            units.append((0, "", "", width))
            continue
        if name in mapping._REGISTER_PURPOSES:
            purpose = mapping._REGISTER_PURPOSES[name]
            labels = (f"v2:{purpose}-function", f"v2:{purpose}-params")
        else:
            labels = (f"v2:unit-function:{fid}:{fname}", f"v2:unit-params:{fid}:{fname}")
        bits = fs.kind == "immediate" or (fs.kind != "register" and width > mapping._MAX_CODEBOOK_WIDTH)
        units.append((1 if bits else 2, *labels, width))
    return tuple(units)


def _ordinary_specs() -> tuple | None:
    """Per constructor: encoded fixed constraints, encoded forbidden values in
    layout._constraint_cubes order, and its specializations (layout.compile_patterns)."""
    from . import layout

    if len(isa.INSTRUCTION_BY_ID) != len(isa.INSTRUCTIONS):
        return None
    by_format: dict[str, list[isa.InstructionSpec]] = {}
    fixed_sets = {}
    rows = []
    try:
        for spec in isa.INSTRUCTIONS:
            src = isa.FORMATS[spec.format_id]
            fields = {fs.name: fs for fs in src.fields}
            index = _field_index(spec)
            fixed = layout.fixed_constraints(spec)
            forbidden = [(name, 0) for name in spec.nonzero_fields]
            for name, values in spec.excluded_values.items():
                forbidden.extend((name, value) for value in values)
            if any(name not in fields for name in [*fixed, *(name for name, _ in forbidden)]):
                return None
            fixed_rows = []
            for name, semantic in fixed.items():
                encoded = layout._encoded_or_none(fields[name], semantic)
                if encoded is None:
                    return None
                fixed_rows.append((index[name], encoded))
            forbidden_rows = []
            for name, semantic in forbidden:
                if name in fixed:
                    if fixed[name] == semantic:
                        return None
                    continue
                encoded = layout._encoded_or_none(fields[name], semantic)
                if encoded is not None:
                    forbidden_rows.append((index[name], encoded))
            fixed_sets[spec.spec_id] = frozenset(fixed.items())
            by_format.setdefault(spec.format_id, []).append(spec)
            rows.append((spec, tuple(fixed_rows), tuple(forbidden_rows)))
    except Exception:
        return None
    return tuple(
        (fixed_rows, forbidden_rows, tuple(
            SPEC_INDEX[other.spec_id] for other in by_format[spec.format_id]
            if fixed_sets[spec.spec_id] < fixed_sets[other.spec_id]
        ))
        for spec, fixed_rows, forbidden_rows in rows
    )


def configure_ordinary(native: ModuleType) -> None:
    """Load the ordinary-geometry tables of layout.py / mapping.py / functions.py.

    Anything the reference would reject for every seed (a static table it raises on)
    leaves the matching native entry point disabled, so the reference always runs it.
    """
    from . import functions, layout, mapping

    fids = tuple(isa.FORMATS)
    length_field = tuple(
        next((i for i, fs in enumerate(src.fields) if fs.name == layout.LENGTH_FIELD), -1)
        for src in isa.FORMATS.values()
    )
    pinned = []
    for fid, src in isa.FORMATS.items():
        try:
            pins = layout.pinned_fields(fid)
        except Exception:
            pins = None
        pinned.append(tuple(i for i, fs in enumerate(src.fields) if pins is not None and fs.name in pins))
    distinct = tuple(
        None if fid not in layout._DISTINCT_FROM_R else tuple(
            i for i, fs in enumerate(src.fields) if fs.name in layout._DISTINCT_FROM_R[fid]
        )
        for fid, src in isa.FORMATS.items()
    )
    lengths = sorted({src.length_bits for src in isa.FORMATS.values()})
    blocks = None
    if (
        all(length in layout.GLOBAL_BLOCKS for length in lengths)
        and sorted(layout.GLOBAL_BLOCKS) == lengths
        and len(layout.LENGTH_POSITIONS) == 2
        and all(idx >= 0 and tuple(isa.FORMATS[fid].fields[idx].positions) == layout.LENGTH_POSITIONS
                for fid, idx in zip(fids, length_field))
    ):
        blocks = tuple((length, tuple(layout.GLOBAL_BLOCKS[length])) for length in sorted(layout.GLOBAL_BLOCKS))
    # Level 3/4 preconditions the reference checks on every call or relies on:
    # _require_pinned_dispatch passes, every pin set resolves, and the R map is chosen
    # before any format of _DISTINCT_FROM_R (no KeyError in _distinct_from_r).
    per_format_ok = "R" in isa.FORMATS
    try:
        for length in lengths:
            layout._require_pinned_dispatch(length)
        for fid in isa.FORMATS:
            layout.pinned_fields(fid)
    except Exception:
        per_format_ok = False
    if per_format_ok:
        for fid in layout._DISTINCT_FROM_R:
            if fid not in isa.FORMATS or fids.index(fid) < fids.index("R") or \
                    isa.FORMATS[fid].length_bits != isa.FORMATS["R"].length_bits:
                per_format_ok = False
            elif not set(layout._DISTINCT_FROM_R[fid]) <= {fs.name for fs in isa.FORMATS[fid].fields}:
                per_format_ok = False
    native.configure_ordinary(
        fids,
        _ordinary_units(),
        tuple(functions.VALUE_FUNCTIONS),
        tuple(functions.BIT_FUNCTIONS),
        mapping.QUADRANT_FUNCTION,
        blocks,
        len(layout.LENGTH_POSITIONS),
        length_field,
        tuple(pinned),
        distinct,
        fids.index("R") if "R" in isa.FORMATS else -1,
        per_format_ok,
        _ordinary_specs(),
        layout.FormatLayout,
        layout.FieldPlacement,
    )
    try:
        uses = mapping._unit_uses()
    except Exception:
        return  # units stay unconfigured: ordinary_formats / check_ordinary_units decline
    field_index = {fid: {fs.name: i for i, fs in enumerate(src.fields)} for fid, src in isa.FORMATS.items()}
    native.configure_ordinary_units(
        mapping.Unit,
        tuple((name, tuple((_FORMAT_INDEX[fid], field_index[fid][fname]) for fid, fname in entries))
              for name, entries in uses),
    )


def codec(native: ModuleType, mapping: Mapping) -> Any:
    """Return the extension's Codec for ``mapping``, cached in ``mapping.derived``."""
    cached = mapping.derived.get("native_codec")
    if cached is not None:
        return cached
    from .randomized import PADDING_SPEC, format_id_for_spec
    from .transform import _decoder, enabled_spec_ids

    layout_ids = list(mapping.formats)
    layout_index = {fid: i for i, fid in enumerate(layout_ids)}
    layouts = tuple(
        (fid, layout.length_bits, layout.fixed_mask, layout.fixed_value)
        for fid, layout in mapping.formats.items()
    )
    enabled = enabled_spec_ids(mapping)
    specs = []
    shared: dict[tuple[str, str], tuple] = {}  # corpus port: placements depend on (layout, source format) only
    for spec in isa.INSTRUCTIONS:
        fid = format_id_for_spec(spec.spec_id) if mapping.randomize else spec.format_id
        layout = mapping.formats[fid]
        placements = shared.get((fid, spec.format_id))
        if placements is None:
            placements = shared[fid, spec.format_id] = tuple(
                (fp.width, tuple(fp.positions), fp.mask, tuple(fp.codebook))
                if (fp := layout.fields.get(fs.name)) is not None else None
                for fs in isa.FORMATS[spec.format_id].fields
            )
        specs.append((layout_index[fid], spec.spec_id in enabled, placements))
    lengths, grouped = _decoder(mapping)
    padding_index = len(isa.INSTRUCTIONS)
    groups = tuple(
        (bits, tuple(
            (mask, tuple((value, padding_index if spec_id == PADDING_SPEC else SPEC_INDEX[spec_id])
                         for value, spec_id in values.items()))
            for mask, values in masks
        ))
        for bits, masks in grouped.items()
    )
    result = native.make_codec(
        mapping.randomize,
        mapping.parcel_endian == "big",
        tuple(lengths[code] for code in range(4)),
        layouts,
        tuple(specs),
        layout_index.get("PADDING_NOP", -1) if mapping.randomize else -1,
        groups,
    )
    mapping.derived["native_codec"] = result
    return result
