"""SLEIGH language specification generator and compiler for scrambled RV32IMC.

This module generates the hidden ground-truth lane of the scrambler: a complete
Ghidra SLEIGH language specification (.slaspec, .ldefs, .pspec, .cspec) and the
compiled binary (.sla) for a Mapping.

The emitter is generic over the source ISA tables (isa.FORMATS/INSTRUCTIONS)
and the mapping geometry (Mapping.formats placements):
- Data and instruction tokens are little-endian and instructions are 2-byte
  aligned. Each output instruction length has one token whose bits are all
  available as one-bit unsigned fields u<L>_<bit> and signed fields
  s<L>_<bit>; contiguous run fields f<L>_<lo>_<hi> are added for constant
  pattern constraints. Every logical output bit is converted to its token bit
  for the mapping's instruction-parcel order (identity for little parcels; the
  two bytes of every 16-bit parcel swapped for big parcels), so match cubes,
  operand tables and numeric reconstruction all address token bits.
- Root constructors match the disjoint logical match cubes produced by
  layout.constructor_patterns, so the SLEIGH decoder and the scrambled codec
  accept exactly the same encodings.
- Register operands enumerate every finite register code of a placed field and
  export the actual architectural register varnode. Separate read and write
  tables make x0 reads the constant zero and x0 writes a disposable temporary,
  so loads, links and computed targets keep their side effects.
- Numeric operands rebuild source semantic values from the placed bits; branch
  and jump operands export inst_start-relative RAM targets. Instruction
  semantics are the source InstructionSpec templates.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from string import Formatter

from .isa import FORMATS, INSTRUCTIONS, FieldSpec, InstructionSpec
from .layout import FieldPlacement, FormatLayout, constructor_patterns
from .mapping import Mapping, language_id
from .randomized import PADDING_SPEC, enabled_specs, format_id_for_spec, register_entries

__all__ = [
    "render_slaspec",
    "LDEFS",
    "PSPEC",
    "CSPEC",
    "write_language",
    "compile_sla",
]

# Ghidra processor specification (.pspec) defining the program counter register.
# Byte-for-byte identical to workspace/rv32/rv32.pspec.
PSPEC: str = """<?xml version="1.0" encoding="UTF-8"?>
<processor_spec>
  <programcounter register="pc"/>
</processor_spec>
"""

# Ghidra compiler specification (.cspec) defining default prototype conventions.
# Byte-for-byte identical to workspace/rv32/rv32.cspec.
CSPEC: str = """<compiler_spec>
  <default_proto>
    <prototype name="unknown" extrapop="unknown" stackshift="0">
      <input/>
      <output/>
    </prototype>
  </default_proto>
</compiler_spec>
"""

# Register storage: architectural register xN lives at offset 4*N; pc sits above
# the largest supported register file so register varnodes never move.
_PC_OFFSET = 256
_MAX_REGISTERS = _PC_OFFSET // 4

# User operations of the reference RV32I language, declared first so CALLOTHER
# indices agree with workspace/rv32/rv32.slaspec. Other user operations called by
# source semantic templates follow in order of first use; a parenthesized local,
# operand or register (`product(4)`) is SLEIGH subpiece notation, not a call.
_BASE_PCODEOPS = ("fence", "ecall", "ebreak")

# Semantic-section keywords and built-in operators that take parentheses but are
# not user-defined P-code operations.
_SEMANTIC_BUILTINS = frozenset({
    "if", "goto", "call", "return", "build", "crossbuild", "delayslot", "export",
    "local", "unimpl", "sext", "zext", "carry", "scarry", "sborrow", "nan", "abs",
    "sqrt", "int2float", "float2float", "trunc", "ceil", "floor", "round",
    "popcount", "lzcount", "cpool", "newobject",
})

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_LOCAL_RE = re.compile(r"\blocal\s+([A-Za-z_][A-Za-z0-9_.]*)")
_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
_DISPLAY_WORD_RE = re.compile(r"[A-Za-z0-9_.]+")
_IMPLICIT_DISPLAY_RE = re.compile(r"x(\d+)")
_IMPLICIT_SEMANTIC_RE = re.compile(r"x(\d+)_([rw])")
_REGISTER_SEMANTIC_RE = re.compile(r"(.+)_([rw])")

# Numeric operand table variants:
# - "v": value immediate; displays the semantic value, exports a 4-byte copy.
# - "hi": upper immediate (U-type); displays the encoded upper field and exports
#   it shifted by implicit_low, like the reference immU operand.
# - "shi": signed upper immediate (C.LUI); displays the unsigned source encoding,
#   like the reference ciLuiImm/Ghidra cbigimm operand. Disassembly actions may
#   only assign the displayed operand, so the semantic section sign-extends it
#   before shifting by implicit_low for its 4-byte export.
# - "t": PC-relative target; displays and exports the RAM target address.
# - "c": constant operand (shift amounts, fence sets); exported as a constant.
_NUMERIC_SYMBOL = {"v": "value", "hi": "hi", "shi": "hi", "t": "target", "c": "value"}


def LDEFS(mapping: Mapping) -> str:
    """Return Ghidra language definition XML (.ldefs) content for a mapping.

    Declares processor 'ADScrambled', 32-bit little-endian data, and the hashed
    language ID of the mapping's ISA metadata, referencing scrambled.sla,
    scrambled.pspec, and scrambled.cspec.

    Args:
        mapping: Scrambler mapping defining the scrambled ISA.

    Returns:
        XML text defining the scrambled SLEIGH language for Ghidra.
    """
    lang_id = language_id(mapping)
    variant = lang_id.rsplit(":", 1)[1]
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<language_definitions>
  <language processor="ADScrambled" endian="little" size="32" variant="{variant}"
            version="1.0" slafile="scrambled.sla" processorspec="scrambled.pspec"
            id="{lang_id}">
    <description>Accelerated Dragon scrambled RV32IMC (level {mapping.level})</description>
    <compiler name="Unknown" spec="scrambled.cspec" id="default"/>
  </language>
</language_definitions>
"""


def _sleigh_int(value: int) -> str:
    """Format an integer for a SLEIGH pattern expression without unary minus."""
    return f"0x{value:x}" if value >= 0 else f"(0 - 0x{-value:x})"


def _display_literal(text: str) -> str:
    """Quote identifier-like literal display text so SLEIGH prints it verbatim."""
    if "^" in text or '"' in text:
        raise ValueError(f"unsupported character in display literal {text!r}")
    return _DISPLAY_WORD_RE.sub(lambda match: f'"{match.group(0)}"', text)


class _Emitter:
    """Accumulates tokens, operand tables and root constructors for one mapping."""

    def __init__(self, mapping: Mapping) -> None:
        if mapping.parcel_endian not in ("little", "big"):
            raise ValueError(f"unsupported instruction parcel order {mapping.parcel_endian!r}")
        selected = frozenset(mapping.registers)
        if not selected or min(selected) < 0 or max(selected) >= _MAX_REGISTERS:
            raise ValueError(
                f"register selection must be within x0..x{_MAX_REGISTERS - 1}: {sorted(selected)}"
            )
        self.mapping = mapping
        self.big_parcels = mapping.parcel_endian == "big"
        self.selected = selected
        self.lengths: set[int] = set()
        self.run_fields: dict[int, set[tuple[int, int]]] = {}
        self.table_names: dict[tuple, str] = {}
        self.table_lines: list[str] = []
        self.constructor_lines: list[str] = []
        self.pcodeops: list[str] = list(_BASE_PCODEOPS)

    # Bit geometry -----------------------------------------------------------

    def token_bit(self, length: int, bit: int) -> int:
        """Convert a logical instruction bit to its little-endian token bit.

        Logical bit p lies in parcel floor(p/16); parcel 0 is at the lowest
        address. Little parcels give T(p)=p. Big parcels store the high byte of
        each parcel first, so T(p)=16*floor(p/16)+8*(1-floor((p%16)/8))+(p%8).
        """
        if length <= 0 or length % 16:
            raise ValueError(f"{length}-bit instruction is not a whole number of 16-bit parcels")
        if not 0 <= bit < length:
            raise ValueError(f"bit {bit} outside {length}-bit instruction")
        if not self.big_parcels:
            return bit
        return 16 * (bit // 16) + 8 * (1 - (bit % 16) // 8) + bit % 8

    def token_cube(self, length: int, mask: int, value: int) -> tuple[int, int]:
        """Convert a logical (mask, value) cube to token-bit order."""
        if mask < 0 or mask >> length or value & ~mask:
            raise ValueError(f"invalid {length}-bit match cube mask=0x{mask:x} value=0x{value:x}")
        token_mask = token_value = 0
        for bit in range(length):
            if (mask >> bit) & 1:
                token = self.token_bit(length, bit)
                token_mask |= 1 << token
                token_value |= ((value >> bit) & 1) << token
        return token_mask, token_value

    def placed_code(self, length: int, placement: FieldPlacement, code: int) -> tuple[int, int]:
        """Token-bit (mask, value) of a field holding output code `code`."""
        if len(placement.positions) != placement.width:
            raise ValueError(f"placement width {placement.width} != {len(placement.positions)} positions")
        stored = code ^ placement.mask
        if code < 0 or stored >> placement.width:
            raise ValueError(f"code {code} does not fit {placement.width}-bit placement")
        token_mask = token_value = 0
        for index, bit in enumerate(placement.positions):
            token = self.token_bit(length, bit)
            token_mask |= 1 << token
            token_value |= ((stored >> index) & 1) << token
        return token_mask, token_value

    def constraints(self, length: int, token_mask: int, token_value: int) -> list[str]:
        """Render constraints in runs of at most 32 bits (SLEIGH full-64 equality overflows)."""
        self.lengths.add(length)
        parts: list[str] = []
        bit = 0
        while bit < length:
            if not (token_mask >> bit) & 1:
                bit += 1
                continue
            low = bit
            while bit < length and bit - low < 32 and (token_mask >> bit) & 1:
                bit += 1
            high = bit - 1
            if low == high:
                field = f"u{length}_{low}"
            else:
                self.run_fields.setdefault(length, set()).add((low, high))
                field = f"f{length}_{low}_{high}"
            parts.append(f"{field}=0x{(token_value >> low) & ((1 << (high - low + 1)) - 1):x}")
        return parts

    # Operand tables -----------------------------------------------------------

    def register_table(
        self, format_id: str, layout: FormatLayout, field: FieldSpec, write: bool
    ) -> str:
        """Return the read or write operand table of a register field.

        Each selected architectural register reachable through the field's
        source register domain gets one constructor matching its placed output
        code and exporting the register varnode. x0 reads export constant zero;
        x0 writes export a disposable temporary.
        """
        placement = layout.fields[field.name]
        length = layout.length_bits
        entries: list[tuple[int, int, int]] = []
        if self.mapping.randomize:
            for register, output in register_entries(self.mapping):
                entries.append((register, *self.placed_code(length, placement, output)))
        else:
            domain = field.register_domain
            if placement.codebook and len(placement.codebook) != len(domain):
                raise ValueError(
                    f"{format_id}.{field.name}: codebook size {len(placement.codebook)} "
                    f"!= register domain size {len(domain)}"
                )
            for code, register in enumerate(domain):
                if register not in self.selected:
                    continue
                output = placement.codebook[code] if placement.codebook else code
                entries.append((register, *self.placed_code(length, placement, output)))
        if not entries:
            raise ValueError(f"{format_id}.{field.name}: no selected register is encodable")
        key = ("register", write, length, tuple(entries))
        name = self.table_names.get(key)
        if name is not None:
            return name
        name = f"{format_id}_{field.name}_{'w' if write else 'r'}"
        self.table_names[key] = name
        for register, token_mask, token_value in entries:
            pattern = " & ".join([*self.constraints(length, token_mask, token_value), f"x{register}"])
            if register != 0:
                body = f"export x{register};"
            elif write:
                body = "local discard:4 = 0; export discard;"
            else:
                body = "export 0:4;"
            self.table_lines.append(f"{name}: x{register} is {pattern} {{ {body} }}")
        self.table_lines.append("")
        return name

    def numeric_table(
        self, format_id: str, layout: FormatLayout, field: FieldSpec, variant: str
    ) -> str:
        """Return the operand table rebuilding a numeric field's semantic value.

        Identity-coded placements reconstruct the value from one-bit token
        fields: stored bit i (XOR mask bit i) carries value bit implicit_low+i,
        and the top stored bit of a signed field is a sign-extending signed
        field. Upper-immediate variants instead reconstruct the unsigned source
        encoding for display; "shi" separately sign-extends the semantic export.
        Codebook placements enumerate each source encoding.
        """
        placement = layout.fields[field.name]
        length = layout.length_bits
        source_width = len(field.positions)
        if len(placement.positions) != placement.width:
            raise ValueError(
                f"{format_id}.{field.name}: placement width {placement.width} "
                f"!= {len(placement.positions)} positions"
            )
        if placement.width < source_width:
            raise ValueError(
                f"{format_id}.{field.name}: {placement.width}-bit placement cannot hold "
                f"{source_width}-bit source field"
            )
        if placement.codebook:
            if len(placement.codebook) != 1 << source_width:
                raise ValueError(
                    f"{format_id}.{field.name}: codebook size {len(placement.codebook)} "
                    f"!= {1 << source_width}"
                )
            encoding: tuple = tuple(
                self.placed_code(length, placement, output) for output in placement.codebook
            )
        else:
            encoding = (
                tuple(self.token_bit(length, bit) for bit in placement.positions),
                placement.mask,
            )
        key = (
            "numeric", variant, length, field.signed, field.implicit_low, source_width,
            bool(placement.codebook), encoding,
        )
        name = self.table_names.get(key)
        if name is not None:
            return name
        name = f"{format_id}_{field.name}_{variant}"
        self.table_names[key] = name
        symbol = _NUMERIC_SYMBOL[variant]
        if variant == "v":
            body = "local tmp:4 = value; export tmp;"
        elif variant == "hi":
            body = f"local tmp:4 = hi << {field.implicit_low}; export tmp;"
        elif variant == "shi":
            sign_bit = 1 << (source_width - 1)
            body = (
                f"local tmp:4 = ((hi ^ 0x{sign_bit:x}) - 0x{sign_bit:x}) << {field.implicit_low}; "
                "export tmp;"
            )
        elif variant == "t":
            body = "export *[ram]:4 target;"
        else:
            body = "export *[const]:4 value;"

        def action(expression: str) -> str:
            if variant == "t":
                return f"target = (inst_start + ({expression})) & 0xffffffff;"
            return f"{symbol} = {expression};"

        if placement.codebook:
            sign_bit = 1 << (source_width - 1)
            for encoded, (token_mask, token_value) in enumerate(encoding):
                if variant in ("hi", "shi"):
                    number = encoded
                else:
                    signed = encoded - (sign_bit << 1) if field.signed and encoded & sign_bit else encoded
                    number = signed << field.implicit_low
                pattern = " & ".join(self.constraints(length, token_mask, token_value))
                self.table_lines.append(
                    f"{name}: {symbol} is {pattern} [ {action(_sleigh_int(number))} ] {{ {body} }}"
                )
        else:
            self.lengths.add(length)
            token_bits, mask = encoding
            fields: list[str] = []
            terms: list[str] = []
            for index, token in enumerate(token_bits):
                inverted = (mask >> index) & 1
                if variant in ("hi", "shi"):
                    if index >= source_width:
                        break
                    shift = index
                    sign = False
                else:
                    shift = field.implicit_low + index
                    sign = field.signed and index == placement.width - 1
                if sign:
                    bit_field = f"s{length}_{token}"
                    term = f"((0 - 1 - {bit_field}) << {shift})" if inverted else f"({bit_field} << {shift})"
                else:
                    bit_field = f"u{length}_{token}"
                    term = f"((1 - {bit_field}) << {shift})" if inverted else f"({bit_field} << {shift})"
                fields.append(bit_field)
                terms.append(term)
            pattern = " & ".join(fields)
            expression = " | ".join(terms)
            self.table_lines.append(f"{name}: {symbol} is {pattern} [ {action(expression)} ] {{ {body} }}")
        self.table_lines.append("")
        return name

    # Root constructors --------------------------------------------------------

    def instruction(self, spec: InstructionSpec) -> None:
        """Emit the root constructors of one source instruction specialization."""
        format_spec = FORMATS[spec.format_id]
        layout_fid = format_id_for_spec(spec.spec_id) if self.mapping.randomize else spec.format_id
        layout = self.mapping.formats[layout_fid]
        if layout.length_bits not in (16, 32, 48, 64):
            raise ValueError(f"{spec.spec_id}: unsupported {layout.length_bits}-bit output length")
        self.lengths.add(layout.length_bits)
        fields = {field.name: field for field in format_spec.fields}
        mnemonic = spec.spec_id.split("#", 1)[0]
        if not mnemonic or any(char.isspace() for char in mnemonic):
            raise ValueError(f"invalid mnemonic in spec id {spec.spec_id!r}")

        semantic_keys: list[str] = []
        for _, key, format_spec_text, conversion in Formatter().parse(spec.semantics):
            if key is None:
                continue
            if not key or format_spec_text or conversion:
                raise ValueError(f"{spec.spec_id}: malformed semantic placeholder {{{key}}}")
            if key not in semantic_keys:
                semantic_keys.append(key)
        display_keys = _PLACEHOLDER_RE.findall(spec.display)

        # Constructors whose implicit registers are not part of the register
        # file cannot be expressed; they decode as invalid.
        implicit = set(spec.implicit_registers)
        for key in display_keys:
            match = _IMPLICIT_DISPLAY_RE.fullmatch(key)
            if match:
                implicit.add(int(match.group(1)))
        for key in semantic_keys:
            match = _IMPLICIT_SEMANTIC_RE.fullmatch(key)
            if match:
                implicit.add(int(match.group(1)))
        if not implicit <= self.selected:
            return
        for name, value in spec.fixed_values.items():
            if name != "quadrant":
                fs = fields.get(name)
                if fs is not None and fs.kind == "register" and value not in self.selected:
                    return


        def field_of(name: str, kind: str) -> FieldSpec:
            field = fields.get(name)
            if field is None or field.kind != kind:
                raise ValueError(f"{spec.spec_id}: {spec.format_id} has no {kind} field {name!r}")
            return field

        def numeric(name: str) -> str:
            field = field_of(name, "immediate")
            if name != "imm":
                variant = "c"
            elif field.implicit_low > 0 and field.implicit_low + len(field.positions) == 32:
                variant = "hi"
            elif field.signed and field.implicit_low == 12:
                variant = "shi"
            else:
                variant = "v"
            return self.numeric_table(layout_fid, layout, field, variant)

        def target() -> str:
            return self.numeric_table(layout_fid, layout, field_of("imm", "immediate"), "t")

        operands: list[str] = []

        def operand(name: str) -> str:
            if name not in operands:
                operands.append(name)
            return name

        display_parts: list[str] = []
        position = 0
        for match in _PLACEHOLDER_RE.finditer(spec.display):
            display_parts.append(_display_literal(spec.display[position:match.start()]))
            key = match.group(1)
            implicit_match = _IMPLICIT_DISPLAY_RE.fullmatch(key)
            if implicit_match:
                name = f"x{int(implicit_match.group(1))}"
            elif key == "target":
                name = target()
            elif key in fields and fields[key].kind == "register":
                name = self.register_table(
                    layout_fid, layout, fields[key], f"{key}_w" in semantic_keys
                )
            elif key in fields and fields[key].kind == "immediate":
                name = numeric(key)
            else:
                raise ValueError(f"{spec.spec_id}: unknown display placeholder {{{key}}}")
            display_parts.append(operand(name))
            position = match.end()
        display_parts.append(_display_literal(spec.display[position:]))
        display = "".join(display_parts).strip()

        rendered: dict[str, str] = {}
        for key in semantic_keys:
            implicit_match = _IMPLICIT_SEMANTIC_RE.fullmatch(key)
            register_match = _REGISTER_SEMANTIC_RE.fullmatch(key)
            if implicit_match:
                register = int(implicit_match.group(1))
                write = implicit_match.group(2) == "w"
                if register == 0 and write:
                    raise ValueError(f"{spec.spec_id}: implicit x0 write is not representable")
                rendered[key] = "0:4" if register == 0 else f"x{register}"
            elif register_match and register_match.group(1) in fields and fields[register_match.group(1)].kind == "register":
                rendered[key] = operand(self.register_table(
                    layout_fid, layout, fields[register_match.group(1)], register_match.group(2) == "w"
                ))
            elif key == "target":
                rendered[key] = operand(target())
            elif key in fields and fields[key].kind == "immediate":
                rendered[key] = operand(numeric(key))
            else:
                raise ValueError(f"{spec.spec_id}: unknown semantic placeholder {{{key}}}")
        semantics = spec.semantics.format_map(rendered).strip()
        specific = {*operands, *_LOCAL_RE.findall(semantics), "pc", *(f"x{r}" for r in self.selected)}
        for call in _CALL_RE.findall(semantics):
            if call not in _SEMANTIC_BUILTINS and call not in specific and call not in self.pcodeops:
                self.pcodeops.append(call)

        length = layout.length_bits
        head = f":{mnemonic} {display}" if display else f":{mnemonic}"
        body = f"{{\n    {semantics}\n}}" if semantics else "{ }"
        cubes = constructor_patterns(self.mapping, spec)
        if not cubes:
            raise ValueError(f"{spec.spec_id}: no match patterns")
        for mask, value in cubes:
            if mask & layout.fixed_mask & (value ^ layout.fixed_value):
                raise ValueError(f"{spec.spec_id}: match pattern contradicts {layout_fid} fixed bits")
            mask |= layout.fixed_mask
            value = (value & ~layout.fixed_mask) | (layout.fixed_value & layout.fixed_mask)
            constraints = self.constraints(length, *self.token_cube(length, mask, value))
            if not constraints:
                raise ValueError(f"{spec.spec_id}: match pattern constrains no instruction bits")
            pattern = " & ".join([*constraints, *operands])
            self.constructor_lines.append(f"{head} is {pattern} {body}")

    def padding_instruction(self) -> None:
        """Emit one padding.nop root constructor from PADDING_NOP fixed layout."""
        layout = self.mapping.formats["PADDING_NOP"]
        length = 16
        self.lengths.add(length)
        cubes = ((layout.fixed_mask, layout.fixed_value),)
        for mask, value in cubes:
            if mask & layout.fixed_mask & (value ^ layout.fixed_value):
                raise ValueError(f"{PADDING_SPEC}: match pattern contradicts PADDING_NOP fixed bits")
            mask |= layout.fixed_mask
            value = (value & ~layout.fixed_mask) | (layout.fixed_value & layout.fixed_mask)
            constraints = self.constraints(length, *self.token_cube(length, mask, value))
            if not constraints:
                raise ValueError(f"{PADDING_SPEC}: match pattern constrains no instruction bits")
            pattern = " & ".join(constraints)
            self.constructor_lines.append(f":{PADDING_SPEC} is {pattern} {{ }}")

    # Assembly -----------------------------------------------------------------

    def render(self) -> str:
        """Render the complete .slaspec text."""
        specs = enabled_specs(self.mapping) if self.mapping.randomize else INSTRUCTIONS
        for spec in specs:
            self.instruction(spec)
        if self.mapping.randomize:
            self.padding_instruction()

        register_names = [
            f"x{register}" if register in self.selected else "_"
            for register in range(max(self.selected) + 1)
        ]
        lines: list[str] = [
            f"# Generated by harness.scrambler for {language_id(self.mapping)}; do not edit.",
            "define endian=little;",
            "define alignment=2;",
            "define space ram type=ram_space size=4 default;",
            "define space register type=register_space size=4;",
            "define register offset=0 size=4 [",
            *("    " + " ".join(register_names[i:i + 16]) for i in range(0, len(register_names), 16)),
            "];",
            f"define register offset={_PC_OFFSET} size=4 [ pc ];",
            f"define pcodeop [ {' '.join(self.pcodeops)} ];",
            "",
        ]
        for length in sorted(self.lengths):
            definitions = [f"u{length}_{bit}=({bit},{bit})" for bit in range(length)]
            definitions += [f"s{length}_{bit}=({bit},{bit}) signed" for bit in range(length)]
            definitions += [
                f"f{length}_{low}_{high}=({low},{high})"
                for low, high in sorted(self.run_fields.get(length, ()))
            ]
            lines.append(f"define token instr{length}({length})")
            lines.extend("    " + " ".join(definitions[i:i + 8]) for i in range(0, len(definitions), 8))
            lines.append(";")
            lines.append("")
        lines.extend(self.table_lines)
        lines.extend(self.constructor_lines)
        return "\n".join(lines) + "\n"


def render_slaspec(mapping: Mapping) -> str:
    """Render the complete SLEIGH specification (.slaspec) for a scrambled ISA.

    Constructors are generated from the source instruction table and the
    mapping's format layouts: root patterns are the mapping's disjoint match
    cubes, operands reconstruct architectural registers and semantic immediates,
    and semantics use the source operations' P-code templates. After relayout,
    PC-relative targets and link values use output addresses and actual
    ``inst_next``; assembly operands/P-code constants need not match the original
    image verbatim.

    Args:
        mapping: Scrambler mapping defining register codes, parcel order and
            per-format field placements.

    Returns:
        Complete SLEIGH specification text ready for compilation by compile_sla.

    Raises:
        ValueError: If the mapping geometry or a source template cannot be
            expressed as SLEIGH.
    """
    return _Emitter(mapping).render()


def write_language(mapping: Mapping, directory: Path | str) -> None:
    """Write the complete SLEIGH language files for a mapping to disk.

    Writes scrambled.slaspec, scrambled.ldefs, scrambled.pspec, and
    scrambled.cspec into the specified directory (creating it if needed).

    Args:
        mapping: Scrambler mapping defining the scrambled ISA.
        directory: Destination directory for the generated language files.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scrambled.slaspec").write_text(render_slaspec(mapping), encoding="utf-8")
    (out_dir / "scrambled.ldefs").write_text(LDEFS(mapping), encoding="utf-8")
    (out_dir / "scrambled.pspec").write_text(PSPEC, encoding="utf-8")
    (out_dir / "scrambled.cspec").write_text(CSPEC, encoding="utf-8")


def compile_sla(slaspec: Path | str, sla: Path | str, compiler: Path | str) -> None:
    """Compile a SLEIGH specification (.slaspec) into binary language format (.sla).

    Invokes the Ghidra SLEIGH compiler with `-l` to report pattern conflicts and
    `-e` to enforce `local` declarations.

    Args:
        slaspec: Path to the input .slaspec file.
        sla: Path to the destination .sla binary file.
        compiler: Path to the Ghidra 'sleigh' compiler executable.

    Raises:
        RuntimeError: If the SLEIGH compiler exits with a non-zero return code.
    """
    res = subprocess.run(
        [str(compiler), "-l", "-e", str(slaspec), str(sla)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"SLEIGH compile failed:\n{res.stdout}{res.stderr}")
