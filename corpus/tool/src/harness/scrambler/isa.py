"""Source RV32IMC instruction model and standard little-endian source codec.

The scrambler reads ordinary RISC-V RV32I/RV32IMC code: little-endian 16-bit parcels, 16-bit
compressed (quadrant 0..2) and 32-bit (quadrant 3) instructions, freely mixed and 2-byte aligned.
This module is the single description of that source ISA; layout/mapping, the scrambled codec,
SLEIGH emission and image analysis all derive their work from these tables.

Records:
- `FieldSpec`: one source field. `positions[i]` is the instruction bit holding encoded bit i,
  listed in logical (semantic) bit order. Numeric fields are signed or unsigned and omit
  `implicit_low` always-zero low value bits. Register fields map an encoded code to an
  architectural register through `register_domain` (`tuple(range(32))` full, `tuple(range(8, 16))`
  compact). Kinds: `selector`, `register`, `immediate`, `reserved`; a reserved field is ignored
  payload unless an instruction fixes it.
- `FormatSpec`: one distinct physical layout. Its fields cover every instruction bit exactly once,
  starting with `quadrant` (bits 0..1). Thirty-two-bit formats keep the upper five original opcode
  bits in `opcode` (bits 2..6) and fix quadrant 3.
- `InstructionSpec`: one canonical constructor. Constraints are stated on semantic field values:
  `fixed_values` (every selector is fixed), `nonzero_fields` and `excluded_values`. They describe
  finite match cubes, and specifications are pairwise disjoint, so no source encoding matches two
  constructors and no ordering rule is needed. Valid HINT encodings are separate specifications
  named `<mnemonic>#<suffix>` whose semantics are empty, preserving every original bit.
- `DecodedInstruction`: one decoded instruction; `values` holds every field of its format
  (selectors and reserved payload included) as architectural registers and full semantic
  immediates, `raw` the instruction bits and `length` its size in bytes.

Templates:
- `display` lists operands only: `{field}` for a format field, `{target}` for the absolute
  PC-relative target of a branch/jump `imm`, `{xN}` for an implicit architectural register.
- `semantics` is a SLEIGH body for `str.format_map`: `{F_r}` / `{F_w}` read / write register
  field F (x0 reads zero, x0 writes are discarded), `{imm}` `{shamt}` `{pred}` `{succ}` `{fm}`
  numeric operands, `{target}` the PC-relative target and `{xN_r}` / `{xN_w}` implicit registers.
  Literal braces would be doubled. Loads into x0 keep their memory access, compressed
  read-modify-write registers use the same field for `_r` and `_w`, jumps compute their target
  before writing the link register, and M operations read both operands before writing rd.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from operator import and_

from . import backend

__all__ = [
    "FieldSpec",
    "FormatSpec",
    "InstructionSpec",
    "DecodedInstruction",
    "FORMATS",
    "INSTRUCTIONS",
    "INSTRUCTION_BY_ID",
    "field_code",
    "field_value",
    "decode_instruction",
    "encode_instruction",
]


@dataclass(frozen=True)
class FieldSpec:
    """One source instruction field.

    Attributes:
        name: Canonical field name, shared by fields with the same role.
        kind: `selector`, `register`, `immediate` or `reserved`.
        positions: Instruction bit holding encoded bit i, in logical bit order.
        signed: True for two's-complement immediates.
        implicit_low: Number of omitted always-zero low bits of an immediate value.
        register_domain: Architectural register for each encoded register code.
    """

    name: str
    kind: str
    positions: tuple[int, ...]
    signed: bool = False
    implicit_low: int = 0
    register_domain: tuple[int, ...] = ()


@dataclass(frozen=True)
class FormatSpec:
    """One distinct source layout whose fields cover all `length_bits` bits exactly once."""

    name: str
    length_bits: int
    fields: tuple[FieldSpec, ...]


@dataclass(frozen=True)
class InstructionSpec:
    """One canonical source constructor.

    Attributes:
        spec_id: Mnemonic, or `<mnemonic>#<suffix>` for a HINT specialization.
        format_id: Key of its `FormatSpec` in `FORMATS`.
        fixed_values: Required semantic value per field; includes every selector.
        nonzero_fields: Fields whose semantic value must not be zero.
        excluded_values: Forbidden semantic values per field.
        implicit_registers: Architectural registers used without a register field.
        display: Operand display template.
        semantics: SLEIGH semantic body template.
    """

    spec_id: str
    format_id: str
    fixed_values: dict[str, int]
    nonzero_fields: tuple[str, ...]
    excluded_values: dict[str, tuple[int, ...]]
    implicit_registers: tuple[int, ...]
    display: str
    semantics: str


@dataclass(frozen=True)
class DecodedInstruction:
    """One decoded instruction at byte `offset` spanning `length` bytes."""

    offset: int
    spec_id: str
    values: dict[str, int]
    raw: int
    length: int


_FIELD_KINDS = frozenset({"selector", "register", "immediate", "reserved"})
_FULL_REGISTERS = tuple(range(32))
_COMPACT_REGISTERS = tuple(range(8, 16))


def _selector(name: str, positions: Iterable[int]) -> FieldSpec:
    return FieldSpec(name, "selector", tuple(positions))


def _register(name: str, positions: Iterable[int], domain: tuple[int, ...]) -> FieldSpec:
    return FieldSpec(name, "register", tuple(positions), register_domain=domain)


def _immediate(
    name: str, positions: Iterable[int], *, signed: bool = False, implicit_low: int = 0
) -> FieldSpec:
    return FieldSpec(name, "immediate", tuple(positions), signed=signed, implicit_low=implicit_low)


def _reserved(name: str, positions: Iterable[int]) -> FieldSpec:
    return FieldSpec(name, "reserved", tuple(positions))


_QUADRANT = _selector("quadrant", (0, 1))

# 32-bit fields.
_OPCODE = _selector("opcode", range(2, 7))
_RD = _register("rd", range(7, 12), _FULL_REGISTERS)
_FUNCT3 = _selector("funct3", range(12, 15))
_RS1 = _register("rs1", range(15, 20), _FULL_REGISTERS)
_RS2 = _register("rs2", range(20, 25), _FULL_REGISTERS)
_FUNCT7 = _selector("funct7", range(25, 32))

# 16-bit fields. Bit 12 is a selector wherever it is not an immediate bit (CR funct4 low bit,
# CA funct6 bit 2, and the RV32 shamt[5] whose set value is custom encoding space).
_C_FUNCT3 = _selector("funct3", range(13, 16))
_C_FUNCT1 = _selector("funct1", (12,))
_C_FUNCT2 = _selector("funct2", (10, 11))
_C_RS2 = _register("rs2", range(2, 7), _FULL_REGISTERS)
_C_RD_LOW = _register("rd", range(2, 5), _COMPACT_REGISTERS)
_C_RS2_LOW = _register("rs2", range(2, 5), _COMPACT_REGISTERS)
_C_RD_HIGH = _register("rd", range(7, 10), _COMPACT_REGISTERS)
_C_RS1_HIGH = _register("rs1", range(7, 10), _COMPACT_REGISTERS)
_C_IMM6 = (2, 3, 4, 5, 6, 12)
_C_WORD_OFFSET = (6, 10, 11, 12, 5)


def _format(name: str, length_bits: int, *fields: FieldSpec) -> FormatSpec:
    return FormatSpec(name, length_bits, fields)


FORMATS: dict[str, FormatSpec] = {
    fmt.name: fmt
    for fmt in (
        _format("R", 32, _QUADRANT, _OPCODE, _RD, _FUNCT3, _RS1, _RS2, _FUNCT7),
        _format(
            "I", 32, _QUADRANT, _OPCODE, _RD, _FUNCT3, _RS1,
            _immediate("imm", range(20, 32), signed=True),
        ),
        _format(
            "I_SHIFT", 32, _QUADRANT, _OPCODE, _RD, _FUNCT3, _RS1,
            _immediate("shamt", range(20, 25)), _FUNCT7,
        ),
        _format(
            "S", 32, _QUADRANT, _OPCODE,
            _immediate("imm", (*range(7, 12), *range(25, 32)), signed=True),
            _FUNCT3, _RS1, _RS2,
        ),
        _format(
            "B", 32, _QUADRANT, _OPCODE,
            _immediate("imm", (*range(8, 12), *range(25, 31), 7, 31), signed=True, implicit_low=1),
            _FUNCT3, _RS1, _RS2,
        ),
        _format(
            "U", 32, _QUADRANT, _OPCODE, _RD, _immediate("imm", range(12, 32), implicit_low=12)
        ),
        _format(
            "J", 32, _QUADRANT, _OPCODE, _RD,
            _immediate(
                "imm", (*range(21, 31), 20, *range(12, 20), 31), signed=True, implicit_low=1
            ),
        ),
        # FENCE rd/rs1 are reserved for future fences: base implementations ignore them.
        _format(
            "FENCE", 32, _QUADRANT, _OPCODE, _reserved("fence_rd", range(7, 12)), _FUNCT3,
            _reserved("fence_rs1", range(15, 20)), _immediate("succ", range(20, 24)),
            _immediate("pred", range(24, 28)), _immediate("fm", range(28, 32)),
        ),
        _format(
            "SYS", 32, _QUADRANT, _OPCODE, _reserved("sys_rd", range(7, 12)), _FUNCT3,
            _reserved("sys_rs1", range(15, 20)), _selector("funct5", range(20, 25)), _FUNCT7,
        ),
        _format(
            "CIW", 16, _QUADRANT, _C_RD_LOW,
            _immediate("imm", (6, 5, 11, 12, 7, 8, 9, 10), implicit_low=2), _C_FUNCT3,
        ),
        _format(
            "CL", 16, _QUADRANT, _C_RD_LOW, _immediate("imm", _C_WORD_OFFSET, implicit_low=2),
            _C_RS1_HIGH, _C_FUNCT3,
        ),
        _format(
            "CS", 16, _QUADRANT, _C_RS2_LOW, _immediate("imm", _C_WORD_OFFSET, implicit_low=2),
            _C_RS1_HIGH, _C_FUNCT3,
        ),
        _format("CI", 16, _QUADRANT, _immediate("imm", _C_IMM6, signed=True), _RD, _C_FUNCT3),
        _format(
            "CI_LUI", 16, _QUADRANT, _immediate("imm", _C_IMM6, signed=True, implicit_low=12),
            _RD, _C_FUNCT3,
        ),
        _format(
            "CI_ADDI16SP", 16, _QUADRANT,
            _immediate("imm", (6, 2, 5, 3, 4, 12), signed=True, implicit_low=4), _RD, _C_FUNCT3,
        ),
        _format(
            "CI_SHIFT", 16, _QUADRANT, _immediate("shamt", range(2, 7)), _RD, _C_FUNCT1, _C_FUNCT3
        ),
        _format(
            "CI_LWSP", 16, _QUADRANT, _immediate("imm", (4, 5, 6, 12, 2, 3), implicit_low=2),
            _RD, _C_FUNCT3,
        ),
        _format(
            "CSS", 16, _QUADRANT, _C_RS2,
            _immediate("imm", (9, 10, 11, 12, 7, 8), implicit_low=2), _C_FUNCT3,
        ),
        _format("CR", 16, _QUADRANT, _C_RS2, _RD, _C_FUNCT1, _C_FUNCT3),
        _format(
            "CB_SHIFT", 16, _QUADRANT, _immediate("shamt", range(2, 7)), _C_RD_HIGH, _C_FUNCT2,
            _C_FUNCT1, _C_FUNCT3,
        ),
        _format(
            "CB_ANDI", 16, _QUADRANT, _immediate("imm", _C_IMM6, signed=True), _C_RD_HIGH,
            _C_FUNCT2, _C_FUNCT3,
        ),
        _format(
            "CA", 16, _QUADRANT, _C_RS2_LOW, _selector("funct2_op", (5, 6)), _C_RD_HIGH,
            _C_FUNCT2, _C_FUNCT1, _C_FUNCT3,
        ),
        _format(
            "CB_BRANCH", 16, _QUADRANT,
            _immediate("imm", (3, 4, 10, 11, 2, 5, 6, 12), signed=True, implicit_low=1),
            _C_RS1_HIGH, _C_FUNCT3,
        ),
        _format(
            "CJ", 16, _QUADRANT,
            _immediate(
                "imm", (3, 4, 5, 11, 2, 7, 6, 9, 10, 8, 12), signed=True, implicit_low=1
            ),
            _C_FUNCT3,
        ),
    )
}


def _spec(
    spec_id: str,
    format_id: str,
    fixed_values: dict[str, int],
    display: str,
    semantics: str,
    *,
    nonzero: tuple[str, ...] = (),
    excluded: dict[str, tuple[int, ...]] | None = None,
    implicit: tuple[int, ...] = (),
) -> InstructionSpec:
    return InstructionSpec(
        spec_id, format_id, fixed_values, nonzero, excluded or {}, implicit, display, semantics
    )


def _rv32(opcode: int, **selectors: int) -> dict[str, int]:
    """Fixed values of a 32-bit instruction from its original seven-bit major opcode."""
    return {"quadrant": opcode & 0b11, "opcode": opcode >> 2, **selectors}


def _rvc(quadrant: int, funct3: int, **fields: int) -> dict[str, int]:
    return {"quadrant": quadrant, "funct3": funct3, **fields}


_LOAD, _MISC_MEM, _OP_IMM, _AUIPC, _STORE, _OP, _LUI = 0x03, 0x0F, 0x13, 0x17, 0x23, 0x33, 0x37
_BRANCH, _JALR, _JAL, _SYSTEM = 0x63, 0x67, 0x6F, 0x73

_MULH = (
    "local lhs:8 = sext({rs1_r}); local rhs:8 = sext({rs2_r}); "
    "local product:8 = lhs * rhs; {rd_w} = product(4);"
)
_MULHSU = (
    "local lhs:8 = sext({rs1_r}); local rhs:8 = zext({rs2_r}); "
    "local product:8 = lhs * rhs; {rd_w} = product(4);"
)
_MULHU = (
    "local lhs:8 = zext({rs1_r}); local rhs:8 = zext({rs2_r}); "
    "local product:8 = lhs * rhs; {rd_w} = product(4);"
)
_DIV = (
    "local dividend:4 = {rs1_r}; local divisor:4 = {rs2_r}; local quotient:4 = 0xffffffff; "
    "if (divisor == 0) goto <done>; quotient = 0x80000000; "
    "if ((dividend == 0x80000000) && (divisor == 0xffffffff)) goto <done>; "
    "quotient = dividend s/ divisor; <done> {rd_w} = quotient;"
)
_DIVU = (
    "local dividend:4 = {rs1_r}; local divisor:4 = {rs2_r}; local quotient:4 = 0xffffffff; "
    "if (divisor == 0) goto <done>; quotient = dividend / divisor; <done> {rd_w} = quotient;"
)
_REM = (
    "local dividend:4 = {rs1_r}; local divisor:4 = {rs2_r}; local remainder:4 = dividend; "
    "if (divisor == 0) goto <done>; remainder = 0; "
    "if ((dividend == 0x80000000) && (divisor == 0xffffffff)) goto <done>; "
    "remainder = dividend s% divisor; <done> {rd_w} = remainder;"
)
_REMU = (
    "local dividend:4 = {rs1_r}; local divisor:4 = {rs2_r}; local remainder:4 = dividend; "
    "if (divisor == 0) goto <done>; remainder = dividend % divisor; <done> {rd_w} = remainder;"
)
_LOAD_WORD = "local address:4 = {rs1_r} + {imm}; {rd_w} = *[ram]:4 address;"
_STORE_WORD = "local address:4 = {rs1_r} + {imm}; *[ram]:4 address = {rs2_r};"
_SP_LOAD_WORD = "local address:4 = {x2_r} + {imm}; {rd_w} = *[ram]:4 address;"
_SP_STORE_WORD = "local address:4 = {x2_r} + {imm}; *[ram]:4 address = {rs2_r};"
_JUMP_REGISTER = "local dest:4 = {rd_r} & 0xfffffffe; goto [dest];"
_CALL_REGISTER = "local dest:4 = {rd_r} & 0xfffffffe; {x1_w} = inst_next; goto [dest];"
_HINT = ""

INSTRUCTIONS: tuple[InstructionSpec, ...] = (
    # RV32I.
    _spec("lui", "U", _rv32(_LUI), "{rd},{imm}", "{rd_w} = {imm};"),
    _spec("auipc", "U", _rv32(_AUIPC), "{rd},{imm}", "{rd_w} = inst_start + {imm};"),
    _spec("jal", "J", _rv32(_JAL), "{rd},{target}", "{rd_w} = inst_next; goto {target};"),
    _spec(
        "jalr", "I", _rv32(_JALR, funct3=0), "{rd},{imm}({rs1})",
        "local dest:4 = ({rs1_r} + {imm}) & 0xfffffffe; {rd_w} = inst_next; goto [dest];",
    ),
    _spec(
        "beq", "B", _rv32(_BRANCH, funct3=0), "{rs1},{rs2},{target}",
        "if ({rs1_r} == {rs2_r}) goto {target};",
    ),
    _spec(
        "bne", "B", _rv32(_BRANCH, funct3=1), "{rs1},{rs2},{target}",
        "if ({rs1_r} != {rs2_r}) goto {target};",
    ),
    _spec(
        "blt", "B", _rv32(_BRANCH, funct3=4), "{rs1},{rs2},{target}",
        "if ({rs1_r} s< {rs2_r}) goto {target};",
    ),
    _spec(
        "bge", "B", _rv32(_BRANCH, funct3=5), "{rs1},{rs2},{target}",
        "if ({rs1_r} s>= {rs2_r}) goto {target};",
    ),
    _spec(
        "bltu", "B", _rv32(_BRANCH, funct3=6), "{rs1},{rs2},{target}",
        "if ({rs1_r} < {rs2_r}) goto {target};",
    ),
    _spec(
        "bgeu", "B", _rv32(_BRANCH, funct3=7), "{rs1},{rs2},{target}",
        "if ({rs1_r} >= {rs2_r}) goto {target};",
    ),
    _spec(
        "lb", "I", _rv32(_LOAD, funct3=0), "{rd},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; {rd_w} = sext(*[ram]:1 address);",
    ),
    _spec(
        "lh", "I", _rv32(_LOAD, funct3=1), "{rd},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; {rd_w} = sext(*[ram]:2 address);",
    ),
    _spec("lw", "I", _rv32(_LOAD, funct3=2), "{rd},{imm}({rs1})", _LOAD_WORD),
    _spec(
        "lbu", "I", _rv32(_LOAD, funct3=4), "{rd},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; {rd_w} = zext(*[ram]:1 address);",
    ),
    _spec(
        "lhu", "I", _rv32(_LOAD, funct3=5), "{rd},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; {rd_w} = zext(*[ram]:2 address);",
    ),
    _spec(
        "sb", "S", _rv32(_STORE, funct3=0), "{rs2},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; *[ram]:1 address = {rs2_r}:1;",
    ),
    _spec(
        "sh", "S", _rv32(_STORE, funct3=1), "{rs2},{imm}({rs1})",
        "local address:4 = {rs1_r} + {imm}; *[ram]:2 address = {rs2_r}:2;",
    ),
    _spec("sw", "S", _rv32(_STORE, funct3=2), "{rs2},{imm}({rs1})", _STORE_WORD),
    _spec("addi", "I", _rv32(_OP_IMM, funct3=0), "{rd},{rs1},{imm}", "{rd_w} = {rs1_r} + {imm};"),
    _spec(
        "slti", "I", _rv32(_OP_IMM, funct3=2), "{rd},{rs1},{imm}",
        "{rd_w} = zext({rs1_r} s< {imm});",
    ),
    _spec(
        "sltiu", "I", _rv32(_OP_IMM, funct3=3), "{rd},{rs1},{imm}",
        "{rd_w} = zext({rs1_r} < {imm});",
    ),
    _spec("xori", "I", _rv32(_OP_IMM, funct3=4), "{rd},{rs1},{imm}", "{rd_w} = {rs1_r} ^ {imm};"),
    _spec("ori", "I", _rv32(_OP_IMM, funct3=6), "{rd},{rs1},{imm}", "{rd_w} = {rs1_r} | {imm};"),
    _spec("andi", "I", _rv32(_OP_IMM, funct3=7), "{rd},{rs1},{imm}", "{rd_w} = {rs1_r} & {imm};"),
    _spec(
        "slli", "I_SHIFT", _rv32(_OP_IMM, funct3=1, funct7=0x00), "{rd},{rs1},{shamt}",
        "{rd_w} = {rs1_r} << {shamt};",
    ),
    _spec(
        "srli", "I_SHIFT", _rv32(_OP_IMM, funct3=5, funct7=0x00), "{rd},{rs1},{shamt}",
        "{rd_w} = {rs1_r} >> {shamt};",
    ),
    _spec(
        "srai", "I_SHIFT", _rv32(_OP_IMM, funct3=5, funct7=0x20), "{rd},{rs1},{shamt}",
        "{rd_w} = {rs1_r} s>> {shamt};",
    ),
    _spec(
        "add", "R", _rv32(_OP, funct3=0, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} + {rs2_r};",
    ),
    _spec(
        "sub", "R", _rv32(_OP, funct3=0, funct7=0x20), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} - {rs2_r};",
    ),
    _spec(
        "sll", "R", _rv32(_OP, funct3=1, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} << ({rs2_r} & 0x1f);",
    ),
    _spec(
        "slt", "R", _rv32(_OP, funct3=2, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = zext({rs1_r} s< {rs2_r});",
    ),
    _spec(
        "sltu", "R", _rv32(_OP, funct3=3, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = zext({rs1_r} < {rs2_r});",
    ),
    _spec(
        "xor", "R", _rv32(_OP, funct3=4, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} ^ {rs2_r};",
    ),
    _spec(
        "srl", "R", _rv32(_OP, funct3=5, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} >> ({rs2_r} & 0x1f);",
    ),
    _spec(
        "sra", "R", _rv32(_OP, funct3=5, funct7=0x20), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} s>> ({rs2_r} & 0x1f);",
    ),
    _spec(
        "or", "R", _rv32(_OP, funct3=6, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} | {rs2_r};",
    ),
    _spec(
        "and", "R", _rv32(_OP, funct3=7, funct7=0x00), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} & {rs2_r};",
    ),
    _spec(
        "fence", "FENCE", _rv32(_MISC_MEM, funct3=0), "{pred},{succ}",
        "fence({fm}, {pred}, {succ});",
    ),
    _spec(
        "ecall", "SYS",
        _rv32(_SYSTEM, funct3=0, sys_rd=0, sys_rs1=0, funct5=0, funct7=0), "", "ecall();",
    ),
    _spec(
        "ebreak", "SYS",
        _rv32(_SYSTEM, funct3=0, sys_rd=0, sys_rs1=0, funct5=1, funct7=0), "", "ebreak();",
    ),
    # RV32M.
    _spec(
        "mul", "R", _rv32(_OP, funct3=0, funct7=0x01), "{rd},{rs1},{rs2}",
        "{rd_w} = {rs1_r} * {rs2_r};",
    ),
    _spec("mulh", "R", _rv32(_OP, funct3=1, funct7=0x01), "{rd},{rs1},{rs2}", _MULH),
    _spec("mulhsu", "R", _rv32(_OP, funct3=2, funct7=0x01), "{rd},{rs1},{rs2}", _MULHSU),
    _spec("mulhu", "R", _rv32(_OP, funct3=3, funct7=0x01), "{rd},{rs1},{rs2}", _MULHU),
    _spec("div", "R", _rv32(_OP, funct3=4, funct7=0x01), "{rd},{rs1},{rs2}", _DIV),
    _spec("divu", "R", _rv32(_OP, funct3=5, funct7=0x01), "{rd},{rs1},{rs2}", _DIVU),
    _spec("rem", "R", _rv32(_OP, funct3=6, funct7=0x01), "{rd},{rs1},{rs2}", _REM),
    _spec("remu", "R", _rv32(_OP, funct3=7, funct7=0x01), "{rd},{rs1},{rs2}", _REMU),
    # RV32C integer instructions. Quadrant 0.
    _spec(
        "c.addi4spn", "CIW", _rvc(0, 0), "{rd},{x2},{imm}", "{rd_w} = {x2_r} + {imm};",
        nonzero=("imm",), implicit=(2,),
    ),
    _spec("c.lw", "CL", _rvc(0, 2), "{rd},{imm}({rs1})", _LOAD_WORD),
    _spec("c.sw", "CS", _rvc(0, 6), "{rs2},{imm}({rs1})", _STORE_WORD),
    # Quadrant 1.
    _spec("c.nop", "CI", _rvc(1, 0, rd=0, imm=0), "", ""),
    _spec("c.nop#hint", "CI", _rvc(1, 0, rd=0), "{imm}", _HINT, nonzero=("imm",)),
    _spec(
        "c.addi", "CI", _rvc(1, 0), "{rd},{imm}", "{rd_w} = {rd_r} + {imm};",
        nonzero=("rd", "imm"),
    ),
    _spec("c.addi#hint", "CI", _rvc(1, 0, imm=0), "{rd},{imm}", _HINT, nonzero=("rd",)),
    _spec(
        "c.jal", "CJ", _rvc(1, 1), "{target}", "{x1_w} = inst_next; goto {target};",
        implicit=(1,),
    ),
    _spec("c.li", "CI", _rvc(1, 2), "{rd},{imm}", "{rd_w} = {imm};", nonzero=("rd",)),
    _spec("c.li#hint", "CI", _rvc(1, 2, rd=0), "{rd},{imm}", _HINT),
    _spec(
        "c.addi16sp", "CI_ADDI16SP", _rvc(1, 3, rd=2), "{rd},{imm}",
        "{rd_w} = {rd_r} + {imm};", nonzero=("imm",),
    ),
    _spec(
        "c.lui", "CI_LUI", _rvc(1, 3), "{rd},{imm}", "{rd_w} = {imm};",
        nonzero=("imm",), excluded={"rd": (0, 2)},
    ),
    _spec("c.lui#hint", "CI_LUI", _rvc(1, 3, rd=0), "{rd},{imm}", _HINT, nonzero=("imm",)),
    _spec(
        "c.srli", "CB_SHIFT", _rvc(1, 4, funct2=0, funct1=0), "{rd},{shamt}",
        "{rd_w} = {rd_r} >> {shamt};", nonzero=("shamt",),
    ),
    _spec(
        "c.srli#hint", "CB_SHIFT", _rvc(1, 4, funct2=0, funct1=0, shamt=0), "{rd},{shamt}", _HINT
    ),
    _spec(
        "c.srai", "CB_SHIFT", _rvc(1, 4, funct2=1, funct1=0), "{rd},{shamt}",
        "{rd_w} = {rd_r} s>> {shamt};", nonzero=("shamt",),
    ),
    _spec(
        "c.srai#hint", "CB_SHIFT", _rvc(1, 4, funct2=1, funct1=0, shamt=0), "{rd},{shamt}", _HINT
    ),
    _spec("c.andi", "CB_ANDI", _rvc(1, 4, funct2=2), "{rd},{imm}", "{rd_w} = {rd_r} & {imm};"),
    _spec(
        "c.sub", "CA", _rvc(1, 4, funct2=3, funct1=0, funct2_op=0), "{rd},{rs2}",
        "{rd_w} = {rd_r} - {rs2_r};",
    ),
    _spec(
        "c.xor", "CA", _rvc(1, 4, funct2=3, funct1=0, funct2_op=1), "{rd},{rs2}",
        "{rd_w} = {rd_r} ^ {rs2_r};",
    ),
    _spec(
        "c.or", "CA", _rvc(1, 4, funct2=3, funct1=0, funct2_op=2), "{rd},{rs2}",
        "{rd_w} = {rd_r} | {rs2_r};",
    ),
    _spec(
        "c.and", "CA", _rvc(1, 4, funct2=3, funct1=0, funct2_op=3), "{rd},{rs2}",
        "{rd_w} = {rd_r} & {rs2_r};",
    ),
    _spec("c.j", "CJ", _rvc(1, 5), "{target}", "goto {target};"),
    _spec("c.beqz", "CB_BRANCH", _rvc(1, 6), "{rs1},{target}", "if ({rs1_r} == 0) goto {target};"),
    _spec("c.bnez", "CB_BRANCH", _rvc(1, 7), "{rs1},{target}", "if ({rs1_r} != 0) goto {target};"),
    # Quadrant 2.
    _spec(
        "c.slli", "CI_SHIFT", _rvc(2, 0, funct1=0), "{rd},{shamt}",
        "{rd_w} = {rd_r} << {shamt};", nonzero=("rd", "shamt"),
    ),
    _spec(
        "c.slli#hint_rd0", "CI_SHIFT", _rvc(2, 0, funct1=0, rd=0), "{rd},{shamt}", _HINT,
        nonzero=("shamt",),
    ),
    _spec("c.slli#hint_shamt0", "CI_SHIFT", _rvc(2, 0, funct1=0, shamt=0), "{rd},{shamt}", _HINT),
    _spec(
        "c.lwsp", "CI_LWSP", _rvc(2, 2), "{rd},{imm}({x2})", _SP_LOAD_WORD,
        nonzero=("rd",), implicit=(2,),
    ),
    _spec("c.jr", "CR", _rvc(2, 4, funct1=0, rs2=0), "{rd}", _JUMP_REGISTER, nonzero=("rd",)),
    _spec(
        "c.mv", "CR", _rvc(2, 4, funct1=0), "{rd},{rs2}", "{rd_w} = {rs2_r};",
        nonzero=("rd", "rs2"),
    ),
    _spec("c.mv#hint", "CR", _rvc(2, 4, funct1=0, rd=0), "{rd},{rs2}", _HINT, nonzero=("rs2",)),
    _spec("c.ebreak", "CR", _rvc(2, 4, funct1=1, rd=0, rs2=0), "", "ebreak();"),
    _spec(
        "c.jalr", "CR", _rvc(2, 4, funct1=1, rs2=0), "{rd}", _CALL_REGISTER,
        nonzero=("rd",), implicit=(1,),
    ),
    _spec(
        "c.add", "CR", _rvc(2, 4, funct1=1), "{rd},{rs2}", "{rd_w} = {rd_r} + {rs2_r};",
        nonzero=("rd", "rs2"),
    ),
    _spec("c.add#hint", "CR", _rvc(2, 4, funct1=1, rd=0), "{rd},{rs2}", _HINT, nonzero=("rs2",)),
    _spec("c.swsp", "CSS", _rvc(2, 6), "{rs2},{imm}({x2})", _SP_STORE_WORD, implicit=(2,)),
)

INSTRUCTION_BY_ID: dict[str, InstructionSpec] = {spec.spec_id: spec for spec in INSTRUCTIONS}


def field_value(field: FieldSpec, code: int) -> int:
    """Return the semantic value of encoded integer `code` stored in `field`.

    Registers map through `register_domain`, immediates are sign- or zero-extended and shifted
    by `implicit_low`, selectors and reserved payload are the encoded integer itself.
    """
    width = len(field.positions)
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code < 1 << width:
        raise ValueError(f"field {field.name!r}: encoded value {code!r} does not fit {width} bits")
    if field.kind == "register":
        return field.register_domain[code]
    if field.kind == "immediate":
        if field.signed and code >> (width - 1):
            code -= 1 << width
        return code << field.implicit_low
    return code


def field_code(field: FieldSpec, value: int) -> int:
    """Return the encoded integer representing semantic `value` in `field`.

    Raises:
        ValueError: The value is not an integer or is not representable by the field.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"field {field.name!r}: value must be an integer, got {value!r}")
    width = len(field.positions)
    if field.kind == "register":
        if value not in field.register_domain:
            first, last = field.register_domain[0], field.register_domain[-1]
            raise ValueError(
                f"field {field.name!r}: register {value} is outside its encodable "
                f"domain x{first}..x{last}"
            )
        return field.register_domain.index(value)
    if field.kind == "immediate":
        scale = 1 << field.implicit_low
        if value % scale:
            raise ValueError(f"field {field.name!r}: value {value} is not a multiple of {scale}")
        stored = value >> field.implicit_low
        low, high = 0, (1 << width) - 1
        if field.signed:
            low, high = -(1 << (width - 1)), (1 << (width - 1)) - 1
        if not low <= stored <= high:
            raise ValueError(
                f"field {field.name!r}: value {value} is outside [{low * scale}, {high * scale}]"
            )
        return stored & ((1 << width) - 1)
    if not 0 <= value < 1 << width:
        raise ValueError(f"field {field.name!r}: value {value} does not fit {width} bits")
    return value


def _gather(raw: int, positions: tuple[int, ...]) -> int:
    code = 0
    for index, position in enumerate(positions):
        code |= ((raw >> position) & 1) << index
    return code


def _scatter(code: int, positions: tuple[int, ...]) -> int:
    raw = 0
    for index, position in enumerate(positions):
        raw |= ((code >> index) & 1) << position
    return raw


@dataclass(frozen=True)
class _Matcher:
    mask: int
    value: int
    spec: InstructionSpec
    format: FormatSpec


def _build_matchers() -> tuple[dict[int, int], dict[tuple[int, int], tuple[_Matcher, ...]]]:
    """Validate the static tables and index specifications by their common fixed bits."""
    for format_id, fmt in FORMATS.items():
        positions = sorted(position for field in fmt.fields for position in field.positions)
        names = [field.name for field in fmt.fields]
        if (
            format_id != fmt.name
            or fmt.length_bits not in (16, 32)
            or positions != list(range(fmt.length_bits))
            or len(set(names)) != len(names)
            or fmt.fields[0] != _QUADRANT
        ):
            raise ValueError(f"source format {format_id}: malformed field coverage")
        for field in fmt.fields:
            domain_size = len(field.register_domain)
            if (
                field.kind not in _FIELD_KINDS
                or (field.kind == "register") != (domain_size == 1 << len(field.positions))
                or (field.kind != "register" and domain_size)
                or (field.kind != "immediate" and (field.signed or field.implicit_low))
            ):
                raise ValueError(f"source format {format_id}: malformed field {field.name!r}")
    if len(INSTRUCTION_BY_ID) != len(INSTRUCTIONS):
        raise ValueError("duplicate source instruction spec_id")
    matchers: dict[int, list[_Matcher]] = {}
    for spec in INSTRUCTIONS:
        fmt = FORMATS[spec.format_id]
        fields = {field.name: field for field in fmt.fields}
        constrained = (*spec.fixed_values, *spec.nonzero_fields, *spec.excluded_values)
        unfixed = [
            field.name
            for field in fmt.fields
            if field.kind == "selector" and field.name not in spec.fixed_values
        ]
        if unfixed or any(name not in fields for name in constrained):
            raise ValueError(f"source instruction {spec.spec_id}: constraints mismatch {fmt.name}")
        for name, excluded in spec.excluded_values.items():
            for value in excluded:
                field_code(fields[name], value)
        mask = value = 0
        for name, fixed in spec.fixed_values.items():
            field = fields[name]
            mask |= _scatter((1 << len(field.positions)) - 1, field.positions)
            value |= _scatter(field_code(field, fixed), field.positions)
        matchers.setdefault(fmt.length_bits, []).append(_Matcher(mask, value, spec, fmt))
    common_masks: dict[int, int] = {}
    buckets: dict[tuple[int, int], list[_Matcher]] = {}
    for length_bits, entries in matchers.items():
        common = reduce(and_, (entry.mask for entry in entries))
        common_masks[length_bits] = common
        for entry in entries:
            buckets.setdefault((length_bits, entry.value & common), []).append(entry)
    return common_masks, {key: tuple(entries) for key, entries in buckets.items()}


_COMMON_MASKS, _BUCKETS = _build_matchers()


def decode_instruction(data: bytes, offset: int, end: int) -> DecodedInstruction:
    """Decode one standard little-endian RV32IMC source instruction at `offset`.

    Args:
        data: Source bytes.
        offset: Even byte offset of the instruction.
        end: Exclusive end of the code range; the instruction must fit before it.

    Returns:
        The single matching canonical specification with every field value.

    Raises:
        TypeError: `data` is not bytes-like.
        ValueError: Invalid window, misaligned offset, truncated instruction, >=48-bit
            instruction or unsupported/reserved encoding; the message names the offset and
            the available encoding.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"source data must be bytes, got {type(data).__name__}")
    for label, number in (("offset", offset), ("end", end)):
        if isinstance(number, bool) or not isinstance(number, int):
            raise ValueError(f"{label} must be an integer, got {number!r}")
    size = len(data)
    if not 0 <= offset <= end <= size:
        raise ValueError(
            f"offset {offset:#x}: decode window ends at {end:#x} outside {size} source bytes"
        )
    native = backend.engine()
    if native is not None:
        decoded = native.decode_source(data, offset, end)
        if not isinstance(decoded, int):
            return decoded
        backend.note_fallback()  # the reference code below raises the exact error
    if offset % 2:
        raise ValueError(f"offset {offset:#x}: source instruction is not 2-byte aligned")
    available = end - offset
    if available < 2:
        found = f" 0x{data[offset]:02x}" if available else ""
        raise ValueError(
            f"offset {offset:#x}: truncated instruction{found} "
            f"({available} byte(s) before end {end:#x})"
        )
    parcel = data[offset] | (data[offset + 1] << 8)
    if parcel & 0b11 != 0b11:
        length, raw = 2, parcel
    elif parcel & 0b11111 == 0b11111:
        raise ValueError(
            f"offset {offset:#x}: unsupported >=48-bit instruction (first parcel 0x{parcel:04x})"
        )
    elif available < 4:
        raise ValueError(
            f"offset {offset:#x}: truncated 32-bit instruction 0x{parcel:04x} "
            f"({available} of 4 bytes before end {end:#x})"
        )
    else:
        length = 4
        raw = parcel | (data[offset + 2] << 16) | (data[offset + 3] << 24)
    length_bits = length * 8
    matches: list[tuple[InstructionSpec, dict[str, int]]] = []
    format_values: dict[str, dict[str, int]] = {}
    for matcher in _BUCKETS.get((length_bits, raw & _COMMON_MASKS[length_bits]), ()):
        if raw & matcher.mask != matcher.value:
            continue
        values = format_values.get(matcher.format.name)
        if values is None:
            values = {
                field.name: field_value(field, _gather(raw, field.positions))
                for field in matcher.format.fields
            }
            format_values[matcher.format.name] = values
        spec = matcher.spec
        if any(values[name] == 0 for name in spec.nonzero_fields):
            continue
        if any(values[name] in excluded for name, excluded in spec.excluded_values.items()):
            continue
        matches.append((spec, values))
    if not matches:
        raise ValueError(
            f"offset {offset:#x}: unsupported or reserved {length_bits}-bit RV32IMC encoding "
            f"0x{raw:0{length * 2}x}"
        )
    if len(matches) > 1:
        names = ", ".join(spec.spec_id for spec, _ in matches)
        raise RuntimeError(f"offset {offset:#x}: encoding 0x{raw:0{length * 2}x} matches {names}")
    spec, values = matches[0]
    return DecodedInstruction(offset, spec.spec_id, dict(values), raw, length)


def encode_instruction(spec_id: str, values: Mapping[str, int]) -> bytes:
    """Encode `spec_id` with semantic field `values` as standard little-endian source bytes.

    Every non-fixed field of the format is required; fixed fields may be omitted and must match
    when given. A decoded instruction's `values` re-encode its original bytes exactly.

    Raises:
        TypeError: `values` is not a mapping.
        ValueError: Unknown specification or field, missing value, or a value that is not
            representable or violates the specification's constraints.
    """
    spec = INSTRUCTION_BY_ID.get(spec_id) if isinstance(spec_id, str) else None
    if spec is None:
        raise ValueError(f"unknown source instruction spec {spec_id!r}")
    if not isinstance(values, Mapping):
        raise TypeError(f"{spec_id}: values must be a mapping, got {type(values).__name__}")
    fmt = FORMATS[spec.format_id]
    unknown = set(values) - {field.name for field in fmt.fields}
    if unknown:
        names = ", ".join(sorted(map(repr, unknown)))
        raise ValueError(f"{spec_id}: unknown field(s) {names} for format {fmt.name}")
    raw = 0
    for field in fmt.fields:
        name = field.name
        if name in values:
            value = values[name]
        elif name in spec.fixed_values:
            value = spec.fixed_values[name]
        else:
            raise ValueError(f"{spec_id}: missing value for field {name!r}")
        try:
            code = field_code(field, value)
        except ValueError as exc:
            raise ValueError(f"{spec_id}: {exc}") from None
        fixed = spec.fixed_values.get(name)
        if fixed is not None and value != fixed:
            raise ValueError(f"{spec_id}: field {name!r} must be {fixed}, got {value}")
        if name in spec.nonzero_fields and value == 0:
            raise ValueError(f"{spec_id}: field {name!r} must be nonzero")
        if value in spec.excluded_values.get(name, ()):
            raise ValueError(f"{spec_id}: field {name!r} cannot be {value}")
        raw |= _scatter(code, field.positions)
    return raw.to_bytes(fmt.length_bits // 8, "little")
