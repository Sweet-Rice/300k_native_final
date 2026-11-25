"""Source RV32IMC codec behavior: decoded semantics, exact re-encoding and strict rejection.

Expected encodings come from independent sources rather than the isa.py tables: GNU `as`
(xPack riscv-none-elf 15.2.0, `-march=rv32imc`) output, and a bit-level classifier written
directly from the RISC-V C-extension encoding tables for all 65536 compressed parcels.
"""
from __future__ import annotations

import random

import pytest

from harness.scrambler.isa import (
    FORMATS,
    INSTRUCTIONS,
    decode_instruction,
    encode_instruction,
    field_code,
    field_value,
)

# (encoding emitted by GNU as for the commented source, spec_id, expected semantic values)
_ASSEMBLED: list[tuple[int, str, dict[str, int]]] = [
    (0xFFFFF2B7, "lui", {"rd": 5, "imm": 0xFFFFF000}),  # lui x5,0xfffff
    (0x12345FB7, "lui", {"rd": 31, "imm": 0x12345000}),  # lui x31,0x12345
    (0x80000097, "auipc", {"rd": 1, "imm": 0x80000000}),  # auipc x1,0x80000
    (0x7FFFF0EF, "jal", {"rd": 1, "imm": 0xFFFFE}),  # jal x1,.+0xffffe
    (0x8000006F, "jal", {"rd": 0, "imm": -0x100000}),  # jal x0,.-0x100000
    (0x800F8067, "jalr", {"rd": 0, "rs1": 31, "imm": -2048}),  # jalr x0,-2048(x31)
    (0x7FF080E7, "jalr", {"rd": 1, "rs1": 1, "imm": 2047}),  # jalr x1,2047(x1)
    (0x80208063, "beq", {"rs1": 1, "rs2": 2, "imm": -4096}),  # beq x1,x2,.-4096
    (0x7E419FE3, "bne", {"rs1": 3, "rs2": 4, "imm": 4094}),  # bne x3,x4,.+4094
    (0x0062C163, "blt", {"rs1": 5, "rs2": 6, "imm": 2}),  # blt x5,x6,.+2
    (0xFE83DFE3, "bge", {"rs1": 7, "rs2": 8, "imm": -2}),  # bge x7,x8,.-2
    (0x00A4E0E3, "bltu", {"rs1": 9, "rs2": 10, "imm": 2048}),  # bltu x9,x10,.+2048
    (0xFE0FFF63, "bgeu", {"rs1": 31, "rs2": 0, "imm": -2050}),  # bgeu x31,x0,.-2050
    (0xFFF10083, "lb", {"rd": 1, "rs1": 2, "imm": -1}),  # lb x1,-1(x2)
    (0x7FF21183, "lh", {"rd": 3, "rs1": 4, "imm": 2047}),  # lh x3,2047(x4)
    (0x8002A003, "lw", {"rd": 0, "rs1": 5, "imm": -2048}),  # lw x0,-2048(x5)
    (0x0003C303, "lbu", {"rd": 6, "rs1": 7, "imm": 0}),  # lbu x6,0(x7)
    (0x001F5F83, "lhu", {"rd": 31, "rs1": 30, "imm": 1}),  # lhu x31,1(x30)
    (0xFE110FA3, "sb", {"rs2": 1, "rs1": 2, "imm": -1}),  # sb x1,-1(x2)
    (0x7E321FA3, "sh", {"rs2": 3, "rs1": 4, "imm": 2047}),  # sh x3,2047(x4)
    (0x81F02023, "sw", {"rs2": 31, "rs1": 0, "imm": -2048}),  # sw x31,-2048(x0)
    (0x00000013, "addi", {"rd": 0, "rs1": 0, "imm": 0}),  # addi x0,x0,0
    (0x800F0F93, "addi", {"rd": 31, "rs1": 30, "imm": -2048}),  # addi x31,x30,-2048
    (0xFFF12093, "slti", {"rd": 1, "rs1": 2, "imm": -1}),  # slti x1,x2,-1
    (0x7FF23193, "sltiu", {"rd": 3, "rs1": 4, "imm": 2047}),  # sltiu x3,x4,2047
    (0xFFF34293, "xori", {"rd": 5, "rs1": 6, "imm": -1}),  # xori x5,x6,-1
    (0x55546393, "ori", {"rd": 7, "rs1": 8, "imm": 1365}),  # ori x7,x8,1365
    (0x80057493, "andi", {"rd": 9, "rs1": 10, "imm": -2048}),  # andi x9,x10,-2048
    (0x01F11093, "slli", {"rd": 1, "rs1": 2, "shamt": 31}),  # slli x1,x2,31
    (0x00125193, "srli", {"rd": 3, "rs1": 4, "shamt": 1}),  # srli x3,x4,1
    (0x41F35293, "srai", {"rd": 5, "rs1": 6, "shamt": 31}),  # srai x5,x6,31
    (0x003100B3, "add", {"rd": 1, "rs1": 2, "rs2": 3}),
    (0x41DF0FB3, "sub", {"rd": 31, "rs1": 30, "rs2": 29}),
    (0x00629233, "sll", {"rd": 4, "rs1": 5, "rs2": 6}),
    (0x009423B3, "slt", {"rd": 7, "rs1": 8, "rs2": 9}),
    (0x00C5B533, "sltu", {"rd": 10, "rs1": 11, "rs2": 12}),
    (0x00F746B3, "xor", {"rd": 13, "rs1": 14, "rs2": 15}),
    (0x0128D833, "srl", {"rd": 16, "rs1": 17, "rs2": 18}),
    (0x415A59B3, "sra", {"rd": 19, "rs1": 20, "rs2": 21}),
    (0x018BEB33, "or", {"rd": 22, "rs1": 23, "rs2": 24}),
    (0x01BD7CB3, "and", {"rd": 25, "rs1": 26, "rs2": 27}),
    (0x023100B3, "mul", {"rd": 1, "rs1": 2, "rs2": 3}),
    (0x02629233, "mulh", {"rd": 4, "rs1": 5, "rs2": 6}),
    (0x029423B3, "mulhsu", {"rd": 7, "rs1": 8, "rs2": 9}),
    (0x02C5B533, "mulhu", {"rd": 10, "rs1": 11, "rs2": 12}),
    (0x02F746B3, "div", {"rd": 13, "rs1": 14, "rs2": 15}),
    (0x0328D833, "divu", {"rd": 16, "rs1": 17, "rs2": 18}),
    (0x035A69B3, "rem", {"rd": 19, "rs1": 20, "rs2": 21}),
    (0x02107FB3, "remu", {"rd": 31, "rs1": 0, "rs2": 1}),
    (0x0330000F, "fence", {"fm": 0, "pred": 3, "succ": 3}),  # fence rw,rw
    (0x8330000F, "fence", {"fm": 8, "pred": 3, "succ": 3}),  # fence.tso
    (0x0FF0000F, "fence", {"fm": 0, "pred": 15, "succ": 15}),  # fence iorw,iorw
    (0x0840000F, "fence", {"fm": 0, "pred": 8, "succ": 4}),  # fence i,o
    (0x00000073, "ecall", {}),
    (0x00100073, "ebreak", {}),
    (0x1FE0, "c.addi4spn", {"rd": 8, "imm": 1020}),  # c.addi4spn x8,sp,1020
    (0x005C, "c.addi4spn", {"rd": 15, "imm": 4}),
    (0x5FE0, "c.lw", {"rd": 8, "rs1": 15, "imm": 124}),  # c.lw x8,124(x15)
    (0x401C, "c.lw", {"rd": 15, "rs1": 8, "imm": 0}),
    (0xC324, "c.sw", {"rs2": 9, "rs1": 14, "imm": 64}),  # c.sw x9,64(x14)
    (0x0001, "c.nop", {"rd": 0, "imm": 0}),
    (0x1081, "c.addi", {"rd": 1, "imm": -32}),
    (0x0FFD, "c.addi", {"rd": 31, "imm": 31}),
    (0x2FFD, "c.jal", {"imm": 2046}),  # c.jal .+2046
    (0x3001, "c.jal", {"imm": -2048}),  # c.jal .-2048
    (0x5281, "c.li", {"rd": 5, "imm": -32}),
    (0x4FFD, "c.li", {"rd": 31, "imm": 31}),
    (0x7101, "c.addi16sp", {"rd": 2, "imm": -512}),
    (0x617D, "c.addi16sp", {"rd": 2, "imm": 496}),
    (0x6141, "c.addi16sp", {"rd": 2, "imm": 16}),
    (0x7181, "c.lui", {"rd": 3, "imm": -0x20000}),  # c.lui x3,0xfffe0
    (0x6FFD, "c.lui", {"rd": 31, "imm": 0x1F000}),  # c.lui x31,31
    (0x6085, "c.lui", {"rd": 1, "imm": 0x1000}),  # c.lui x1,1
    (0x807D, "c.srli", {"rd": 8, "shamt": 31}),
    (0x8385, "c.srli", {"rd": 15, "shamt": 1}),
    (0x8785, "c.srai", {"rd": 15, "shamt": 1}),
    (0x84C1, "c.srai", {"rd": 9, "shamt": 16}),
    (0x9881, "c.andi", {"rd": 9, "imm": -32}),
    (0x897D, "c.andi", {"rd": 10, "imm": 31}),
    (0x8C1D, "c.sub", {"rd": 8, "rs2": 15}),
    (0x8CB9, "c.xor", {"rd": 9, "rs2": 14}),
    (0x8D55, "c.or", {"rd": 10, "rs2": 13}),
    (0x8DF1, "c.and", {"rd": 11, "rs2": 12}),
    (0xAFFD, "c.j", {"imm": 2046}),
    (0xB001, "c.j", {"imm": -2048}),
    (0xD001, "c.beqz", {"rs1": 8, "imm": -256}),
    (0xEFFD, "c.bnez", {"rs1": 15, "imm": 254}),
    (0xC209, "c.beqz", {"rs1": 12, "imm": 2}),
    (0x0FFE, "c.slli", {"rd": 31, "shamt": 31}),
    (0x0086, "c.slli", {"rd": 1, "shamt": 1}),
    (0x50FE, "c.lwsp", {"rd": 1, "imm": 252}),  # c.lwsp x1,252(sp)
    (0x4F82, "c.lwsp", {"rd": 31, "imm": 0}),
    (0x8082, "c.jr", {"rd": 1}),
    (0x8F82, "c.jr", {"rd": 31}),
    (0x829A, "c.mv", {"rd": 5, "rs2": 6}),
    (0x9002, "c.ebreak", {}),
    (0x9F82, "c.jalr", {"rd": 31}),
    (0x9082, "c.jalr", {"rd": 1}),
    (0x908A, "c.add", {"rd": 1, "rs2": 2}),
    (0x9FFE, "c.add", {"rd": 31, "rs2": 31}),
    (0xDFFE, "c.swsp", {"rs2": 31, "imm": 252}),  # c.swsp x31,252(sp)
    (0xC202, "c.swsp", {"rs2": 0, "imm": 4}),
]


def _length(encoding: int) -> int:
    return 4 if encoding & 0b11 == 0b11 else 2


def _bits(word: int, high: int, low: int) -> int:
    return (word >> low) & ((1 << (high - low + 1)) - 1)


def _signed(value: int, width: int) -> int:
    return value - (1 << width) if value >> (width - 1) else value


def _compressed_reference(parcel: int) -> tuple[str, dict[str, int]] | None:
    """Classify a 16-bit parcel from the RV32C tables: integer subset, HINTs, no F/D/custom."""
    quadrant, funct3, bit12 = parcel & 0b11, parcel >> 13, _bits(parcel, 12, 12)
    rd, rs2 = _bits(parcel, 11, 7), _bits(parcel, 6, 2)
    rd_c, rs2_c = 8 + _bits(parcel, 9, 7), 8 + _bits(parcel, 4, 2)
    imm6 = _signed((bit12 << 5) | rs2, 6)
    if quadrant == 0:
        if funct3 == 0:
            nzuimm = (
                (_bits(parcel, 10, 7) << 6) | (_bits(parcel, 12, 11) << 4)
                | (_bits(parcel, 5, 5) << 3) | (_bits(parcel, 6, 6) << 2)
            )
            return ("c.addi4spn", {"rd": rs2_c, "imm": nzuimm}) if nzuimm else None
        uimm = (_bits(parcel, 12, 10) << 3) | (_bits(parcel, 6, 6) << 2) | (_bits(parcel, 5, 5) << 6)
        if funct3 == 2:
            return "c.lw", {"rd": rs2_c, "rs1": rd_c, "imm": uimm}
        if funct3 == 6:
            return "c.sw", {"rs2": rs2_c, "rs1": rd_c, "imm": uimm}
        return None  # c.fld, c.flw, reserved funct3=4, c.fsd, c.fsw
    if quadrant == 1:
        if funct3 == 0:
            if rd == 0:
                return ("c.nop" if imm6 == 0 else "c.nop#hint"), {"rd": 0, "imm": imm6}
            return ("c.addi" if imm6 else "c.addi#hint"), {"rd": rd, "imm": imm6}
        if funct3 in (1, 5):
            offset = (
                (bit12 << 11) | (_bits(parcel, 11, 11) << 4) | (_bits(parcel, 10, 9) << 8)
                | (_bits(parcel, 8, 8) << 10) | (_bits(parcel, 7, 7) << 6)
                | (_bits(parcel, 6, 6) << 7) | (_bits(parcel, 5, 3) << 1)
                | (_bits(parcel, 2, 2) << 5)
            )
            return ("c.jal" if funct3 == 1 else "c.j"), {"imm": _signed(offset, 12)}
        if funct3 == 2:
            return ("c.li" if rd else "c.li#hint"), {"rd": rd, "imm": imm6}
        if funct3 == 3:
            if rd == 2:
                nzimm = _signed(
                    (bit12 << 9) | (_bits(parcel, 4, 3) << 7) | (_bits(parcel, 5, 5) << 6)
                    | (_bits(parcel, 2, 2) << 5) | (_bits(parcel, 6, 6) << 4),
                    10,
                )
                return ("c.addi16sp", {"rd": 2, "imm": nzimm}) if nzimm else None
            if imm6 == 0:
                return None
            return ("c.lui" if rd else "c.lui#hint"), {"rd": rd, "imm": imm6 << 12}
        if funct3 == 4:
            funct2 = _bits(parcel, 11, 10)
            if funct2 == 2:
                return "c.andi", {"rd": rd_c, "imm": imm6}
            if bit12:
                return None  # RV32 shamt[5] custom space, RV64 c.subw/c.addw, reserved
            if funct2 == 3:
                name = ("c.sub", "c.xor", "c.or", "c.and")[_bits(parcel, 6, 5)]
                return name, {"rd": rd_c, "rs2": rs2_c}
            name = "c.srli" if funct2 == 0 else "c.srai"
            return (name if rs2 else f"{name}#hint"), {"rd": rd_c, "shamt": rs2}
        offset = (
            (bit12 << 8) | (_bits(parcel, 6, 5) << 6) | (_bits(parcel, 2, 2) << 5)
            | (_bits(parcel, 11, 10) << 3) | (_bits(parcel, 4, 3) << 1)
        )
        return ("c.beqz" if funct3 == 6 else "c.bnez"), {"rs1": rd_c, "imm": _signed(offset, 9)}
    if funct3 == 0:
        if bit12:
            return None  # RV32 shamt[5] custom space
        if rd and rs2:
            return "c.slli", {"rd": rd, "shamt": rs2}
        return ("c.slli#hint_rd0" if rs2 else "c.slli#hint_shamt0"), {"rd": rd, "shamt": rs2}
    if funct3 == 2:
        uimm = (bit12 << 5) | (_bits(parcel, 6, 4) << 2) | (_bits(parcel, 3, 2) << 6)
        return ("c.lwsp", {"rd": rd, "imm": uimm}) if rd else None
    if funct3 == 4:
        if rs2 == 0:
            if not bit12:
                return ("c.jr", {"rd": rd}) if rd else None
            return ("c.jalr", {"rd": rd}) if rd else ("c.ebreak", {"rd": 0, "rs2": 0})
        name = "c.add" if bit12 else "c.mv"
        return (name if rd else f"{name}#hint"), {"rd": rd, "rs2": rs2}
    if funct3 == 6:
        return "c.swsp", {"rs2": rs2, "imm": (_bits(parcel, 12, 9) << 2) | (_bits(parcel, 8, 7) << 6)}
    return None  # c.fldsp, c.flwsp, c.fsdsp, c.fswsp




@pytest.mark.parametrize(
    ("encoding", "spec_id", "expected"),
    _ASSEMBLED,
    ids=[f"{spec_id}-{encoding:x}" for encoding, spec_id, _ in _ASSEMBLED],
)
def test_assembled_instructions_decode_semantics_and_reencode(encoding, spec_id, expected):
    length = _length(encoding)
    data = encoding.to_bytes(length, "little")
    decoded = decode_instruction(data, 0, length)
    spec_format = FORMATS[next(s.format_id for s in INSTRUCTIONS if s.spec_id == spec_id)]
    assert (decoded.offset, decoded.spec_id, decoded.raw, decoded.length) == (
        0, spec_id, encoding, length,
    )
    assert set(decoded.values) == {field.name for field in spec_format.fields}
    assert {name: decoded.values[name] for name in expected} == expected
    assert encode_instruction(decoded.spec_id, decoded.values) == data


def test_assembled_vectors_cover_every_canonical_constructor():
    canonical = {spec.spec_id for spec in INSTRUCTIONS if "#" not in spec.spec_id}
    assert {spec_id for _, spec_id, _ in _ASSEMBLED} == canonical


def test_every_compressed_parcel_matches_reference_and_reencodes_exactly():
    mismatches: list[str] = []
    seen: set[str] = set()
    for parcel in range(0x10000):
        if parcel & 0b11 == 0b11:
            continue
        data = parcel.to_bytes(2, "little")
        expected = _compressed_reference(parcel)
        try:
            decoded = decode_instruction(data, 0, 2)
        except ValueError as exc:
            message = str(exc)
            if expected is not None or "offset 0x0" not in message or f"0x{parcel:04x}" not in message:
                mismatches.append(f"0x{parcel:04x}: expected {expected}, got error {message}")
            continue
        if expected is None:
            mismatches.append(f"0x{parcel:04x}: accepted as {decoded.spec_id}")
            continue
        spec_id, operands = expected
        actual = {name: decoded.values.get(name) for name in operands}
        if (decoded.spec_id, actual, decoded.raw, decoded.length) != (spec_id, operands, parcel, 2):
            mismatches.append(f"0x{parcel:04x}: expected {expected}, got {decoded}")
        elif encode_instruction(decoded.spec_id, decoded.values) != data:
            mismatches.append(f"0x{parcel:04x}: {decoded.spec_id} does not re-encode exactly")
        seen.add(decoded.spec_id)
    assert not mismatches, mismatches[:20]
    compressed = {spec.spec_id for spec in INSTRUCTIONS if FORMATS[spec.format_id].length_bits == 16}
    assert seen == compressed


def test_32_bit_and_longer_first_parcels_need_their_full_instruction():
    for parcel in range(0x10000):
        if parcel & 0b11 != 0b11:
            continue
        with pytest.raises(ValueError) as caught:
            decode_instruction(parcel.to_bytes(2, "little"), 0, 2)
        message = str(caught.value)
        assert "offset 0x0" in message and f"0x{parcel:04x}" in message
        kind = ">=48-bit" if parcel & 0b11111 == 0b11111 else "truncated 32-bit"
        assert kind in message
    for prefix in (0x001F, 0x003F, 0x007F, 0x707F):
        data = prefix.to_bytes(2, "little") + bytes(14)
        with pytest.raises(ValueError, match=r"offset 0x4: unsupported >=48-bit"):
            decode_instruction(bytes(2) + b"\x01\x00" + data, 4, 4 + len(data))


def test_mixed_stream_decodes_exact_boundaries_and_restores_bytes():
    # c.nop; addi x1,x0,16 at offset 2; mul x11,x1,x9; c.swsp x9,0(sp); followed by a data gap.
    stream = bytes.fromhex("0100" "93000001" "b3859002" "26c0")
    data = stream + bytes.fromhex("deadbeef")
    offset, decoded = 0, []
    while offset < len(stream):
        instruction = decode_instruction(data, offset, len(stream))
        decoded.append(instruction)
        offset += instruction.length
    assert [(d.offset, d.length, d.spec_id) for d in decoded] == [
        (0, 2, "c.nop"), (2, 4, "addi"), (6, 4, "mul"), (10, 2, "c.swsp"),
    ]
    assert decoded[1].values | decoded[2].values | decoded[3].values == decoded[3].values | {
        "rd": 11, "rs1": 1, "imm": 16, "rs2": 9, "funct7": 1, "funct3": 0, "opcode": 0x0C,
    } | {"rs2": 9, "imm": 0, "quadrant": 2, "funct3": 6}
    assert (decoded[1].values["rd"], decoded[1].values["rs1"], decoded[1].values["imm"]) == (1, 0, 16)
    assert (decoded[2].values["rd"], decoded[2].values["rs1"], decoded[2].values["rs2"]) == (11, 1, 9)
    assert (decoded[3].values["rs2"], decoded[3].values["imm"]) == (9, 0)
    assert b"".join(encode_instruction(d.spec_id, d.values) for d in decoded) == stream


def test_stream_errors_name_exact_offset_and_encoding():
    csr = bytes.fromhex("0100") + (0x300110F3).to_bytes(4, "little")  # c.nop; csrrw x1,mstatus,x2
    with pytest.raises(ValueError, match=r"offset 0x2\b.*0x300110f3"):
        decode_instruction(csr, 2, len(csr))
    split = bytes.fromhex("0100") + (0x01000093).to_bytes(4, "little")  # addi cut by range end
    with pytest.raises(ValueError, match=r"offset 0x2: truncated 32-bit instruction 0x0093"):
        decode_instruction(split, 2, 4)
    with pytest.raises(ValueError, match=r"offset 0x2: truncated instruction 0x93"):
        decode_instruction(split, 2, 3)
    with pytest.raises(ValueError, match=r"offset 0x6: truncated instruction"):
        decode_instruction(split, 6, 6)


@pytest.mark.parametrize(
    ("encoding", "description"),
    [
        (0x300110F3, "csrrw x1,mstatus,x2"),
        (0xC00022F3, "rdcycle x5"),
        (0x30200073, "mret"),
        (0x10500073, "wfi"),
        (0x12000073, "sfence.vma"),
        (0x000000F3, "ecall with nonzero rd"),
        (0x00108073, "ebreak with nonzero rs1"),
        (0x0000100F, "fence.i"),
        (0x1001A0AF, "lr.w"),
        (0x0021A0AF, "amoadd.w"),
        (0x00012087, "flw"),
        (0x00013087, "fld"),
        (0x003170D3, "fadd.s"),
        (0x00013083, "RV64 ld"),
        (0x00016083, "RV64 lwu"),
        (0x00113023, "RV64 sd"),
        (0x0000009B, "RV64 addiw"),
        (0x003100BB, "RV64 addw"),
        (0x02009093, "RV64 slli shamt 32"),
        (0x40001013, "slli with reserved funct7"),
        (0x403170B3, "Zbb andn"),
        (0x80000033, "OP reserved funct7"),
        (0x00002063, "BRANCH reserved funct3"),
        (0x00007003, "LOAD reserved funct3"),
        (0x00001067, "JALR reserved funct3"),
        (0x0000000B, "custom-0"),
        (0x0000, "all-zero illegal parcel"),
        (0x2000, "c.fld"),
        (0x6000, "c.flw"),
        (0x8000, "reserved quadrant0 funct3=4"),
        (0xA000, "c.fsd"),
        (0xE000, "c.fsw"),
        (0x2002, "c.fldsp"),
        (0x6002, "c.flwsp"),
        (0xA002, "c.fsdsp"),
        (0xE002, "c.fswsp"),
        (0x4002, "c.lwsp x0"),
        (0x8002, "c.jr x0"),
        (0x6101, "c.addi16sp 0"),
        (0x6281, "c.lui x5,0"),
        (0x6001, "c.lui x0,0"),
        (0x9001, "c.srli shamt[5]"),
        (0x1002, "c.slli shamt[5]"),
        (0x9C01, "RV64 c.subw"),
    ],
    ids=lambda item: item if isinstance(item, str) else f"{item:x}",
)
def test_unsupported_and_reserved_encodings_are_rejected(encoding, description):
    length = _length(encoding)
    data = bytes.fromhex("0100") + encoding.to_bytes(length, "little")
    with pytest.raises(ValueError, match=rf"offset 0x2\b.*0x{encoding:0{length * 2}x}"):
        decode_instruction(data, 2, len(data))


@pytest.mark.parametrize(
    ("encoding", "spec_id", "expected"),
    [
        (0x1001, "c.nop#hint", {"rd": 0, "imm": -32}),
        (0x0005, "c.nop#hint", {"rd": 0, "imm": 1}),
        (0x0281, "c.addi#hint", {"rd": 5, "imm": 0}),
        (0x4015, "c.li#hint", {"rd": 0, "imm": 5}),
        (0x7001, "c.lui#hint", {"rd": 0, "imm": -0x20000}),
        (0x8001, "c.srli#hint", {"rd": 8, "shamt": 0}),
        (0x8401, "c.srai#hint", {"rd": 8, "shamt": 0}),
        (0x0016, "c.slli#hint_rd0", {"rd": 0, "shamt": 5}),
        (0x0282, "c.slli#hint_shamt0", {"rd": 5, "shamt": 0}),
        (0x0002, "c.slli#hint_shamt0", {"rd": 0, "shamt": 0}),
        (0x8016, "c.mv#hint", {"rd": 0, "rs2": 5}),
        (0x9016, "c.add#hint", {"rd": 0, "rs2": 5}),  # c.ntl.all
        (0x8331878F, "fence", {"fence_rd": 15, "fence_rs1": 3, "fm": 8, "pred": 3, "succ": 3}),
    ],
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_hint_and_ignored_payload_bits_are_preserved(encoding, spec_id, expected):
    length = _length(encoding)
    data = encoding.to_bytes(length, "little")
    decoded = decode_instruction(data, 0, length)
    assert decoded.spec_id == spec_id
    assert {name: decoded.values[name] for name in expected} == expected
    assert encode_instruction(spec_id, decoded.values) == data


def test_decode_window_and_argument_validation():
    data = bytes.fromhex("01001300000001")
    with pytest.raises(ValueError, match=r"offset 0x1: .*not 2-byte aligned"):
        decode_instruction(data, 1, 3)
    for offset, end in ((0, len(data) + 1), (4, 2), (-2, 2)):
        with pytest.raises(ValueError, match="offset"):
            decode_instruction(data, offset, end)
    for offset, end in ((True, 2), (0, 2.0)):
        with pytest.raises(ValueError, match="must be an integer"):
            decode_instruction(data, offset, end)
    with pytest.raises(TypeError):
        decode_instruction("0100", 0, 2)
    for view in (bytearray(data), memoryview(data)):
        assert decode_instruction(view, 2, 6).spec_id == "addi"


@pytest.mark.parametrize(
    ("spec_id", "values"),
    [
        ("nope", {}),
        ("addi", {"rd": 1, "rs1": 2}),
        ("addi", {"rd": 1, "rs1": 2, "imm": 0, "rs2": 3}),
        ("addi", {"rd": 1, "rs1": 2, "imm": 2048}),
        ("addi", {"rd": 1, "rs1": 2, "imm": -2049}),
        ("addi", {"rd": 32, "rs1": 2, "imm": 0}),
        ("addi", {"rd": True, "rs1": 2, "imm": 0}),
        ("add", {"rd": 1, "rs1": 2, "rs2": 3, "funct7": 0x20}),
        ("lui", {"rd": 1, "imm": -4096}),
        ("lui", {"rd": 1, "imm": 0x800}),
        ("jal", {"rd": 1, "imm": 3}),
        ("beq", {"rs1": 1, "rs2": 2, "imm": 4096}),
        ("c.lw", {"rd": 7, "rs1": 8, "imm": 0}),
        ("c.lw", {"rd": 8, "rs1": 8, "imm": 2}),
        ("c.addi4spn", {"rd": 8, "imm": 0}),
        ("c.addi", {"rd": 1, "imm": 0}),
        ("c.li", {"rd": 0, "imm": 1}),
        ("c.lui", {"rd": 2, "imm": 4096}),
        ("c.lui", {"rd": 0, "imm": 4096}),
        ("c.addi16sp", {"rd": 3, "imm": 16}),
        ("c.slli", {"rd": 1, "shamt": 32}),
        ("c.jr", {"rd": 0}),
        ("c.nop#hint", {"imm": 0}),
    ],
)
def test_encode_rejects_unrepresentable_or_constraint_violating_values(spec_id, values):
    with pytest.raises(ValueError):
        encode_instruction(spec_id, values)


def test_encode_requires_mapping_values():
    with pytest.raises(TypeError):
        encode_instruction("addi", [("rd", 1), ("rs1", 2), ("imm", 3)])


def test_random_operands_round_trip_every_constructor_at_offset_two():
    rng = random.Random(0x15A)
    for spec in INSTRUCTIONS:
        fmt = FORMATS[spec.format_id]
        for _ in range(64):
            values: dict[str, int] = {}
            for field in fmt.fields:
                if field.name in spec.fixed_values:
                    values[field.name] = spec.fixed_values[field.name]
                    continue
                forbidden = set(spec.excluded_values.get(field.name, ()))
                if field.name in spec.nonzero_fields:
                    forbidden.add(0)
                value = field_value(field, rng.randrange(1 << len(field.positions)))
                while value in forbidden:
                    value = field_value(field, rng.randrange(1 << len(field.positions)))
                values[field.name] = value
            operands = {name: value for name, value in values.items() if name not in spec.fixed_values}
            encoded = encode_instruction(spec.spec_id, operands)
            assert encode_instruction(spec.spec_id, values) == encoded
            assert len(encoded) * 8 == fmt.length_bits
            data = b"\x01\x00" + encoded + b"\x01\x00"
            decoded = decode_instruction(data, 2, 2 + len(encoded))
            assert (decoded.spec_id, decoded.values, decoded.length, decoded.raw) == (
                spec.spec_id, values, len(encoded), int.from_bytes(encoded, "little"),
            )


def test_random_32_bit_words_reencode_exactly_or_fail_with_encoding():
    rng = random.Random(0x32)
    for _ in range(20000):
        word = rng.getrandbits(32) | 0b11
        if word & 0b11111 == 0b11111:
            continue
        data = word.to_bytes(4, "little")
        try:
            decoded = decode_instruction(data, 0, 4)
        except ValueError as exc:
            assert f"0x{word:08x}" in str(exc)
            continue
        assert encode_instruction(decoded.spec_id, decoded.values) == data


def test_32_bit_constructors_have_disjoint_fixed_patterns():
    cubes = []
    for spec in INSTRUCTIONS:
        fmt = FORMATS[spec.format_id]
        if fmt.length_bits != 32:
            continue
        # 32-bit constructors are distinguished by fixed selector values alone.
        assert not spec.nonzero_fields and not spec.excluded_values
        mask = value = 0
        for field in fmt.fields:
            if field.name in spec.fixed_values:
                code = field_code(field, spec.fixed_values[field.name])
                for index, position in enumerate(field.positions):
                    mask |= 1 << position
                    value |= ((code >> index) & 1) << position
        cubes.append((spec.spec_id, mask, value))
    for index, (first, first_mask, first_value) in enumerate(cubes):
        for second, second_mask, second_value in cubes[index + 1:]:
            assert (first_value ^ second_value) & first_mask & second_mask, (first, second)




def test_field_conversions_use_architectural_registers_and_semantic_immediates():
    by_name = {name: {field.name: field for field in fmt.fields} for name, fmt in FORMATS.items()}
    compact = by_name["CL"]["rs1"]
    assert [field_value(compact, code) for code in range(8)] == list(range(8, 16))
    assert field_code(compact, 15) == 7
    assert field_value(by_name["B"]["imm"], 0x800) == -4096
    assert field_value(by_name["U"]["imm"], 0xFFFFF) == 0xFFFFF000
    assert field_value(by_name["CI_LUI"]["imm"], 0x20) == -0x20000
    assert field_code(by_name["CJ"]["imm"], -2) == 0x7FF
    assert field_code(by_name["FENCE"]["fence_rd"], 31) == 31
    with pytest.raises(ValueError):
        field_value(by_name["R"]["rd"], 32)
