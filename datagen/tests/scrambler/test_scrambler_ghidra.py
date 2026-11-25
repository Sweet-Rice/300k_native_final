"""Independent RV32IMC decode and architectural execution proofs using real Ghidra.

The hand-written workspace/rv32/rv32imc.slaspec is compiled afresh, never rendered
from production tables. Full canonical text and normalized P-code are compared at
nonzero, two-byte-aligned addresses. An independently decoded C subset also bounds
stock Ghidra's much broader ISA. Ghidra's concrete PcodeEmulator executes both
languages against independent expected register, memory, load/store and PC values;
the small arithmetic helper below computes expectations, not instruction execution.

Every scrambled proof runs per explicit lane: level 0 (little-endian instruction
parcels), level 1 with its seed-selected parcel byte order, level 2, which adds
one global source-bit block move per instruction length, and level 3, which adds
per-format field moves; levels 1, 2 and 3 each run little and big parcels. Neither
parcel order nor bit moves reach data, so every lane keeps the same little-endian
data/stack expectations as the reference.

Requires GHIDRA_INSTALL_DIR and SLEIGH_COMPILER_PATH. The integration owner must
supply a repository-local pytest basetemp and Ghidra cache/temp configuration.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

if not os.environ.get("GHIDRA_INSTALL_DIR") or not os.environ.get("SLEIGH_COMPILER_PATH"):
    pytest.skip(
        "GHIDRA_INSTALL_DIR and SLEIGH_COMPILER_PATH must be set",
        allow_module_level=True,
    )

from datagen.scrambler.ghidra_lang import Decoder, load_language  # noqa: E402
from datagen.scrambler.isa import (  # noqa: E402
    INSTRUCTION_BY_ID,
    decode_instruction,
    encode_instruction,
)
from datagen.scrambler.mapping import build_mapping, language_id  # noqa: E402
from datagen.scrambler.sleigh import compile_sla, write_language  # noqa: E402
from datagen.scrambler.transform import encode_scrambled  # noqa: E402

# Covered mappings as (level, seed, parcel byte order). Level 0 parcels are always
# little-endian; levels 1, 2 and 3 select the order from the seed alone with the same
# draw: seed 0 is little and seed 1 is big. Level 2 additionally relocates whole
# source bit blocks, shared by every format of an instruction length, while logical
# length bits 0..1 stay pinned. Level 3 relocates fields per format. Each lane
# compiles once under its explicit key.
LANES = (
    (0, 1, "little"), (0, 2, "little"), (0, 3, "little"),
    (1, 0, "little"), (1, 1, "big"),
    (2, 0, "little"), (2, 1, "big"),
    (3, 0, "little"), (3, 1, "big"),
    (4, 0, "little"), (4, 1, "big"),
)
LANE_KEYS = tuple(f"level{level}-{endian}-seed{seed}" for level, seed, endian in LANES)
# One level-0 lane and both parcel orders at levels 1, 2 and 3 decode all 65536 C patterns.
EXHAUSTIVE_LANE_KEYS = (
    "level0-little-seed1",
    "level1-little-seed0", "level1-big-seed1",
    "level2-little-seed0", "level2-big-seed1",
    "level3-little-seed0", "level3-big-seed1",
    "level4-little-seed0", "level4-big-seed1",
)
# Same seed, hence the same seed-only geometry; only the parcel byte order differs.
PARCEL_ORDER_PAIR = ("level0-little-seed1", "level1-big-seed1")
BASE = 0x12000
MASK32 = 0xFFFFFFFF
# Poison the physical x0 slot: architectural reads must still return zero, and
# writes must leave the slot alone. Other slots are deliberately distinguishable.
INITIAL_REGISTERS = (0xCAFEBABE, *(0x01010101 * n for n in range(1, 32)))


def _normalize_pcode(instruction):
    """Rename only compiler-allocated unique varnodes; retain all other bits.

    Constants, register/RAM offsets, widths, op order and unique aliasing remain
    exact. In particular, this must not normalize away bad immediates or targets.
    """
    if instruction is None:
        return None
    unique_map: dict[int, int] = {}

    def norm(varnode):
        if varnode is None:
            return None
        space = str(varnode.getAddress().getAddressSpace().getName())
        offset = int(varnode.getOffset())
        size = int(varnode.getSize())
        if space == "unique" or varnode.isUnique():
            if offset not in unique_map:
                unique_map[offset] = len(unique_map)
            return ("unique", unique_map[offset], size)
        return (space, offset, size)

    return [
        (str(op.getMnemonic()), norm(op.getOutput()), [norm(vn) for vn in op.getInputs()])
        for op in instruction.getPcode()
    ]


@pytest.fixture(scope="module")
def original_rv32(tmp_path_factory):
    """Compile only the independent IMC source and reuse the existing pspec/cspec."""
    directory = tmp_path_factory.mktemp("rv32imc-reference")
    source = Path(__file__).resolve().parents[2] / "workspace" / "rv32"
    for name in ("rv32imc.slaspec", "rv32imc.ldefs", "rv32.pspec", "rv32.cspec"):
        (directory / name).write_bytes((source / name).read_bytes())
    compile_sla(
        directory / "rv32imc.slaspec",
        directory / "rv32imc.sla",
        Path(os.environ["SLEIGH_COMPILER_PATH"]),
    )
    return Decoder(load_language(directory / "rv32imc.ldefs", "RISCV:LE:32:AD-RV32IMC"))


@pytest.fixture(scope="module")
def scrambled_languages(tmp_path_factory, original_rv32):
    """Compile each covered Mapping once, keyed by level, parcel order and seed."""
    result = {}
    for key, (level, seed, parcel_endian) in zip(LANE_KEYS, LANES):
        mapping = build_mapping(seed, level=level)
        assert (mapping.level, mapping.seed, mapping.parcel_endian) == (level, seed, parcel_endian), key
        directory = tmp_path_factory.mktemp(f"scrambled-{key}")
        write_language(mapping, directory)
        compile_sla(
            directory / "scrambled.slaspec",
            directory / "scrambled.sla",
            Path(os.environ["SLEIGH_COMPILER_PATH"]),
        )
        decoder = Decoder(load_language(directory / "scrambled.ldefs", language_id(mapping)))
        # Instruction parcel order is not data endianness: memory stays little-endian.
        assert not decoder.language.isBigEndian(), key
        result[key] = (mapping, decoder)
    # IDs digest ISA metadata only, never the level: each level-2 and level-3 lane must really
    # move the layout of its same-seed, same-parcel-order predecessor lane.
    assert len({language_id(mapping) for mapping, _ in result.values()}) == len(LANES)
    return result


@pytest.fixture(scope="module")
def stock_rv32(original_rv32):
    """Stock decode is a cross-check, never the supported-subset acceptance rule."""
    from ghidra.program.model.lang import LanguageID
    from ghidra.program.util import DefaultLanguageService

    language = DefaultLanguageService.getLanguageService().getLanguage(
        LanguageID("RISCV:LE:32:default")
    )
    return Decoder(language)


def _reference(reference, address, source, label):
    """Decode source bytes once with the hand-written reference."""
    original = reference.decode(address, source)
    assert original is not None, f"reference rejects {label}: {source.hex()}"
    assert int(original.getLength()) == len(source), label
    return original, _normalize_pcode(original)


def _assert_decodes_as(expected, scrambled, address, output, label):
    """One scrambled lane reproduces the reference length, full text and P-code."""
    original, pcode = expected
    decoded = scrambled.decode(address, output)
    assert decoded is not None, f"scrambled rejects {label}: {output.hex()}"
    assert int(decoded.getLength()) == len(output) == int(original.getLength()), label
    assert str(original.getMnemonicString()) == str(decoded.getMnemonicString()), label
    assert str(original) == str(decoded), f"{label}: {original!s} != {decoded!s}"
    assert pcode == _normalize_pcode(decoded), label


def _assert_equivalent(reference, scrambled, address, source, output, label):
    expected = _reference(reference, address, source, label)
    _assert_decodes_as(expected, scrambled, address, output, label)
    return expected[0]


def _length_code(output, mapping):
    """Logical bits 0..1 of parcel 0: in its first byte if little, its second if big.

    Every enabled level pins these logical bits; level 2 moves only source bits 2 and up.
    """
    return output[1 if mapping.parcel_endian == "big" else 0] & 3


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_scrambler_ghidra_equivalence(lane_key, original_rv32, scrambled_languages, mixed_source_stream):
    """All constructors, payload edges and HINTs decode in a real mixed-width stream."""
    mapping, decoder = scrambled_languages[lane_key]
    stream = b"".join(
        encode_scrambled(record.spec_id, record.values, mapping)
        for record in mixed_source_stream.instructions
    )
    covered = set()
    alignments = set()
    for offset, record in zip(mixed_source_stream.offsets, mixed_source_stream.instructions):
        length = len(record.data)
        output = stream[offset:offset + length]
        label = f"{lane_key}, {record.spec_id}, offset {offset:#x}"
        _assert_equivalent(original_rv32, decoder, BASE + offset, record.data, output, label)
        # Non-random length codes: logical 11 is 32-bit, 00/01/10 are 16-bit.
        assert (_length_code(output, mapping) == 3) == (length == 4), f"{label}: {output.hex()}"
        # Decode again with the following parcels present: a 32-bit token must
        # not consume the next compressed instruction, nor demand alignment 4.
        window = decoder.decode(BASE + offset, stream[offset:offset + 8])
        assert window is not None and int(window.getLength()) == length, label
        covered.add(record.spec_id)
        if length == 4:
            alignments.add((BASE + offset) % 4)
    assert covered == set(INSTRUCTION_BY_ID)
    assert alignments == {0, 2}


def test_big_parcels_swap_bytes_only_within_each_parcel(scrambled_languages, mixed_source_stream):
    """Same seed, same seed-only geometry: big parcels differ only in in-parcel byte order.

    Anchors every big-parcel byte to the accepted level-0 little-endian layout:
    parcel 0 stays at the lowest address and a 32-bit word is never reversed whole.
    """
    little_mapping, _ = scrambled_languages[PARCEL_ORDER_PAIR[0]]
    big_mapping, _ = scrambled_languages[PARCEL_ORDER_PAIR[1]]
    assert (little_mapping.parcel_endian, big_mapping.parcel_endian) == ("little", "big")
    for name in ("registers", "register_codes", "dispatch", "formats", "units"):
        assert getattr(big_mapping, name) == getattr(little_mapping, name), name
    assert language_id(big_mapping) != language_id(little_mapping)
    for record in mixed_source_stream.instructions:
        little = encode_scrambled(record.spec_id, record.values, little_mapping)
        big = encode_scrambled(record.spec_id, record.values, big_mapping)
        swapped = b"".join(bytes((little[k + 1], little[k])) for k in range(0, len(little), 2))
        assert big == swapped, (record.spec_id, little.hex(), big.hex())


def _signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _compressed_source(word):
    """Hand-decoded integer RV32C legality/operands, independent of source tables.

    Return (canonical specialization, semantic operands), or None for reserved,
    custom, RV64, floating-point and non-compressed encodings. These explicit
    bit equations are intentionally not a second call into the production codec.
    """
    quadrant, major = word & 3, word >> 13
    rd, rs2 = (word >> 7) & 31, (word >> 2) & 31
    high, low = 8 + ((word >> 7) & 7), 8 + ((word >> 2) & 7)
    bit12 = (word >> 12) & 1
    imm6 = _signed((bit12 << 5) | rs2, 6)
    jump = _signed(
        (bit12 << 11) | (((word >> 11) & 1) << 4)
        | (((word >> 9) & 3) << 8) | (((word >> 8) & 1) << 10)
        | (((word >> 7) & 1) << 6) | (((word >> 6) & 1) << 7)
        | (((word >> 3) & 7) << 1) | (((word >> 2) & 1) << 5), 12,
    )
    if quadrant == 0:
        if major == 0:
            imm = (((word >> 7) & 15) << 6) | (((word >> 11) & 3) << 4)
            imm |= (((word >> 5) & 1) << 3) | (((word >> 6) & 1) << 2)
            return ("c.addi4spn", {"rd": low, "imm": imm}) if imm else None
        if major in (2, 6):
            imm = (((word >> 5) & 1) << 6) | (((word >> 10) & 7) << 3)
            imm |= ((word >> 6) & 1) << 2
            operand = "rd" if major == 2 else "rs2"
            return ("c.lw" if major == 2 else "c.sw", {operand: low, "rs1": high, "imm": imm})
        return None
    if quadrant == 1:
        if major == 0:
            name = "c.nop" if rd == 0 else "c.addi"
            hint = (rd == 0 and imm6 != 0) or (rd != 0 and imm6 == 0)
            return (name + ("#hint" if hint else ""), {"rd": rd, "imm": imm6})
        if major in (1, 5):
            return ("c.jal" if major == 1 else "c.j", {"imm": jump})
        if major == 2:
            return ("c.li" + ("#hint" if rd == 0 else ""), {"rd": rd, "imm": imm6})
        if major == 3:
            if imm6 == 0:
                return None
            if rd == 2:
                imm = (bit12 << 9) | (((word >> 3) & 3) << 7)
                imm |= (((word >> 5) & 1) << 6) | (((word >> 2) & 1) << 5)
                imm |= ((word >> 6) & 1) << 4
                return ("c.addi16sp", {"rd": 2, "imm": _signed(imm, 10)})
            return ("c.lui" + ("#hint" if rd == 0 else ""), {"rd": rd, "imm": imm6 << 12})
        if major == 4:
            selector = (word >> 10) & 3
            if selector in (0, 1):
                if bit12:
                    return None
                name = "c.srli" if selector == 0 else "c.srai"
                return (name + ("#hint" if rs2 == 0 else ""), {"rd": high, "shamt": rs2})
            if selector == 2:
                return ("c.andi", {"rd": high, "imm": imm6})
            if bit12:
                return None
            return (("c.sub", "c.xor", "c.or", "c.and")[(word >> 5) & 3], {"rd": high, "rs2": low})
        if major in (6, 7):
            imm = (bit12 << 8) | (((word >> 5) & 3) << 6)
            imm |= (((word >> 2) & 1) << 5) | (((word >> 10) & 3) << 3)
            imm |= ((word >> 3) & 3) << 1
            return ("c.beqz" if major == 6 else "c.bnez", {"rs1": high, "imm": _signed(imm, 9)})
        return None
    if quadrant == 2:
        if major == 0:
            if bit12:
                return None
            suffix = "#hint_shamt0" if rs2 == 0 else "#hint_rd0" if rd == 0 else ""
            return ("c.slli" + suffix, {"rd": rd, "shamt": rs2})
        if major == 2:
            imm = (((word >> 2) & 3) << 6) | (bit12 << 5) | (((word >> 4) & 7) << 2)
            return ("c.lwsp", {"rd": rd, "imm": imm}) if rd else None
        if major == 4:
            if rs2 == 0:
                if rd == 0:
                    return ("c.ebreak", {"rd": 0, "rs2": 0}) if bit12 else None
                return ("c.jalr" if bit12 else "c.jr", {"rd": rd, "rs2": 0})
            name = "c.add" if bit12 else "c.mv"
            return (name + ("#hint" if rd == 0 else ""), {"rd": rd, "rs2": rs2})
        if major == 6:
            imm = (((word >> 7) & 3) << 6) | (((word >> 9) & 15) << 2)
            return ("c.swsp", {"rs2": rs2, "imm": imm})
    return None


_ABI_REGISTERS = (
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3",
    "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
)


def _stock_operands(instruction):
    """Structured stock operands with ABI names, ret and zero-shift aliases removed."""
    from ghidra.program.model.address import Address
    from ghidra.program.model.lang import Register
    from ghidra.program.model.scalar import Scalar

    mnemonic = str(instruction.getMnemonicString()).lower()
    operands = []
    for index in range(int(instruction.getNumOperands())):
        for obj in instruction.getOpObjects(index):
            if isinstance(obj, Register):
                name = str(obj.getName()).lower()
                number = int(name[1:]) if name.startswith("x") else _ABI_REGISTERS.index(name)
                operands.append(("reg", number))
            elif isinstance(obj, Scalar):
                operands.append(("value", int(obj.getValue()) & MASK32))
            elif isinstance(obj, Address):
                operands.append(("target", int(obj.getOffset()) & MASK32))
    if mnemonic == "ret":
        return "c.jr", (("reg", 1),)
    if mnemonic in ("c.slli64", "c.srli64", "c.srai64"):
        mnemonic = mnemonic[:-2]
        operands.append(("value", 0))
    return mnemonic, tuple(operands)


def _expected_stock(spec_id, values, address):
    """Canonical stock operand sequence from the independent source bit equations."""
    reg = lambda name: ("reg", values[name])
    number = lambda value: ("value", value & MASK32)
    target = ("target", (address + values.get("imm", 0)) & MASK32)
    if spec_id in ("c.nop", "c.ebreak"):
        operands = ()
    elif spec_id == "c.addi4spn":
        operands = (reg("rd"), ("reg", 2), number(values["imm"]))
    elif spec_id in ("c.lw", "c.sw"):
        operands = (reg("rd" if spec_id == "c.lw" else "rs2"), number(values["imm"]), reg("rs1"))
    elif spec_id in ("c.lwsp", "c.swsp"):
        operands = (reg("rd" if spec_id == "c.lwsp" else "rs2"), number(values["imm"]), ("reg", 2))
    elif spec_id in ("c.j", "c.jal"):
        operands = (target,)
    elif spec_id in ("c.beqz", "c.bnez"):
        operands = (reg("rs1"), target)
    elif spec_id in ("c.jr", "c.jalr"):
        operands = (reg("rd"),)
    elif "rs2" in values:
        operands = (reg("rd"), reg("rs2"))
    else:
        value = values.get("shamt", values.get("imm", 0))
        if spec_id == "c.lui":
            value = (value >> 12) & 63
        operands = (reg("rd"), number(value))
    return spec_id, operands


def test_exhaustive_compressed_supported_subset(original_rv32, scrambled_languages, stock_rv32):
    """All 65536 patterns: independent legality, source bytes, reference, stock and each exhaustive lane."""
    lanes = [(key, *scrambled_languages[key]) for key in EXHAUSTIVE_LANE_KEYS]
    assert {(mapping.level, mapping.parcel_endian) for _, mapping, _ in lanes} == {
        (0, "little"), (1, "little"), (1, "big"), (2, "little"), (2, "big"), (3, "little"), (3, "big"),
        (4, "little"), (4, "big"),
    }
    covered = set()
    for word in range(1 << 16):
        data = word.to_bytes(2, "little")
        expected = _compressed_source(word)
        if expected is None:
            with pytest.raises(ValueError):
                decode_instruction(data, 0, 2)
            assert original_rv32.decode(BASE + 2, data) is None, f"reference accepts unsupported {word:#06x}"
            continue
        spec_id, operands = expected
        source = decode_instruction(data, 0, 2)
        assert source.spec_id == spec_id, f"{word:#06x}: {source.spec_id} != {spec_id}"
        assert all(source.values[name] == value for name, value in operands.items()), f"{word:#06x}"
        assert encode_instruction(source.spec_id, source.values) == data
        reference = _reference(original_rv32, BASE + 2, data, f"{word:#06x}")
        for key, mapping, scrambled in lanes:
            output = encode_scrambled(source.spec_id, source.values, mapping)
            label = f"{key}: {word:#06x}"
            _assert_decodes_as(reference, scrambled, BASE + 2, output, label)
            assert _length_code(output, mapping) != 3, f"{label}: {output.hex()}"
        covered.add(spec_id)
        # Stock Ghidra intentionally has broader legality and different HINT
        # aliases/semantics; it must not decide acceptance or stand in for the
        # hand-written oracle. Every ordinary supported C encoding is compared.
        if "#" not in spec_id:
            stock = stock_rv32.decode(BASE + 2, data)
            assert stock is not None and int(stock.getLength()) == 2, f"stock {word:#06x}"
            assert _stock_operands(stock) == _expected_stock(spec_id, operands, BASE + 2), f"stock {word:#06x}: {stock}"
    assert covered == {name for name in INSTRUCTION_BY_ID if name.startswith("c.")}


@pytest.mark.parametrize("encoding", [
    "af200110",  # LR.W / A extension
    "d3812000",  # FADD.S / floating point
    "f3100130",  # CSRRW / CSR extension
    "73002030",  # MRET / privileged
    "0f100000",  # FENCE.I / Zifencei
    "9b001000",  # ADDIW / RV64
    "1f0000000000",  # >=48-bit source prefix
])
def test_reference_rejects_unsupported_source(original_rv32, encoding):
    data = bytes.fromhex(encoding)
    with pytest.raises(ValueError):
        decode_instruction(data, 0, len(data))
    assert original_rv32.decode(BASE + 2, data) is None


def _scramble_stream(source, mapping):
    if mapping is None:
        return source
    output = bytearray()
    offset = 0
    while offset < len(source):
        instruction = decode_instruction(source, offset, len(source))
        output += encode_scrambled(instruction.spec_id, instruction.values, mapping)
        offset += instruction.length
    assert len(output) == len(source)
    return bytes(output)


def _lanes(reference, languages, lane_key):
    mapping, scrambled = languages[lane_key]
    return (("reference", reference, None), (lane_key, scrambled, mapping))


@pytest.fixture(scope="module")
def memory_trace_type(tmp_path_factory, original_rv32):
    """Compile a Java observer so generic default callbacks stay inside the JVM."""
    import jpype

    compiler = jpype.JClass("javax.tools.ToolProvider").getSystemJavaCompiler()
    if compiler is None:
        pytest.fail("Architectural execution requires a JDK with its Java compiler")
    directory = tmp_path_factory.mktemp("memory-trace")
    source = Path(__file__).with_name("fixtures") / "MemoryTrace.java"
    ghidra = Path(os.environ["GHIDRA_INSTALL_DIR"])
    classpath = os.pathsep.join(str(path) for path in sorted(ghidra.rglob("*.jar")))
    status = compiler.run(
        None, None, None, "-encoding", "UTF-8", "-classpath", classpath,
        "-d", str(directory), str(source),
    )
    assert status == 0, f"Memory observer compilation failed with exit code {status}"
    jpype.addClassPath(str(directory))
    return jpype.JClass("ad.scrambler.proof.MemoryTrace")


class _Machine:
    """Real Ghidra concrete-byte execution with observational LOAD/STORE callbacks.

    No instruction injection, patches, userop stubs or Python execution model is
    used. Java's default callbacks implement the normal emulator behavior; the
    two overridden notifications only record genuine executed memory operations.
    """

    def __init__(
        self, decoder, code, memory_trace_type, registers=None, memory=None, register_numbers=range(32)
    ):
        from jpype import JArray, JByte
        from ghidra.pcode.emu import PcodeEmulator
        from ghidra.pcode.exec import PcodeExecutorStatePiece

        self.trace = memory_trace_type()
        self.emulator = PcodeEmulator(decoder.language, self.trace)
        self.thread = self.emulator.newThread("proof")
        self.state = self.thread.getState()
        self.space = decoder.language.getDefaultSpace()
        self.registers = {n: decoder.language.getRegister(f"x{n}") for n in register_numbers}
        self.reason = PcodeExecutorStatePiece.Reason.INSPECT
        self.byte_array = lambda data: JArray(JByte)(data)
        self.write_memory(BASE, code)
        for n in self.registers:
            value = INITIAL_REGISTERS[n] if n < 32 else (0x01010101 * n) & MASK32
            self.write_register(n, value)
        for n, value in (registers or {}).items():
            self.write_register(n, value)
        for address, data in (memory or {}).items():
            self.write_memory(address, data)
        self.thread.overrideCounter(self.space.getAddress(BASE))

    @property
    def loads(self):
        return [
            (str(event.space()), int(event.offset()), int(event.size()))
            for event in self.trace.loads
        ]

    @property
    def stores(self):
        return [
            (str(event.space()), int(event.offset()), int(event.size()), int(event.value()))
            for event in self.trace.stores
        ]

    def write_register(self, number, value):
        self.state.setVar(self.registers[number], self.byte_array((value & MASK32).to_bytes(4, "little")))

    def read_registers(self):
        return tuple(
            int.from_bytes(bytes(self.state.getVar(register, self.reason)), "little")
            for register in self.registers.values()
        )

    def write_memory(self, address, data):
        self.state.setVar(self.space.getAddress(address), len(data), True, self.byte_array(data))

    def read_memory(self, address, size):
        return bytes(self.state.getVar(self.space.getAddress(address), size, True, self.reason))

    @property
    def pc(self):
        return int(self.thread.getCounter().getOffset()) & MASK32

    def step(self, address=None):
        if address is not None:
            self.thread.overrideCounter(self.space.getAddress(address))
        self.thread.stepInstruction()


def _m_result(name, lhs, rhs):
    """Mathematical RV32M expectations; Python never executes decoded instructions."""
    signed_lhs, signed_rhs = _signed(lhs, 32), _signed(rhs, 32)
    if name == "mul":
        result = lhs * rhs
    elif name == "mulh":
        result = (signed_lhs * signed_rhs) >> 32
    elif name == "mulhsu":
        result = (signed_lhs * rhs) >> 32
    elif name == "mulhu":
        result = (lhs * rhs) >> 32
    elif name in ("divu", "remu"):
        result = (MASK32 if name == "divu" else lhs) if rhs == 0 else (lhs // rhs if name == "divu" else lhs % rhs)
    elif rhs == 0:
        result = MASK32 if name == "div" else lhs
    elif signed_lhs == -(1 << 31) and signed_rhs == -1:
        result = 1 << 31 if name == "div" else 0
    else:
        quotient = abs(signed_lhs) // abs(signed_rhs)
        if (signed_lhs < 0) != (signed_rhs < 0):
            quotient = -quotient
        result = quotient if name == "div" else signed_lhs - quotient * signed_rhs
    return result & MASK32


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_m_architectural_execution(lane_key, original_rv32, scrambled_languages, source_encoder, memory_trace_type):
    """All M operations: signs, high halves, div0, overflow and operand/x0 aliasing."""
    operand_pairs = (
        (0, 0), (1, 0), (MASK32, 0), (0x80000000, 0),
        (0x80000000, MASK32), (0x80000000, 1), (0x80000000, 0x80000000),
        (MASK32, MASK32), (MASK32, 2), (0x7FFFFFFF, 0x7FFFFFFF),
        (0x7FFFFFFF, MASK32), (0xFFFFFFF9, 3), (7, 0xFFFFFFFD),
        (0xFFFFFFF9, 0xFFFFFFFD), (0xDEADBEEF, 0x12345678),
    )
    aliases = ((5, 6, 7), (6, 6, 7), (7, 6, 7), (5, 6, 6), (0, 6, 7), (5, 0, 7), (5, 6, 0), (0, 0, 0))
    chunks = [source_encoder("c.nop")]
    cases = []
    offset = 2
    for name in ("mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"):
        for lhs, rhs in operand_pairs:
            for rd, rs1, rs2 in aliases:
                chunks.append(source_encoder(name, rd=rd, rs1=rs1, rs2=rs2))
                cases.append((offset, name, lhs, rhs, rd, rs1, rs2))
                offset += 4
    source = b"".join(chunks)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(decoder, _scramble_stream(source, mapping), memory_trace_type)
        for offset, name, lhs, rhs, rd, rs1, rs2 in cases:
            expected = list(INITIAL_REGISTERS)
            expected[6], expected[7] = lhs, rhs
            for register in (5, 6, 7):
                machine.write_register(register, expected[register])
            left = 0 if rs1 == 0 else expected[rs1]
            right = 0 if rs2 == 0 else expected[rs2]
            if rd != 0:
                expected[rd] = _m_result(name, left, right)
            machine.step(BASE + offset)
            assert machine.read_registers() == tuple(expected), (lane, name, lhs, rhs, rd, rs1, rs2)
            assert machine.pc == BASE + offset + 4
        assert machine.loads == [] and machine.stores == []


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_compressed_rmw_alias_and_stack_execution(lane_key, original_rv32, scrambled_languages, source_encoder, memory_trace_type):
    """Every compact register aliases full operands; stack/base-overlap loads are real."""
    steps = [("c.nop", {}, {}, None, None)]
    for rd in range(8, 16):
        peer = 8 + (rd - 7) % 8
        steps.extend([
            ("addi", {"rd": rd, "rs1": 0, "imm": 17}, {rd: 17}, None, None),
            ("c.addi", {"rd": rd, "imm": -3}, {rd: 14}, None, None),
            ("c.slli", {"rd": rd, "shamt": 2}, {rd: 56}, None, None),
            ("c.srli", {"rd": rd, "shamt": 1}, {rd: 28}, None, None),
            ("c.li", {"rd": rd, "imm": -16}, {rd: 0xFFFFFFF0}, None, None),
            ("c.srai", {"rd": rd, "shamt": 2}, {rd: 0xFFFFFFFC}, None, None),
            ("c.andi", {"rd": rd, "imm": 15}, {rd: 12}, None, None),
            ("addi", {"rd": peer, "rs1": 0, "imm": 5}, {peer: 5}, None, None),
            ("c.sub", {"rd": rd, "rs2": peer}, {rd: 7}, None, None),
            ("c.xor", {"rd": rd, "rs2": peer}, {rd: 2}, None, None),
            ("c.or", {"rd": rd, "rs2": peer}, {rd: 7}, None, None),
            ("c.and", {"rd": rd, "rs2": peer}, {rd: 5}, None, None),
            ("c.add", {"rd": rd, "rs2": peer}, {rd: 10}, None, None),
            ("c.mv", {"rd": 31, "rs2": rd}, {31: 10}, None, None),
            ("add", {"rd": 30, "rs1": 31, "rs2": rd}, {30: 20}, None, None),
        ])
        displacement = 4 * (rd - 7)
        address = 0x8000 + displacement
        steps.extend([
            ("c.addi4spn", {"rd": rd, "imm": displacement}, {rd: address}, None, None),
            ("c.sw", {"rs1": rd, "rs2": peer, "imm": 0}, {}, None, (address, 5)),
            ("c.lw", {"rd": rd, "rs1": rd, "imm": 0}, {rd: 5}, address, None),
            ("c.swsp", {"rs2": rd, "imm": displacement}, {}, None, (address, 5)),
            ("c.lwsp", {"rd": peer, "imm": displacement}, {peer: 5}, address, None),
            ("lw", {"rd": 30, "rs1": 2, "imm": displacement}, {30: 5}, address, None),
        ])
    steps.extend([
        ("c.addi16sp", {"imm": -16}, {2: 0x7FF0}, None, None),
        ("c.lui", {"rd": 27, "imm": -4096}, {27: 0xFFFFF000}, None, None),
        ("c.lwsp", {"rd": 2, "imm": 0}, {2: 0x9000}, 0x7FF0, None),
        ("c.swsp", {"rs2": 0, "imm": 0}, {}, None, (0x9000, 0)),
    ])
    chunks = [source_encoder(name, **operands) for name, operands, _, _, _ in steps]
    source = b"".join(chunks)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(
            decoder, _scramble_stream(source, mapping), memory_trace_type, registers={2: 0x8000},
            memory={0x7FF0: (0x9000).to_bytes(4, "little"), 0x9000: b"\xaa" * 4},
        )
        expected = list(INITIAL_REGISTERS)
        expected[2] = 0x8000
        loads, stores = [], []
        offset = 0
        for chunk, (name, operands, changes, load, store) in zip(chunks, steps):
            assert machine.pc == BASE + offset
            machine.step()
            offset += len(chunk)
            for register, value in changes.items():
                expected[register] = value
            assert machine.read_registers() == tuple(expected), (lane, name, operands)
            assert machine.pc == BASE + offset
            if load is not None:
                loads.append(("ram", load, 4))
            if store is not None:
                address, value = store
                stores.append(("ram", address, 4, value))
                assert machine.read_memory(address, 4) == value.to_bytes(4, "little")
        assert machine.loads == loads, lane
        assert machine.stores == stores, lane


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_x0_memory_side_effect_execution(lane_key, original_rv32, scrambled_languages, source_encoder, memory_trace_type):
    """Discarding a load result must not discard the access; stores read architectural x0."""
    operations = [
        ("lw", {"rd": 0, "rs1": 5, "imm": 0}),
        ("lb", {"rd": 0, "rs1": 5, "imm": 0}),
        ("lh", {"rd": 0, "rs1": 5, "imm": 0}),
        ("lbu", {"rd": 0, "rs1": 5, "imm": 0}),
        ("lhu", {"rd": 0, "rs1": 5, "imm": 0}),
        ("sb", {"rs2": 0, "rs1": 5, "imm": 4}),
        ("sh", {"rs2": 0, "rs1": 5, "imm": 6}),
        ("sw", {"rs2": 0, "rs1": 5, "imm": 8}),
        ("addi", {"rd": 6, "rs1": 0, "imm": 1}),
    ]
    source = source_encoder("c.nop") + b"".join(source_encoder(name, **values) for name, values in operations)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(
            decoder, _scramble_stream(source, mapping), memory_trace_type, registers={5: 0x9000},
            memory={0x9000: b"\xdd\xcc\xbb\xaa" + b"\xff" * 12},
        )
        for _ in range(1 + len(operations)):
            machine.step()
        expected = list(INITIAL_REGISTERS)
        expected[5], expected[6] = 0x9000, 1
        assert machine.read_registers() == tuple(expected), lane
        assert machine.pc == BASE + len(source)
        assert machine.loads == [("ram", 0x9000, size) for size in (4, 1, 2, 1, 2)], lane
        assert machine.stores == [("ram", 0x9004, 1, 0), ("ram", 0x9006, 2, 0), ("ram", 0x9008, 4, 0)], lane
        assert machine.read_memory(0x9000, 16) == b"\xdd\xcc\xbb\xaa\0\xff\0\0\0\0\0\0" + b"\xff" * 4


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_little_endian_data_and_stack_execution(lane_key, original_rv32, scrambled_languages, source_encoder, memory_trace_type):
    """Instruction parcel order never reaches data: every access width stays little-endian.

    Asymmetric bytes make each loaded value, sign/zero extension and stored byte
    placement differ from any big-endian reading of data or stack memory.
    """
    data = bytes.fromhex("f1e0c0807f01fe02") + b"\x55" * 24
    stack = bytes.fromhex("04030201") + b"\x55" * 4
    registers = {2: 0x8000, 5: 0x9000, 9: 0x9000}
    # (instruction, operands, register writes, load (address, size), store (address, size, value))
    steps = [
        ("c.nop", {}, {}, None, None),
        ("lw", {"rd": 6, "rs1": 5, "imm": 0}, {6: 0x80C0E0F1}, (0x9000, 4), None),
        ("lh", {"rd": 7, "rs1": 5, "imm": 2}, {7: 0xFFFF80C0}, (0x9002, 2), None),
        ("lhu", {"rd": 28, "rs1": 5, "imm": 2}, {28: 0x000080C0}, (0x9002, 2), None),
        ("lb", {"rd": 29, "rs1": 5, "imm": 3}, {29: 0xFFFFFF80}, (0x9003, 1), None),
        ("lbu", {"rd": 30, "rs1": 5, "imm": 0}, {30: 0x000000F1}, (0x9000, 1), None),
        ("lh", {"rd": 31, "rs1": 5, "imm": 4}, {31: 0x0000017F}, (0x9004, 2), None),
        ("c.lw", {"rd": 8, "rs1": 9, "imm": 4}, {8: 0x02FE017F}, (0x9004, 4), None),
        ("sw", {"rs2": 6, "rs1": 5, "imm": 8}, {}, None, (0x9008, 4, 0x80C0E0F1)),
        ("sh", {"rs2": 7, "rs1": 5, "imm": 12}, {}, None, (0x900C, 2, 0x80C0)),
        ("sb", {"rs2": 29, "rs1": 5, "imm": 14}, {}, None, (0x900E, 1, 0x80)),
        ("c.sw", {"rs2": 8, "rs1": 9, "imm": 16}, {}, None, (0x9010, 4, 0x02FE017F)),
        ("c.swsp", {"rs2": 6, "imm": 4}, {}, None, (0x8004, 4, 0x80C0E0F1)),
        ("c.lwsp", {"rd": 10, "imm": 4}, {10: 0x80C0E0F1}, (0x8004, 4), None),
        ("c.lwsp", {"rd": 11, "imm": 0}, {11: 0x01020304}, (0x8000, 4), None),
    ]
    chunks = [source_encoder(name, **operands) for name, operands, _, _, _ in steps]
    offsets = [sum(map(len, chunks[:index])) for index in range(len(chunks))]
    assert {offset % 4 for offset, chunk in zip(offsets, chunks) if len(chunk) == 4} == {0, 2}
    source = b"".join(chunks)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(
            decoder, _scramble_stream(source, mapping), memory_trace_type, registers=registers,
            memory={0x9000: data, 0x8000: stack},
        )
        expected = list(INITIAL_REGISTERS)
        for register, value in registers.items():
            expected[register] = value
        loads, stores = [], []
        for chunk, offset, (name, operands, writes, load, store) in zip(chunks, offsets, steps):
            assert machine.pc == BASE + offset, (lane, name, operands)
            machine.step()
            for register, value in writes.items():
                expected[register] = value
            assert machine.read_registers() == tuple(expected), (lane, name, operands)
            assert machine.pc == BASE + offset + len(chunk), (lane, name, operands)
            if load is not None:
                loads.append(("ram", *load))
            if store is not None:
                address, size, value = store
                stores.append(("ram", address, size, value))
                assert machine.read_memory(address, size) == value.to_bytes(size, "little"), (lane, name)
        assert machine.loads == loads, lane
        assert machine.stores == stores, lane
        assert machine.read_memory(0x9000, len(data)) == (
            data[:8] + bytes.fromhex("f1e0c080" "c080" "80") + data[15:16]
            + bytes.fromhex("7f01fe02") + data[20:]
        ), lane
        assert machine.read_memory(0x8000, len(stack)) == bytes.fromhex("04030201" "f1e0c080"), lane


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_control_flow_and_overlap_execution(lane_key, original_rv32, scrambled_languages, source_encoder, memory_trace_type):
    """Actual targets/links, including implicit ra and JALR rd==rs1, are checked independently."""
    # (instruction, operands, initial-register overrides, expected writes,
    #  absolute target or None, taken PC-relative displacement or None)
    cases = [
        ("jal", {"rd": 1, "imm": 10}, {}, {1: "next"}, None, 10),
        ("jal", {"rd": 0, "imm": -6}, {}, {}, None, -6),
        ("jalr", {"rd": 5, "rs1": 5, "imm": 3}, {5: 0x2400}, {5: "next"}, 0x2402, None),
        ("jalr", {"rd": 1, "rs1": 1, "imm": 0}, {1: 0x2401}, {1: "next"}, 0x2400, None),
        ("jalr", {"rd": 0, "rs1": 5, "imm": -1}, {5: 0x2401}, {}, 0x2400, None),
        ("c.jalr", {"rd": 1}, {1: 0x2401}, {1: "next"}, 0x2400, None),
        ("c.jr", {"rd": 1}, {1: 0x2401}, {}, 0x2400, None),
        ("c.jal", {"imm": 10}, {}, {1: "next"}, None, 10),
        ("c.j", {"imm": -8}, {}, {}, None, -8),
        ("c.beqz", {"rs1": 8, "imm": -6}, {8: 0}, {}, None, -6),
        ("c.beqz", {"rs1": 8, "imm": -6}, {8: 1}, {}, None, None),
        ("c.bnez", {"rs1": 15, "imm": 10}, {15: 1}, {}, None, 10),
        ("c.bnez", {"rs1": 15, "imm": 10}, {15: 0}, {}, None, None),
    ]
    for name, left, right, taken in (
        ("beq", 5, 5, True), ("beq", 5, 6, False),
        ("bne", 5, 6, True), ("bne", 5, 5, False),
        ("blt", 0x80000000, 1, True), ("blt", 1, MASK32, False),
        ("bge", 1, MASK32, True), ("bge", 0x80000000, 1, False),
        ("bltu", 1, MASK32, True), ("bltu", MASK32, 1, False),
        ("bgeu", MASK32, 1, True), ("bgeu", 1, MASK32, False),
    ):
        cases.append((name, {"rs1": 5, "rs2": 6, "imm": -6}, {5: left, 6: right}, {}, None, -6 if taken else None))
    chunks = [source_encoder(name, **operands) for name, operands, _, _, _, _ in cases]
    source = source_encoder("c.nop") + b"".join(chunks)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(decoder, _scramble_stream(source, mapping), memory_trace_type)
        offset = 2
        for chunk, (name, operands, initial, writes, target, displacement) in zip(chunks, cases):
            expected = list(INITIAL_REGISTERS)
            for register, value in initial.items():
                expected[register] = value
            for register, value in enumerate(expected):
                machine.write_register(register, value)
            address = BASE + offset
            next_address = address + len(chunk)
            machine.step(address)
            for register, value in writes.items():
                expected[register] = next_address if value == "next" else value
            expected_pc = target if target is not None else address + displacement if displacement is not None else next_address
            assert machine.pc == expected_pc, (lane, name, operands)
            assert machine.read_registers() == tuple(expected), (lane, name, operands)
            offset += len(chunk)
        assert machine.loads == [] and machine.stores == []


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_hints_execute_without_architectural_changes(lane_key, original_rv32, scrambled_languages, source_corpus, memory_trace_type):
    """All corpus HINT specializations and canonical c.nop really execute as no-ops."""
    records = [record for record in source_corpus if "#" in record.spec_id or record.spec_id == "c.nop"]
    assert {record.spec_id for record in records} == {name for name in INSTRUCTION_BY_ID if "#" in name or name == "c.nop"}
    source = b"".join(record.data for record in records)
    for lane, decoder, mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(decoder, _scramble_stream(source, mapping), memory_trace_type, memory={0x9000: b"hint-data"})
        offset = 0
        for record in records:
            machine.step()
            offset += len(record.data)
            assert machine.pc == BASE + offset, (lane, record.spec_id)
            assert machine.read_registers() == INITIAL_REGISTERS, (lane, record.spec_id)
        assert machine.read_memory(0x9000, 9) == b"hint-data"
        assert machine.loads == [] and machine.stores == []


@pytest.mark.parametrize("lane_key", LANE_KEYS)
def test_c_lui_unsigned_display_signed_execution(lane_key, original_rv32, scrambled_languages, memory_trace_type):
    """Raw six-bit C.LUI display is unsigned; execution independently sign-extends it."""
    mapping, scrambled = scrambled_languages[lane_key]
    cases = ((0x6485, 1, 0x1000), (0x74FD, 63, 0xFFFFF000))
    source = b"\x01\x00" + b"".join(word.to_bytes(2, "little") for word, _, _ in cases)
    for index, (word, raw6, result) in enumerate(cases):
        offset = 2 + 2 * index
        data = word.to_bytes(2, "little")
        decoded = decode_instruction(data, 0, 2)
        assert decoded.spec_id == "c.lui" and decoded.values["rd"] == 9
        assert decoded.values["imm"] == (0x1000 if raw6 == 1 else -4096)
        output = encode_scrambled(decoded.spec_id, decoded.values, mapping)
        reference = _assert_equivalent(
            original_rv32, scrambled, BASE + offset, data, output, f"{lane_key}: c.lui raw6={raw6}",
        )
        assert _stock_operands(reference) == ("c.lui", (("reg", 9), ("value", raw6)))
        assert int(str(reference.getDefaultOperandRepresentation(1)), 0) == raw6
    for lane, decoder, lane_mapping in _lanes(original_rv32, scrambled_languages, lane_key):
        machine = _Machine(decoder, _scramble_stream(source, lane_mapping), memory_trace_type)
        machine.step()  # c.nop: first C.LUI begins at 2 mod 4.
        for index, (_, raw6, result) in enumerate(cases):
            machine.step()
            expected = list(INITIAL_REGISTERS)
            expected[9] = result
            assert machine.read_registers() == tuple(expected), (lane, raw6)
            assert machine.pc == BASE + 4 + 2 * index
        assert machine.loads == [] and machine.stores == []


@pytest.fixture(scope="module")
def randomized_languages(tmp_path_factory, original_rv32):
    """Real tagged languages over the complete source architecture, not generated oracles."""
    result = {}
    for level in (1, 2, 3, 4):
        for seed in (0, 1, 18):
            mapping = build_mapping(seed, level=level, randomize=True, used_registers=tuple(range(32)))
            directory = tmp_path_factory.mktemp(f"randomized-{level}-{seed}")
            write_language(mapping, directory)
            compile_sla(directory / "scrambled.slaspec", directory / "scrambled.sla",
                        Path(os.environ["SLEIGH_COMPILER_PATH"]))
            result[level, seed] = (mapping, Decoder(load_language(
                directory / "scrambled.ldefs", language_id(mapping))))
    return result


def test_randomized_constructor_text_and_pcode(original_rv32, randomized_languages, source_corpus):
    """Wider encodings keep numeric constants exact; address-sensitive links are tested separately."""
    links = {"jal", "jalr", "c.jal", "c.jalr"}
    lengths = {level: set() for level in (1, 2, 3, 4)}
    for (level, seed), (mapping, decoder) in randomized_languages.items():
        for index, record in enumerate(source_corpus):
            address = BASE + 2 * (index % 2)
            output = encode_scrambled(record.spec_id, record.values, mapping)
            reference = original_rv32.decode(address, record.data)
            actual = decoder.decode(address, output)
            label = (level, seed, record.spec_id, output.hex())
            assert actual is not None, label
            assert int(actual.getLength()) == len(output), label
            assert str(actual) == str(reference), label
            if record.spec_id not in links:
                assert _normalize_pcode(actual) == _normalize_pcode(reference), label
            lengths[level].add(len(output))
    assert lengths == {level: {2, 4, 6, 8} for level in (1, 2, 3, 4)}


def test_randomized_links_use_real_instruction_end(randomized_languages, memory_trace_type):
    """JAL/JALR and compressed links observe new lengths, including rd==rs1 aliasing."""
    cases = (
        ("jal", {"rd": 1, "imm": 34}, {}, 1, BASE + 34),
        ("c.jal", {"imm": -10}, {}, 1, BASE - 10),
        ("jalr", {"rd": 5, "rs1": 5, "imm": 3}, {5: 0x2400}, 5, 0x2402),
        ("c.jalr", {"rd": 1}, {1: 0x2401}, 1, 0x2400),
    )
    for key, (mapping, decoder) in randomized_languages.items():
        for spec_id, operands, initial, link, target in cases:
            code = encode_scrambled(spec_id, operands, mapping)
            machine = _Machine(decoder, code, memory_trace_type, registers=initial,
                               register_numbers=mapping.registers)
            before = dict(zip(mapping.registers, machine.read_registers()))
            machine.step()
            after = dict(zip(mapping.registers, machine.read_registers()))
            before[link] = BASE + len(code)
            assert after == before, (key, spec_id)
            assert machine.pc == target, (key, spec_id)


@pytest.mark.parametrize("level", (1, 2, 3, 4))
@pytest.mark.parametrize("seed,count", ((94, 8), (0, 15), (18, 64)))
def test_randomized_register_storage_and_invalid_codes(
    level, seed, count, tmp_path, original_rv32, memory_trace_type
):
    """Omitted registers are absent; extras are independent; unassigned codes do not decode."""
    from datagen.scrambler.transform import enabled_spec_ids

    used = (0, 8, 9, 10, 11, 12, 13, 14)
    mapping = build_mapping(seed, level=level, randomize=True, used_registers=used)
    assert len(mapping.registers) == count
    write_language(mapping, tmp_path)
    compile_sla(tmp_path / "scrambled.slaspec", tmp_path / "scrambled.sla",
                Path(os.environ["SLEIGH_COMPILER_PATH"]))
    decoder = Decoder(load_language(tmp_path / "scrambled.ldefs", language_id(mapping)))
    assert not decoder.language.isBigEndian()
    for number in range(64):
        register = decoder.language.getRegister(f"x{number}")
        if number in mapping.registers:
            assert register is not None
            assert int(register.getAddress().getOffset()) == 4 * number
            assert int(register.getMinimumByteSize()) == 4
        else:
            assert register is None
    assert int(decoder.language.getRegister("pc").getAddress().getOffset()) == 256
    if count == 8:
        assert 1 not in mapping.registers and 2 not in mapping.registers
        assert {"c.jal", "c.jalr", "c.lwsp", "c.swsp", "c.addi4spn", "c.addi16sp"}.isdisjoint(
            enabled_spec_ids(mapping))
    if count == 64:
        operations = (("addi", {"rd": 63, "rs1": 0, "imm": 7}),
                      ("addi", {"rd": 32, "rs1": 0, "imm": 11}),
                      ("c.add", {"rd": 63, "rs2": 32}))
        code = b"".join(encode_scrambled(spec, values, mapping) for spec, values in operations)
        machine = _Machine(decoder, code, memory_trace_type, register_numbers=mapping.registers)
        before = dict(zip(mapping.registers, machine.read_registers()))
        for _ in operations:
            machine.step()
        after = dict(zip(mapping.registers, machine.read_registers()))
        before.update({32: 11, 63: 18})
        assert after == before
    elif count & (count - 1):
        code = encode_scrambled("addi", {"rd": 8, "rs1": 9, "imm": 17}, mapping)
        word = sum(int.from_bytes(code[p:p + 2], mapping.parcel_endian) << (8 * p)
                   for p in range(0, len(code), 2))
        placement = mapping.formats["I"].fields["rd"]
        for index, position in enumerate(placement.positions):
            word = (word & ~(1 << position)) | ((((count ^ placement.mask) >> index) & 1) << position)
        invalid = b"".join(((word >> (16 * p)) & 0xffff).to_bytes(2, mapping.parcel_endian)
                           for p in range(len(code) // 2))
        assert decoder.decode(BASE, invalid) is None


@pytest.fixture(scope="module")
def relocation_source_fixture(tmp_path_factory):
    """Rebuild from real source every run; generated bytes are never the semantic oracle."""
    import json
    import subprocess
    import sys
    from elftools.elf.elffile import ELFFile
    from datagen.scrambler.image import load_code_map

    root = Path(__file__).resolve().parents[2]
    directory = tmp_path_factory.mktemp("source-relocation-fixture")
    prefix = os.environ.get("RISCV_TOOLCHAIN_PREFIX",
                            str(root / ".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-"))
    subprocess.run([sys.executable, str(Path(__file__).with_name("fixtures") / "build.py"),
                    "--prefix", prefix, "--output", str(directory)], check=True, capture_output=True)
    with (directory / "relayout.elf").open("rb") as stream:
        elf = ELFFile(stream)
        symbols = {symbol.name: int(symbol["st_value"]) for symbol in elf.get_section_by_name(".symtab").iter_symbols()
                   if symbol.name and symbol["st_shndx"] != "SHN_UNDEF"}
    source = (directory / "relayout.bin").read_bytes()
    sidecar = directory / "relayout.ranges.json"
    return source, load_code_map(sidecar), json.loads(sidecar.read_text()), symbols


def _mapped_fixture_offset(image, offset):
    for record in image["instructions"]:
        if record["input_offset"] == offset:
            return record["output_offset"]
    for segment in image["segments"]:
        if segment["kind"] != "code" and segment["input_start"] <= offset < segment["input_start"] + segment["size"]:
            return segment["output_start"] + offset - segment["input_start"]
    raise AssertionError(f"fixture offset {offset:#x} has no recorded image mapping")


def test_randomized_source_fixture_execution(
    relocation_source_fixture, original_rv32, tmp_path_factory, memory_trace_type
):
    """Actual relocated targets, return links, pointers, relative tables and globals agree."""
    from datagen.scrambler.image import analyze_image, transform_image, restore_image

    source, code_map, sidecar, symbols = relocation_source_fixture
    assert code_map.base_address == BASE
    analysis = analyze_image(source, code_map, level=1)
    reference = _Machine(original_rv32, source, memory_trace_type)
    source_exit = symbols["fixture_exit"]
    reference_path = []
    for _ in range(256):
        if reference.pc == source_exit:
            break
        reference_path.append(reference.pc - BASE)
        reference.step()
    else:
        pytest.fail("source fixture did not reach its declared exit")
    assert reference.read_registers()[8] == 8
    expected_result = (17 * 3) ^ 0x11223344
    assert int.from_bytes(reference.read_memory(symbols["result"], 4), "little") == expected_result
    assert int.from_bytes(reference.read_memory(symbols["observed"], 4), "little") == 7
    padded_four_label = False
    for level in (1, 2, 3, 4):
        for seed in (0, 1, 18):
            mapping = build_mapping(seed, level=level, randomize=True, used_registers=analysis.used_registers)
            result = transform_image(source, mapping, code_map)
            assert restore_image(result.data, mapping, result.image) == source
            directory = tmp_path_factory.mktemp(f"relocated-{level}-{seed}")
            write_language(mapping, directory)
            compile_sla(directory / "scrambled.slaspec", directory / "scrambled.sla",
                        Path(os.environ["SLEIGH_COMPILER_PATH"]))
            decoder = Decoder(load_language(directory / "scrambled.ldefs", language_id(mapping)))
            machine = _Machine(decoder, result.data, memory_trace_type, register_numbers=mapping.registers)
            mapped = lambda address: BASE + _mapped_fixture_offset(result.image, address - BASE)
            exit_pc = mapped(source_exit)
            path = []
            padding = result.image["padding"]
            for _ in range(512):
                if machine.pc == exit_pc:
                    break
                offset = machine.pc - BASE
                if not any(p["kind"] == "code" and p["output_offset"] <= offset < p["output_offset"] + p["size"]
                           for p in padding):
                    path.append(offset)
                machine.step()
            else:
                pytest.fail(f"relocated level{level}/seed{seed} did not reach its exit")
            assert path == [_mapped_fixture_offset(result.image, p) for p in reference_path]
            registers = dict(zip(mapping.registers, machine.read_registers()))
            assert registers[8] == 8 and registers[19] == 0x11223344
            assert int.from_bytes(machine.read_memory(mapped(symbols["result"]), 4), "little") == expected_result
            assert int.from_bytes(machine.read_memory(mapped(symbols["observed"]), 4), "little") == 7
            assert mapped(symbols["four_aligned_label"]) % 4 == 0
            assert mapped(symbols["aligned_helper"]) % 64 == 0
            for record in sidecar["relocations"]:
                if record["kind"] in ("abs32", "delta32"):
                    output_offset = _mapped_fixture_offset(result.image, record["offset"])
                    expected = mapped(record["target"])
                    if record["kind"] == "delta32":
                        expected -= mapped(record["origin"])
                    assert int.from_bytes(result.data[output_offset:output_offset + 4], "little") == expected & MASK32
            padded_four_label |= any(p["kind"] == "code" and p["input_offset"] == symbols["four_aligned_label"] - BASE
                                     and p["size"] == 2 for p in padding)
    assert padded_four_label, "covered seeds must exercise inserted NOPs before the four-aligned label"


def test_randomized_batch_profiles_are_corpus_dependent_and_order_independent(
    relocation_source_fixture, source_encoder, tmp_path
):
    """Batch union changes the ISA; reordering/duplicates do not; every file restores."""
    import hashlib
    import json
    from datagen.scrambler.batch import scramble_batch
    from datagen.scrambler.cli import scramble_file
    from datagen.scrambler.unscramble import unscramble_file

    source, code_map, sidecar, _ = relocation_source_fixture
    first = tmp_path / "first.bin"
    first.write_bytes(source)
    first.with_suffix(".ranges.json").write_text(json.dumps(sidecar))
    single_dir = tmp_path / "single"
    scramble_file(first, 0, single_dir, level=2, randomize=True, code_map=code_map)
    single_doc = json.loads((single_dir / "truth/mapping.json").read_text())
    one_dir = tmp_path / "one"
    scramble_batch([first, first], 0, one_dir, level=2, randomize=True)
    assert (one_dir / "blind/first.bin").read_bytes() == (single_dir / "blind/scrambled.bin").read_bytes()
    one_doc = json.loads((one_dir / "truth/mappings/first.json").read_text())
    assert one_doc["language_id"] == single_doc["language_id"]
    extra = tmp_path / "extra.bin"
    extra_data = source_encoder("addi", rd=31, rs1=0, imm=123)
    extra.write_bytes(extra_data)
    extra_sidecar = dict(
        code_ranges=[[0, len(extra_data)]], base_address=BASE,
        relocation_format="ad-relocations/2", relocations_complete=True, relocations=[],
        alignment_sites=[], alignments_complete=True,
        image_sha256=hashlib.sha256(extra_data).hexdigest(),
        sections=[dict(start=0, end=len(extra_data), alignment=2, kind="code")],
    )
    extra.with_suffix(".ranges.json").write_text(json.dumps(extra_sidecar))
    forward, reversed_ = tmp_path / "forward", tmp_path / "reversed"
    scramble_batch([first, extra, first], 0, forward, level=2, randomize=True)
    scramble_batch([extra, first], 0, reversed_, level=2, randomize=True)
    for name, original in (("first", source), ("extra", extra_data)):
        relative = f"truth/mappings/{name}.json"
        document = json.loads((forward / relative).read_text())
        assert document["used_registers"] == sorted(set(single_doc["used_registers"]) | {31})
        assert document["language_id"] != single_doc["language_id"]
        assert (forward / relative).read_bytes() == (reversed_ / relative).read_bytes()
        assert (forward / f"blind/{name}.bin").read_bytes() == (reversed_ / f"blind/{name}.bin").read_bytes()
        restored = tmp_path / f"{name}-restored.bin"
        unscramble_file(forward / f"blind/{name}.bin", forward / relative, restored)
        assert restored.read_bytes() == original


def test_complete_relocation_free_elf_exports_and_relayouts(tmp_path):
    """A real --emit-relocs build may legitimately need no relocation sections."""
    import importlib.util
    import json
    import subprocess
    from datagen.scrambler.image import load_code_map, transform_image, restore_image
    from datagen.scrambler.transform import decode_scrambled

    root = Path(__file__).resolve().parents[2]
    prefix = os.environ.get("RISCV_TOOLCHAIN_PREFIX",
                            str(root / ".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-"))
    elf = tmp_path / "no-relocations.elf"
    subprocess.run(
        [f"{prefix}gcc", "-march=rv32imc", "-mabi=ilp32", "-mno-relax",
         "-fno-pic", "-fno-pie", "-ffreestanding", "-nostdlib", "-nostartfiles",
         "-Wl,--emit-relocs,--no-relax,-Ttext=0x12000", "-x", "assembler", "-", "-o", str(elf)],
        input=".text\n.option rvc\n.globl _start\n_start:\n c.ebreak\n",
        check=True, text=True, capture_output=True,
    )
    exporter_path = Path(__file__).resolve().parents[2] / "scripts" / "export_sidecar.py"
    module_spec = importlib.util.spec_from_file_location("empty_relocation_exporter", exporter_path)
    exporter = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(exporter)
    data, metadata = exporter.export_elf(elf)
    assert metadata["relocations"] == []
    assert decode_instruction(data, 0, len(data)).spec_id == "c.ebreak"
    sidecar = elf.with_suffix(".ranges.json")
    sidecar.write_text(json.dumps(metadata))
    mapping = build_mapping(94, level=4, randomize=True, used_registers=(0,))
    result = transform_image(data, mapping, load_code_map(sidecar))
    assert decode_scrambled(result.data, 0, len(result.data), mapping).spec_id == "c.ebreak"
    assert restore_image(result.data, mapping, result.image) == data
