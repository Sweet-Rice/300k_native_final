"""RV32I/RV32IMC ISA-aware binary scrambler and ground-truth language generator.

Produces the evaluation lanes for Accelerated Dragon:
  - Blind lane: Scrambled little-endian RV32 binary containing instruction-level
    transformations, served to evaluation agents.
  - Hidden ground-truth lane: Deterministic mapping metadata (mapping.json) and
    compiled SLEIGH processor language (scrambled.sla) capable of disassembling
    the scrambled binary back to the exact original program semantics.

Modules:
  - __main__: Entry point for python -m datagen.scrambler.
  - batch: Multi-binary batch scrambling with unified mapping and language.
  - cli: Command-line entry points and high-level file scrambling pipeline.
  - disasm: SLEIGH-based disassembler with code range and data gap handling.
  - ghidra_lang: Ghidra JVM lifecycle, language loading, and decoding utilities.
  - image: Binary image analysis, code mapping, and reversible image transforms.
  - isa: RV32I/RV32IMC instruction definitions, formats, and codec.
  - mapping: Scramble mapping generation, layout definition, and JSON serialization.
  - sleigh: Ground-truth SLEIGH specification generator and compiler interface.
  - tools: LLM operator tool definitions and dispatch for evaluation workflows.
  - transform: Instruction stream scrambling and unscrambling transformations.
  - unscramble: Restoring original binaries from ground-truth mappings.
"""

from __future__ import annotations

from .batch import scramble_batch
from .cli import scramble_file
from .disasm import disassemble
from .image import analyze_image, load_code_map, restore_image, transform_image
from .isa import decode_instruction, encode_instruction
from .mapping import build_mapping, language_id, mapping_from_json, mapping_to_json
from .sleigh import compile_sla, render_slaspec, write_language
from .transform import decode_scrambled, encode_scrambled
from .unscramble import load_mapping_ranges, unscramble_file

__all__ = [
    "analyze_image",
    "build_mapping",
    "compile_sla",
    "decode_instruction",
    "decode_scrambled",
    "disassemble",
    "encode_instruction",
    "encode_scrambled",
    "language_id",
    "load_code_map",
    "load_mapping_ranges",
    "mapping_from_json",
    "mapping_to_json",
    "render_slaspec",
    "restore_image",
    "scramble_batch",
    "scramble_file",
    "transform_image",
    "unscramble_file",
    "write_language",
]
