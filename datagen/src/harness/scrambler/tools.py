"""Operator-side LLM tools for RV32I/RV32IMC ISA scrambling.

These definitions provide OpenAI Responses API function-calling schemas (TOOLS)
and an execution dispatcher (call_tool) for automated evaluation orchestrators.

Role in pipeline:
    Orchestrators generate hidden ground truth: a SLEIGH specification (.slaspec),
    compiled language (.sla) and mapping (mapping.json). Levels 0–4 select ordinary
    field geometry; randomized geometry at levels 1–4 additionally requires complete
    relocation/alignment metadata. Only instruction parcels change byte order;
    data remains little-endian. Exact source code ranges are required: the scrambler
    does not detect code, and data inside a supplied range would be scrambled.
Trust boundary / security invariant:
    These are OPERATOR tools that generate ground truth and must NEVER be exposed
    to the agent under evaluation. Exposing them would leak ground-truth mappings,
    SLEIGH specifications, or un-scrambled binary metadata.

Error contract:
    call_tool adheres to a strict no-raise contract: all user and runtime errors
    (malformed JSON, type errors, missing files, non-empty output directories,
    unaligned ranges) are caught and returned as {"error": "<message>"}.
"""

from __future__ import annotations

import json
from typing import Any

from .cli import scramble_file
from .mapping import validate_request

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "scramble_binary",
        "description": (
            "Scramble an RV32I/RV32IMC binary using a deterministic seed and generate"
            " ground-truth SLEIGH language. Ordinary mode copies non-code bytes unchanged;"
            " randomized mode relayouts the image and repairs code/data references using"
            " complete relocation/alignment metadata. Input code ranges must be 2-byte"
            " aligned at both ends and contain only code; the scrambler does not detect code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "bin_path": {
                    "type": "string",
                    "description": "Path to the raw binary (.bin) to scramble.",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Non-negative integer seed for deterministic scrambling.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Output directory (must not exist or must be empty).",
                },
                "level": {
                    "type": "integer",
                    "description": (
                        "Scrambler level (0 for baseline LE parcels, 1 for seed-selected parcel endianness, "
                        "2 for globally moved fields, 3 for format-specific positions, 4 for scattered bits)."
                    ),
                },
                "randomize": {
                    "type": "boolean",
                    "description": "Randomize geometry at level >= 1; requires code_map_path with complete relocation/alignment metadata.",
                },
                "code_ranges": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": (
                        "List of byte ranges 'START:END' (e.g. ['0x0:0x1000'])"
                        " of code to scramble. Mutually exclusive with code_map_path."
                    ),
                },
                "code_map_path": {
                    "type": "string",
                    "description": (
                        "Path to code map JSON file defining code ranges."
                        " Mutually exclusive with code_ranges."
                    ),
                },
            },
            "required": ["bin_path", "seed", "out_dir", "level"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


def call_tool(name: str, arguments: str | dict) -> dict:
    """Execute an operator tool call by name with parsed or serialized arguments.

    This dispatcher implements an error-safe boundary: it validates incoming arguments
    and guarantees that user/runtime errors never raise unhandled exceptions. All errors
    are captured and returned in the standard {"error": "<message>"} format.

    Args:
        name: Tool function name to execute ('scramble_binary').
        arguments: Arguments payload, either as a JSON string from an LLM tool call
            or as a pre-parsed dictionary.

    Returns:
        On success, a dictionary containing tool output fields:
        - For 'scramble_binary': 'blind', 'truth', 'seed', 'code_ranges', 'input',
          'output' (checksums are nested in 'input' and 'output').
        On failure, a dictionary with a single 'error' key describing the issue.
    """
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except (json.JSONDecodeError, RecursionError, TypeError) as e:
            return {"error": f"invalid JSON in arguments: {e}"}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        return {"error": "arguments must be a JSON object or string"}

    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}

    if name == "scramble_binary":
        bin_path = args.get("bin_path")
        if bin_path is None:
            return {"error": "missing required argument: bin_path"}
        if not isinstance(bin_path, str) or not bin_path.strip():
            return {"error": "bin_path must be a non-empty string"}

        if "seed" not in args or args["seed"] is None:
            return {"error": "missing required argument: seed"}
        seed = args["seed"]
        # In Python, bool is an int subclass; explicitly reject bools and negative seeds.
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            return {"error": "seed must be a non-negative integer"}

        out_dir = args.get("out_dir")
        if out_dir is None:
            return {"error": "missing required argument: out_dir"}
        if not isinstance(out_dir, str) or not out_dir.strip():
            return {"error": "out_dir must be a non-empty string"}

        if "level" not in args or args["level"] is None:
            return {"error": "missing required argument: level"}
        level = args["level"]
        randomize = args.get("randomize", False)
        try:
            validate_request(level, randomize)
        except ValueError as exc:
            return {"error": str(exc)}

        has_ranges = "code_ranges" in args and args["code_ranges"] is not None
        has_map = "code_map_path" in args and args["code_map_path"] is not None

        if has_ranges and has_map:
            return {"error": "code_ranges and code_map_path are mutually exclusive"}
        if not has_ranges and not has_map:
            return {"error": "either code_ranges or code_map_path is required"}

        code_range_specs: list[str] | None = None
        code_map_obj: Any = None

        if has_ranges:
            code_ranges = args["code_ranges"]
            if not isinstance(code_ranges, list):
                return {"error": "code_ranges must be a list of 'START:END' strings"}
            if len(code_ranges) == 0:
                return {"error": "at least one code range is required"}
            if any(not isinstance(r, str) for r in code_ranges):
                return {"error": "code_ranges items must be 'START:END' strings"}
            code_range_specs = code_ranges
        else:
            code_map_path = args["code_map_path"]
            if not isinstance(code_map_path, str) or not code_map_path.strip():
                return {"error": "code_map_path must be a string"}
            try:
                from .image import load_code_map
                code_map_obj = load_code_map(code_map_path)
            except Exception as e:
                return {"error": str(e)}

        try:
            return scramble_file(
                bin_path,
                seed,
                out_dir,
                level=level,
                randomize=randomize,
                code_range_specs=code_range_specs,
                code_map=code_map_obj,
            )
        except Exception as e:
            return {"error": str(e)}
    else:
        return {"error": f"unknown tool: {name}"}

