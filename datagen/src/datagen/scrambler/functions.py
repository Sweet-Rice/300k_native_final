"""Scramble function catalogs and parameter builders for bitfield units.

Fixed-width field transforms used by ordinary RV32I/RV32IMC geometry have two kinds:

1. **Value units** (opcode, registers, funct3, funct7):
   The field encodes a discrete code or identifier. Scrambling applies a bijective lookup
   table mapping ``range(2**width)`` to ``range(2**width)``. The catalog includes:
   - ``"xor"``: Bitwise XOR with non-zero constant `k`.
   - ``"add"``: Modular addition ``(v + k) % (2**width)`` with non-zero constant `k`.
   - ``"permute"``: Full pseudo-random permutation of all field values.

2. **Bits units** (immediates, shamt):
   The field represents a numeric quantity whose value must be preserved across disassembly.
   Scrambling relocates and/or inverts the physical bit positions inside the instruction
   word without altering the underlying numeric value. The catalog includes:
   - ``"bit_permute"``: Pseudo-random permutation of bit positions; mask is 0.
   - ``"bit_reverse"``: Complete reversal of bit position ordering; mask is 0.
   - ``"bit_xor"``: Original bit ordering preserved; bits inverted by non-zero mask `k`.

Each transform is a bijection over its encoded source-field payload domain, not
over signed semantic values. Physical output placement belongs to ``layout.py``;
randomized per-format codebooks and variable-width geometry to ``randomized.py``.
"""

from typing import Any
from .rng import SeedStream

VALUE_FUNCTIONS: tuple[str, ...] = ("xor", "add", "permute")
BIT_FUNCTIONS: tuple[str, ...] = ("bit_permute", "bit_reverse", "bit_xor")


def build_value(
    function: str,
    width: int,
    stream: SeedStream,
) -> tuple[list[int], dict[str, Any]]:
    """Build a bijective lookup table and parameters for a value unit.

    Args:
        function: Function name, one of :data:`VALUE_FUNCTIONS` (``"xor"``, ``"add"``,
            ``"permute"``).
        width: Bit width of the field (e.g. 7 for opcode/funct7, 5 for registers, 3 for funct3).
        stream: SeedStream instance for parameter sampling.

    Returns:
        A tuple ``(table, params)`` where:
        - ``table`` is a length-``2**width`` list mapping original value ``v`` to scrambled value.
        - ``params`` is a dictionary of parameters for serialization (e.g. ``{"k": k}``).

    Raises:
        ValueError: If width < 1 or function is not in :data:`VALUE_FUNCTIONS`.
    """
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if function not in VALUE_FUNCTIONS:
        raise ValueError(f"Unknown value function: {function!r}")

    size = 1 << width
    if function == "xor":
        # Draw non-zero k in [1, size - 1] so the mapping is never identity.
        k = 1 + stream.randbelow(size - 1)
        table = [v ^ k for v in range(size)]
        return table, {"k": k}
    elif function == "add":
        # Draw non-zero k in [1, size - 1] so (v + k) mod size != v.
        k = 1 + stream.randbelow(size - 1)
        table = [(v + k) % size for v in range(size)]
        return table, {"k": k}
    else:
        table = stream.shuffle(range(size))
        return table, {}


def build_bits(
    function: str,
    n: int,
    stream: SeedStream,
) -> tuple[list[int], int, dict[str, Any]]:
    """Build bit relocation ordering, inversion mask, and parameters for a bits unit.

    For a bits unit with `n` stored bits (associated with word positions `layout.positions`),
    stored bit `i` is written to word bit `layout.positions[order[i]]`, inverted if bit `i` of
    `mask` is set (i.e. XORed with `(mask >> i) & 1`).

    Args:
        function: Function name, one of :data:`BIT_FUNCTIONS` (``"bit_permute"``,
            ``"bit_reverse"``, ``"bit_xor"``).
        n: Number of stored bit positions in the immediate layout. Must be >= 1.
        stream: SeedStream instance for parameter sampling.

    Returns:
        A tuple ``(order, mask, params)`` where:
        - ``order`` is a permutation of ``range(n)`` mapping stored bit index ``i`` to
          destination slot index ``order[i]``.
        - ``mask`` is an integer bitmask where bit ``i`` specifies inversion of stored bit ``i``.
        - ``params`` is a dictionary for JSON serialization (e.g. ``{"order": order}`` or
          ``{"mask": mask}``).

    Raises:
        ValueError: If n < 1 or function is not in :data:`BIT_FUNCTIONS`.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if function not in BIT_FUNCTIONS:
        raise ValueError(f"Unknown bit function: {function!r}")

    if function == "bit_permute":
        order = stream.shuffle(range(n))
        mask = 0
        return order, mask, {"order": order}
    elif function == "bit_reverse":
        order = list(reversed(range(n)))
        mask = 0
        return order, mask, {}
    else:
        order = list(range(n))
        mask = 1 + stream.randbelow((1 << n) - 1)
        return order, mask, {"mask": mask}
