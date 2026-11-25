"""Deterministic pseudo-random number generator for ISA scrambling.

This module provides a reproducible pseudo-random stream (:class:`SeedStream`) based on SHA-256
in counter mode. Standard library :mod:`random` is intentionally avoided because Python does not
guarantee stable PRNG sampling algorithms (e.g. ``randbelow``, ``shuffle``) across minor Python
versions or implementations. A scrambler seed must produce byte-exact, identical ISA mappings
and scrambled binaries on any host and Python runtime.

Domain separation combines the integer seed with a versioned label
``v2:<purpose>[:<format>[:<field>]]`` (for example ``"v2:unit-function:I:funct3"``). Adding or
modifying one draw cannot shift or perturb the draws of other labels.
"""

import hashlib
from typing import Iterable, TypeVar

T = TypeVar("T")

STREAM_VERSION = "ad-scrambler-v2"
LABEL_PREFIX = "v2:"


class SeedStream:
    """Deterministic pseudo-random stream derived from seed and label.

    Uses SHA-256 in counter mode to yield uniform 64-bit blocks, supporting unbiased
    rejection sampling and Fisher-Yates shuffles of a copy of the input.
    """

    def __init__(self, seed: int, label: str) -> None:
        """Initialize the stream with a seed and a versioned domain-separation label.

        Args:
            seed: Non-negative integer seed defining the ISA.
            label: Purpose string starting with ``"v2:"``.

        Raises:
            ValueError: If the seed is not a non-negative integer (booleans rejected) or the
                label is not a ``v2:`` label.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(label, str) or not label.startswith(LABEL_PREFIX) or label == LABEL_PREFIX:
            raise ValueError(f"seed stream label must start with {LABEL_PREFIX!r}, got {label!r}")
        self._prefix = f"{STREAM_VERSION}:{seed}:{label}:".encode()
        self._counter: int = 0
        self._buffer: bytearray = bytearray()

    def _next64(self) -> int:
        """Extract the next 64-bit big-endian unsigned integer from the stream.

        Expands the internal buffer by hashing ``_prefix + counter`` using SHA-256
        whenever fewer than 8 bytes remain.
        """
        while len(self._buffer) < 8:
            digest = hashlib.sha256(self._prefix + str(self._counter).encode()).digest()
            self._buffer.extend(digest)
            self._counter += 1
        chunk = bytes(self._buffer[:8])
        del self._buffer[:8]
        return int.from_bytes(chunk, byteorder="big")

    def randbelow(self, n: int) -> int:
        """Return a uniform random integer in the range [0, n).

        Uses rejection sampling over 64-bit integers to eliminate modulo bias.
        Samples >= floor(2^64 / n) * n are discarded.

        Args:
            n: Exclusive upper bound; supported range is 1 <= n <= 2**64. Larger bounds
                cannot be sampled by this 64-bit stream.

        Returns:
            Uniform integer in [0, n).

        Raises:
            ValueError: If n is not a non-boolean integer in [1, 2**64].
        """
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 2**64:
            raise ValueError(f"n must be an integer in [1, 2**64], got {n!r}")
        if n == 1:
            return 0
        # Discard values in the incomplete final bucket to eliminate modulo bias.
        limit = (2**64 // n) * n
        while True:
            val = self._next64()
            if val < limit:
                return val % n

    def shuffle(self, items: Iterable[T]) -> list[T]:
        """Return a new list with items shuffled uniformly via Fisher-Yates.

        Args:
            items: Iterable of elements to shuffle.

        Returns:
            A new list containing elements of items in uniformly permuted order.
        """
        result = list(items)
        for i in range(len(result) - 1, 0, -1):
            j = self.randbelow(i + 1)
            result[i], result[j] = result[j], result[i]
        return result
