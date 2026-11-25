"""Backend switch between the pure-Python scrambler and the optional C++ extension.

The pure-Python modules are the reference implementation. The optional extension
``datagen.scrambler._native`` (built from ``native/``) accelerates whole-image work:
image analysis, image transform/restore, and the mapping JSON writer; and ordinary
(randomize=False) mapping generation and validation: unit draws, ``format_bit_maps``,
``compile_patterns``, the unit/layout assembly and ``_validate_units`` check,
``_same_json`` and the ``language_id`` digest. Every native
entry point either produces exactly the reference result or reports that it cannot,
in which case the caller runs the reference Python code, so exception types and
messages always come from Python.

Selection:
    ``AD_SCRAMBLER_BACKEND`` = ``auto`` (default: native when the extension imports,
    else Python), ``python`` (never use the extension) or ``native`` (require the
    extension; an import failure raises ``RuntimeError`` on first use).
    ``use(name)`` forces a backend inside a ``with`` block (tests, benchmarks).
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

__all__ = ["ENV_VAR", "BACKENDS", "current", "engine", "native_available", "use", "fallbacks"]

ENV_VAR = "AD_SCRAMBLER_BACKEND"
BACKENDS = ("auto", "python", "native")

_forced: str | None = None
_module: ModuleType | None = None
_import_error: BaseException | None = None
_imported = False

# Number of times a native fast path declined an input and the Python reference ran
# instead (error inputs, unusual container types). Parity tests read it to make sure
# valid inputs never leave the native path.
fallbacks = 0


def _load() -> ModuleType | None:
    global _module, _import_error, _imported
    if not _imported:
        _imported = True
        try:
            from . import _native  # type: ignore[attr-defined]
        except ImportError as exc:
            _import_error = exc
        else:
            from ._native_setup import configure

            configure(_native)
            _module = _native
    return _module


def native_available() -> bool:
    """Whether the C++ extension is built and importable."""
    return _load() is not None


def _requested() -> str:
    if _forced is not None:
        return _forced
    name = os.environ.get(ENV_VAR, "auto").strip().lower() or "auto"
    if name not in BACKENDS:
        raise RuntimeError(f"{ENV_VAR}={name!r} is not one of {', '.join(BACKENDS)}")
    return name


def current() -> str:
    """Return the backend the public API uses right now: ``"python"`` or ``"native"``.

    Raises:
        RuntimeError: ``native`` is requested but the extension is not importable, or
            the environment variable holds an unknown value.
    """
    name = _requested()
    if name == "python":
        return "python"
    if _load() is not None:
        return "native"
    if name == "native":
        raise RuntimeError(
            f"{ENV_VAR}=native but datagen.scrambler._native is not built "
            f"({_import_error}); build it with `python setup.py build_ext --inplace`"
        )
    return "python"


def engine() -> ModuleType | None:
    """The extension module when the native backend is active, else ``None``."""
    return _module if current() == "native" else None


def note_fallback() -> None:
    """Record that a native fast path handed an input back to the Python reference."""
    global fallbacks
    fallbacks += 1


@contextmanager
def use(name: str) -> Iterator[None]:
    """Force backend ``name`` (``auto``, ``python`` or ``native``) inside the block.

    Raises:
        RuntimeError: ``name`` is unknown, or ``native`` while the extension is missing.
    """
    global _forced
    if name not in BACKENDS:
        raise RuntimeError(f"unknown scrambler backend {name!r}; expected one of {', '.join(BACKENDS)}")
    previous = _forced
    _forced = name
    try:
        current()
        yield
    finally:
        _forced = previous
