"""Ghidra and SLEIGH language loading and instruction decoding utilities.

Provides utilities for interacting with Ghidra's SLEIGH engine:
  - start_ghidra: Idempotently start the PyGhidra JVM with GHIDRA_INSTALL_DIR.
  - extract_language_id: Parse .ldefs XML to extract the processor language ID.
  - load_language: Load an out-of-tree SleighLanguage via Java reflection.
  - Decoder: Wrap a SleighLanguage to decode RV32 instruction bytes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

__all__ = [
    "start_ghidra",
    "extract_language_id",
    "load_language",
    "Decoder",
]


def start_ghidra(install_dir: str | Path | None = None) -> None:
    """Start the PyGhidra JVM if not already active.

    Honors GHIDRA_INSTALL_DIR environment variable if install_dir is None.

    Raises:
        ValueError: If GHIDRA_INSTALL_DIR is not set and install_dir is None.
        FileNotFoundError: If the resolved Ghidra installation directory does not exist.
    """
    import pyghidra
    from pyghidra.launcher import HeadlessPyGhidraLauncher

    if pyghidra.started():
        return

    if install_dir is None:
        install_dir = os.environ.get("GHIDRA_INSTALL_DIR")
    if not install_dir:
        raise ValueError("GHIDRA_INSTALL_DIR is not set; run: set -a; . ./.env; set +a")

    ghidra_path = Path(install_dir)
    if not ghidra_path.is_dir():
        raise FileNotFoundError(f"Ghidra installation directory not found: {ghidra_path}")

    repo_root = Path(__file__).resolve().parents[3]
    user_dir = repo_root / ".tools" / "ghidra-user"
    user_dir.mkdir(parents=True, exist_ok=True)
    (user_dir / "cache").mkdir(parents=True, exist_ok=True)
    (user_dir / "temp").mkdir(parents=True, exist_ok=True)

    launcher = HeadlessPyGhidraLauncher(verbose=False, install_dir=ghidra_path)
    launcher.vm_args.append(f"-Dapplication.settingsdir={user_dir}")
    launcher.vm_args.append(f"-Dapplication.cachedir={user_dir / 'cache'}")
    launcher.vm_args.append(f"-Dapplication.tempdir={user_dir / 'temp'}")
    launcher.start()


def extract_language_id(ldefs_path: str | Path) -> str:
    """Extract language ID attribute from a Ghidra .ldefs XML file.

    Args:
        ldefs_path: Path to the .ldefs language definitions file.

    Returns:
        The language ID string.

    Raises:
        ValueError: If no language tag with an 'id' attribute is found.
    """
    tree = ET.parse(ldefs_path)
    root = tree.getroot()
    lang = root.find("language")
    if lang is not None and "id" in lang.attrib:
        return lang.attrib["id"]
    for elem in root.iter("language"):
        if "id" in elem.attrib:
            return elem.attrib["id"]
    raise ValueError(f"No language id found in {ldefs_path}")


def load_language(ldefs_path: str | Path, lang_id_str: str | None = None) -> Any:
    """Load a Sleigh language directly from an out-of-tree .ldefs file via reflection.

    Args:
        ldefs_path: Path to the .ldefs language definition file.
        lang_id_str: Optional language ID string. If omitted, extracted from .ldefs XML.

    Returns:
        The instantiated SleighLanguage.
    """
    start_ghidra()

    path = Path(ldefs_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")

    if lang_id_str is None:
        lang_id_str = extract_language_id(path)

    from generic.jar import ResourceFile
    from ghidra.app.plugin.processors.sleigh import SleighLanguageProvider
    from ghidra.program.model.lang import LanguageID
    from java.io import File

    ctor = SleighLanguageProvider.class_.getDeclaredConstructor(ResourceFile.class_)
    ctor.setAccessible(True)
    provider = ctor.newInstance(ResourceFile(File(str(path.resolve()))))
    return provider.getLanguage(LanguageID(lang_id_str))


class Decoder:
    """Disassembly decoder wrapping a Ghidra SleighLanguage instance."""

    def __init__(self, language: Any) -> None:
        """Initialize the decoder with a SleighLanguage and processor context.

        Args:
            language: Instantiated Ghidra SleighLanguage.
        """
        from ghidra.program.model.lang import ProcessorContextImpl

        self.language = language
        self.context = ProcessorContextImpl(language)
        try:
            self.space = language.getDefaultSpace()
        except Exception:
            self.space = language.getAddressFactory().getDefaultAddressSpace()

    def decode(self, address: int, data: bytes) -> Any:
        """Attempt to decode instruction bytes into a Ghidra PseudoInstruction.

        Args:
            address: Base memory address for the decoded instruction.
            data: Raw instruction bytes.

        Returns:
            A PseudoInstruction if decoding succeeds and length <= len(data), else None.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("Decoder.decode requires bytes")
        data_bytes = bytes(data)

        from jpype import JArray, JByte
        from ghidra.app.util import PseudoInstruction
        from ghidra.program.model.lang import (
            InsufficientBytesException,
            UnknownContextException,
            UnknownInstructionException,
        )
        from ghidra.program.model.mem import ByteMemBufferImpl

        decode_errors = (
            InsufficientBytesException,
            UnknownInstructionException,
            UnknownContextException,
        )

        addr = self.space.getAddress(address)
        buf = ByteMemBufferImpl(addr, JArray(JByte)(data_bytes), self.language.isBigEndian())
        try:
            proto = self.language.parse(buf, self.context, False)
            length = int(proto.getLength())
            if length > len(data_bytes):
                return None
            return PseudoInstruction(addr, proto, buf, self.context)
        except decode_errors:
            return None
