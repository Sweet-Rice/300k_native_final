import os
from pathlib import Path

import pyghidra
from jpype import JArray, JByte


class GhidraDecoder:
    def __init__(self, language_id: str = "RISCV:LE:32:default"):
        if not pyghidra.started():
            install_dir = os.environ.get("GHIDRA_INSTALL_DIR")
            if not install_dir:
                raise RuntimeError(
                    "GHIDRA_INSTALL_DIR is not set; run: set -a; . ./.env; set +a"
                )
            pyghidra.start(install_dir=Path(install_dir))

        from ghidra.app.util import PseudoInstruction
        from ghidra.framework import Application
        from ghidra.program.model.lang import (
            InsufficientBytesException,
            LanguageID,
            ProcessorContextImpl,
            UnknownContextException,
            UnknownInstructionException,
        )
        from ghidra.program.model.mem import ByteMemBufferImpl
        from ghidra.program.util import DefaultLanguageService

        self.language_id = language_id
        self.ghidra_version = str(Application.getApplicationVersion())
        self._language = DefaultLanguageService.getLanguageService().getLanguage(
            LanguageID(language_id)
        )
        self._context = ProcessorContextImpl(self._language)
        self._space = self._language.getDefaultSpace()
        self._buffer_type = ByteMemBufferImpl
        self._instruction_type = PseudoInstruction
        self._decode_errors = (
            InsufficientBytesException,
            UnknownInstructionException,
            UnknownContextException,
        )

    def decode(self, address: int, window: bytes) -> tuple[str, int] | None:
        addr = self._space.getAddress(address)
        buf = self._buffer_type(
            addr, JArray(JByte)(window), self._language.isBigEndian()
        )
        try:
            proto = self._language.parse(buf, self._context, False)
            length = int(proto.getLength())
            if length > len(window):
                return None
            instruction = self._instruction_type(addr, proto, buf, self._context)
            return str(instruction.getMnemonicString()), length
        except self._decode_errors:
            return None
