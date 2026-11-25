from hashlib import sha256
import os
import random

import pytest

from accelerated_dragon.initial_pass import survey


class StubDecoder:
    language_id = "stub"
    ghidra_version = "stub"

    def __init__(self):
        self.addresses = []

    def decode(self, address, window):
        self.addresses.append(address)
        return {
            b"\x01\x00": ("zeta", 2),
            b"\x05\x00": ("alpha", 2),
            b"\x09\x00": ("beta", 2),
        }.get(window[:2])


def test_survey_aggregation():
    data = bytes.fromhex("0100 0500 0500 0900 7b000000 0000 0000 ffff aa")
    decoder = StubDecoder()
    result = survey(data, decoder, 0x1000)
    assert result["input"] == {
        "sha256": sha256(data).hexdigest(),
        "size": len(data),
        "base_address": "0x1000",
        "language": "stub",
        "ghidra_version": "stub",
    }
    assert result["summary"] == {
        "total_instructions": 9,
        "decoded_instructions": 4,
        "failed_instructions": 5,
        "decoded_percent": 44.44,
        "failed_percent": 55.56,
    }
    assert result["decoded"] == [
        {"mnemonic": "alpha", "count": 2},
        {"mnemonic": "beta", "count": 1},
        {"mnemonic": "zeta", "count": 1},
    ]
    assert result["failed"] == [
        {"instruction": "0x0000", "width": 2, "count": 2},
        {"instruction": "0x0000007b", "width": 4, "count": 1},
        {"instruction": "0xaa", "width": 1, "count": 1},
        {"instruction": "0xffff", "width": 2, "count": 1},
    ]
    assert decoder.addresses == [
        0x1000 + offset for offset in (0, 2, 4, 6, 8, 12, 14, 16, 18)
    ]


def test_empty_survey():
    decoder = StubDecoder()
    result = survey(b"", decoder)
    assert result["summary"] == {
        "total_instructions": 0,
        "decoded_instructions": 0,
        "failed_instructions": 0,
        "decoded_percent": 0.0,
        "failed_percent": 0.0,
    }
    assert result["decoded"] == []
    assert result["failed"] == []
    assert decoder.addresses == []


@pytest.mark.parametrize(
    ("encoding", "instruction", "width"),
    [("7b", "0x7b", 1), ("7b34", "0x347b", 2), ("7b3412", "0x12347b", 3)],
)
def test_truncated_failure_width(encoding, instruction, width):
    result = survey(bytes.fromhex(encoding), StubDecoder())
    assert result["failed"] == [
        {"instruction": instruction, "width": width, "count": 1}
    ]
    assert result["summary"]["failed_percent"] == 100.0


@pytest.mark.skipif(
    not os.environ.get("GHIDRA_INSTALL_DIR"), reason="GHIDRA_INSTALL_DIR not set"
)
def test_ghidra_survey():
    from accelerated_dragon.initial_pass.ghidra import GhidraDecoder

    decoder = GhidraDecoder()
    result = survey(bytes.fromhex("93005000 13810000 ffffffff"), decoder)
    assert result["summary"] == {
        "total_instructions": 4,
        "decoded_instructions": 2,
        "failed_instructions": 2,
        "decoded_percent": 50.0,
        "failed_percent": 50.0,
    }
    assert result["decoded"] == [
        {"mnemonic": "li", "count": 1},
        {"mnemonic": "mv", "count": 1},
    ]
    assert result["failed"] == [{"instruction": "0xffff", "width": 2, "count": 2}]

    # Ghidra can supply zero-filled bytes beyond a short buffer during parsing.
    for tail in ("93", "9300", "930050"):
        data = bytes.fromhex(tail)
        assert decoder.decode(0, data) is None
        truncated = survey(data, decoder)
        assert truncated["decoded"] == []
        assert truncated["failed"] == [
            {"instruction": f"0x{int.from_bytes(data, 'little'):0{len(data) * 2}x}",
             "width": len(data), "count": 1}
        ]

    result = survey(random.Random(1).randbytes(4096), decoder)
    assert result["summary"]["total_instructions"] == sum(
        row["count"] for row in result["decoded"] + result["failed"]
    )
