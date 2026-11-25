from collections import Counter
from hashlib import sha256


def survey(data: bytes, decoder, base_address: int = 0) -> dict:
    decoded = Counter()
    failed = Counter()
    offset = 0
    while offset < len(data):
        window = data[offset : offset + 8]
        result = decoder.decode(base_address + offset, window)
        if result is not None:
            mnemonic, length = result
            decoded[mnemonic] += 1
            offset += length
            continue

        if len(window) == 1:
            width = 1
        else:
            low = int.from_bytes(window[:2], "little")
            if low & 3 != 3:
                width = 2
            elif low & 0x1C != 0x1C:
                width = 4
            else:
                width = 2
            width = min(width, len(window))
        encoding = int.from_bytes(window[:width], "little")
        failed[(f"0x{encoding:0{2 * width}x}", width)] += 1
        offset += width

    decoded_count = sum(decoded.values())
    failed_count = sum(failed.values())
    total = decoded_count + failed_count
    return {
        "input": {
            "sha256": sha256(data).hexdigest(),
            "size": len(data),
            "base_address": hex(base_address),
            "language": decoder.language_id,
            "ghidra_version": decoder.ghidra_version,
        },
        "summary": {
            "total_instructions": total,
            "decoded_instructions": decoded_count,
            "failed_instructions": failed_count,
            "decoded_percent": round(decoded_count / total * 100, 2) if total else 0.0,
            "failed_percent": round(failed_count / total * 100, 2) if total else 0.0,
        },
        "decoded": [
            {"mnemonic": mnemonic, "count": count}
            for mnemonic, count in sorted(
                decoded.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "failed": [
            {"instruction": instruction, "width": width, "count": count}
            for (instruction, width), count in sorted(
                failed.items(), key=lambda item: (-item[1], item[0])
            )
        ],
    }
