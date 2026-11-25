#!/usr/bin/env python3
"""Build a static RV32IMC proof ELF, flat image and complete relocation sidecar."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default=".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-")
    parser.add_argument("--output", type=Path, default=Path(".tools/tmp/gate-r-fixture"))
    parser.add_argument("--stem", default="relayout")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = Path(__file__).resolve().parent
    common = ["-march=rv32imc", "-mabi=ilp32", "-mno-relax", "-fno-pic", "-fno-pie",
              "-ffreestanding", "-nostdlib", "-nostartfiles", "-msmall-data-limit=0",
              "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-fno-stack-protector",
              "-falign-functions=2", "-falign-jumps=1", "-falign-labels=1", "-falign-loops=1"]
    objects = []
    for filename in ("relayout.c", "relayout.S"):
        obj = args.output / f"{filename}.o"
        subprocess.run([f"{args.prefix}gcc", *common, "-Os", "-c", str(sources / filename), "-o", str(obj)], check=True)
        objects.append(str(obj))
    elf = args.output / f"{args.stem}.elf"
    subprocess.run([f"{args.prefix}gcc", *common, *objects, "-Wl,--emit-relocs,--no-relax",
                    f"-Wl,-T,{sources / 'relayout.ld'}", "-o", str(elf)], check=True)
    sites = [{"symbol": "four_aligned_label", "alignment": 4},
             {"symbol": "aligned_helper", "alignment": 64}]
    subprocess.run([sys.executable, str(sources.parents[3] / "scripts" / "export_sidecar.py"), str(elf),
                    "--alignment-sites", json.dumps(sites)], check=True)
    provenance = {"compiler": subprocess.check_output([f"{args.prefix}gcc", "--version"], text=True),
                  "flags": common + ["-Os", "-Wl,--emit-relocs,--no-relax"],
                  "sources": [str(sources / name) for name in ("relayout.c", "relayout.S", "relayout.ld")]}
    elf.with_suffix(".build.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(elf)
    print(elf.with_suffix(".bin"))
    print(elf.with_suffix(".ranges.json"))


if __name__ == "__main__":
    main()
