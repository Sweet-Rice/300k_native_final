"""Paths and fixed build settings shared by the corpus builder's modules."""
from __future__ import annotations

from pathlib import Path


# The datagen directory of the source tree: default manifest, profiles and outputs live under
# REPO/corpus, and the relocation exporter is a script run as a separate process.
REPO = Path(__file__).resolve().parents[3]
# The repository root: corpus/ (manifest, profiles, records, downloaded sources) and build_corpus/
# (compiled images, build trees) sit at its top level.
ROOT = REPO.parent
EXPORTER = REPO / "scripts/export_sidecar.py"
ISAS = {"rv32imc": ["-march=rv32imc", "-mabi=ilp32"], "rv32i": ["-march=rv32i", "-mabi=ilp32"]}
# Compiler and code-generation flags live in corpus/profiles.toml; link flags are shared.
OPTS = ("O0", "O1", "O2", "O3", "Os", "Oz")  # levels a profile may list, in display order
LDFLAGS = ["--specs=nosys.specs", "-Wl,--no-relax,--emit-relocs"]
NOLIBC_LDFLAGS = ["-nostdlib", "-Wl,--no-relax,--emit-relocs"]
MAX_CARVE_FRACTION = 0.02
CUTOFF = "2022-06-01"
USER_AGENT = "corpus-build/1"


class InputError(Exception):
    """Invalid manifest, profiles, selection or upstream archive (the builder exits 2 with the message)."""
