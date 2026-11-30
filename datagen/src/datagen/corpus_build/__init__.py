"""Corpus builder: fetch and sha256-check the pinned archives (corpus/sources.toml), compile each program
per lane x ISA x opt x profile (corpus/profiles.toml) with a generic recipe (no upstream build system),
link with the GNU toolchain, ingest (datagen.corpus.elf) and cross-check against objdump; -nolibc images
also go through the reference exporter. Writes <out>/<image>.bin + .ranges.json, build records in
<work>/results/, and SOURCES.md + images.sha256 (rendered from the manifest and the records only).

Exit status: 0 ok (rejected images included), 2 bad arguments, manifest or profiles, 4 some images failed.
"""
