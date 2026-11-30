"""Corpus builder: fetch -> verify sha256 -> compile -> link -> ingest -> render SOURCES.md.

Builds flat RV32 images plus scrambler sidecars from the pinned projects in corpus/sources.toml,
one per program x lane x ISA x opt level x build profile (corpus/profiles.toml). Archives are
untrusted: extracted and compiled with a generic recipe, never running an upstream build system.
Every image is linked by the GNU toolchain, ingested by datagen.corpus.elf, and cross-checked
against objdump -d; -nolibc images also go through the scrambler's reference exporter.
allow_undefined symbols are bound to 0 with --defsym; an image fails if a linked object defines one.

Outputs:
  <out>/<image>.bin, <out>/<image>.ranges.json   image and sidecar
  <work>/build/, <work>/results/<image>.json     build trees, per-image build records
  <sources-md dir>/SOURCES.md, images.sha256     rendered from the manifest and build records only,
                                                 so --render-only reproduces them byte for byte

Exit status: 0 ok (rejected images included), 2 bad arguments, manifest or profiles, 4 some images
failed to build.
"""

OVERVIEW = __doc__
