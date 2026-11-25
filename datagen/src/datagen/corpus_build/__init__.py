"""Corpus acquisition: fetch -> verify sha256 -> compile -> link -> ingest -> render SOURCES.md.

Builds flat RV32 firmware images plus scrambler sidecars from the pinned upstream
projects in ``corpus/sources.toml``. Archives are untrusted data: each is extracted
into its own directory under ``--work`` and only compiled with the generic recipe
below; no upstream build system, script or configure step is ever run.

Each image is one program x lane x ISA x optimisation level x build profile. A profile
(``corpus/profiles.toml``) is a compiler (Clang or GCC) plus code-generation flags; every
profile links with the GNU toolchain driver and ld, so startup code, libraries, linker
script and map format are the same for all of them. ``gcc-base`` images are named
``<stem>[-nolibc]-<isa>-<opt>``; other profiles append ``-<profile>``.

Each image is ingested by ``datagen.corpus.elf`` (flat-image layout and code-range
rules are in its docstring). Its code ranges are then validated with the scrambler's
``analyze_image`` and cross-checked instruction by instruction against the toolchain's
``objdump -d``; a mismatch rejects the image. ``-nolibc`` images (projects with a
``[project.nolibc]`` table) additionally go through the scrambler's reference exporter,
whose ``ad-relocations/2`` sidecar (plus our ``corpus`` key) is written instead of the
ordinary one; an exporter error rejects the image.

A project's ``allow_undefined`` symbols are bound to address 0 with ``--defsym``, which GNU
ld lets override a real definition silently. The link therefore traces those symbols
(``ld -y``) and the image fails if any object linked into it (a project object or a loaded
archive member) defines one, globally or weakly.

Outputs:
  <out>/<image>.bin, <out>/<image>.ranges.json   ordinary lane (levels 0-4)
  <out>/<image>.ranges.json with randomize_ok    randomized lane (exporter sidecar)
  <work>/build/...                                objects, unstripped ELF, linker map, logs
  <work>/results/<image>.json                     per-image build record (sizes, code
                                                  bytes by origin, carve-outs, sha256,
                                                  sources, project function names)

The sidecar's ``corpus`` key carries group, project, program, tier, lane, related
(project plus program tags), program_related (the program entry's own tags),
isa, opt, profile, compiler, randomize_ok, provenance (tag, flags, compiler and link
toolchain version strings), sources ({object, path, sha256, role} per compiled
file; ``object`` matches ``regions[].object``), excluded_ranges and regions.
  corpus/SOURCES.md                               provenance summary from manifest + results
  corpus/images.sha256                            sha256 of every ok image's .bin, sorted
                                                  (cd corpus/images && sha256sum -c ../images.sha256)

SOURCES.md and images.sha256 are committed; images and build records are not. Both
are written next to each other (--sources-md picks the directory) and depend only on
the manifest and the build records, so --render-only reproduces them byte for byte.

Modules: common (paths, fixed settings), manifest, profiles, fetch, image (build one image),
jobs, render (SOURCES.md, images.sha256), cli.
"""

OVERVIEW = __doc__
