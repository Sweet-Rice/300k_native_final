# Builder scripts (not copied)

The two scripts that built and scrambled the corpus were byte-identical copies of the repository's
own, so they are referenced instead of copied. Both are in commit 26bb120 ("300k_native_final:
initial snapshot"):

| Script | Path in 26bb120 | md5 |
|---|---|---|
| Corpus builder | `corpus-provenance/tools/build_corpus.py` (= `datagen/scripts/build_corpus.py`) | `64da19397f752ef55f4b193394364a7f` |
| Scrambler driver | `corpus-provenance/tools/scramble_corpus.py` (= `datagen/scripts/scramble_corpus.py`) | `3a11094fa940c042354f24b55c3a244b` |

Recover them with `git show 26bb120:corpus-provenance/tools/build_corpus.py > build_corpus.py`.
To rebuild a part today, run the live builder from the repository root, e.g.
`datagen/scripts/build_corpus.py --manifest corpus-provenance/base/sources.toml --profiles-file
corpus-provenance/base/profiles.toml --out ... --work ...`; it differs from the 26bb120 copy only in
where it finds the sidecar exporter (`datagen/scripts/export_sidecar.py`).
