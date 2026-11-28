# Shared locations for the shell scripts in this repo; source it, do not run it.
# Everything outside the repo is configurable through the environment; the defaults are the
# layout on the training machine. Inputs and outputs live in the repo:
#   corpus/         manifest, profiles, hold-out lists, records, downloaded sources; corpus/make_combined.sh
#   build_corpus/   compiled corpus images (build_corpus/images) and build trees
#   datagen/        dataset builder code and recipes
#   build_datagen/  built datasets, their label caches (cache/) and build logs (logs/)
#   AD_REPO        this repository (derived from this file's location)
#   AD_ROOT        directory holding .venv-train/                     (default: the repo's parent)
#   AD_CORPUS_SRC  corpus sources and hold-out lists                  (default: $AD_REPO/corpus)
#   AD_CORPUS      flat image corpus the dataset builder reads        (default: $AD_REPO/build_corpus/images)
#   AD_DATA        built datasets                                     (default: $AD_REPO/build_datagen)
#   AD_PYTHON      interpreter with torch, numpy, pyghidra            (default: $AD_ROOT/.venv-train/bin/python)
#   AD_CACHE_ROOT  Stage B label caches, <name>/train                 (default: $AD_DATA/cache)
AD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AD_ROOT=${AD_ROOT:-$(dirname "$AD_REPO")}
AD_CORPUS_SRC=${AD_CORPUS_SRC:-$AD_REPO/corpus}
AD_CORPUS=${AD_CORPUS:-$AD_REPO/build_corpus/images}
AD_DATA=${AD_DATA:-$AD_REPO/build_datagen}
AD_PYTHON=${AD_PYTHON:-$AD_ROOT/.venv-train/bin/python}
AD_CACHE_ROOT=${AD_CACHE_ROOT:-$AD_DATA/cache}
# Both packages from source (no install needed): vit (training) and datagen.
export PYTHONPATH=$AD_REPO/training/src:$AD_REPO/datagen/src${PYTHONPATH:+:$PYTHONPATH}
