# Shared locations for the shell scripts in this repo; source it, do not run it.
# Everything outside the repo is configurable through the environment; the defaults are the
# layout on the training machine (the repo checked out next to data/, corpus3/ and .venv-train/).
#   AD_REPO        this repository (derived from this file's location)
#   AD_ROOT        directory holding data/, corpus3/, .venv-train/  (default: the repo's parent)
#   AD_DATA        built datasets                                     (default: $AD_ROOT/data)
#   AD_CORPUS      combined image corpus with heldout_projects.txt    (default: $AD_ROOT/corpus3)
#   AD_PYTHON      interpreter with torch, numpy, pyghidra            (default: $AD_ROOT/.venv-train/bin/python)
#   AD_CACHE_ROOT  existing Stage B label caches, <name>/train        (default: $AD_ROOT/vit-encoder/runs/cache)
AD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AD_ROOT=${AD_ROOT:-$(dirname "$AD_REPO")}
AD_DATA=${AD_DATA:-$AD_ROOT/data}
AD_CORPUS=${AD_CORPUS:-$AD_ROOT/corpus3}
AD_PYTHON=${AD_PYTHON:-$AD_ROOT/.venv-train/bin/python}
AD_CACHE_ROOT=${AD_CACHE_ROOT:-$AD_ROOT/vit-encoder/runs/cache}
# Both packages from source (no install needed): vit (training) and datagen.
export PYTHONPATH=$AD_REPO/training/src:$AD_REPO/datagen/src${PYTHONPATH:+:$PYTHONPATH}
