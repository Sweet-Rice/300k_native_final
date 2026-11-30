#!/bin/bash
# The two C++ extensions: the scrambler (datagen) and the eval scorer (training).
source "$(dirname "$0")/../lib.sh"
set -euo pipefail
(cd "$AD_REPO/datagen" && "$AD_PYTHON" setup.py build_ext --inplace)
(cd "$AD_REPO/training" && "$AD_PYTHON" setup.py build_ext --inplace)
"$AD_PYTHON" -c "import datagen.scrambler._native, vit._native_metrics; print('native ok')"
