import os
from pathlib import Path

import pytest
import torch

torch.set_num_threads(2)
MAIN = Path(os.environ.get("AD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("AD_DATA", MAIN / "build_datagen"))


def need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path} not present")
    return path
