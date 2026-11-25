# harness.corpus and harness.scrambler are shared with the dataset builder: they live once, in
# datagen/src/harness, and are found through this package path.
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[3] / "datagen" / "src" / "harness"))
