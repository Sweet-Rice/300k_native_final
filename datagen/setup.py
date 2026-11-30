"""Optional C++ scrambler core (datagen.scrambler._native); metadata is in pyproject.toml.
Without a C++17 compiler the build warns and the pure-Python scrambler is used.
In place: python setup.py build_ext --inplace"""
from setuptools import Extension, setup

N = "src/datagen/scrambler/native/"
PARTS = ["module", "isa", "scrambled", "image", "json_writer", "ordinary", "corpus_native", "randomized"]
setup(ext_modules=[Extension(
    "datagen.scrambler._native", sources=[f"{N}{p}.cpp" for p in PARTS],
    depends=[f"{N}{p}.hpp" for p in ["common"] + PARTS[1:]], language="c++",
    extra_compile_args=["-std=c++17", "-O2", "-Wall", "-Wextra"], optional=True)])
