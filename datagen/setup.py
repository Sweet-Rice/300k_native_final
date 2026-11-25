"""Build hook for the optional C++ scrambler core (harness.scrambler._native).

Package metadata lives in pyproject.toml. The extension is optional: without a C++17
compiler the build prints a warning and the scrambler runs on its pure-Python
implementation. Build it in place with:

    python setup.py build_ext --inplace
"""
from setuptools import Extension, setup

NATIVE = "src/harness/scrambler/native"

setup(
    ext_modules=[
        Extension(
            "harness.scrambler._native",
            sources=[
                f"{NATIVE}/module.cpp",
                f"{NATIVE}/isa.cpp",
                f"{NATIVE}/scrambled.cpp",
                f"{NATIVE}/image.cpp",
                f"{NATIVE}/records.cpp",
                f"{NATIVE}/json_writer.cpp",
                f"{NATIVE}/ordinary.cpp",
                f"{NATIVE}/corpus_native.cpp",  # corpus port
                f"{NATIVE}/randomized.cpp",  # randomized port
            ],
            depends=[
                f"{NATIVE}/common.hpp",
                f"{NATIVE}/isa.hpp",
                f"{NATIVE}/scrambled.hpp",
                f"{NATIVE}/image.hpp",
                f"{NATIVE}/records.hpp",
                f"{NATIVE}/json_writer.hpp",
                f"{NATIVE}/ordinary.hpp",
                f"{NATIVE}/corpus_native.hpp",  # corpus port
                f"{NATIVE}/randomized.hpp",  # randomized port
            ],
            language="c++",
            extra_compile_args=["-std=c++17", "-O2", "-Wall", "-Wextra"],
            optional=True,
        )
    ],
)
