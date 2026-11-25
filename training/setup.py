"""Build hook for the optional C++ metrics core (vit._native_metrics).

Package metadata lives in pyproject.toml. The extension is optional: without a C++17 compiler
the build prints a warning and vit.metrics runs on its numpy implementation. Build it in
place with:

    python setup.py build_ext --inplace
"""
from setuptools import Extension, setup

NATIVE = "src/vit/native"

setup(
    package_dir={"": "src"},
    ext_modules=[
        Extension(
            "vit._native_metrics",
            sources=[f"{NATIVE}/metrics_native.cpp"],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-Wall", "-Wextra"],
            optional=True,
        )
    ],
)
