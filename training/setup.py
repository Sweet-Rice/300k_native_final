"""Builds the C++ metrics core (vit._native_metrics) that Stage B eval needs:
python setup.py build_ext --inplace. Package metadata lives in pyproject.toml."""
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
        )
    ],
)
