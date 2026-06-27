"""
client/setup.py — Build the Cython-compiled DAEG core binary.

Build commands:
    # Compile in-place (development):
    python setup.py build_ext --inplace

    # Build distributable wheel (Premium distribution):
    pip wheel . --no-deps -w dist/
    # Produces: daeg_core_compiled-1.0.0-cpXXX-linux_x86_64.whl

The wheel is platform-specific. Build separately for:
    Linux x86_64   (most server/cloud environments)
    Windows AMD64  (enterprise Windows workstations)
    macOS arm64    (Apple Silicon)

CI/CD: use cibuildwheel to build all three in one pipeline.
"""

from setuptools import setup, Extension
import numpy as np

try:
    from Cython.Build import cythonize
    USE_CYTHON = True
except ImportError:
    USE_CYTHON = False

ext = ".pyx" if USE_CYTHON else ".c"

extensions = [
    Extension(
        name="daeg_core_compiled",
        sources=[f"daeg_core_compiled{ext}"],
        include_dirs=[np.get_include()],
        extra_compile_args=[
            "-O3",           # maximum optimisation
            "-ffast-math",   # float fast-math (safe for our use case)
            "-march=native", # tune for build host CPU
        ],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
]

if USE_CYTHON:
    extensions = cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck":    False,
            "wraparound":     False,
            "cdivision":      True,
            "nonecheck":      False,
        },
        annotate=False,   # set True during development to inspect C output
    )

setup(
    name="daeg-core-compiled",
    version="1.0.0",
    description="DAEG PURE compiled core engine (Premium binary)",
    ext_modules=extensions,
    install_requires=["numpy>=1.24"],
    python_requires=">=3.10",
    zip_safe=False,
)
