import platform
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "win32":
    cflags, lflags = ["/O2", "/arch:AVX2"], []
else:
    cflags, lflags = ["-O3", "-pthread"], ["-pthread"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        cflags.append("-march=native")

setup(
    name="vectorforge",
    version="1.0.0",
    packages=["vectorforge"],
    ext_modules=[Pybind11Extension("vectorforge._core", ["src/bindings.cpp"], include_dirs=["include"],
                                   cxx_std=17, extra_compile_args=cflags, extra_link_args=lflags)],
    cmdclass={"build_ext": build_ext},
    install_requires=["numpy"],
    python_requires=">=3.9",
)
