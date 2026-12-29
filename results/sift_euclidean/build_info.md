# Extension build

The Euclidean run used the Windows extension rebuilt with
`python setup.py build_ext --inplace --force`.

- Compiler toolset: MSVC 14.52.37025, x64
- Flags from the build log include `/std:c++17`, `/O2` and `/arch:AVX2`.
- The extension SHA-256 is recorded in [metadata.json](metadata.json).
