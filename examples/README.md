# BITE examples

Each folder is a small stand-alone CMake project that uses an **installed** BITE through
`find_package(bite)`. The test suite builds and runs the C and C++ ones against a fresh installation
(ctest entry `install.consumer`), so they stay in step with the library.

| example | language | shows |
|---|---|---|
| [`cpp_overlap`](cpp_overlap/main.cpp) | C++ | basis from a Gaussian94 file, overlap and kinetic matrices, build information |
| [`df_fit`](df_fit/main.cpp) | C++ | density fitting with and without charge conservation, fit error, RI-J against the exact J |
| [`gradient`](gradient/main.cpp) | C++ | nuclear-attraction and overlap gradients checked against finite differences |
| [`c_api`](c_api/main.c) | C | the C ABI: basis from a file, overlap and kinetic matrices, status codes and `bite_last_error()` |
| [`c_df`](c_df/main.c) | C | density fitting, RI-J and `bite_build_jk` through the C ABI |
| [`fortran_overlap`](fortran_overlap/) | Fortran | `iso_c_binding` access to the C ABI. Runs in `install.consumer` when the C++ compiler is GCC or Intel and CMake finds a Fortran compiler. |
| [`python_ctypes`](python_ctypes/README.md) | Python | `ctypes` against the shared library, no numpy |

## Building one

First build and install BITE ([README](../README.md#building)), for example to `C:\opt\bite` or `$HOME/opt/bite`.
Then, from the BITE source directory:

**Linux, macOS**

```bash
cmake -S examples/cpp_overlap -B build/ex/cpp_overlap -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$HOME/opt/bite
cmake --build build/ex/cpp_overlap
build/ex/cpp_overlap/cpp_overlap data/basis/def2-svp.gbs
```

Use the compiler BITE was built with (`-DCMAKE_CXX_COMPILER=...`); with Homebrew `libomp` add
`-DOpenMP_ROOT=$(brew --prefix libomp)`.

**Windows** (x64 Native Tools Command Prompt for VS, with the bootstrap toolchain on `PATH`):

```bat
set PATH=%CD%\.mambaenv\llvm\Library\bin;%CD%\.mambaenv\env\Library\bin;%PATH%
cmake -S examples\cpp_overlap -B build\ex\cpp_overlap -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_C_COMPILER=clang-cl -DCMAKE_PREFIX_PATH=C:\opt\bite
cmake --build build\ex\cpp_overlap
build\ex\cpp_overlap\cpp_overlap.exe data\basis\def2-svp.gbs
```

The build copies `libiomp5md.dll` next to the executable. For the other examples replace `cpp_overlap` by the
folder name. `cpp_overlap`, `c_api` and `fortran_overlap` take the path of `def2-svp.gbs`. The C/C++ density
fitting and gradient examples take the folder `data/basis`
(both default to paths relative to the BITE source directory).

## What they print

All use water (O at (0, 0, 0.1173) Å, H at (0, ±0.7572, −0.4692) Å) in def2-SVP, spherical functions.

Printed on Windows (clang-cl, Intel OpenMP, MKL). The build line depends on your configuration. Other
compilers or `BITE_ARCH` settings can change the last printed digits, above all of small differences such as
`max |analytic - finite difference|`.

`cpp_overlap`, `c_api` and `fortran_overlap` print the same traces. The C++ and C examples also print the
library configuration.

    bite 0.1.0 (openmp=IOMP blas=MKL arch=x86-64-v3)
    nbf = 24
    trace(S) = 24.0000000000
    trace(T) = 81.3286519308

`df_fit` (core-Hamiltonian density with 5 doubly occupied orbitals, def2-universal-jkfit), shortened:

    naux = 113
    electrons Tr(DS) = 10.0000000000
    (rho|rho) = 138.3000939219
    [plain] electrons in fit = 10.0007395326
    [plain] fit error (rho-rho_fit|rho-rho_fit) = 2.064193e-04
    [constrained] electrons in fit = 10.0000000000
    [constrained] fit error (rho-rho_fit|rho-rho_fit) = 2.065163e-04
    trace(J direct) = 187.0386834381
    trace(J RI) = 187.0388535428
    max |J RI - J direct| = 9.026324e-05

`gradient` (frozen density, `E = Tr(D V) - Tr(W S)`, central differences with step 1e-4 bohr), shortened:

    E = -100.0211269066
    atom axis       analytic       finite-diff
       0    z     2.70194434     2.70194434
       1    y     1.73250628     1.73250628
       1    z    -1.35097217    -1.35097217
    max |analytic - finite difference| = 7.128021e-09
    gradient norm = 4.1175126987

`c_df` (a diagonal model density with 6 electrons, not an SCF density):

    electrons Tr(DS) = 6.0000000000
    electrons in fit = 6.0000000000
    fit error (rho-rho_fit|rho-rho_fit) = 1.611381e-04
    trace(J direct) = 105.3988540661
    trace(J RI) = 105.4009836908
    max |J RI - J direct| = 4.177236e-04

`python_ctypes`: see its [README](python_ctypes/README.md). What each program does, line by line, is in the
comments at the top of its source file; the [guide](../docs/guide.md) explains the calls.
