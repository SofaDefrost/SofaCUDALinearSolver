# SofaCUDALinearSolver

A SOFA plugin providing direct sparse linear solvers running on the GPU, based on CUDA.

Documentation: https://sofadefrost.github.io/SofaCUDALinearSolver/

## Components

| Component | Backend | Availability |
|---|---|---|
| `CUDASparseCholeskySolver` | cuSOLVER (part of the CUDA Toolkit) | always built |
| `CUDASparseCholeskySolverCUDSS` | [cuDSS](https://developer.nvidia.com/cudss) on GPU, cuSOLVER on CPU | built only if cuDSS is found at configuration time |

Both components are templated on the matrix type (`CompressedRowSparseMatrixd`, `CompressedRowSparseMatrixMat3x3d`, and their `float` counterparts) and expose two Data:

- `hardware`: `GPU` (default) or `CPU`
- `permutation`: fill-in reducing permutation (see [Fill-in reduction](#fill-in-reduction))

Example scenes are in [`example/`](example), e.g. `FEMBAR_CUDASparseCholeskySolver.scn` and `FEMBAR_CUDASparseCholeskySolverCUDSS.scn`.

## Dependencies

| Dependency | Required | Notes |
|---|---|---|
| SOFA (`Sofa.Core`, `Sofa.Component.LinearSolver.Iterative`) | yes | |
| CUDA Toolkit ≥ 12.0 | yes | provides `nvcc`, cudart, cuSPARSE, cuSOLVER |
| cuDSS | no | enables `CUDASparseCholeskySolverCUDSS`. Versions 0.7, 0.8 and 1.0 are supported |
| CMake ≥ 3.24 | yes | |

cuDSS is distributed separately from the CUDA Toolkit: download it from https://developer.nvidia.com/cudss-downloads.
A cuDSS installation contains **one build per CUDA major version** (e.g. `bin/12` and `bin/13`).
The build used must match the major version of the CUDA Toolkit the plugin is compiled with.

## Configuration (CMake)

Build the plugin as any SOFA plugin: see https://www.sofa-framework.org/community/doc/plugins/build-a-plugin-from-sources/.

### CUDA Toolkit

The CUDA Toolkit is located with CMake's `FindCUDAToolkit`.
If several toolkits are installed, or if it is not found, select one explicitly with `CUDAToolkit_ROOT`, or by pointing `CMAKE_CUDA_COMPILER` to the desired `nvcc`:

```bash
cmake -DCUDAToolkit_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" ..
# or
cmake -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc ..
```

The CUDA compiler is cached by CMake: changing the toolkit of an existing build directory requires a fresh configuration (`cmake --fresh ..` or a new build directory).

### cuDSS

cuDSS is optional. The configuration output tells whether it has been found:

```
-- SofaCUDALinearSolver: cuDSS 0.8.0 found (C:/Program Files/NVIDIA cuDSS/v0.8/lib/13/cmake/cudss), enabling CUDASparseCholeskySolverCUDSS.
```

or

```
-- SofaCUDALinearSolver: cuDSS not found, CUDASparseCholeskySolverCUDSS will not be compiled.
```

cuDSS installs its CMake package in a CUDA-versioned sub-directory, which is not part of the default `find_package` search layout.
[`SofaCUDALinearSolverFindCuDSS.cmake`](SofaCUDALinearSolverFindCuDSS.cmake) handles this and automatically selects the build matching the CUDA Toolkit in use. The following locations are searched:

| Installation | Location of the CMake package |
|---|---|
| Windows installer | `C:/Program Files/NVIDIA cuDSS/v<version>/lib/<cuda major>/cmake/cudss` (newest version first) |
| Linux `.deb` packages | `/usr/lib/<arch>/libcudss/<cuda major>/cmake/cudss` |
| Linux `.rpm` packages | `/usr/lib64/libcudss/<cuda major>/cmake/cudss` |
| Tarball archive | `<root>/lib/cmake/cudss` |

If cuDSS is not found, or to select a specific installation, use one of:

- `cudss_ROOT` (CMake variable or environment variable): root of the installation, e.g. `C:/Program Files/NVIDIA cuDSS/v0.7` or the extracted tarball
- `CUDSS_ROOT` or `CUDSS_DIR` (environment variables): same as above
- `cudss_DIR` (CMake variable): the directory containing `cudss-config.cmake` itself

The result is cached in `cudss_DIR`. To switch to another installation in an existing build directory, clear it:

```bash
cmake -U cudss_DIR -Dcudss_ROOT="C:/Program Files/NVIDIA cuDSS/v0.7" .
```

> [!NOTE]
> Use forward slashes in paths given to CMake, including on Windows.

## Runtime

The plugin is a shared library (`SofaCUDALinearSolver.dll` / `libSofaCUDALinearSolver.so`) linked to the CUDA libraries, and to cuDSS when it was enabled at configuration time.
These libraries are **not** copied next to the plugin: they must be found by the system loader when SOFA loads the plugin.

Required at runtime:

- an NVIDIA driver supporting the CUDA version used to build the plugin
- the CUDA libraries: `cudart`, `cusparse`, `cusolver` (and `cublas`, used by cuSOLVER and cuDSS)
- if the plugin was built with cuDSS: the cuDSS library
  - with the **same major version** as the one used at build time: `cudss64_0.dll` for cuDSS 0.x, `cudss64_1.dll` for cuDSS 1.x on Windows; `libcudss.so.0` / `libcudss.so.1` on Linux
  - from the build matching the **CUDA major version** used at build time

### Windows

The DLLs are searched in the directory of the plugin, then in the directories listed in `PATH`.

- The CUDA Toolkit installer adds its `bin` directory to `PATH` (`bin/x64` since CUDA 13).
- The cuDSS installer does **not** add its `bin` directory to `PATH`. Add the directory matching your CUDA major version yourself, e.g.:

  ```powershell
  # current session only
  $env:PATH = "C:\Program Files\NVIDIA cuDSS\v0.8\bin\13;$env:PATH"
  # persistent (user), takes effect in applications started afterwards
  [Environment]::SetEnvironmentVariable("PATH", "C:\Program Files\NVIDIA cuDSS\v0.8\bin\13;" + [Environment]::GetEnvironmentVariable("PATH", "User"), "User")
  ```

  Alternatively, copy `cudss64_*.dll` next to `SofaCUDALinearSolver.dll`.
  When running from an IDE, the IDE must be restarted after modifying `PATH` (or set `PATH` in the run/debug configuration).

#### "The specified module could not be found"

If cuDSS (or any CUDA library) cannot be found, loading the plugin fails with:

```
[ERROR] [PluginManager] Plugin loading failed (C:/.../bin/Release/SofaCUDALinearSolver.dll): The specified module could not be found.
```

This message is misleading: `SofaCUDALinearSolver.dll` **does** exist. It is one of **its dependencies** that could not be found, and Windows does not tell which one.
In practice, it is almost always the cuDSS DLL, since its directory is not added to `PATH` by its installer.

To identify the missing DLL:

- List the dependencies of the plugin, from a *Developer Command Prompt for Visual Studio*:

  ```
  dumpbin /dependents SofaCUDALinearSolver.dll
  ```

  then check that each CUDA/cuDSS DLL of the list is found in `PATH`, e.g. `where.exe cudss64_1.dll`.
- Or open the plugin in [Dependencies](https://github.com/lucasg/Dependencies), which highlights the missing DLLs directly.

Common causes:

- the cuDSS `bin/<cuda major>` directory is not in `PATH`, or `PATH` was modified after the application/IDE was started
- the cuDSS directory in `PATH` is from another cuDSS major version (`cudss64_0.dll` vs `cudss64_1.dll`) than the one used at build time (see `cudss_DIR` in `CMakeCache.txt`)
- the cuDSS directory in `PATH` is the build for another CUDA major version (`bin/12` vs `bin/13`): the cuDSS DLL is found, but not its own CUDA dependencies (e.g. `cublas64_12.dll`)

### Linux

The libraries are searched in the `RPATH` of the plugin, then in `LD_LIBRARY_PATH`, then in the system library cache (`ldconfig`).
In the build tree, CMake sets the `RPATH` of the plugin to the directories of the libraries it was linked to, so no action is usually required.
For an installed plugin, or if the libraries have moved, the error looks like:

```
[ERROR] [PluginManager] Plugin loading failed (.../libSofaCUDALinearSolver.so): libcudss.so.0: cannot open shared object file: No such file or directory
```

Unlike Windows, the missing library is named. Make it findable, e.g.:

```bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/libcudss/12:$LD_LIBRARY_PATH
```

`ldd libSofaCUDALinearSolver.so | grep "not found"` lists all the unresolved dependencies.

## Description

Parallelization of direct linear solver is a hard problem.
The use case is for large linear systems.
In SOFA, it means a high number of degrees of freedom.
Depending on your hardware, there is a threshold on the number of DoFs: below this threshold it is faster to use an efficient CPU-based solver, and above this threshold it is more interesting to go with a GPU-based solver.

The solvers provided in this plugin are based on the Cholesky factorization and have the following features, making them more efficient:

### Fill-in reduction

Fill-in is reduced using permutations. The following methods are available:
  - `None`: no permutation
  - `RCM`: symmetric Reverse Cuthill-McKee permutation
  - `AMD`: symmetric Approximate Minimum Degree algorithm based on quotient graph
  - `METIS`: nested dissection

With `CUDASparseCholeskySolverCUDSS` on GPU, the reordering is performed by cuDSS, which only distinguishes `AMD` from its default algorithm (METIS-based nested dissection), used for all the other values.

### Symbolic analysis

The matrix decomposition is divided in the symbolic analysis and the numerical factorization.
The symbolic analysis computes the shape of the decomposition factors.
It is entirely depending on the shape of the input matrix.
Meaning that if the input matrix does not change its shape, the symbolic analysis will be computed only once.
The symbolic analysis runs only if the input matrix changes.

### Data transfer

If the input matrix does not change its shape, it is only necessary to copy the non-zero values from the CPU to the GPU.

## To do

- In some cases, the solving part (2 triangular systems) is faster on the CPU than on the GPU, but the numerical factorization is faster on the GPU. An hybrid approach (GPU and CPU) would help reach better performances.
- cuSolver provides an API for refactorization based on the LU decomposition. See if it can be interesting.
- Make the solver asynchronous
