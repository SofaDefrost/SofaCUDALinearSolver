# Locate the optional cuDSS library (NVIDIA CUDA Direct Sparse Solver).
#
# Meant to be include()d (not called as a function) after CUDAToolkit has been found, so that
# the variables set by sofa_find_package (cudss_FOUND, <PROJECT>_HAVE_CUDSS) reach the caller.
# On success, the imported target 'cudss' is available.
#
# cuDSS ships one build per CUDA major version and installs its CMake config in a
# CUDA-versioned sub-directory that is not part of the default find_package layout:
#   - Windows installer:   C:/Program Files/NVIDIA cuDSS/v<ver>/lib/<cuda>/cmake/cudss
#   - Linux deb packages:  /usr/lib/<arch>/libcudss/<cuda>/cmake/cudss
#   - Linux rpm packages:  /usr/lib64/libcudss/<cuda>/cmake/cudss
#   - tarball archives:    <root>/lib/cmake/cudss (standard layout)
# The suffixes below are tried under every search prefix (system prefixes, CMAKE_PREFIX_PATH,
# cudss_ROOT and the hints), selecting the build matching the CUDA toolkit in use.
# A specific installation can be selected with cudss_ROOT (CMake or environment variable),
# CUDSS_ROOT / CUDSS_DIR (environment variables), or cudss_DIR pointing to the config directory.
# As for any package, the result is cached in cudss_DIR: clear it to switch installation, e.g.
#   cmake -U cudss_DIR -Dcudss_ROOT="C:/Program Files/NVIDIA cuDSS/v0.7" .
#
# Note: paths passed to sofa_find_package must use forward slashes, since backslashes
# are interpreted as escape sequences when the macro re-parses its arguments.

if(NOT DEFINED CUDAToolkit_VERSION_MAJOR)
    message(FATAL_ERROR "SofaCUDALinearSolverFindCuDSS.cmake must be included after finding CUDAToolkit.")
endif()

set(_cudss_path_suffixes
    lib/${CUDAToolkit_VERSION_MAJOR}/cmake/cudss
    lib64/libcudss/${CUDAToolkit_VERSION_MAJOR}/cmake/cudss
    lib/libcudss/${CUDAToolkit_VERSION_MAJOR}/cmake/cudss
)
if(CMAKE_LIBRARY_ARCHITECTURE)
    list(APPEND _cudss_path_suffixes lib/${CMAKE_LIBRARY_ARCHITECTURE}/libcudss/${CUDAToolkit_VERSION_MAJOR}/cmake/cudss)
endif()

set(_cudss_hints)
foreach(_cudss_root IN ITEMS "$ENV{CUDSS_ROOT}" "$ENV{CUDSS_DIR}")
    if(_cudss_root)
        file(TO_CMAKE_PATH "${_cudss_root}" _cudss_root)
        list(APPEND _cudss_hints "${_cudss_root}")
    endif()
endforeach()
if(WIN32)
    # The Windows installer does not use a standard prefix: one sub-directory per cuDSS version, newest first
    file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _cudss_program_files)
    file(GLOB _cudss_versioned_dirs LIST_DIRECTORIES true "${_cudss_program_files}/NVIDIA cuDSS/v*")
    list(SORT _cudss_versioned_dirs COMPARE NATURAL ORDER DESCENDING)
    list(APPEND _cudss_hints ${_cudss_versioned_dirs})
endif()

# cudss-config.cmake recomputes these from its own location, but reuses cached values from a
# previously selected installation if present: clear them so they always match cudss_DIR.
unset(cudss_INCLUDE_DIR CACHE)
unset(cudss_LIBRARY_DIR CACHE)
unset(cudss_BINARY_DIR CACHE)

if(_cudss_hints)
    sofa_find_package(cudss QUIET HINTS ${_cudss_hints} PATH_SUFFIXES ${_cudss_path_suffixes})
else()
    sofa_find_package(cudss QUIET PATH_SUFFIXES ${_cudss_path_suffixes})
endif()

if(cudss_FOUND)
    message(STATUS "${PROJECT_NAME}: cuDSS ${cudss_VERSION} found (${cudss_DIR}), enabling CUDASparseCholeskySolverCUDSS.")
else()
    message(STATUS "${PROJECT_NAME}: cuDSS not found, CUDASparseCholeskySolverCUDSS will not be compiled.")
endif()

unset(_cudss_path_suffixes)
unset(_cudss_hints)
unset(_cudss_root)
unset(_cudss_program_files)
unset(_cudss_versioned_dirs)
