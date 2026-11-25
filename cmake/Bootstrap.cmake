# cmake -P cmake/Bootstrap.cmake
# Creates the project-local micromamba toolchain (Windows x64 for now):
#   .mambaenv/llvm : clang/clang-cl, lld, llvm-tools, compiler-rt   (environment-llvm-win.yaml)
#   .mambaenv/env  : mkl-devel, mkl-static, intel-openmp, ninja      (environment.yaml)
cmake_minimum_required(VERSION 3.25)
get_filename_component(SRC "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(MM_DIR "${SRC}/.mambaenv")
set(MM_ROOT "${MM_DIR}/root")
set(MM_BOOT "${MM_DIR}/bootstrap")
file(MAKE_DIRECTORY "${MM_ROOT}" "${MM_BOOT}")

cmake_host_system_information(RESULT _plat QUERY OS_PLATFORM)
string(TOLOWER "${_plat}" _plat)
if(CMAKE_HOST_WIN32)
  set(_mm_plat win-64)
  if(_plat MATCHES "arm64|aarch64")
    set(_mm_plat win-arm64)
  endif()
  set(MM_EXE "${MM_BOOT}/Library/bin/micromamba.exe")
elseif(CMAKE_HOST_APPLE)
  set(_mm_plat osx-64)
  if(_plat MATCHES "arm64|aarch64")
    set(_mm_plat osx-arm64)
  endif()
  set(MM_EXE "${MM_BOOT}/bin/micromamba")
else()
  set(_mm_plat linux-64)
  if(_plat MATCHES "arm64|aarch64")
    set(_mm_plat linux-aarch64)
  endif()
  set(MM_EXE "${MM_BOOT}/bin/micromamba")
endif()

if(NOT EXISTS "${MM_EXE}")
  message(STATUS "Downloading micromamba (${_mm_plat})")
  file(DOWNLOAD "https://micro.mamba.pm/api/micromamba/${_mm_plat}/latest"
       "${MM_BOOT}/micromamba.tar.bz2" STATUS _st SHOW_PROGRESS)
  list(GET _st 0 _rc)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "micromamba download failed: ${_st}")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xjf micromamba.tar.bz2
                  WORKING_DIRECTORY "${MM_BOOT}" COMMAND_ERROR_IS_FATAL ANY)
  file(REMOVE "${MM_BOOT}/micromamba.tar.bz2")
endif()

# Install (idempotent: micromamba re-solves and is a no-op when satisfied).
function(gtoint_mamba_env PREFIX FILE)
  message(STATUS "Populating ${PREFIX} from ${FILE}")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "MAMBA_ROOT_PREFIX=${MM_ROOT}"
      "${MM_EXE}" create --yes --prefix "${PREFIX}" --file "${SRC}/${FILE}"
    COMMAND_ERROR_IS_FATAL ANY)
endfunction()

if(NOT EXISTS "${MM_DIR}/env/conda-meta/history")
  gtoint_mamba_env("${MM_DIR}/env" environment.yaml)
endif()
if(CMAKE_HOST_WIN32 AND NOT EXISTS "${MM_DIR}/llvm/conda-meta/history")
  gtoint_mamba_env("${MM_DIR}/llvm" environment-llvm-win.yaml)
elseif(NOT CMAKE_HOST_WIN32 AND NOT EXISTS "${MM_DIR}/llvm/conda-meta/history")
  message(STATUS "Non-Windows: install clang yourself or adapt environment-llvm-win.yaml (placeholder)")
endif()
message(STATUS "Bootstrap complete: ${MM_DIR}")
