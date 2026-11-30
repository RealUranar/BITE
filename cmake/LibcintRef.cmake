# libcint as a TEST-ONLY reference (never linked into the shipped bite library).
# Provides the static target `cint_ref`, built like NoSpherA2 does:
#   PYPZPX=ON (p order y,z,x), WITH_RANGE_COULOMB=ON, no Fortran / cint2 interface / shared lib.
# The 4 sources that need MSVC/clang-cl fixes are rewritten into OUR build tree; the libcint tree
# itself is never modified.
include_guard(GLOBAL)

set(_lc_src "")
if(LIBCINT_SOURCE_DIR AND EXISTS "${LIBCINT_SOURCE_DIR}/CMakeLists.txt")
  set(_lc_src "${LIBCINT_SOURCE_DIR}")
else()
  # No checkout given: the libcint fork the reference tests were developed with (upstream 6.1.3 plus a cint.h
  # that compiles with clang-cl; upstream's `double complex` does not, found 2026-11-30)
  set(_lc_fetched "${CMAKE_BINARY_DIR}/_deps/libcint-src")
  if(NOT EXISTS "${_lc_fetched}/CMakeLists.txt")
    message(STATUS "bite: LIBCINT_SOURCE_DIR='${LIBCINT_SOURCE_DIR}' not found; downloading libcint for the reference tests")
    include(FetchContent)
    FetchContent_Populate(libcint_ref QUIET
      GIT_REPOSITORY https://github.com/RealUranar/libcint.git
      GIT_TAG bffd551aa47e1e17a53fe22994dcf623bf5347c7
      SOURCE_DIR "${_lc_fetched}"
      SUBBUILD_DIR "${CMAKE_BINARY_DIR}/_deps/libcint-subbuild")
  endif()
  if(EXISTS "${_lc_fetched}/CMakeLists.txt")
    set(_lc_src "${_lc_fetched}")
  endif()
endif()

if(NOT _lc_src)
  message(WARNING "bite: libcint sources unavailable -> no cint_ref target, ref tests are skipped")
  return()
endif()

# libcint is plain C: clang-cl compiles both, so reuse it unless the user chose one. Elsewhere CMake finds cc
# itself (clang++ / g++ as the C compiler fails CMake's compiler test; found on macOS 2026-11-30)
if(MSVC AND NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "C compiler (same as CXX)" FORCE)
endif()
enable_language(C)

set(WITH_FORTRAN OFF)
set(WITH_CINT2_INTERFACE OFF)
set(ENABLE_STATIC ON)
set(PYPZPX ON)
set(WITH_RANGE_COULOMB ON)
set(WITH_PYTHON_BINDINGS OFF)
set(BUILD_SHARED_LIBS OFF)
set(ENABLE_EXAMPLE OFF)
set(ENABLE_TEST OFF)

add_subdirectory("${_lc_src}" "${CMAKE_BINARY_DIR}/_deps/libcint" EXCLUDE_FROM_ALL)
if(NOT TARGET cint)
  message(FATAL_ERROR "libcint did not define target 'cint'")
endif()

if(MSVC)
  # clang-cl defines _MSC_VER but provides C99 _Complex; fix ivdep + complex builtins (as NoSpherA2)
  set(_lc_ivdep
    "#if defined(_MSC_VER) && !defined(__clang__)\n#pragma loop(ivdep)\n#elif defined(__GNUC__) || defined(__clang__)\n#pragma GCC ivdep\n#endif")
  get_target_property(_lc_sources cint SOURCES)
  foreach(_f IN ITEMS src/cart2sph.c src/g1e_grids.c src/fblas.c src/breit.c)
    set(_in "${_lc_src}/${_f}")
    set(_out "${CMAKE_BINARY_DIR}/patched/libcint/${_f}")
    file(READ "${_in}" _txt)
    string(REPLACE "#pragma GCC ivdep" "${_lc_ivdep}" _txt "${_txt}")
    string(REPLACE "#ifdef _MSC_VER" "#if defined(_MSC_VER) && !defined(__clang__)" _txt "${_txt}")
    string(REPLACE "#include <complex.h>"
      "#include <complex.h>\n#if defined(_MSC_VER) && defined(__clang__)\n#define creal __builtin_creal\n#define cimag __builtin_cimag\n#define conj __builtin_conj\n#endif"
      _txt "${_txt}")
    set(_old "")
    if(EXISTS "${_out}")
      file(READ "${_out}" _old)
    endif()
    if(NOT _old STREQUAL _txt)   # write only on change: avoids recompiling after each configure
      file(WRITE "${_out}" "${_txt}")
    endif()
    list(REMOVE_ITEM _lc_sources "${_f}")
    list(APPEND _lc_sources "${_out}")
  endforeach()
  set_target_properties(cint PROPERTIES SOURCES "${_lc_sources}")
  # "-lm" (from libcint's CMakeLists) is meaningless for lld-link
  get_target_property(_lc_libs cint LINK_LIBRARIES)
  if(_lc_libs)
    list(REMOVE_ITEM _lc_libs "-lm")
    set_target_properties(cint PROPERTIES LINK_LIBRARIES "${_lc_libs}")
  endif()
endif()

# silence warnings, keep it optimised even in Debug (reference must be fast and is not under test)
target_compile_options(cint PRIVATE -w)
if(MSVC)
  target_compile_options(cint PRIVATE $<$<CONFIG:Debug>:/O2>)
else()
  # no fused multiply-add in the reference: on arm64 (FMA is baseline) clang contracts by default, and libcint's
  # one-electron digit loss then grows past the test bounds (multipole order 2, la = 1, lb = 4: 2.0e-10 of S
  # on an Apple M2 against a bound of 1e-10; found 2026-11-30)
  target_compile_options(cint PRIVATE -ffp-contract=off)
endif()
# public headers of the source tree (cint_funcs.h); generated cint.h is in the build tree
target_include_directories(cint PUBLIC "$<BUILD_INTERFACE:${_lc_src}/include>")

add_library(cint_ref INTERFACE)
target_link_libraries(cint_ref INTERFACE cint)
set(BITE_LIBCINT_GENERATED_INCLUDE "${CMAKE_BINARY_DIR}/_deps/libcint/include" CACHE INTERNAL "")

# ---- guard: libcint symbols must never end up in the shipped library ------------------------
if(BITE_BUILD_TESTS)
  get_filename_component(_llvm_root "${CMAKE_CXX_COMPILER}/../.." ABSOLUTE)
  find_program(BITE_LLVM_NM llvm-nm HINTS "${_llvm_root}/bin" "${PROJECT_SOURCE_DIR}/.mambaenv/llvm/Library/bin")
  if(NOT BITE_LLVM_NM AND APPLE)
    find_program(BITE_LLVM_NM nm)   # Xcode's nm is llvm-nm; its llvm-nm is not on the PATH
  endif()
  if(BITE_LLVM_NM)
    enable_testing()
    add_test(NAME ref.no_cint_symbols
      COMMAND ${CMAKE_COMMAND}
        "-DNM=${BITE_LLVM_NM}" "-DLIB=$<TARGET_LINKER_FILE:bite>"  # static archive, or the import library of a shared build
        -P "${CMAKE_CURRENT_LIST_DIR}/CheckNoCintSymbols.cmake")
    set_tests_properties(ref.no_cint_symbols PROPERTIES LABELS ref)
  else()
    message(WARNING "llvm-nm not found: ref.no_cint_symbols not registered")
  endif()
endif()
