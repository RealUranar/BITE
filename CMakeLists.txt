cmake_minimum_required(VERSION 3.25)
project(bite VERSION 0.1.0 LANGUAGES CXX DESCRIPTION "Gaussian molecular integrals")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(Options)

# ---- library -------------------------------------------------------------
set(_bite_src_dirs core math md integrals drivers capi)
set(BITE_SOURCES "")
foreach(_d IN LISTS _bite_src_dirs)
  file(GLOB _s CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${_d}/*.cpp")
  list(APPEND BITE_SOURCES ${_s})
endforeach()

configure_file(include/bite/config.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/generated/bite/config.hpp" @ONLY)

if(BITE_BUILD_SHARED)
  add_library(bite SHARED ${BITE_SOURCES})
  # The C ABI is marked with BITE_API (include/bite/bite.h). The C++ API is exported too: on Windows
  # through WINDOWS_EXPORT_ALL_SYMBOLS, elsewhere because symbols have default visibility.
  target_compile_definitions(bite PRIVATE BITE_BUILDING_SHARED PUBLIC BITE_SHARED)
  set_target_properties(bite PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON CXX_VISIBILITY_PRESET default
    VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
  # executables, DLLs and the import library of the build tree in one place: the tests find bite.dll
  if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endif()
else()
  add_library(bite STATIC ${BITE_SOURCES})
endif()
add_library(bite::bite ALIAS bite)
target_include_directories(bite
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(bite PUBLIC cxx_std_20)
if(BITE_HAVE_OPENBLAS)
  target_include_directories(bite PRIVATE "${BITE_LAPACKE_INCLUDE_DIR}")
endif()
bite_apply_options(bite)

# ---- optional libcint reference (another task provides this file) --------
if(BITE_WITH_LIBCINT_REF AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
endif()

# ---- tests ---------------------------------------------------------------
if(BITE_BUILD_TESTS)
  enable_testing()
  add_library(bite_test_common INTERFACE)
  # tests may include internal headers ("math/boys.hpp") and shared test helpers ("tests/...")
  target_include_directories(bite_test_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}/reference")
  target_compile_definitions(bite_test_common INTERFACE
    BITE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT BITE_CLANG_CL)
    # doctest.h includes <ciso646>, which libstdc++ 15 answers with a #warning in every test file; clang shows
    # #warning even from system headers, so -isystem does not help
    target_compile_options(bite_test_common INTERFACE "-Wno-#warnings")
  endif()

  function(bite_add_test_exe kind)
    file(GLOB _t CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${kind}/*.cpp")
    set(_name bite_tests_${kind})
    add_executable(${_name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/main.cpp" ${_t})
    target_link_libraries(${_name} PRIVATE bite::bite bite_test_common ${ARGN})
    bite_apply_options(${_name})
    if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
      # the app directory wins the DLL search: guarantees libiomp5md from the env, never another runtime
      add_custom_command(TARGET ${_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:${_name}>")
    endif()
    if(WIN32 AND CMAKE_CXX_FLAGS MATCHES "fsanitize=address")
      # VS puts its own (different) ASan DLL on PATH; use the one matching clang
      get_filename_component(_llvm_root "${CMAKE_CXX_COMPILER}/../../.." ABSOLUTE)
      file(GLOB _asan_dll "${_llvm_root}/lib/clang/*/lib/windows/clang_rt.asan_dynamic-x86_64.dll")
      if(_asan_dll)
        add_custom_command(TARGET ${_name} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_asan_dll} "$<TARGET_FILE_DIR:${_name}>")
      endif()
    endif()
    # one ctest entry per test source file: "<kind>.<file stem>", e.g. unit.test_boys
    if(_t)
      foreach(_f IN LISTS _t)
        get_filename_component(_stem "${_f}" NAME_WE)
        get_filename_component(_fname "${_f}" NAME)
        add_test(NAME ${kind}.${_stem} COMMAND ${_name} "--source-file=*${_fname}")
        set_tests_properties(${kind}.${_stem} PROPERTIES LABELS ${kind})
      endforeach()
    else()
      add_test(NAME ${kind}.empty COMMAND ${_name})
      set_tests_properties(${kind}.empty PROPERTIES LABELS ${kind})
    endif()
  endfunction()

  bite_add_test_exe(unit)
  bite_add_test_exe(properties)
  bite_add_test_exe(golden)
  # allocation-failure tests: replace the global operator new, hence their own executable
  bite_add_test_exe(alloc)
  if(BITE_WITH_LIBCINT_REF AND TARGET cint_ref)
    bite_add_test_exe(ref cint_ref)
    # arbiter for disagreements with libcint: the frozen prototype kernels of the stress tool (tests/ref/oracle_arbiter.hpp)
    file(GLOB _oracle CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/oracle/*.cpp")
    target_sources(bite_tests_ref PRIVATE ${_oracle})
    target_include_directories(bite_tests_ref PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress")
    # shared libcint adapter / comparison helpers live in reference/*.cpp
    file(GLOB _refsrc CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/*.cpp")
    if(_refsrc)
      target_sources(bite_tests_ref PRIVATE ${_refsrc})
    endif()
    # golden-data generator (not part of the library, not built by default: target bite_refgen)
    file(GLOB _refgen CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/refgen/*.cpp")
    if(_refgen)
      add_executable(bite_refgen EXCLUDE_FROM_ALL ${_refgen}
        "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(bite_refgen PRIVATE bite::bite bite_test_common cint_ref)
      bite_apply_options(bite_refgen)
      if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
        add_custom_command(TARGET bite_refgen POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:bite_refgen>")
      endif()
    endif()
  endif()

  # differential stress tool (tests/stress, docs/verification.md); only the short smoke run is a ctest entry
  file(GLOB _stress CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/*.cpp"
                                      "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/oracle/*.cpp")
  if(_stress)
    add_executable(bite_stress ${_stress})
    target_include_directories(bite_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress")
    target_link_libraries(bite_stress PRIVATE bite::bite bite_test_common)
    if(BITE_WITH_LIBCINT_REF AND TARGET cint_ref)
      target_sources(bite_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(bite_stress PRIVATE cint_ref)
      target_compile_definitions(bite_stress PRIVATE BITE_STRESS_LIBCINT=1)
    endif()
    bite_apply_options(bite_stress)
    if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
      add_custom_command(TARGET bite_stress POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:bite_stress>")
    endif()
    add_test(NAME stress.smoke COMMAND bite_stress --smoke --seed 1 --count 60 --maxl 4)
    set_tests_properties(stress.smoke PROPERTIES LABELS stress TIMEOUT 60)
  endif()
endif()

# ---- bench / tools / reference: only when they carry a CMakeLists.txt ------
if(BITE_BUILD_BENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
  add_subdirectory(bench)
endif()
foreach(_d tools reference)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_d}/CMakeLists.txt")
    add_subdirectory(${_d})
  endif()
endforeach()

# ---- install / package config -------------------------------------------
install(TARGETS bite bite_openmp bite_blas EXPORT biteTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/bite DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/bite/config.hpp"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/bite)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/licenses/bite)
install(EXPORT biteTargets NAMESPACE bite:: FILE biteTargets.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
# BITE_OPENMP_RUNTIME_DLL (cmake/Options.cmake): in the package as bite_OPENMP_RUNTIME, for a parent project here
set_target_properties(bite PROPERTIES BITE_OPENMP_RUNTIME_DLL "${BITE_OPENMP_RUNTIME_DLL}")
configure_package_config_file(cmake/biteConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/biteConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/biteConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/biteConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/biteConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
if(BITE_HAVE_OPENBLAS)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BiteOpenBLAS.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
endif()

# ---- install consumer test: install, then build + run the examples against the installation ------
# Registered after the install rules so that `cmake --install` of this tree is what is tested.
if(BITE_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake")
  # The Fortran example links with the C++ compiler, so it needs a Fortran compiler of the same toolchain.
  # Only GNU and Intel are paired that way here: a gfortran next to clang++ or clang-cl brings another C++ runtime
  # (system gfortran 11 with conda clang++ 22 linked the old libstdc++ and failed on AKL007).
  set(_bite_fortran "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|IntelLLVM)$")
    include(CheckLanguage)
    check_language(Fortran)
    set(_bite_fortran "${CMAKE_Fortran_COMPILER}")
  endif()
  add_test(NAME install.consumer
    COMMAND ${CMAKE_COMMAND}
      -DBUILD_DIR=${CMAKE_BINARY_DIR}
      -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
      -DINSTALL_DIR=${CMAKE_BINARY_DIR}/install-test
      -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DFORTRAN_COMPILER=${_bite_fortran}
      -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
      -DGENERATOR=${CMAKE_GENERATOR}
      -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
      -DLINKER=${CMAKE_LINKER}
      -DARCHIVER=${CMAKE_AR}
      -DENV_PREFIX=${BITE_ENV_PREFIX}
      -DOPENMP_ROOT=${OpenMP_ROOT}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake)
  set_tests_properties(install.consumer PROPERTIES LABELS install TIMEOUT 300)
endif()

# ---- random draws in the tests must not depend on the compiler's evaluation order --------------------
if(BITE_BUILD_TESTS)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME tools.rng_order_selftest
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_rng_order.py" --self-test)
    add_test(NAME tools.rng_order
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_rng_order.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_tests_properties(tools.rng_order_selftest tools.rng_order PROPERTIES LABELS tools TIMEOUT 120)
  endif()
endif()

# ---- shared build: the Python ctypes example runs against the built library -------------------------
if(BITE_BUILD_TESTS AND BITE_BUILD_SHARED)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME examples.python_ctypes
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/examples/python_ctypes/bite_water.py"
              "$<TARGET_FILE:bite>" "${CMAKE_CURRENT_SOURCE_DIR}/data/basis")
    set_tests_properties(examples.python_ctypes PROPERTIES LABELS examples TIMEOUT 120
      ENVIRONMENT "BITE_DLL_DIRS=${BITE_ENV_PREFIX}/Library/bin"
      PASS_REGULAR_EXPRESSION "ctypes example OK: nbf = 24, trace\\(S\\) = 24\\.0000000000, trace\\(T\\) = 81\\.3286519308"
      FAIL_REGULAR_EXPRESSION "Traceback")
  else()
    message(STATUS "Python 3 not found: examples.python_ctypes not registered")
  endif()
endif()
