cmake_minimum_required(VERSION 3.25)
project(gtoint VERSION 0.1.0 LANGUAGES CXX DESCRIPTION "Gaussian molecular integrals")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(Options)

# ---- library -------------------------------------------------------------
set(_gtoint_src_dirs core math md integrals drivers capi)
set(GTOINT_SOURCES "")
foreach(_d IN LISTS _gtoint_src_dirs)
  file(GLOB _s CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${_d}/*.cpp")
  list(APPEND GTOINT_SOURCES ${_s})
endforeach()

configure_file(include/gtoint/config.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/generated/gtoint/config.hpp" @ONLY)

if(GTOINT_BUILD_SHARED)
  add_library(gtoint SHARED ${GTOINT_SOURCES})
  # The C ABI is marked with GTOINT_API (include/gtoint/gtoint.h). The C++ API is exported too: on Windows
  # through WINDOWS_EXPORT_ALL_SYMBOLS, elsewhere because symbols have default visibility.
  target_compile_definitions(gtoint PRIVATE GTOINT_BUILDING_SHARED PUBLIC GTOINT_SHARED)
  set_target_properties(gtoint PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON CXX_VISIBILITY_PRESET default
    VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
  # executables, DLLs and the import library of the build tree in one place: the tests find gtoint.dll
  if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endif()
else()
  add_library(gtoint STATIC ${GTOINT_SOURCES})
endif()
add_library(gtoint::gtoint ALIAS gtoint)
target_include_directories(gtoint
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(gtoint PUBLIC cxx_std_20)
gtoint_apply_options(gtoint)

# ---- optional libcint reference (another task provides this file) --------
if(GTOINT_WITH_LIBCINT_REF AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
endif()

# ---- tests ---------------------------------------------------------------
if(GTOINT_BUILD_TESTS)
  enable_testing()
  add_library(gtoint_test_common INTERFACE)
  # tests may include internal headers ("math/boys.hpp") and shared test helpers ("tests/...")
  target_include_directories(gtoint_test_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}/reference")
  target_compile_definitions(gtoint_test_common INTERFACE
    GTOINT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

  function(gtoint_add_test_exe kind)
    file(GLOB _t CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${kind}/*.cpp")
    set(_name gtoint_tests_${kind})
    add_executable(${_name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/main.cpp" ${_t})
    target_link_libraries(${_name} PRIVATE gtoint::gtoint gtoint_test_common ${ARGN})
    gtoint_apply_options(${_name})
    if(WIN32 AND GTOINT_OPENMP STREQUAL "IOMP")
      # the app directory wins the DLL search: guarantees libiomp5md from the env, never another runtime
      add_custom_command(TARGET ${_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${GTOINT_ENV_PREFIX}/Library/bin/libiomp5md.dll" "$<TARGET_FILE_DIR:${_name}>")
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

  gtoint_add_test_exe(unit)
  gtoint_add_test_exe(properties)
  gtoint_add_test_exe(golden)
  if(GTOINT_WITH_LIBCINT_REF AND TARGET cint_ref)
    gtoint_add_test_exe(ref cint_ref)
    # shared libcint adapter / comparison helpers live in reference/*.cpp
    file(GLOB _refsrc CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/*.cpp")
    if(_refsrc)
      target_sources(gtoint_tests_ref PRIVATE ${_refsrc})
    endif()
    # golden-data generator (not part of the library, not built by default: target gtoint_refgen)
    file(GLOB _refgen CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/refgen/*.cpp")
    if(_refgen)
      add_executable(gtoint_refgen EXCLUDE_FROM_ALL ${_refgen}
        "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(gtoint_refgen PRIVATE gtoint::gtoint gtoint_test_common cint_ref)
      gtoint_apply_options(gtoint_refgen)
      if(WIN32 AND GTOINT_OPENMP STREQUAL "IOMP")
        add_custom_command(TARGET gtoint_refgen POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${GTOINT_ENV_PREFIX}/Library/bin/libiomp5md.dll" "$<TARGET_FILE_DIR:gtoint_refgen>")
      endif()
    endif()
  endif()

  # differential stress tool (tests/stress, docs/verification.md); only the short smoke run is a ctest entry
  file(GLOB _stress CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/*.cpp"
                                      "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/oracle/*.cpp")
  if(_stress)
    add_executable(gtoint_stress ${_stress})
    target_include_directories(gtoint_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress")
    target_link_libraries(gtoint_stress PRIVATE gtoint::gtoint gtoint_test_common)
    if(GTOINT_WITH_LIBCINT_REF AND TARGET cint_ref)
      target_sources(gtoint_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(gtoint_stress PRIVATE cint_ref)
      target_compile_definitions(gtoint_stress PRIVATE GTOINT_STRESS_LIBCINT=1)
    endif()
    gtoint_apply_options(gtoint_stress)
    if(WIN32 AND GTOINT_OPENMP STREQUAL "IOMP")
      add_custom_command(TARGET gtoint_stress POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${GTOINT_ENV_PREFIX}/Library/bin/libiomp5md.dll" "$<TARGET_FILE_DIR:gtoint_stress>")
    endif()
    add_test(NAME stress.smoke COMMAND gtoint_stress --smoke --seed 1 --count 60 --maxl 4)
    set_tests_properties(stress.smoke PROPERTIES LABELS stress TIMEOUT 60)
  endif()
endif()

# ---- bench / tools / reference: only when they carry a CMakeLists.txt ------
if(GTOINT_BUILD_BENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
  add_subdirectory(bench)
endif()
foreach(_d tools reference)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_d}/CMakeLists.txt")
    add_subdirectory(${_d})
  endif()
endforeach()

# ---- install / package config -------------------------------------------
install(TARGETS gtoint gtoint_openmp gtoint_blas EXPORT gtointTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/gtoint DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/gtoint/config.hpp"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gtoint)
install(EXPORT gtointTargets NAMESPACE gtoint:: FILE gtointTargets.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)
# Windows + Intel OpenMP: exported so that consumers can copy the runtime next to their executables
set(GTOINT_OPENMP_RUNTIME_DLL "")
if(WIN32 AND GTOINT_OPENMP STREQUAL "IOMP")
  set(GTOINT_OPENMP_RUNTIME_DLL "${GTOINT_ENV_PREFIX}/Library/bin/libiomp5md.dll")
endif()
configure_package_config_file(cmake/gtointConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/gtointConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/gtointConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)

# ---- install consumer test: install, then build + run the examples against the installation ------
# Registered after the install rules so that `cmake --install` of this tree is what is tested.
if(GTOINT_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake")
  add_test(NAME install.consumer
    COMMAND ${CMAKE_COMMAND}
      -DBUILD_DIR=${CMAKE_BINARY_DIR}
      -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
      -DINSTALL_DIR=${CMAKE_BINARY_DIR}/install-test
      -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
      -DGENERATOR=${CMAKE_GENERATOR}
      -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
      -DLINKER=${CMAKE_LINKER}
      -DARCHIVER=${CMAKE_AR}
      -DENV_PREFIX=${GTOINT_ENV_PREFIX}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake)
  set_tests_properties(install.consumer PROPERTIES LABELS install TIMEOUT 300)
endif()

# ---- shared build: the Python ctypes example runs against the built library -------------------------
if(GTOINT_BUILD_TESTS AND GTOINT_BUILD_SHARED)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME examples.python_ctypes
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/examples/python_ctypes/gtoint_water.py"
              "$<TARGET_FILE:gtoint>" "${CMAKE_CURRENT_SOURCE_DIR}/data/basis")
    set_tests_properties(examples.python_ctypes PROPERTIES LABELS examples TIMEOUT 120
      ENVIRONMENT "GTOINT_DLL_DIRS=${GTOINT_ENV_PREFIX}/Library/bin"
      PASS_REGULAR_EXPRESSION "ctypes example OK: nbf = 24, trace\\(S\\) = 24\\.0000000000, trace\\(T\\) = 81\\.3286519308"
      FAIL_REGULAR_EXPRESSION "Traceback")
  else()
    message(STATUS "Python 3 not found: examples.python_ctypes not registered")
  endif()
endif()
