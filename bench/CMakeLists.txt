# gtoint_bench: gtoint kernels vs libcint (needs the libcint reference target).
if(NOT TARGET cint_ref)
  message(STATUS "gtoint_bench: cint_ref not available (GTOINT_WITH_LIBCINT_REF=OFF?) - bench skipped")
  return()
endif()

add_executable(gtoint_bench
  main.cpp
  harness.hpp
  "${CMAKE_SOURCE_DIR}/reference/libcint_adapter.cpp")
target_link_libraries(gtoint_bench PRIVATE gtoint::gtoint cint_ref)
target_include_directories(gtoint_bench PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/reference")
target_compile_definitions(gtoint_bench PRIVATE
  GTOINT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  GTOINT_BENCH_ARCH="${GTOINT_ARCH}"
  GTOINT_BENCH_BUILD_TYPE="$<CONFIG>")
gtoint_apply_options(gtoint_bench)

if(WIN32 AND GTOINT_OPENMP STREQUAL "IOMP")
  add_custom_command(TARGET gtoint_bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${GTOINT_ENV_PREFIX}/Library/bin/libiomp5md.dll" "$<TARGET_FILE_DIR:gtoint_bench>")
endif()
