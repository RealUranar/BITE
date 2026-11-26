# bite_bench: bite kernels vs libcint (needs the libcint reference target).
if(NOT TARGET cint_ref)
  message(STATUS "bite_bench: cint_ref not available (BITE_WITH_LIBCINT_REF=OFF?) - bench skipped")
  return()
endif()

add_executable(bite_bench
  main.cpp
  harness.hpp
  "${CMAKE_SOURCE_DIR}/reference/libcint_adapter.cpp")
target_link_libraries(bite_bench PRIVATE bite::bite cint_ref)
target_include_directories(bite_bench PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/reference")
target_compile_definitions(bite_bench PRIVATE
  BITE_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  BITE_BENCH_ARCH="${BITE_ARCH}"
  BITE_BENCH_BUILD_TYPE="$<CONFIG>")
bite_apply_options(bite_bench)

if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
  add_custom_command(TARGET bite_bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${BITE_ENV_PREFIX}/Library/bin/libiomp5md.dll" "$<TARGET_FILE_DIR:bite_bench>")
endif()
