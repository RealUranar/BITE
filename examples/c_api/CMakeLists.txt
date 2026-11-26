# Stand-alone pure-C consumer of an installed bite:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<bite install prefix>
cmake_minimum_required(VERSION 3.25)
# bite is a C++ static library: CXX is enabled only so that CMake can drive the final link
# (C++ runtime); main.c itself is compiled as C.
project(bite_example_c LANGUAGES C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(bite CONFIG REQUIRED)

add_executable(c_api main.c)
target_link_libraries(c_api PRIVATE bite::bite)

if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET c_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:c_api>")
endif()
