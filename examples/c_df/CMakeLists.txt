# Stand-alone pure-C consumer of an installed gtoint:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<gtoint install prefix>
cmake_minimum_required(VERSION 3.25)
# gtoint is a C++ static library: CXX is enabled only so that CMake can drive the final link
# (C++ runtime); main.c itself is compiled as C.
project(gtoint_example_c_df LANGUAGES C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(gtoint CONFIG REQUIRED)

add_executable(c_df main.c)
target_link_libraries(c_df PRIVATE gtoint::gtoint)

if(gtoint_OPENMP_RUNTIME AND EXISTS "${gtoint_OPENMP_RUNTIME}")
  add_custom_command(TARGET c_df POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${gtoint_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:c_df>")
endif()
