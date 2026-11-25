# Stand-alone consumer of an installed gtoint:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<gtoint install prefix>
cmake_minimum_required(VERSION 3.25)
project(gtoint_example_gradient LANGUAGES CXX)

find_package(gtoint CONFIG REQUIRED)

add_executable(gradient main.cpp)
target_link_libraries(gradient PRIVATE gtoint::gtoint)

# Windows + Intel OpenMP: make libiomp5md.dll available next to the executable.
if(gtoint_OPENMP_RUNTIME AND EXISTS "${gtoint_OPENMP_RUNTIME}")
  add_custom_command(TARGET gradient POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${gtoint_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:gradient>")
endif()
