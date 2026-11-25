# Stand-alone consumer of an installed gtoint:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<gtoint install prefix>
cmake_minimum_required(VERSION 3.25)
project(gtoint_example_cpp LANGUAGES CXX)

find_package(gtoint CONFIG REQUIRED)

add_executable(cpp_overlap main.cpp)
# OpenMP and (if gtoint was built with it) MKL come in transitively.
target_link_libraries(cpp_overlap PRIVATE gtoint::gtoint)

# Windows + Intel OpenMP: make libiomp5md.dll available next to the executable.
if(gtoint_OPENMP_RUNTIME AND EXISTS "${gtoint_OPENMP_RUNTIME}")
  add_custom_command(TARGET cpp_overlap POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${gtoint_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:cpp_overlap>")
endif()
