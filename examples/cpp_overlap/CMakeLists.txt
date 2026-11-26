# Stand-alone consumer of an installed bite:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<bite install prefix>
cmake_minimum_required(VERSION 3.25)
project(bite_example_cpp LANGUAGES CXX)

find_package(bite CONFIG REQUIRED)

add_executable(cpp_overlap main.cpp)
# OpenMP and (if bite was built with it) MKL come in transitively.
target_link_libraries(cpp_overlap PRIVATE bite::bite)

# Windows + Intel OpenMP: make libiomp5md.dll available next to the executable.
if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET cpp_overlap POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:cpp_overlap>")
endif()
