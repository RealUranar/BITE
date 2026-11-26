# Stand-alone consumer of an installed bite:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<bite install prefix>
cmake_minimum_required(VERSION 3.25)
project(bite_example_gradient LANGUAGES CXX)

find_package(bite CONFIG REQUIRED)

add_executable(gradient main.cpp)
target_link_libraries(gradient PRIVATE bite::bite)

# Windows + Intel OpenMP: make libiomp5md.dll available next to the executable.
if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET gradient POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:gradient>")
endif()
