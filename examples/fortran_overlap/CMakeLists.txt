cmake_minimum_required(VERSION 3.25)
project(bite_example_fortran LANGUAGES Fortran CXX)

find_package(bite CONFIG REQUIRED)

add_executable(fortran_overlap main.f90)
set_target_properties(fortran_overlap PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(fortran_overlap PRIVATE bite::bite)

if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET fortran_overlap POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:fortran_overlap>")
endif()
