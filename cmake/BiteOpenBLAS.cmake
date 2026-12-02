# Normalize the OpenBLAS package target across upstream and distribution packages.
function(bite_openblas_target)
  if(NOT TARGET OpenBLAS::OpenBLAS)
    if(NOT OpenBLAS_LIBRARIES OR NOT OpenBLAS_INCLUDE_DIRS)
      message(FATAL_ERROR "The OpenBLAS package must provide OpenBLAS::OpenBLAS or its library and include paths")
    endif()
    add_library(OpenBLAS::OpenBLAS INTERFACE IMPORTED)
    set_target_properties(OpenBLAS::OpenBLAS PROPERTIES
      INTERFACE_LINK_LIBRARIES "${OpenBLAS_LIBRARIES}"
      INTERFACE_INCLUDE_DIRECTORIES "${OpenBLAS_INCLUDE_DIRS}")
  endif()
endfunction()

function(bite_lapacke_target)
  if(NOT TARGET BITE::LAPACKE)
    find_library(BITE_LAPACKE_LIBRARY NAMES lapacke REQUIRED)
    add_library(BITE::LAPACKE UNKNOWN IMPORTED)
    set_target_properties(BITE::LAPACKE PROPERTIES IMPORTED_LOCATION "${BITE_LAPACKE_LIBRARY}")
  endif()
endfunction()
