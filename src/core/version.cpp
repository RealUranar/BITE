#include "bite/bite.hpp"

namespace bite {

Version version() noexcept {
  return {BITE_VERSION_MAJOR, BITE_VERSION_MINOR, BITE_VERSION_PATCH};
}

const char* version_string() noexcept { return BITE_VERSION_STRING; }

const char* build_info() noexcept {
  return "openmp=" BITE_OPENMP_KIND " blas=" BITE_BLAS_KIND " arch=" BITE_ARCH_KIND;
}

}  // namespace bite
