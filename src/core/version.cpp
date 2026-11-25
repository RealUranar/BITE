#include "gtoint/gtoint.hpp"

namespace gtoint {

Version version() noexcept {
  return {GTOINT_VERSION_MAJOR, GTOINT_VERSION_MINOR, GTOINT_VERSION_PATCH};
}

const char* version_string() noexcept { return GTOINT_VERSION_STRING; }

const char* build_info() noexcept {
  return "openmp=" GTOINT_OPENMP_KIND " blas=" GTOINT_BLAS_KIND " arch=" GTOINT_ARCH_KIND;
}

}  // namespace gtoint
