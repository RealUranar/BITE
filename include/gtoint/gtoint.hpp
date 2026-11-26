// gtoint - Gaussian molecular integrals. Public umbrella header.
#pragma once

#include "gtoint/config.hpp"
#include "gtoint/basis.hpp"
#include "gtoint/basis_io.hpp"
#include "gtoint/engine.hpp"
#include "gtoint/drivers.hpp"
#include "gtoint/derivatives.hpp"
#include "gtoint/density_fitting.hpp"
#include "gtoint/fock.hpp"
#include "gtoint/ecp.hpp"
#include "gtoint/grid.hpp"
#include "gtoint/point_potential.hpp"
#include "gtoint/relativistic.hpp"
#include "gtoint/stored_jk.hpp"

namespace gtoint {

struct Version {
  int major;
  int minor;
  int patch;
};

/// Library version as numbers.
Version version() noexcept;

/// Library version as "major.minor.patch" (never null, never empty).
const char* version_string() noexcept;

/// One-line description of the build configuration (OpenMP / BLAS / arch).
const char* build_info() noexcept;

}  // namespace gtoint
