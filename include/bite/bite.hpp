// bite - Gaussian molecular integrals. Public umbrella header.
#pragma once

#include "bite/config.hpp"
#include "bite/basis.hpp"
#include "bite/basis_io.hpp"
#include "bite/engine.hpp"
#include "bite/drivers.hpp"
#include "bite/derivatives.hpp"
#include "bite/hessians.hpp"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "bite/fourier.hpp"
#include "bite/ecp.hpp"
#include "bite/grid.hpp"
#include "bite/point_potential.hpp"
#include "bite/relativistic.hpp"
#include "bite/stored_jk.hpp"

namespace bite {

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

}  // namespace bite
