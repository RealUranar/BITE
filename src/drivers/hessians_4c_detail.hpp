// Internal companion of coulomb_4c_hessian (src/drivers/jk_hessian.cpp): the same computation with a count of
// the screened quartets and the size of the pair data, for tests and measurements.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite::detail {

/// visited: unique shell quartets (8-fold symmetry) over all shell pairs, without the quartets on one atom (which
/// contribute nothing); computed: the quartets evaluated. Skip fraction of the screening = 1 - computed / visited.
/// pair_doubles: doubles of the derivative pair data held during the call (all views of every kept pair).
struct Hess4cCount {
  std::size_t visited = 0;
  std::size_t computed = 0;
  std::size_t pair_doubles = 0;
};

/// coulomb_4c_hessian (bite/hessians.hpp; arguments, result and checks as there) with the quartet count.
Hess4cCount coulomb_4c_hessian_counted(const Basis& orb, std::size_t nterm, const double* Da, const double* Db,
                                       const double* cj, const double* ck, int natom, double* out,
                                       const ExecOptions& opt = {});

}  // namespace bite::detail
