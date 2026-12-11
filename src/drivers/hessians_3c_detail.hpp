// Internal companion of coulomb_3c_hessian (src/drivers/hessians_3c.cpp): the same computation with a count of
// the screened triples, for tests and measurements.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite::detail {

/// visited: (orbital shell pair, auxiliary shell) triples of the pairs with a nonzero density block, without the
/// triples on one atom (which contribute nothing); computed: the triples evaluated. Skip fraction of the
/// screening = 1 - computed / visited.
struct Hess3cCount {
  std::size_t visited = 0;
  std::size_t computed = 0;
};

/// coulomb_3c_hessian (bite/hessians.hpp; arguments, result and checks as there) with the triple count.
Hess3cCount coulomb_3c_hessian_counted(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                                       double* out, const ExecOptions& opt = {});

}  // namespace bite::detail
