// ao_values at deriv 3 (bite/grid.hpp): third derivatives, for a GGA XC Hessian. The kernels are those of deriv 0..2
// (ao_grid_kernels.hpp, the deriv-3 branches); the per-thread buffers come from ao_grid.cpp (ao_detail::prepare).
// A translation unit of its own so that the d0-d2 code of ao_grid.cpp keeps its layout (see there, FILES).
#include "core/ao_grid_kernels.hpp"

namespace bite {

void ao_detail::eval_d3(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out,
                        std::size_t npts, const double* pts, int deriv, double* out) {
  if (deriv != 3) throw std::invalid_argument("bite::ao_values: deriv must be 0, 1, 2 or 3");
  drv::detail::StateLease lease;  // the calling thread's kept state (a fresh one inside a driver task)
  drv::ThreadState& st = lease.get();
  Work work = prepare(st, basis, shells, nsh, nbf_out, ao_ncomp(3), kNr<3>);
  if (work.nslot > 0) batch_loop<3, true>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  else batch_loop<3, false>(basis, shells, nsh, nbf_out, npts, pts, out, work);
}

}  // namespace bite
