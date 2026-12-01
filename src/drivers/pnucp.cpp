// pnucp: W = sum_x <d_x mu| V_nuc |d_x nu> (bite/relativistic.hpp).
//
// pnucp: fused shell-pair kernel (integrals/pnucp_kernel.cpp).
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/engine.hpp"
#include "bite/relativistic.hpp"
#include "core/result_buffer.hpp"
#include "drivers/parallel.hpp"
#include "integrals/pnucp_kernel.hpp"
#include "math/cart2sph.hpp"

namespace bite {

// Fused path: per shell pair (s, t), t <= s, one kernel::pnucp_pair call (one E table and one Hermite R table per
// primitive pair, the derivatives applied through E); the upper triangle is mirrored at the end (exact symmetry).
void pnucp(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const std::size_t nbf = basis.nbf();
  if (nbf == 0) return;
  if (out == nullptr) throw std::invalid_argument("pnucp: null output pointer");
  const std::size_t ns = basis.nshell();
  std::vector<ShellView> bv;
  for (std::size_t s = 0; s < ns; ++s) {
    bv.push_back(basis.shell(s));
    if (bv.back().l > 9)
      throw std::invalid_argument("pnucp: shell " + std::to_string(s) + " has l = " + std::to_string(bv.back().l) +
                                  " > 9 (needs l = 11 intermediates)");
  }
  const Angular ang = basis.angular();
  const std::vector<drv::Task> tasks = drv::plan_tasks(
      ns, opt.nthreads, [&](std::size_t s) { return std::pair<std::size_t, std::size_t>(0, s + 1); },
      [&](std::size_t s, std::size_t t) { return drv::shell_cost(bv[s]) * drv::shell_cost(bv[t]); });
  drv::parallel_tasks(tasks.size(), opt.nthreads, [&](std::size_t ti, drv::ThreadState& st) {
    const drv::Task tk = tasks[ti];
    const ShellView& vs = bv[tk.row];
    const std::size_t ma = static_cast<std::size_t>(vs.ncontr * vs.nfunc_per_contr);
    for (std::size_t t = tk.begin; t < tk.end; ++t) {
      const ShellView& vt = bv[t];
      const std::size_t mb = static_cast<std::size_t>(vt.ncontr * vt.nfunc_per_contr);
      kernel::Workspace::Scope scope(st.ws);
      double* blk = st.ws.alloc(static_cast<std::size_t>(kernel::cart_block_dim(vs)) *
                                static_cast<std::size_t>(kernel::cart_block_dim(vt)));
      kernel::pnucp_pair(vs, vt, charges, ang, st.ws, blk);
      for (std::size_t a = 0; a < ma; ++a)
        std::memcpy(out + (vs.offset + a) * nbf + vt.offset, blk + a * mb, mb * sizeof(double));
    }
  });
  for (std::size_t i = 0; i < nbf; ++i)
    for (std::size_t j = i + 1; j < nbf; ++j) out[i * nbf + j] = out[j * nbf + i];
}

std::vector<double> pnucp(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt) {
  auto w = detail::result_buffer({basis.nbf(), basis.nbf()});
  pnucp(basis, charges, w.data(), opt);
  return w;
}

}  // namespace bite
