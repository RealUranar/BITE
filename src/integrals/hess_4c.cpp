// d^2 (ab|cd) blocks from derivative views and the energy kernel (see hess_4c.hpp).
#include "integrals/hess_4c.hpp"

#include <cstddef>
#include <stdexcept>

#include "integrals/kernels.hpp"

namespace bite::kernel {

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
}  // namespace

void coulomb_4c_hess(const HessPair& ab, const HessPair& cd, double omega, Workspace& ws, double* out) {
  constexpr unsigned need = kHessNeedD1 | kHessNeedD2;
  if ((ab.built & need) != need || (cd.built & need) != need)
    throw std::logic_error("bite::kernel::coulomb_4c_hess: both pairs need the views kHessNeedD1 | kHessNeedD2");
  if (ab.ang != cd.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  const int nab = ab.base.nrows, ncd = cd.base.nrows;
  const std::size_t blk = sz(nab) * sz(ncd);
  Workspace::Scope scope(ws);
  double* t = ws.alloc(36 * blk + 1);
  // 21-component layout of a d2 view -> (centre pair offset in the 78 layout, component), for the bra (centres
  // A, B) or the ket (C, D)
  auto d2_target = [](int e, bool ket) {
    const int base = ket ? 2 : 0;
    if (e < 6) return kHess4cOff[base][base] + e;
    if (e < 15) return kHess4cOff[base][base + 1] + (e - 6);
    return kHess4cOff[base + 1][base + 1] + (e - 15);
  };
  // bra-bra: t[(e nab + r) ncd + c]
  coulomb_4c(ab.d2, cd.base, omega, ws, t);
  for (int e = 0; e < 21; ++e) {
    double* o = out + sz(d2_target(e, false)) * blk;
    const double* s = t + sz(e) * blk;
    for (std::size_t i = 0; i < blk; ++i) o[i] = s[i];
  }
  // ket-ket: t[r (21 ncd) + e ncd + c]
  coulomb_4c(ab.base, cd.d2, omega, ws, t);
  for (int e = 0; e < 21; ++e) {
    double* o = out + sz(d2_target(e, true)) * blk;
    for (int r = 0; r < nab; ++r)
      for (int c = 0; c < ncd; ++c) o[sz(r) * sz(ncd) + sz(c)] = t[sz(r) * sz(21 * ncd) + sz(e * ncd + c)];
  }
  // bra-ket: t[(cb nab + r) (6 ncd) + ck ncd + c], cb = [A x | B x], ck = [C y | D y]
  coulomb_4c(ab.d1, cd.d1, omega, ws, t);
  for (int cb = 0; cb < 6; ++cb)
    for (int ck = 0; ck < 6; ++ck) {
      const int X = cb / 3, x = cb % 3, Y = 2 + ck / 3, y = ck % 3;
      double* o = out + sz(kHess4cOff[X][Y] + 3 * x + y) * blk;
      for (int r = 0; r < nab; ++r)
        for (int c = 0; c < ncd; ++c)
          o[sz(r) * sz(ncd) + sz(c)] = t[(sz(cb) * sz(nab) + sz(r)) * sz(6 * ncd) + sz(ck) * sz(ncd) + sz(c)];
    }
}

}  // namespace bite::kernel
