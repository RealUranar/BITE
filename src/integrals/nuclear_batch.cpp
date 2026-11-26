// Nuclear attraction / point-charge potential, batched over the charges (kernel::nuclear
// dispatches here; see one_electron.cpp).
//
//   V_ab = sum_C (-q_C) (2 pi / p) sum_{tuv} E^x_t E^y_u E^z_v R_{tuv}(p, P - C)
//
// Per primitive pair (p, P) the charge-weighted Hermite integrals
//   Rsum_{tuv} = sum_C (-q_C) R_{tuv}(p, P - C)
// are formed by md::hermite_r_batch_sum (SIMD across the charges, 8 charges per block, the
// weights applied in the last recursion stage), and only then contracted with E
// (hermite_contract_e3_r) and transformed to the cartesian/spherical block. The cost of the
// Hermite->cartesian part is therefore independent of the number of charges; the per-charge
// work is the vectorised Boys + R recursion only.
// Charges with q = 0 are dropped up front (as the previous scalar loop skipped them).
#include <cstring>
#include <span>

#include "integrals/kernels.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"

namespace gtoint::kernel {

// Declared next to kernel::nuclear in one_electron.cpp; a, b already validated (l <= 10).
void nuclear_batched(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                     Workspace& ws, double* out);

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
}  // namespace

void nuclear_batched(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                     Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t contr_size = sz(cart_block_dim(a)) * sz(cart_block_dim(b));
  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));

  std::size_t nq = 0;
  for (const PointCharge& c : q)
    if (c.charge != 0.0) ++nq;
  if (nq > 0) {
    // charges as structure of arrays, weight -q_C
    double* cx = ws.alloc(nq);
    double* cy = ws.alloc(nq);
    double* cz = ws.alloc(nq);
    double* w = ws.alloc(nq);
    std::size_t k = 0;
    for (const PointCharge& c : q) {
      if (c.charge == 0.0) continue;
      cx[k] = c.position[0];
      cy[k] = c.position[1];
      cz[k] = c.position[2];
      w[k] = -c.charge;
      ++k;
    }
    const int nh = md::nherm(L);
    double* prim = ws.alloc(sz(nca) * sz(ncb));
    const std::size_t esz = md::e_size(la, lb);
    double* E = ws.alloc(3 * esz);
    double* Rsum = ws.alloc(sz(nh));
    double* scratch = ws.alloc(md::hermite_r_batch_scratch_size(L));
    for (int ia = 0; ia < a.nprim; ++ia)
      for (int ib = 0; ib < b.nprim; ++ib) {
        const double ea = a.exps[ia], eb = b.exps[ib];
        const double p = ea + eb;
        md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, E);
        if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;  // Gaussian product underflows
        double P[3];
        for (int d = 0; d < 3; ++d) {  // from the centre difference: P = A exactly for coincident centres
          const double XAB = a.center[d] - b.center[d];
          P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
        }
        md::hermite_r_batch_sum(L, p, P, nq, cx, cy, cz, w, 0.0, Rsum, scratch);
        md::hermite_contract_e3_r(la, lb, E, Rsum, prim);
        const ContractionIndex idx[2] = {contraction_index(a, ia), contraction_index(b, ib)};
        accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
      }
  }
  const ShellView* sh[2] = {&a, &b};
  finish_block(1, sh, ang, contr, out, ws);
}

}  // namespace gtoint::kernel
