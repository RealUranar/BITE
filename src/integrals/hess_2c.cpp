// d^2 (a|b) / dA dA by the Hermite method (see hess_2c.hpp). Same structure as the first-derivative core of
// deriv_fast_coulomb.cpp (core2): primitives contracted into the seeds before the R recursion, one R box per
// (j, contraction) combination, the ket tables of both one-centre shells applied group by group. The only
// differences: R of order la + lb + 2 and six index shifts e_x + e_y instead of three shifts e_x.
#include "integrals/hess_2c.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>

#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {
constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }
}  // namespace

void coulomb_2c_hess(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out) {
  if (!a.one_centre || !b.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_2c_hess: expects one-centre data for both shells");
  if (a.ang != b.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  const int la = a.la, lb = b.la;
  if (la > hess_max_l || lb > hess_max_l || la < 0 || lb < 0)
    throw std::invalid_argument("bite::kernel::coulomb_2c_hess: shell l outside [0, hess_max_l]");
  const int L2 = la + lb + 2;
  const int nfa = a.nfa, nfb = b.nfa, nca = a.ncontr_a, ncb = b.ncontr_a;
  const int ncolb = ncb * nfb;
  const std::size_t nout = sz(nca) * sz(nfa) * sz(ncolb);
  std::memset(out, 0, 6 * nout * sizeof(double));
  const int Ka = a.nprim, Kb = b.nprim;
  if (Ka == 0 || Kb == 0) return;
  const double AB[3] = {a.A[0] - b.A[0], a.A[1] - b.A[1], a.A[2] - b.A[2]};
  const double R2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  Workspace::Scope scope(ws);
  const KetTable& ta = ket_table(la, a.ang);
  const KetTable& tb = ket_table(lb, b.ang);
  const int nja = a.nj, njb = b.nj;
  const int ncombo = nja * njb * nca * ncb;
  const int nh0 = md::nherm(L2);
  const int ncart_a = ncart(la);
  const std::size_t n1 = r8(sz(ncombo) * sz(L2 + 1)), n2 = r8(sz(L2 + 1)), n3 = r8(sz(nh0));
  double* seeds = ws.alloc(n1 + n2 + 2 * n3 + 6 * sz(ncart_a) * sz(nfb));
  double* g = seeds + n1;
  double* R = g + n2;
  double* S = R + n3;
  double* T = S + n3;  // T[k][group of a][fb]
  const double sign = (lb & 1) ? -1.0 : 1.0;
  std::memset(seeds, 0, sz(ncombo) * sz(L2 + 1) * sizeof(double));
  for (int ia = 0; ia < Ka; ++ia)
    for (int ib = 0; ib < Kb; ++ib) {
      const double pa = a.p[ia], pb = b.p[ib];
      const double s = 1.0 / (pa + pb);
      md::hermite_seeds_scaled(L2, pa * pb * s, R2, omega, sign * kTwoPi52 / (pa * pb) * std::sqrt(s), g);
      int idx = 0;
      for (int ja = 0; ja < nja; ++ja)
        for (int jb = 0; jb < njb; ++jb) {
          const int Lj = L2 - 2 * ja - 2 * jb;
          for (int ca = 0; ca < nca; ++ca) {
            const double wa = a.wj[(sz(ja) * sz(nca) + sz(ca)) * sz(Ka) + sz(ia)];
            for (int cb = 0; cb < ncb; ++cb, ++idx) {
              const double w = wa * b.wj[(sz(jb) * sz(ncb) + sz(cb)) * sz(Kb) + sz(ib)];
              double* sd = seeds + sz(idx) * sz(L2 + 1);
              for (int n = 0; n <= Lj; ++n) sd[n] += w * g[n];
            }
          }
        }
    }
  int idx = 0;
  for (int ja = 0; ja < nja; ++ja)
    for (int jb = 0; jb < njb; ++jb) {
      const int Lj = L2 - 2 * ja - 2 * jb;
      const KetTable::Group* ga = ta.groups[ja];
      const KetTable::Group* gb = tb.groups[jb];
      const int nga = ta.ngroups[ja], ngb = tb.ngroups[jb];
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++idx) {
          md::hermite_r_box(Lj, seeds + sz(idx) * sz(L2 + 1), AB, R, S);
          std::memset(T, 0, 6 * sz(nga) * sz(nfb) * sizeof(double));
          for (int x = 0; x < nga; ++x) {
            const KetTable::Group& A = ga[x];
            for (int y = 0; y < ngb; ++y) {
              const KetTable::Group& B = gb[y];
              const int hx = A.hx + B.hx, hy = A.hy + B.hy, hz = A.hz + B.hz;
              const double r[6] = {R[md::box_index(Lj, hx + 2, hy, hz)], R[md::box_index(Lj, hx + 1, hy + 1, hz)],
                                   R[md::box_index(Lj, hx + 1, hy, hz + 1)], R[md::box_index(Lj, hx, hy + 2, hz)],
                                   R[md::box_index(Lj, hx, hy + 1, hz + 1)], R[md::box_index(Lj, hx, hy, hz + 2)]};
              for (int k = 0; k < 6; ++k) {
                double* Tx = T + (sz(k) * sz(nga) + sz(x)) * sz(nfb);
                for (int e = B.begin; e < B.end; ++e) Tx[tb.f[e]] += tb.val[e] * r[k];
              }
            }
          }
          for (int k = 0; k < 6; ++k)
            for (int x = 0; x < nga; ++x) {
              const KetTable::Group& A = ga[x];
              const double* Tx = T + (sz(k) * sz(nga) + sz(x)) * sz(nfb);
              for (int e = A.begin; e < A.end; ++e) {
                const double v = ta.val[e];
                double* o = out + sz(k) * nout + (sz(ca) * sz(nfa) + sz(ta.f[e])) * sz(ncolb) + sz(cb) * sz(nfb);
                for (int fb = 0; fb < nfb; ++fb) o[fb] += v * Tx[fb];
              }
            }
        }
    }
}

}  // namespace bite::kernel
