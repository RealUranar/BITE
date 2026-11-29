// Fused pnucp kernel (declared in pnucp_kernel.hpp).
//
// For a primitive pair, d/dx x_A^i exp(-a x_A^2) = i x_A^(i-1) - 2a x_A^(i+1), so the 1-D expansion of
// d_x G_i(a) d_x G_j(b) in Hermite Gaussians is
//   D_t^{ij} = 4ab E_t^{i+1,j+1} - 2a j E_t^{i+1,j-1} - 2b i E_t^{i-1,j+1} + ij E_t^{i-1,j-1},  t <= i+j+2,
// all from the one table E(la+1, lb+1). With the charge-summed Rsum_{tuv} (L = la+lb+2, as in nuclear_batch.cpp):
//   W_ab = (2 pi / p) sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz)_{tuv} Rsum_{tuv},
// contracted in one pass over (t, u, v) per cartesian component pair.
#include "integrals/pnucp_kernel.hpp"

#include <cstring>

#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"

namespace bite::kernel {

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// D tables of the three directions from E (both in the layout of e_size(la+1, lb+1)); entries t > i+j+2 untouched.
void derivative_tables(int la, int lb, double a, double b, const double* E, double* D) noexcept {
  const int La = la + 1, Lb = lb + 1;
  const std::size_t n1 = md::e_size(La, Lb);
  for (int d = 0; d < 3; ++d) {
    const double* e = E + sz(d) * n1;
    double* o = D + sz(d) * n1;
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        const double* pp = e + md::e_index(La, Lb, i + 1, j + 1, 0);
        const double* pm = j > 0 ? e + md::e_index(La, Lb, i + 1, j - 1, 0) : nullptr;
        const double* mp = i > 0 ? e + md::e_index(La, Lb, i - 1, j + 1, 0) : nullptr;
        const double* mm = i > 0 && j > 0 ? e + md::e_index(La, Lb, i - 1, j - 1, 0) : nullptr;
        double* oo = o + md::e_index(La, Lb, i, j, 0);
        const double cpp = 4.0 * a * b, cpm = -2.0 * a * j, cmp = -2.0 * b * i, cmm = static_cast<double>(i * j);
        for (int t = 0; t <= i + j + 2; ++t) {
          double v = cpp * pp[t];
          if (pm) v += cpm * pm[t];
          if (mp) v += cmp * mp[t];
          if (mm) v += cmm * mm[t];
          oo[t] = v;
        }
      }
  }
}

// prim[ca*ncb + cb] = sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz) R, E and D in the (la+1, lb+1) layout.
// Every R index read has t+u+v <= la+lb+2 (an E factor is zero beyond i+j, a D factor beyond i+j+2).
void contract(int la, int lb, const double* E, const double* D, const double* R, const int* pa, const int* pb,
              double* prim) noexcept {
  const int La = la + 1, Lb = lb + 1, nca = ncart(la), ncb = ncart(lb);
  const std::size_t n1 = md::e_size(La, Lb);
  for (int ca = 0; ca < nca; ++ca)
    for (int cb = 0; cb < ncb; ++cb) {
      const int* A = pa + 3 * ca;
      const int* B = pb + 3 * cb;
      const std::size_t ox = md::e_index(La, Lb, A[0], B[0], 0), oy = md::e_index(La, Lb, A[1], B[1], 0),
                        oz = md::e_index(La, Lb, A[2], B[2], 0);
      const double *ex = E + ox, *ey = E + n1 + oy, *ez = E + 2 * n1 + oz;
      const double *dx = D + ox, *dy = D + n1 + oy, *dz = D + 2 * n1 + oz;
      const int tx = A[0] + B[0], ty = A[1] + B[1], tz = A[2] + B[2];
      double acc = 0.0;
      for (int t = 0; t <= tx + 2; ++t) {
        const bool xe = t <= tx;  // Ex[t] may be nonzero
        double aee = 0.0, ax = 0.0;  // sum_u Ey Ez R  and  sum_u (Ey Dz + Dy Ez) R
        for (int u = 0; u <= (xe ? ty + 2 : ty); ++u) {
          const bool ye = u <= ty;
          double se = 0.0, sd = 0.0;
          for (int v = 0; v <= tz; ++v) se += ez[v] * R[md::herm_index(t, u, v)];
          if (ye) {
            aee += ey[u] * se;
            if (xe) {
              for (int v = 0; v <= tz + 2; ++v) sd += dz[v] * R[md::herm_index(t, u, v)];
              ax += ey[u] * sd;
            }
          }
          if (xe) ax += dy[u] * se;
        }
        acc += dx[t] * aee;
        if (xe) acc += ex[t] * ax;
      }
      prim[sz(ca) * sz(ncb) + sz(cb)] = acc;
    }
}
}  // namespace

void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out) {
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb + 2;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t contr_size = sz(cart_block_dim(a)) * sz(cart_block_dim(b));
  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));

  std::size_t nq = 0;
  for (const PointCharge& c : q)
    if (c.charge != 0.0) ++nq;
  if (nq > 0) {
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
    int pa[3 * 55], pb[3 * 55];  // cartesian powers, l <= 9
    for (int c = 0; c < nca; ++c) cart_powers(la, c, pa[3 * c], pa[3 * c + 1], pa[3 * c + 2]);
    for (int c = 0; c < ncb; ++c) cart_powers(lb, c, pb[3 * c], pb[3 * c + 1], pb[3 * c + 2]);
    const std::size_t esz = md::e_size(la + 1, lb + 1);
    double* E = ws.alloc(3 * esz);
    double* D = ws.alloc(3 * esz);
    double* prim = ws.alloc(sz(nca) * sz(ncb));
    double* Rsum = ws.alloc(sz(md::nherm(L)));
    double* scratch = ws.alloc(md::hermite_r_batch_scratch_size(L));
    for (int ia = 0; ia < a.nprim; ++ia)
      for (int ib = 0; ib < b.nprim; ++ib) {
        const double ea = a.exps[ia], eb = b.exps[ib];
        const double p = ea + eb;
        md::hermite_e_3d(la + 1, lb + 1, ea, eb, a.center, b.center, E);
        if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;  // Gaussian product underflows
        double P[3];
        for (int d = 0; d < 3; ++d) {  // as nuclear_batch.cpp: P = A exactly for coincident centres
          const double XAB = a.center[d] - b.center[d];
          P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
        }
        md::hermite_r_batch_sum(L, p, P, nq, cx, cy, cz, w, 0.0, Rsum, scratch);
        derivative_tables(la, lb, ea, eb, E, D);
        contract(la, lb, E, D, Rsum, pa, pb, prim);
        const ContractionIndex idx[2] = {contraction_index(a, ia), contraction_index(b, ib)};
        accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
      }
  }
  const ShellView* sh[2] = {&a, &b};
  finish_block(1, sh, ang, contr, out, ws);
}

}  // namespace bite::kernel
