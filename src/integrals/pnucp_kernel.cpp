// Fused pnucp kernel (declared in pnucp_kernel.hpp).
//
// For a primitive pair, d/dx x_A^i exp(-a x_A^2) = i x_A^(i-1) - 2a x_A^(i+1), so the 1-D expansion of
// d_x G_i(a) d_x G_j(b) in Hermite Gaussians is
//   D_t^{ij} = 4ab E_t^{i+1,j+1} - 2a j E_t^{i+1,j-1} - 2b i E_t^{i-1,j+1} + ij E_t^{i-1,j-1},  t <= i+j+2,
// all from the one table E(la+1, lb+1). With the charge-summed Rsum_{tuv} (L = la+lb+2, as in nuclear_batch.cpp):
//   W_ab = (2 pi / p) sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz)_{tuv} Rsum_{tuv},
// contracted in one pass over (t, u, v) per cartesian component pair.
#include "integrals/pnucp_kernel.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include "math/cart2sph.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// Map box rows to the charge kernel's Hermite order once for each L. In box order the
// innermost z contraction reads consecutive elements.
const std::vector<int>& box_to_herm(int L) {
  static const auto maps = [] {
    std::array<std::vector<int>, 2 * max_angular_momentum + 1> out;
    for (int l = 0; l <= 2 * max_angular_momentum; ++l)
      for (int t = 0; t <= l; ++t)
        for (int u = 0; u <= l - t; ++u)
          for (int v = 0; v <= l - t - u; ++v) out[sz(l)].push_back(md::herm_index(t, u, v));
    return out;
  }();
  return maps[sz(L)];
}

double dot(const double* a, const double* r, int n) noexcept {
  double sum = 0.0;
  int i = 0;
  if constexpr (simd::width > 1) {
    if (n >= 2 * simd::width) {
      simd::vd lanes = simd::set1(0.0);
      for (; i + simd::width <= n; i += simd::width)
        lanes = lanes + simd::load(a + i) * simd::load(r + i);
      sum = simd::hsum(lanes);
    }
  }
  for (; i < n; ++i) sum += a[i] * r[i];
  return sum;
}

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
  const int L = la + lb + 2;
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
        const double* line = R + md::box_off(L, t, 0);
        for (int u = 0; u <= (xe ? ty + 2 : ty); ++u) {
          const bool ye = u <= ty;
          const double se = dot(ez, line, tz + 1);
          if (ye) {
            aee += ey[u] * se;
            if (xe) ax += ey[u] * dot(dz, line, tz + 3);
          }
          if (xe) ax += dy[u] * se;
          line += L - t - u + 1;
        }
        acc += dx[t] * aee;
        if (xe) acc += ex[t] * ax;
      }
      prim[sz(ca) * sz(ncb) + sz(cb)] = acc;
    }
}

void accumulate_pair(const ContractionIndex& a, const ContractionIndex& b, double scale, const double* prim,
                     double* out, std::size_t stride) noexcept {
  for (int i = 0; i < a.ncontr; ++i) {
    const double ca = a.w[sz(i) * sz(a.stride)];
    if (ca == 0.0) continue;
    for (int j = 0; j < b.ncontr; ++j) {
      const double cb = b.w[sz(j) * sz(b.stride)];
      if (cb == 0.0) continue;
      const double w = (scale * ca) * cb;
      double* dst = out + sz(i) * sz(a.ncart) * stride + sz(j) * sz(b.ncart);
      for (int ca_index = 0; ca_index < a.ncart; ++ca_index) {
        double* row = dst + sz(ca_index) * stride;
        const double* src = prim + sz(ca_index) * sz(b.ncart);
        for (int cb_index = 0; cb_index < b.ncart; ++cb_index) row[cb_index] += w * src[cb_index];
      }
    }
  }
}
}  // namespace

void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out, std::size_t stride) {
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb + 2;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  const bool cart = ang == Angular::Cartesian;
  if (stride == 0) stride = cart ? cols : sz(b.nfunc);
  const std::size_t contr_stride = cart ? stride : cols;
  double* contr = cart ? out : ws.alloc(rows * cols);
  for (std::size_t i = 0; i < rows; ++i) std::fill_n(contr + i * contr_stride, cols, 0.0);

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
    const auto& permutation = box_to_herm(L);
    double* Rbox = ws.alloc(permutation.size());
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
        for (std::size_t h = 0; h < permutation.size(); ++h) Rbox[h] = Rsum[sz(permutation[h])];
        derivative_tables(la, lb, ea, eb, E, D);
        contract(la, lb, E, D, Rbox, pa, pb, prim);
        accumulate_pair(contraction_index(a, ia), contraction_index(b, ib), 2.0 * md::pi / p, prim, contr,
                        contr_stride);
      }
  }
  if (!cart) {
    double* temp = ws.alloc(sz(a.nfunc) * cols);
    math::cart2sph_transform(la, sz(a.ncontr), cols, contr, temp);
    for (std::size_t i = 0; i < sz(a.nfunc); ++i)
      math::cart2sph_transform(lb, sz(b.ncontr), 1, temp + i * cols, out + i * stride);
  }
}

}  // namespace bite::kernel
