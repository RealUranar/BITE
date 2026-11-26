// ORACLE (tests/stress only): straightforward three-centre overlap int a b c of contracted CARTESIAN shells.
// Independent of the library and of the prototype (whose overlap_3c loses accuracy when the product
// centre is far from a tight function's centre). Per primitive triple (a, b, c), per axis:
//     int (x-A)^i (x-B)^j (x-C)^k e^{-a(x-A)^2 - b(x-B)^2 - c(x-C)^2} dx
//   = e^{-K} sum_n poly_n Gamma((n+1)/2) / s^{(n+1)/2},   poly(t) = (t + W-A)^i (t + W-B)^j (t + W-C)^k,
// s = a + b + c, W - A = (b (B-A) + c (C-A)) / s (from centre DIFFERENCES), K = (ab AB^2 + ac AC^2 + bc BC^2)/s.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "gtoint/basis.hpp"

namespace gtoint::oracle {

/// out[a][b][c] (cartesian contracted dims ncontr*ncart(l) per index), coefficients as given in the views
inline void ovl3_ref(const ShellView& A, const ShellView& B, const ShellView& C, double* out) {
  const int la = A.l, lb = B.l, lc = C.l, L = la + lb + lc;
  const int nca = ncart(la), ncb = ncart(lb), ncc = ncart(lc);
  const std::size_t da = static_cast<std::size_t>(A.ncontr) * nca, db = static_cast<std::size_t>(B.ncontr) * ncb,
                    dc = static_cast<std::size_t>(C.ncontr) * ncc;
  for (std::size_t i = 0; i < da * db * dc; ++i) out[i] = 0.0;
  std::vector<double> tab(3 * static_cast<std::size_t>((la + 1) * (lb + 1) * (lc + 1)));
  std::vector<double> poly(static_cast<std::size_t>(L + 1)), tmp(static_cast<std::size_t>(L + 1));
  std::vector<double> mom(static_cast<std::size_t>(L + 1));
  std::vector<double> prim(static_cast<std::size_t>(nca) * ncb * ncc);
  auto T = [&](int x, int i, int j, int k) -> double& {
    return tab[((static_cast<std::size_t>(x) * (la + 1) + i) * (lb + 1) + j) * (lc + 1) + k];
  };
  for (int pa = 0; pa < A.nprim; ++pa)
    for (int pb = 0; pb < B.nprim; ++pb)
      for (int pc = 0; pc < C.nprim; ++pc) {
        const double a = A.exps[pa], b = B.exps[pb], c = C.exps[pc], s = a + b + c;
        double K = 0.0;
        for (int x = 0; x < 3; ++x) {
          const double ab = A.center[x] - B.center[x], ac = A.center[x] - C.center[x], bc = B.center[x] - C.center[x];
          K += (a * b * ab * ab + a * c * ac * ac + b * c * bc * bc) / s;
        }
        const double eK = std::exp(-K);
        if (eK == 0.0) continue;
        // moments int t^n e^{-s t^2} dt
        for (int n = 0; n <= L; ++n)
          mom[n] = (n & 1) ? 0.0 : std::tgamma(0.5 * (n + 1)) / std::pow(s, 0.5 * (n + 1));
        for (int x = 0; x < 3; ++x) {
          const double WA = (b * (B.center[x] - A.center[x]) + c * (C.center[x] - A.center[x])) / s;
          const double WB = (a * (A.center[x] - B.center[x]) + c * (C.center[x] - B.center[x])) / s;
          const double WC = (a * (A.center[x] - C.center[x]) + b * (B.center[x] - C.center[x])) / s;
          for (int i = 0; i <= la; ++i)
            for (int j = 0; j <= lb; ++j)
              for (int k = 0; k <= lc; ++k) {
                // poly = (t+WA)^i (t+WB)^j (t+WC)^k
                int deg = 0;
                poly[0] = 1.0;
                auto mul = [&](double w, int times) {
                  for (int r = 0; r < times; ++r) {
                    tmp[0] = poly[0] * w;
                    for (int q = 1; q <= deg; ++q) tmp[q] = poly[q] * w + poly[q - 1];
                    tmp[deg + 1] = poly[deg];
                    ++deg;
                    for (int q = 0; q <= deg; ++q) poly[q] = tmp[q];
                  }
                };
                mul(WA, i);
                mul(WB, j);
                mul(WC, k);
                double v = 0.0;
                for (int q = 0; q <= deg; q += 2) v += poly[q] * mom[q];
                T(x, i, j, k) = v;
              }
        }
        for (int ia = 0; ia < nca; ++ia) {
          int ax, ay, az;
          cart_powers(la, ia, ax, ay, az);
          for (int ib = 0; ib < ncb; ++ib) {
            int bx, by, bz;
            cart_powers(lb, ib, bx, by, bz);
            for (int ic = 0; ic < ncc; ++ic) {
              int cx, cy, cz;
              cart_powers(lc, ic, cx, cy, cz);
              prim[(static_cast<std::size_t>(ia) * ncb + ib) * ncc + ic] =
                  eK * T(0, ax, bx, cx) * T(1, ay, by, cy) * T(2, az, bz, cz);
            }
          }
        }
        for (int ka = 0; ka < A.ncontr; ++ka) {
          const double wa = A.coefs[static_cast<std::size_t>(ka) * A.nprim + pa];
          if (wa == 0.0) continue;
          for (int kb = 0; kb < B.ncontr; ++kb) {
            const double wb = wa * B.coefs[static_cast<std::size_t>(kb) * B.nprim + pb];
            if (wb == 0.0) continue;
            for (int kc = 0; kc < C.ncontr; ++kc) {
              const double w = wb * C.coefs[static_cast<std::size_t>(kc) * C.nprim + pc];
              if (w == 0.0) continue;
              for (int ia = 0; ia < nca; ++ia)
                for (int ib = 0; ib < ncb; ++ib)
                  for (int ic = 0; ic < ncc; ++ic)
                    out[((static_cast<std::size_t>(ka) * nca + ia) * db + kb * ncb + ib) * dc + kc * ncc + ic] +=
                        w * prim[(static_cast<std::size_t>(ia) * ncb + ib) * ncc + ic];
            }
          }
        }
      }
}

}  // namespace gtoint::oracle
