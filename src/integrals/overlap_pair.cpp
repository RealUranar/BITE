// Overlap pair data builder and shared Gauss-Hermite helpers; see overlap_pair.hpp.
#include "integrals/overlap_pair.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <stdexcept>

namespace gtoint::kernel {

namespace {

constexpr int kMaxL = 10;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("gtoint::kernel: shell angular momentum outside [0, 10]");
}

struct CartTables {
  gh::CartPowers t[kMaxL + 1];
  constexpr CartTables() : t{} {
    for (int l = 0; l <= kMaxL; ++l) {
      int n = 0;
      for (int a = l; a >= 0; --a)
        for (int b = l - a; b >= 0; --b, ++n) {
          t[l].i[n] = static_cast<unsigned char>(a);
          t[l].j[n] = static_cast<unsigned char>(b);
          t[l].k[n] = static_cast<unsigned char>(l - a - b);
        }
      t[l].n = n;
    }
  }
};
constexpr CartTables kCart{};

}  // namespace

const gh::CartPowers& gh::cart_powers(int l) noexcept { return kCart.t[l]; }

OverlapPairData make_overlap_pair_data(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws) {
  check_l(a);
  check_l(b);
  OverlapPairData d;
  d.la = a.l;
  d.lb = b.l;
  d.ncontr_a = a.ncontr;
  d.ncontr_b = b.ncontr;
  d.ang = ang;
  for (int x = 0; x < 3; ++x) {
    d.A[x] = a.center[x];
    d.B[x] = b.center[x];
  }
  const int nab = a.ncontr * b.ncontr;
  const int ncand = (a.nprim * b.nprim + 7) & ~7;  // array stride (room for the padding)
  // p | K | PA (3) | PB (3) | wmax | w
  double* blk = ws.alloc(sz(ncand) * (9 + sz(nab)));
  double* p = blk;
  double* K = p + ncand;
  double* PA = K + ncand;
  double* PB = PA + 3 * sz(ncand);
  double* wmax = PB + 3 * sz(ncand);
  double* w = wmax + ncand;
  const double AB[3] = {d.A[0] - d.B[0], d.A[1] - d.B[1], d.A[2] - d.B[2]};
  const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  int n = 0;
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      double wm = 0.0;
      double* wk = w + sz(n) * sz(nab);
      for (int ka = 0; ka < a.ncontr; ++ka)
        for (int kb = 0; kb < b.ncontr; ++kb) {
          const double v = a.coefs[ka * a.nprim + ia] * b.coefs[kb * b.nprim + ib];
          wk[ka * b.ncontr + kb] = v;
          wm = std::max(wm, std::abs(v));
        }
      if (wm == 0.0) continue;
      const double ea = a.exps[ia], eb = b.exps[ib];
      const double pp = ea + eb, ip = 1.0 / pp;
      const double Kab = std::exp(-(ea * eb * ip) * AB2);
      if (!(Kab > 0.0)) continue;  // underflow: exact zero contribution
      p[n] = pp;
      K[n] = Kab;
      wmax[n] = wm;
      for (int x = 0; x < 3; ++x) {
        PA[sz(x) * sz(ncand) + sz(n)] = -(eb * ip) * AB[x];
        PB[sz(x) * sz(ncand) + sz(n)] = (ea * ip) * AB[x];
      }
      ++n;
    }
  // zero-weight padding up to a multiple of 8 (p = 1 keeps 1/(p + c) finite, K = 0 makes it vanish)
  const int npad = (n + 7) & ~7;
  for (int k = n; k < npad; ++k) {
    p[k] = 1.0;
    K[k] = 0.0;
    wmax[k] = 0.0;
    for (int x = 0; x < 3; ++x) {
      PA[sz(x) * sz(ncand) + sz(k)] = 0.0;
      PB[sz(x) * sz(ncand) + sz(k)] = 0.0;
    }
    for (int e = 0; e < nab; ++e) w[sz(k) * sz(nab) + sz(e)] = 0.0;
  }
  d.nprim = n;
  d.nprim_pad = npad;
  d.stride = ncand;
  d.p = p;
  d.K = K;
  d.PA = PA;
  d.PB = PB;
  d.w = w;
  d.wmax = wmax;
  return d;
}

}  // namespace gtoint::kernel
