// McMurchie-Davidson building blocks; see hermite.hpp for formulas and layouts.
#include "md/hermite.hpp"

#include <cmath>
#include <cstring>

#include "math/boys.hpp"
#include "math/boys_erfc.hpp"

namespace gtoint::md {

namespace {

constexpr int kMaxL = 10;                 // per-shell angular momentum limit (cart2sph limit)
constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;

// Powers of all cartesian components of shell l in lexicographic order.
struct CartPowers {
  int n = 0;
  int i[kMaxCart], j[kMaxCart], k[kMaxCart];
  explicit CartPowers(int l) noexcept {
    for (int a = l; a >= 0; --a)
      for (int b = l - a; b >= 0; --b) {
        i[n] = a;
        j[n] = b;
        k[n] = l - a - b;
        ++n;
      }
  }
};

}  // namespace

void hermite_e_1d(int la, int lb, double a, double b, double XAB, double* E) noexcept {
  std::memset(E, 0, e_size(la, lb) * sizeof(double));
  const double p = a + b;
  const double oo2p = 0.5 / p;
  const double XPA = -(b / p) * XAB;
  const double XPB = (a / p) * XAB;
  const double mu = a * b / p;
  auto at = [&](int i, int j) noexcept { return E + e_index(la, lb, i, j, 0); };

  at(0, 0)[0] = std::exp(-mu * XAB * XAB);
  // raise i with j = 0
  for (int i = 0; i < la; ++i) {
    const double* s = at(i, 0);
    double* d = at(i + 1, 0);
    for (int t = 0; t <= i + 1; ++t) {
      double v = XPA * s[t];  // s[i+1] == 0
      if (t > 0) v += oo2p * s[t - 1];
      if (t + 1 <= i) v += (t + 1) * s[t + 1];
      d[t] = v;
    }
  }
  // raise j for every i
  for (int i = 0; i <= la; ++i)
    for (int j = 0; j < lb; ++j) {
      const double* s = at(i, j);
      double* d = at(i, j + 1);
      const int tmax = i + j;  // s[t] = 0 for t > tmax
      for (int t = 0; t <= tmax + 1; ++t) {
        double v = (t <= tmax) ? XPB * s[t] : 0.0;
        if (t > 0) v += oo2p * s[t - 1];
        if (t + 1 <= tmax) v += (t + 1) * s[t + 1];
        d[t] = v;
      }
    }
}

void hermite_e_3d(int la, int lb, double a, double b, const double* A, const double* B, double* E) noexcept {
  const std::size_t n = e_size(la, lb);
  for (int d = 0; d < 3; ++d) hermite_e_1d(la, lb, a, b, A[d] - B[d], E + static_cast<std::size_t>(d) * n);
}

void hermite_r_seeds(int L, double alpha, double R2, double omega, double* seeds) noexcept {
  double F[math::boys_max_m + 1];
  auto add = [&](double al, double scale, bool overwrite) noexcept {
    math::boys(L, al * R2, F);
    double f = scale;
    const double m2a = -2.0 * al;
    for (int n = 0; n <= L; ++n) {
      const double v = f * F[n];
      seeds[n] = overwrite ? v : seeds[n] + v;
      f *= m2a;
    }
  };
  if (omega == 0.0) {
    add(alpha, 1.0, true);
    return;
  }
  const double w2 = omega * omega;
  const double theta2 = w2 / (alpha + w2);
  const double theta = std::sqrt(theta2);
  const double alpha_s = alpha * theta2;
  if (omega > 0.0) {
    add(alpha_s, theta, true);
  } else {  // erfc: direct short-range Boys function (no 1/r - erf cancellation)
    const double wc = alpha / (alpha + w2);
    math::boys_erfc(L, alpha * R2, theta2, wc, F);
    double f = 1.0;
    const double m2a = -2.0 * alpha;
    for (int n = 0; n <= L; ++n) {
      seeds[n] = f * F[n];
      f *= m2a;
    }
  }
}

void hermite_r_from_seeds(int L, const double* seeds, const double* PC, double* R, double* scratch) noexcept {
  const double X = PC[0], Y = PC[1], Z = PC[2];
  // Stage m holds R^m_{tuv} for t+u+v <= L-m. Stage 0 must land in R: stage m goes to R if m even.
  for (int m = L; m >= 0; --m) {
    double* dst = (m % 2 == 0) ? R : scratch;
    const double* src = (m % 2 == 0) ? scratch : R;  // stage m+1
    dst[0] = seeds[m];
    int h = 1;
    for (int N = 1; N <= L - m; ++N)
      for (int t = N; t >= 0; --t)
        for (int u = N - t; u >= 0; --u, ++h) {
          const int v = N - t - u;
          double val;
          if (t > 0) {
            val = X * src[herm_index(t - 1, u, v)];
            if (t > 1) val += (t - 1) * src[herm_index(t - 2, u, v)];
          } else if (u > 0) {
            val = Y * src[herm_index(t, u - 1, v)];
            if (u > 1) val += (u - 1) * src[herm_index(t, u - 2, v)];
          } else {
            val = Z * src[herm_index(t, u, v - 1)];
            if (v > 1) val += (v - 1) * src[herm_index(t, u, v - 2)];
          }
          dst[h] = val;
        }
  }
}

void hermite_r(int L, double alpha, const double* PC, double omega, double* R, double* scratch) noexcept {
  double seeds[math::boys_max_m + 1];
  const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
  hermite_r_seeds(L, alpha, R2, omega, seeds);
  hermite_r_from_seeds(L, seeds, PC, R, scratch);
}

void hermite_pair_expand(int la, int lb, const double* E, bool ket_sign, double* out) noexcept {
  const std::size_t n1 = e_size(la, lb);
  const double* Ex = E;
  const double* Ey = E + n1;
  const double* Ez = E + 2 * n1;
  const int L = la + lb;
  const int nh = nherm(L);
  const CartPowers pa(la), pb(lb);
  double* o = out;
  for (int ca = 0; ca < pa.n; ++ca)
    for (int cb = 0; cb < pb.n; ++cb, o += nh) {
      std::memset(o, 0, static_cast<std::size_t>(nh) * sizeof(double));
      const int ia = pa.i[ca], ja = pa.j[ca], ka = pa.k[ca];
      const int ib = pb.i[cb], jb = pb.j[cb], kb = pb.k[cb];
      const double* ex = Ex + e_index(la, lb, ia, ib, 0);
      const double* ey = Ey + e_index(la, lb, ja, jb, 0);
      const double* ez = Ez + e_index(la, lb, ka, kb, 0);
      for (int t = 0; t <= ia + ib; ++t)
        for (int u = 0; u <= ja + jb; ++u) {
          const double exy = ex[t] * ey[u];
          const bool odd_tu = ((t + u) & 1) != 0;
          for (int v = 0; v <= ka + kb; ++v) {
            const double val = exy * ez[v];
            const bool neg = ket_sign && (odd_tu != ((v & 1) != 0));
            o[herm_index(t, u, v)] = neg ? -val : val;
          }
        }
    }
}

void hermite_contract_r(int nbra, int Lbra, const double* Ebra, int nket, int Lket, const double* Eket,
                        const double* R, double* W, double* out) noexcept {
  const int nhb = nherm(Lbra), nhk = nherm(Lket);
  // W[k][h] = sum_{h'} Eket[k][h'] R[h + h']
  for (int k = 0; k < nket; ++k) {
    const double* ek = Eket + static_cast<std::size_t>(k) * static_cast<std::size_t>(nhk);
    double* w = W + static_cast<std::size_t>(k) * static_cast<std::size_t>(nhb);
    int h = 0;
    for (int N = 0; N <= Lbra; ++N)
      for (int t = N; t >= 0; --t)
        for (int u = N - t; u >= 0; --u, ++h) {
          const int v = N - t - u;
          double acc = 0.0;
          int h2 = 0;
          for (int N2 = 0; N2 <= Lket; ++N2)
            for (int t2 = N2; t2 >= 0; --t2)
              for (int u2 = N2 - t2; u2 >= 0; --u2, ++h2) {
                const double e = ek[h2];
                if (e != 0.0) acc += e * R[herm_index(t + t2, u + u2, v + N2 - t2 - u2)];
              }
          w[h] = acc;
        }
  }
  for (int i = 0; i < nbra; ++i) {
    const double* eb = Ebra + static_cast<std::size_t>(i) * static_cast<std::size_t>(nhb);
    for (int k = 0; k < nket; ++k) {
      const double* w = W + static_cast<std::size_t>(k) * static_cast<std::size_t>(nhb);
      double acc = 0.0;
      for (int h = 0; h < nhb; ++h) acc += eb[h] * w[h];
      out[static_cast<std::size_t>(i) * static_cast<std::size_t>(nket) + static_cast<std::size_t>(k)] = acc;
    }
  }
}

void hermite_contract_e3_r(int la, int lb, const double* E, const double* R, double* out) noexcept {
  const std::size_t n1 = e_size(la, lb);
  const double* Ex = E;
  const double* Ey = E + n1;
  const double* Ez = E + 2 * n1;
  const CartPowers pa(la), pb(lb);
  double* o = out;
  for (int ca = 0; ca < pa.n; ++ca)
    for (int cb = 0; cb < pb.n; ++cb, ++o) {
      const int ia = pa.i[ca], ja = pa.j[ca], ka = pa.k[ca];
      const int ib = pb.i[cb], jb = pb.j[cb], kb = pb.k[cb];
      const double* ex = Ex + e_index(la, lb, ia, ib, 0);
      const double* ey = Ey + e_index(la, lb, ja, jb, 0);
      const double* ez = Ez + e_index(la, lb, ka, kb, 0);
      double acc = 0.0;
      for (int t = 0; t <= ia + ib; ++t) {
        double acc_t = 0.0;
        for (int u = 0; u <= ja + jb; ++u) {
          double acc_u = 0.0;
          for (int v = 0; v <= ka + kb; ++v) acc_u += ez[v] * R[herm_index(t, u, v)];
          acc_t += ey[u] * acc_u;
        }
        acc += ex[t] * acc_t;
      }
      *o = acc;
    }
}

}  // namespace gtoint::md
