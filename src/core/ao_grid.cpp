// Basis-function values and derivatives on grid points (gtoint/grid.hpp).
//
// chi = S(x,y,z) g(r^2): S = angular polynomial (monomial or solid harmonic), g = sum_p c_p exp(-a_p r^2).
// With R0 = g, R1 = sum_p c_p (-2 a_p) e_p, R2 = sum_p c_p (4 a_p^2) e_p (so dg/dx = x R1):
//   d_x chi  = S_x R0 + S x R1
//   d_xy chi = S_xy R0 + (S_x y + S_y x) R1 + S x y R2
//   d_xx chi = S_xx R0 + 2 S_x x R1 + S (R1 + x^2 R2)
// The polynomial and its derivatives are transformed to spherical once per point and shell; the
// contractions then only differ in R0, R1, R2.
// shortcut: scalar code, one exp per primitive and point; vectorise over points if a profile of a
// DFT run shows this routine.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gtoint/grid.hpp"
#include "math/cart2sph.hpp"

namespace gtoint {
namespace {

constexpr int kMaxCart = ncart(max_angular_momentum);

void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, int deriv, double* out) {
  if (deriv < 0 || deriv > 2) throw std::invalid_argument("gtoint::ao_values: deriv must be 0, 1 or 2");
  const int nc = ao_ncomp(deriv);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  thread_local std::vector<double> radial;  // R0, R1, R2 per contraction
  radial.resize(3 * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  double cart[10][kMaxCart], sbuf[10][2 * max_angular_momentum + 1];
  double px[max_angular_momentum + 1], py[max_angular_momentum + 1], pz[max_angular_momentum + 1];
  px[0] = py[0] = pz[0] = 1.0;

  for (std::size_t g = 0; g < npts; ++g) {
    double* row = out + g * nbf_out;
    std::size_t col = 0;
    for (std::size_t s = 0; s < nsh; ++s) {
      const ShellView sh = basis.shell(shells ? shells[s] : s);
      const int l = sh.l, nf = sh.nfunc_per_contr;
      const double x = pts[3 * g] - sh.center[0], y = pts[3 * g + 1] - sh.center[1], z = pts[3 * g + 2] - sh.center[2];
      const double r2 = x * x + y * y + z * z;

      // radial sums
      double* R = radial.data();
      std::fill(R, R + 3 * sh.ncontr, 0.0);
      for (int p = 0; p < sh.nprim; ++p) {
        const double a = sh.exps[p], e = std::exp(-a * r2);
        const double e1 = -2.0 * a * e, e2 = 4.0 * a * a * e;
        for (int k = 0; k < sh.ncontr; ++k) {
          const double c = sh.coefs[k * sh.nprim + p];
          R[3 * k] += c * e;
          R[3 * k + 1] += c * e1;
          R[3 * k + 2] += c * e2;
        }
      }

      // angular polynomial and its derivatives, cartesian components in lexicographic order
      for (int n = 1; n <= l; ++n) {
        px[n] = px[n - 1] * x;
        py[n] = py[n - 1] * y;
        pz[n] = pz[n - 1] * z;
      }
      int idx = 0;
      for (int i = l; i >= 0; --i)
        for (int j = l - i; j >= 0; --j, ++idx) {
          const int k = l - i - j;
          cart[0][idx] = px[i] * py[j] * pz[k];
          if (deriv == 0) continue;
          const double dx = i ? i * px[i - 1] : 0.0, dy = j ? j * py[j - 1] : 0.0, dz = k ? k * pz[k - 1] : 0.0;
          cart[1][idx] = dx * py[j] * pz[k];
          cart[2][idx] = px[i] * dy * pz[k];
          cart[3][idx] = px[i] * py[j] * dz;
          if (deriv == 1) continue;
          cart[4][idx] = i > 1 ? i * (i - 1) * px[i - 2] * py[j] * pz[k] : 0.0;
          cart[5][idx] = dx * dy * pz[k];
          cart[6][idx] = dx * py[j] * dz;
          cart[7][idx] = j > 1 ? px[i] * j * (j - 1) * py[j - 2] * pz[k] : 0.0;
          cart[8][idx] = px[i] * dy * dz;
          cart[9][idx] = k > 1 ? px[i] * py[j] * k * (k - 1) * pz[k - 2] : 0.0;
        }
      const double (*S)[kMaxCart] = cart;
      if (sph) {
        const math::Cart2SphRow* rows = math::cart2sph_sparse(l);
        for (int c = 0; c < nc; ++c)
          for (int m = 0; m < nf; ++m) {
            double v = 0.0;
            for (int t = 0; t < rows[m].count; ++t) v += rows[m].val[t] * cart[c][rows[m].idx[t]];
            sbuf[c][m] = v;
          }
      }
      const auto A = [&](int c, int m) { return sph ? sbuf[c][m] : S[c][m]; };

      for (int k = 0; k < sh.ncontr; ++k) {
        const double R0 = R[3 * k], R1 = R[3 * k + 1], R2 = R[3 * k + 2];
        double* o = row + col + static_cast<std::size_t>(k) * nf;
        for (int m = 0; m < nf; ++m) {
          const double s0 = A(0, m);
          o[m] = s0 * R0;
          if (deriv == 0) continue;
          const double sx = A(1, m), sy = A(2, m), sz = A(3, m);
          o[plane + m] = sx * R0 + s0 * x * R1;
          o[2 * plane + m] = sy * R0 + s0 * y * R1;
          o[3 * plane + m] = sz * R0 + s0 * z * R1;
          if (deriv == 1) continue;
          o[4 * plane + m] = A(4, m) * R0 + 2.0 * sx * x * R1 + s0 * (R1 + x * x * R2);
          o[5 * plane + m] = A(5, m) * R0 + (sx * y + sy * x) * R1 + s0 * x * y * R2;
          o[6 * plane + m] = A(6, m) * R0 + (sx * z + sz * x) * R1 + s0 * x * z * R2;
          o[7 * plane + m] = A(7, m) * R0 + 2.0 * sy * y * R1 + s0 * (R1 + y * y * R2);
          o[8 * plane + m] = A(8, m) * R0 + (sy * z + sz * y) * R1 + s0 * y * z * R2;
          o[9 * plane + m] = A(9, m) * R0 + 2.0 * sz * z * R1 + s0 * (R1 + z * z * R2);
        }
      }
      col += static_cast<std::size_t>(sh.nfunc);
    }
  }
}

}  // namespace

std::size_t ao_nbf(const Basis& basis, std::span<const std::size_t> shells) {
  std::size_t n = 0;
  for (std::size_t s : shells) {
    if (s >= basis.nshell()) throw std::out_of_range("gtoint::ao_nbf: shell index out of range");
    n += static_cast<std::size_t>(basis.shell(s).nfunc);
  }
  return n;
}

void ao_values(const Basis& basis, std::size_t npts, const double* points, int deriv, double* out) {
  eval(basis, nullptr, basis.nshell(), basis.nbf(), npts, points, deriv, out);
}

void ao_values(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
               int deriv, double* out) {
  eval(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
}

std::vector<double> ao_shell_radii(const Basis& basis, double threshold) {
  constexpr double four_pi = 12.566370614359172954;
  std::vector<double> radii(basis.nshell());
  std::vector<double> cmax;
  for (std::size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView sh = basis.shell(s);
    cmax.assign(static_cast<std::size_t>(sh.nprim), 0.0);
    double amin = sh.exps[0];
    for (int p = 0; p < sh.nprim; ++p) {
      amin = std::min(amin, sh.exps[p]);
      for (int k = 0; k < sh.ncontr; ++k) cmax[p] = std::max(cmax[p], std::abs(sh.coefs[k * sh.nprim + p]));
    }
    // |Y_lm| <= sqrt((2l+1)/4pi); a cartesian monomial is at most r^l
    const double ang = basis.angular() == Angular::Spherical ? std::sqrt((2 * sh.l + 1) / four_pi) : 1.0;
    const auto bound = [&](double r) {
      double v = 0.0;
      for (int p = 0; p < sh.nprim; ++p) v += cmax[p] * std::exp(-sh.exps[p] * r * r);
      return ang * std::pow(r, sh.l) * v;
    };
    // every term r^l exp(-a r^2) decreases beyond sqrt(l/2a), so the bound decreases beyond r0
    const double r0 = std::sqrt(sh.l / (2.0 * amin));
    if (!(bound(r0) >= threshold)) {
      // below threshold from r0 on; inside r0 each term is at most its value at its own maximum
      double peak = 0.0;
      for (int p = 0; p < sh.nprim; ++p) {
        const double rp = std::sqrt(sh.l / (2.0 * sh.exps[p]));
        peak += cmax[p] * std::pow(rp, sh.l) * std::exp(-0.5 * sh.l);
      }
      radii[s] = ang * peak < threshold ? 0.0 : r0;
      continue;
    }
    double lo = r0, hi = std::max(2.0 * r0, 1.0);
    while (bound(hi) >= threshold) { lo = hi; hi *= 2.0; }
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      (bound(mid) >= threshold ? lo : hi) = mid;
    }
    radii[s] = hi;
  }
  return radii;
}

}  // namespace gtoint
