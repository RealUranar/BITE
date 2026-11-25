// Screening quantities for the whole-tensor drivers (see screening.hpp).
#include "drivers/screening.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "integrals/kernels.hpp"

namespace gtoint::drv {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kE = 2.71828182845904523536;
constexpr double kDelta = 0.2;  // envelope exponent reduction for l > 0 (see header)

double dist2(const double* a, const double* b) {
  const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
  return x * x + y * y + z * z;
}

}  // namespace

Envelope shell_envelope(const ShellView& s, Angular ang) {
  Envelope e;
  e.l = s.l;
  for (int d = 0; d < 3; ++d) e.C[d] = s.center[d];
  const bool sph = ang == Angular::Spherical;
  const int l = s.l;
  const double cl = sph ? std::sqrt((2.0 * l + 1.0) / (4.0 * kPi)) : 1.0;
  const double delta = l > 0 ? kDelta : 0.0;
  double amin = 0.0;
  bool any = false;
  for (int p = 0; p < s.nprim; ++p) {
    bool nz = false;
    for (int k = 0; k < s.ncontr; ++k) nz = nz || s.coefs[k * s.nprim + p] != 0.0;
    if (!nz) continue;
    amin = any ? std::min(amin, s.exps[p]) : s.exps[p];
    any = true;
  }
  if (!any) {
    e.M = 0.0;
    e.alpha = 1.0;
    return e;
  }
  e.alpha = (1.0 - delta) * amin;
  // far-field multipole (estimate only)
  e.l_eff = sph ? l : l % 2;
  const double mpow = 0.5 * (l + e.l_eff + 3);  // int_0^inf r^{l+l_eff+2} e^{-a r^2} dr = Gamma(mpow)/(2 a^mpow)
  const double mpref = sph ? std::sqrt(4.0 * kPi / (2.0 * l + 1.0)) : 4.0 * kPi / std::sqrt(2.0 * e.l_eff + 1.0);
  const double gmp = std::tgamma(mpow);
  double Mmax = 0.0, mom = 0.0;
  for (int k = 0; k < s.ncontr; ++k) {
    double m = 0.0, q = 0.0;
    for (int p = 0; p < s.nprim; ++p) {
      const double c = std::fabs(s.coefs[k * s.nprim + p]);
      if (c == 0.0) continue;
      const double a = s.exps[p];
      const double fac = l > 0 ? std::pow(l / (2.0 * kE * delta * a), 0.5 * l) : 1.0;
      m += c * fac;
      q += c * gmp / (2.0 * std::pow(a, mpow));
    }
    Mmax = std::max(Mmax, m);
    mom = std::max(mom, q);
  }
  e.M = cl * Mmax;
  e.moment = mpref * mom;
  return e;
}

PairEnvelope pair_envelope(const Envelope& a, const Envelope& b) {
  PairEnvelope r;
  r.p = a.alpha + b.alpha;
  for (int d = 0; d < 3; ++d) r.P[d] = (a.alpha * a.C[d] + b.alpha * b.C[d]) / r.p;
  const double mu = a.alpha * b.alpha / r.p;
  r.W = a.M * b.M * std::exp(-mu * dist2(a.C, b.C));
  r.S = r.W * std::pow(kPi / r.p, 1.5);
  return r;
}

double overlap3_bound(const PairEnvelope& ab, const Envelope& c) {
  if (ab.W == 0.0 || c.M == 0.0) return 0.0;
  const double g = c.alpha, s = ab.p + g;
  return ab.W * c.M * std::pow(kPi / s, 1.5) * std::exp(-ab.p * g / s * dist2(ab.P, c.C));
}

double schwarz_envelope(const PairEnvelope& ab) {
  // self-repulsion of exp(-p r^2): 2 pi^{5/2} / (p p sqrt(p + p))
  return ab.W * std::sqrt(2.0 * std::pow(kPi, 2.5) / (ab.p * ab.p * std::sqrt(2.0 * ab.p)));
}

double schwarz_pair(const kernel::ShellPairData& ab, double omega, kernel::Workspace& ws) {
  if (ab.nprim == 0) return 0.0;
  kernel::Workspace::Scope scope(ws);
  const std::size_t n = static_cast<std::size_t>(ab.nrows);
  double* blk = ws.alloc(n * n);
  kernel::coulomb_4c(ab, ab, omega, ws, blk, 0.0);  // no primitive-quartet screening: exact diagonal
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r) m = std::max(m, std::fabs(blk[r * n + r]));
  return std::sqrt(m);
}

double schwarz_aux(const kernel::ShellPairData& p, double omega, kernel::Workspace& ws) {
  if (p.nprim == 0) return 0.0;
  kernel::Workspace::Scope scope(ws);
  const std::size_t n = static_cast<std::size_t>(p.ncontr_a) * static_cast<std::size_t>(p.nfa);
  double* blk = ws.alloc(n * n);
  kernel::coulomb_2c(p, p, omega, ws, blk);
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r) m = std::max(m, std::fabs(blk[r * n + r]));
  return std::sqrt(m);
}

double estimate_3c(const PairEnvelope& ab, double qab, const Envelope& p, double qp, double omega,
                   double threshold) {
  const double schwarz = qab * qp;
  if (!(schwarz > threshold) || threshold <= 0.0) return schwarz;
  const double L = std::log(schwarz / threshold);
  const double r_ab = std::sqrt(L / ab.p);
  double g = p.alpha;
  if (omega != 0.0) g = g * omega * omega / (g + omega * omega);
  const double r_p = std::sqrt(L / g);
  const double R = std::sqrt(dist2(ab.P, p.C));
  const double Rp = R - r_ab;
  if (Rp <= r_p) return schwarz;
  if (omega < 0.0) return 0.0;  // short-range potential of P has decayed over the bra
  const double est = ab.S * p.moment / std::pow(Rp, p.l_eff + 1);
  return std::min(schwarz, est);
}

}  // namespace gtoint::drv
