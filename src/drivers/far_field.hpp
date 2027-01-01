// Far field of the density-fitted Coulomb matrix (ExecOptions::far_field; internal header), after the multipole-accelerated
// RI-J of Sierka, Hogekamp and Ahlrichs, J. Chem. Phys. 118, 9136 (2003), doi:10.1063/1.1567253.
//
// Outside its charge a spherical auxiliary shell is a pure multipole of degree l at its centre, a primitive pair of orbital
// functions a sum of multipoles of degree <= la + lb at its centre P. The latter are shifted to the nearest auxiliary centre A,
// so that all pairs of A act on (or feel) a distant centre C through one expansion. With the solid harmonics
//   R_lm = r^l P_lm(cos t) e^(im f) / (l + m)!,   I_lm = (l - m)! P_lm(cos t) e^(im f) / r^(l + 1),
//   R_lm(a + b) = sum R_jk(a) R_(l-j)(m-k)(b),    I_lm(r - s) = sum conj(R_jk(s)) I_(l+j)(m+k)(r)  (|s| < |r|)
// the moments M = <rho|R(r - A)> of the pairs and X of the auxiliary functions about C interact with
//   sum_jk sum_lm conj(M_jk) (-1)^l conj(X_lm) I_(j+l)(k+m)(C - A).
// What is far depends on the geometry and the exponents only: gamma and J leave out the same pairs of a density's and an
// auxiliary multipole, so that J stays the derivative of the fitted Coulomb energy.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"

namespace bite::drv::ctr {

class FarField {
 public:
  static constexpr int kDegree = 16, kAux = 5, kPair = 8;  // highest degrees: the pairs' expansions, auxiliary shells, la + lb
  static constexpr int kClasses = 12;                      // of pairs, by their reach, as that of a smallest exponent
  static constexpr double kExtent = 2.0;                   // of a pair about its centre A at most, bohr
  static constexpr size_t size(int l) { return static_cast<size_t>((l + 1) * (l + 1)); }
  static constexpr size_t kLen = 2 * (kDegree + 1) * (kDegree + 1);  // doubles of an expansion: real, then imaginary parts [l (l + 1) + m]
  /// Centre and class of a pair (class -1: every auxiliary shell is near)
  struct Place {
    std::uint32_t at = 0;
    int cls = -1;
    bool operator==(const Place&) const = default;
  };

  /// Off (on() false) unless there is something far: set in J-engine order, eps the relative accuracy (at least 1e-16: the
  /// searches for the distances below would not end for tiny values)
  FarField(const Shells& O, const kernel::JAuxSet& set, double eps, int nthreads) : O_(O), set_(set), eps_(std::max(eps, 1e-16)), nt_(nthreads) {
    if (!(eps > 0) || set.ang != Angular::Spherical) return;
    // the auxiliary shells by centre, with their charge-like amplitudes sum_k c_k (pi / q_k)^(3/2)
    amp_.assign(set.size(), 0.0);
    std::vector<double> qmin(set.size(), 0.0);
    for (size_t t = 0; t < set.size(); ++t) {
      const kernel::ShellPairData& c = *set.cs[t];
      const std::array<double, 3> r{c.A[0], c.A[1], c.A[2]};
      size_t a = std::find(at_.begin(), at_.end(), r) - at_.begin();
      if (a == at_.size()) at_.push_back(r), shells_.emplace_back();
      shells_[a].push_back(static_cast<std::uint32_t>(t));
      if (c.ncontr_a != 1 || c.nprim == 0 || c.la > kAux) continue;  // amplitude 0: near
      qmin[t] = *std::min_element(c.p, c.p + c.nprim);
      for (int k = 0; k < c.nprim; ++k) amp_[t] += c.wj[k] * std::pow(std::numbers::pi / c.p[k], 1.5);
    }
    low_.resize(O.size()), near_.resize(O.size());
    for (size_t i = 0; i < O.size(); ++i) {
      low_[i] = *std::min_element(O.v[i].exps, O.v[i].exps + O.v[i].nprim), lo_ = std::max(lo_, O.v[i].l);
      near_[i] = nearest({O.v[i].center[0], O.v[i].center[1], O.v[i].center[2]});
    }
    for (double q : qmin)
      if (q > 0) qmin_ = std::min(qmin_, q);
    if (2 * lo_ > kPair || qmin_ == 1e300) return;
    double converged[kAux + 1];
    for (int l = 0; l <= kAux; ++l) {
      for (converged[l] = 2 * kExtent; degree(converged[l], l) > kDegree;) converged[l] += 0.1;
      for (int L = 0; L <= 2 * lo_; ++L) boys_[L][l] = boys_far(L + l);
    }
    rmin_ = converged[0];
    for (int e = 0; e < kClasses; ++e) inverse_[e] = inverse(kExtent, 2 * lo_, 2 * *std::min_element(low_.begin(), low_.end())) / std::pow(1.3, e);
    // the squared distance from which shell t is far for class e, the first such class of the pairs of A (kClasses: none)
    const size_t na = at_.size(), n = set.size();
    std::vector<double> reach(n * kClasses, 1e300);
    for (size_t t = 0; t < n; ++t)
      for (int e = 0; e < kClasses && amp_[t] != 0; ++e)
        reach[t * kClasses + e] = std::max(converged[set.l[t]] * converged[set.l[t]], boys_[2 * lo_][set.l[t]] * (inverse_[e] + 1 / qmin[t]));
    first_.assign(na * n, kClasses);
    parallel_for(na, nt_, [&](size_t a, ThreadState&) {
      for (size_t c = 0; c < na; ++c) {
        const double r2 = distance2(at_[a], at_[c]);
        for (std::uint32_t t : shells_[c])
          first_[a * n + t] = static_cast<std::uint8_t>(std::partition_point(&reach[t * kClasses], &reach[t * kClasses] + kClasses, [&](double x) { return r2 < x; }) - &reach[t * kClasses]);
      }
    });
    on_ = std::any_of(first_.begin(), first_.end(), [](std::uint8_t e) { return e < kClasses; });
    for (int l = 0; l <= kAux; ++l) {  // moments of degree l of the shell's functions for amplitude 1
      const kernel::KetTable& k = kernel::ket_table(l, Angular::Spherical);
      for (int g = 0; g < k.ngroups[0]; ++g)
        for (int e = k.groups[0][g].begin; e < k.groups[0][g].end; ++e)
          for (int m = 0; m <= l; ++m)
            aux_[l][k.f[e]][m] += k.val[e] * derivative(l, m, k.groups[0][g].hx, k.groups[0][g].hy, k.groups[0][g].hz);
    }
    for (int L = 0; L <= 2 * lo_; ++L)
      for (int t = 0; t <= L; ++t)
        for (int u = 0; u <= L - t; ++u)
          for (int v = 0; v <= L - t - u; ++v) {
            herm_[L].push_back({t + u + v, {}});
            for (int m = 0; m <= t + u + v; ++m) herm_[L].back().d[m] = derivative(t + u + v, m, t, u, v);
          }
  }

  bool on() const { return on_; }
  size_t centres() const { return at_.size(); }

  /// The auxiliary shells that are near the pairs of p, ascending
  void near(const Place& p, std::vector<std::uint32_t>& out) const {
    out.clear();
    for (std::uint32_t t = 0; t < set_.size(); ++t)
      if (p.cls < first_[p.at * set_.size() + t]) out.push_back(t);
  }

  Place place(PairIJ pr) const {
    const ShellView &a = O_.v[pr.i], &b = O_.v[pr.j];
    Place best;
    const double r2 = distance2({a.center[0], a.center[1], a.center[2]}, {b.center[0], b.center[1], b.center[2]});
    const auto between = [&](double p, double q) {
      std::array<double, 3> r;
      for (int x = 0; x < 3; ++x) r[x] = (p * a.center[x] + q * b.center[x]) / (p + q);
      return r;
    };
    // the centre nearest to the most diffuse product or to one of the shells. A product with the factor K counts with
    // K^(1/12) of its distance: that is what the expansion's truncated terms lose
    double off = 1e300;
    for (std::uint32_t c : {near_[pr.i], near_[pr.j], nearest(between(low_[pr.i], low_[pr.j]))}) {
      double d = 0;
      for (int i = 0; i < a.nprim && d < off; ++i)
        for (int j = 0; j < b.nprim; ++j) {
          const double p = a.exps[i], q = b.exps[j];
          d = std::max(d, std::sqrt(distance2(between(p, q), at_[c])) * std::exp(-p * q / (p + q) * r2 / 12));
        }
      if (d < off) off = d, best.at = c;
    }
    if (off > kExtent) return best;
    const double x = inverse(off, a.l + b.l, low_[pr.i] + low_[pr.j]);
    for (best.cls = 0; best.cls + 1 < kClasses && x <= inverse_[best.cls + 1];) ++best.cls;
    return best;
  }

  /// M += the moments about A of the pair with the Hermite density Dh (orders m >= 0)
  void add_moments(const kernel::ShellPairData& ab, const Place& at, const double* Dh, double* M) const {
    double p[2 * size(kPair)], R[kLen];
    for (int k = 0; k < ab.nprim; ++k) {
      const double c = std::pow(std::numbers::pi / ab.p[k], 1.5);
      std::fill(p, p + 2 * size(ab.L), 0.0);
      for (int h = 0; h < ab.nherm; ++h) {
        const Hermite& H = herm_[ab.L][h];
        for (int m = 0; m <= H.l; ++m)
          p[id(H.l, m)] += c * Dh[k * ab.nherm + h] * H.d[m].real(), p[size(ab.L) + id(H.l, m)] += c * Dh[k * ab.nherm + h] * H.d[m].imag();
      }
      mirror(ab.L, p, p + size(ab.L));
      const int top = shift(ab, k, at, R);
      for (int l = 0; l <= ab.L; ++l)
        for (int m = -l; m <= l; ++m) {
          const double re = p[id(l, m)], im = p[size(ab.L) + id(l, m)];
          for (int j = l; j <= std::max(l, top) && (re != 0 || im != 0); ++j) {
            const double* __restrict r = R + id(j - l, 0);
            double* __restrict o = M + id(j, 0);
            for (int i = std::max(0, m - (j - l)); i <= m + (j - l); ++i) {
              o[i] += re * r[i - m] - im * r[kLen / 2 + i - m];
              o[kLen / 2 + i] += re * r[kLen / 2 + i - m] + im * r[i - m];
            }
          }
        }
    }
  }

  /// Vh += the Hermite potentials of the pair in the local expansion N about A (all orders)
  void add_potential(const kernel::ShellPairData& ab, const Place& at, const double* N, double* Vh) const {
    double p[2 * size(kPair)], R[kLen];
    for (int k = 0; k < ab.nprim; ++k) {
      const double c = std::pow(std::numbers::pi / ab.p[k], 1.5);
      const int top = shift(ab, k, at, R);
      for (int l = 0; l <= ab.L; ++l)
        for (int m = 0; m <= l; ++m) {
          double re = 0, im = 0;
          for (int j = l; j <= std::max(l, top); ++j) {
            const double *r = R + id(j - l, 0), *n = N + id(j, 0);
            for (int i = m - (j - l); i <= m + (j - l); ++i) {
              re += r[i - m] * n[i] + r[kLen / 2 + i - m] * n[kLen / 2 + i];
              im += r[i - m] * n[kLen / 2 + i] - r[kLen / 2 + i - m] * n[i];
            }
          }
          p[id(l, m)] = c * re, p[size(ab.L) + id(l, m)] = c * im;
        }
      for (int h = 0; h < ab.nherm; ++h) {
        const Hermite& H = herm_[ab.L][h];
        for (int m = 0; m <= H.l; ++m)
          Vh[k * ab.nherm + h] += (m ? 2 : 1) * (H.d[m].real() * p[id(H.l, m)] + H.d[m].imag() * p[size(ab.L) + id(H.l, m)]);
      }
    }
  }

  /// gamma[set.col] += the far part, from the moments M[centre][class] of all pairs (overwritten)
  void density(double* M, double* gamma) const {
    parallel_for(at_.size(), nt_, [&](size_t a, ThreadState&) {
      double* m = M + a * kClasses * kLen;
      for (int e = kClasses - 1; e >= 0; --e) {
        mirror(kDegree, m + e * kLen, m + e * kLen + kLen / 2);
        for (size_t i = 0; e + 1 < kClasses && i < kLen; ++i) m[e * kLen + i] += m[(e + 1) * kLen + i];
      }
    });
    parallel_for(at_.size(), nt_, [&](size_t c, ThreadState&) {
      std::vector<std::array<std::complex<double>, kAux + 1>> g(shells_[c].size());
      for (size_t a = 0; a < at_.size(); ++a) translate(a, c, [&](int e, int la, int L, const double* I, const double* Ii) {
        std::complex<double> v[kAux + 1][kAux + 1];
        const double *mr = M + (a * kClasses + e) * kLen, *mi = mr + kLen / 2;
        for (int l = 0; l <= la; ++l)
          for (int m = 0; m <= l; ++m) {
            double re[4] = {}, im[4] = {};
            for (int j = 0; j <= L; ++j) {
              const double *__restrict i0 = I + id(j + l, m), *__restrict i1 = Ii + id(j + l, m), *__restrict m0 = mr + id(j, 0),
                           *__restrict m1 = mi + id(j, 0);
              int k = -j;
              for (; k + 3 <= j; k += 4)
                for (int s = 0; s < 4; ++s) {
                  re[s] += m0[k + s] * i0[k + s] + m1[k + s] * i1[k + s];
                  im[s] += m0[k + s] * i1[k + s] - m1[k + s] * i0[k + s];
                }
              for (; k <= j; ++k) re[0] += m0[k] * i0[k] + m1[k] * i1[k], im[0] += m0[k] * i1[k] - m1[k] * i0[k];
            }
            v[l][m] = {(re[0] + re[1]) + (re[2] + re[3]), (im[0] + im[1]) + (im[2] + im[3])};
          }
        for (size_t i = 0; i < shells_[c].size(); ++i)
          if (const std::uint32_t t = shells_[c][i]; first_[a * set_.size() + t] == e)
            for (int m = 0; m <= set_.l[t]; ++m) g[i][m] += v[set_.l[t]][m];
      });
      for (size_t i = 0; i < shells_[c].size(); ++i) {
        const std::uint32_t t = shells_[c][i];
        const int l = set_.l[t];
        for (int f = 0; f <= 2 * l && l <= kAux; ++f)
          for (int m = 0; m <= l; ++m)
            gamma[set_.col[t] + f] += (l % 2 ? -1 : 1) * (m ? 2 : 1) * amp_[t] * (aux_[l][f][m].real() * g[i][m].real() + aux_[l][f][m].imag() * g[i][m].imag());
      }
    });
  }

  /// The local expansions [centre][class] of the auxiliary density coef for add_potential
  std::vector<double> potential(const double* coef) const {
    std::vector<std::array<std::complex<double>, kAux + 1>> x(set_.size());
    for (size_t t = 0; t < x.size(); ++t)
      for (int l = set_.l[t], f = 0; f <= 2 * l && l <= kAux; ++f)
        for (int m = 0; m <= l; ++m) x[t][m] += amp_[t] * coef[set_.col[t] + f] * aux_[l][f][m];
    std::vector<double> N(at_.size() * kClasses * kLen);
    parallel_for(at_.size(), nt_, [&](size_t a, ThreadState&) {
      double* n = N.data() + a * kClasses * kLen;
      for (size_t c = 0; c < at_.size(); ++c) translate(a, c, [&](int e, int la, int L, const double* I, const double* Ii) {
        double X[2 * size(kAux)] = {}, *Xi = X + size(kAux);
        for (std::uint32_t t : shells_[c])
          if (first_[a * set_.size() + t] == e)
            for (int m = 0; m <= set_.l[t]; ++m) X[id(set_.l[t], m)] += x[t][m].real(), Xi[id(set_.l[t], m)] += x[t][m].imag();
        mirror(la, X, Xi);
        double *o0 = n + e * kLen, *o1 = o0 + kLen / 2;
        for (int l = 0; l <= la; ++l)
          for (int m = -l; m <= l; ++m) {
            const double sr = l % 2 ? -X[id(l, m)] : X[id(l, m)], si = l % 2 ? -Xi[id(l, m)] : Xi[id(l, m)];
            for (int j = 0; j <= L; ++j) {
              const double *__restrict i0 = I + id(j + l, m), *__restrict i1 = Ii + id(j + l, m);
              double *__restrict r = o0 + id(j, 0), *__restrict q = o1 + id(j, 0);
              for (int k = 0; k <= j; ++k) r[k] += sr * i0[k] + si * i1[k], q[k] += sr * i1[k] - si * i0[k];
            }
          }
      });
      for (int e = 0; e < kClasses; ++e) {
        mirror(kDegree, n + e * kLen, n + e * kLen + kLen / 2);
        for (size_t i = 0; e > 0 && i < kLen; ++i) n[e * kLen + i] += n[(e - 1) * kLen + i];
      }
    });
    return N;
  }

 private:
  struct Hermite {
    int l;                                  // t + u + v
    std::complex<double> d[kPair + 1];      // d^(t+u+v) R_lm(0), m >= 0
  };

  static constexpr int id(int l, int m) { return l * (l + 1) + m; }
  static double distance2(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
  }
  std::uint32_t nearest(const std::array<double, 3>& r) const {
    size_t c = 0;
    double best = 1e300;
    for (size_t a = 0; a < at_.size(); ++a)
      if (const double d = distance2(at_[a], r); d < best) best = d, c = a;
    return static_cast<std::uint32_t>(c);
  }

  /// 1 / b of the class of a pair of extent off, total degree L and smallest exponent p: for every auxiliary shell of degree l
  /// and exponent q, the distance off + sqrt(T(L + l) (1/p + 1/q)) from which their charges do not overlap is within
  /// sqrt(T(highest L + l) (1/b + 1/q)), T = boys_
  double inverse(double off, int L, double p) const {
    double x = 0;
    for (int l = 0; l <= kAux; ++l) x = std::max(x, boys_[L][l] / boys_[2 * lo_][l]);
    const double T = boys_[2 * lo_][0];
    return off * off / T + 2 * off * std::sqrt(x * (1 / p + 1 / qmin_) / T) + x / p;
  }

  /// T from which F_n(T) is its asymptotic form to eps: Q(n + 1/2, T) <= eps
  double boys_far(int n) const {
    for (double T = 1;; T += 0.25) {
      double q = std::erfc(std::sqrt(T)), t = 2 * std::sqrt(T / std::numbers::pi) * std::exp(-T);
      for (int i = 1; i <= n; ++i) q += t, t *= T / (i + 0.5);
      if (q <= eps_) return T;
    }
  }

  /// Degree from which the expansion of a pair of extent kExtent at distance r is exact to eps in its l-th derivatives
  int degree(double r, int l) const {
    double x = 1;
    for (int L = 0; L <= kDegree; ++L)
      if (x *= kExtent / r * (L + 1 + l) / (L + 1); x <= eps_) return L;
    return kDegree + 1;
  }

  /// R(P_k - A) up to the degree returned: what the nearest far centre still sees of this offset
  int shift(const kernel::ShellPairData& ab, int k, const Place& at, double* R) const {
    const double s[3] = {ab.Px[k] - at_[at.at][0], ab.Py[k] - at_[at.at][1], ab.Pz[k] - at_[at.at][2]};
    const double r = std::hypot(s[0], s[1], s[2]);
    const int top = r == 0 ? 0 : std::min(kDegree, degree(rmin_ * kExtent / r, kAux));
    solid<true>(top, s, R, R + kLen / 2);
    return top;
  }

  /// f(e, highest l, degree, I(C - A)) for the classes e of pairs of centre a that are the first far ones of shells of centre c
  template <class F>
  void translate(size_t a, size_t c, F&& f) const {
    int la[kClasses], top = -1;
    std::fill(la, la + kClasses, -1);
    for (std::uint32_t t : shells_[c])
      if (const int e = first_[a * set_.size() + t]; e < kClasses) la[e] = std::max(la[e], set_.l[t]), top = std::max(top, set_.l[t]);
    if (top < 0) return;
    const double r[3] = {at_[c][0] - at_[a][0], at_[c][1] - at_[a][1], at_[c][2] - at_[a][2]};
    const int L = degree(std::sqrt(distance2(at_[a], at_[c])), top);
    double I[2 * size(kDegree + kAux)];
    solid<false>(L + top, r, I, I + size(kDegree + kAux));
    for (int e = 0; e < kClasses; ++e)
      if (la[e] >= 0) f(e, la[e], L, I, I + size(kDegree + kAux));
  }

  /// The orders m < 0 of a real density's or potential's expansion from the others: (-1)^m conj
  static void mirror(int L, double* re, double* im) {
    for (int l = 1; l <= L; ++l)
      for (int m = 1; m <= l; ++m) re[id(l, -m)] = m % 2 ? -re[id(l, m)] : re[id(l, m)], im[id(l, -m)] = m % 2 ? im[id(l, m)] : -im[id(l, m)];
  }

  template <bool Regular>
  static void solid(int L, const double* r, double* re, double* im) {
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2], f = Regular ? 1 : 1 / r2;
    re[0] = Regular ? 1 : std::sqrt(f), im[0] = 0;
    for (int l = 1; l <= L; ++l) {
      const double c = Regular ? 0.5 / l : (2 * l - 1) * f, u = re[id(l - 1, l - 1)], v = im[id(l - 1, l - 1)];
      re[id(l, l)] = c * (r[0] * u - r[1] * v), im[id(l, l)] = c * (r[0] * v + r[1] * u);
      for (int m = 0; m < l; ++m) {
        const double d = Regular ? 1.0 / ((l + m) * (l - m)) : f, a = d * (2 * l - 1) * r[2],
                     b = m + 2 > l ? 0 : d * (Regular ? r2 : (l - 1) * (l - 1) - m * m);
        re[id(l, m)] = a * re[id(l - 1, m)] - (b != 0 ? b * re[id(l - 2, m)] : 0);
        im[id(l, m)] = a * im[id(l - 1, m)] - (b != 0 ? b * im[id(l - 2, m)] : 0);
      }
    }
    mirror(L, re, im);
  }

  /// d^t/dx^t d^u/dy^u d^v/dz^v R_lm at 0, t + u + v = l:
  /// d/dz R_lm = R_(l-1)m, d/dx R_lm = (R_(l-1)(m-1) - R_(l-1)(m+1)) / 2, d/dy R_lm = i (R_(l-1)(m-1) + R_(l-1)(m+1)) / 2
  static std::complex<double> derivative(int l, int m, int t, int u, int v) {
    if (std::abs(m) > l) return 0;
    if (l == 0) return 1;
    if (v > 0) return derivative(l - 1, m, t, u, v - 1);
    const std::complex<double> a = derivative(l - 1, m - 1, t - (t > 0), u - (t == 0), v),
                               b = derivative(l - 1, m + 1, t - (t > 0), u - (t == 0), v);
    return t > 0 ? 0.5 * (a - b) : std::complex<double>(0, 0.5) * (a + b);
  }

  const Shells& O_;
  const kernel::JAuxSet& set_;
  double eps_, rmin_ = 0, qmin_ = 1e300, inverse_[kClasses] = {}, boys_[kPair + 1][kAux + 1] = {};
  int nt_, lo_ = 0;  // highest l of the orbitals
  bool on_ = false;
  std::vector<std::array<double, 3>> at_;             // the centres
  std::vector<std::vector<std::uint32_t>> shells_;    // their auxiliary shells
  std::vector<double> amp_;
  std::vector<double> low_;                           // smallest exponent of every orbital shell
  std::vector<std::uint32_t> near_;                   // its centre
  std::vector<std::uint8_t> first_;                   // [A][auxiliary shell]
  std::complex<double> aux_[kAux + 1][2 * kAux + 1][kAux + 1] = {};  // [l][function][m >= 0]
  std::vector<Hermite> herm_[kPair + 1];              // by la + lb
};

}  // namespace bite::drv::ctr
