// ECP integrals (bite/ecp.hpp): exact identities, an independent brute-force quadrature oracle, invariances,
// finite-difference gradients and thread-count reproducibility. No external ECP code is used (none available).
//
// Tolerances (relative to the largest |element| of the matrix / gradient):
//  * exact checks (purely local power-2 potential = c * three-centre overlap; one-centre channels; analytic radial
//    integrals for powers 0 and 1): 1e-12;
//  * oracle: brute-force quadrature about the ECP centre (composite Gauss-Legendre radial rule x product angular
//    rule, function values from ao_values, projections onto real Y_lm done numerically, every radial node
//    summed separately to keep rounding at 1e-15). Each oracle run is first shown to be converged (two grids
//    agree to 5e-13; measured 1e-15 .. 7e-15), then the library must agree with the finer grid to 1e-12
//    (measured <= 5e-15; printed with MESSAGE);
//  * hermiticity exact; rotation / translation invariance 1e-12; gradient vs. 4-point central differences 1e-9.
#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <tuple>
#include <vector>

#include "common/geometry.hpp"
#include "bite/basis_io.hpp"
#include "bite/drivers.hpp"
#include "bite/ecp.hpp"
#include "bite/grid.hpp"
#include "integrals/ecp_kernel.hpp"

using namespace bite;
using bite::testing::DVec;
using bite::testing::kPi;
using bite::testing::Mat3;
using bite::testing::Vec3;

namespace {

Shell shell(int l, Vec3 c, std::vector<double> e, std::vector<double> d, int ncontr = 1, int atom = -1) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = std::move(e);
  s.coefficients = std::move(d);
  s.ncontr = ncontr;
  s.atom = atom;
  return s;
}

EcpCenter center(Vec3 pos, int atom, int lmax, std::vector<EcpTerm> local, std::vector<std::vector<EcpTerm>> semi) {
  EcpCenter c;
  c.position = pos;
  c.atom = atom;
  c.potential.lmax = lmax;
  c.potential.local = std::move(local);
  c.potential.semilocal = std::move(semi);
  return c;
}

// A made-up potential with powers 0, 1 and 2 in every part (lmax <= 5).
EcpCenter mixed_center(Vec3 pos, int atom, int lmax) {
  std::vector<std::vector<EcpTerm>> semi;
  for (int l = 0; l < lmax; ++l)
    semi.push_back({{l % 3, 1.3 + 0.7 * l, 4.0 - 1.5 * l}, {2, 0.8 + 0.3 * l, 1.2 + 0.4 * l}, {(l + 1) % 3, 2.6, -0.9}});
  return center(pos, atom, lmax, {{1, 1.7, -2.4}, {0, 3.1, 0.8}, {2, 0.9, -0.6}}, semi);
}

// The real def2 ECP of Rb (ECP28MWB), from occ/share/basis/def2-svp.json (Basis Set Exchange data).
EcpCenter rb_center(Vec3 pos, int atom) {
  return center(pos, atom, 3, {{2, 3.8431140, -12.3169000}},
                {{{2, 5.0365510, 89.5001980}, {2, 1.9708490, 0.4937610}, {2, 3.8431140, 12.3169000}},
                 {{2, 4.2583410, 58.5689740}, {2, 1.4707090, 0.4317910}, {2, 3.8431140, 12.3169000}},
                 {{2, 3.0231270, 26.2248980}, {2, 0.6503830, 0.9628390}, {2, 3.8431140, 12.3169000}}});
}

double maxabs(const DVec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}
double maxdiff(const DVec& a, const DVec& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

void gauss_legendre(int n, DVec& x, DVec& w) {  // independent of the library's
  x.resize(static_cast<std::size_t>(n));
  w.resize(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), dp = 0.0;
    for (int it = 0; it < 200; ++it) {
      double p0 = 1.0, p1 = 0.0;
      for (int k = 1; k <= n; ++k) {
        const double p2 = p1;
        p1 = p0;
        p0 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p2) / k;
      }
      dp = n * (z * p0 - p1) / (z * z - 1.0);
      const double dz = p0 / dp;
      z -= dz;
      if (std::abs(dz) < 1e-16) break;
    }
    x[static_cast<std::size_t>(i)] = z;
    w[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - z * z) * dp * dp);
  }
}

double radial_fn(const std::vector<EcpTerm>& t, double r) {
  double s = 0.0;
  for (const EcpTerm& e : t) s += e.coefficient * std::pow(r, e.power - 2) * std::exp(-e.exponent * r * r);
  return s;
}

// Brute-force <mu|U_C|nu>: radial composite Gauss-Legendre on [0, rmax] (npan panels x ng points) times a product
// angular rule (nt Gauss-Legendre points in cos theta x np points in phi). Projections onto real Y_lm are numerical;
// the Y_lm come from ao_values of a Raw spherical basis at the origin (exponent 1e-30) evaluated on the unit sphere.
DVec oracle(const Basis& b, const EcpCenter& c, int npan, int ng, int nt, int np, double rmax = 9.0) {
  const std::size_t n = b.nbf();
  DVec M(n * n, 0.0), tx, tw, rx, rw;
  gauss_legendre(nt, tx, tw);
  gauss_legendre(ng, rx, rw);
  DVec u, wa;
  for (int i = 0; i < nt; ++i)
    for (int j = 0; j < np; ++j) {
      const double ct = tx[static_cast<std::size_t>(i)], st = std::sqrt(1.0 - ct * ct), ph = 2.0 * kPi * j / np;
      u.insert(u.end(), {st * std::cos(ph), st * std::sin(ph), ct});
      wa.push_back(tw[static_cast<std::size_t>(i)] * 2.0 * kPi / np);
    }
  const std::size_t na = wa.size();
  const int L = c.potential.lmax;
  DVec Y;
  std::size_t ny = 0;
  if (L > 0) {
    std::vector<Shell> ys;
    for (int l = 0; l < L; ++l) ys.push_back(shell(l, {0, 0, 0}, {1e-30}, {1.0}));
    const Basis yb(ys, Angular::Spherical, Normalization::Raw);
    ny = yb.nbf();
    Y.resize(na * ny);
    ao_values(yb, na, u.data(), 0, Y.data());
  }
  DVec pts(3 * na), V(na * n), P, Nd(n * n);
  const double h = rmax / npan;
  for (int pnl = 0; pnl < npan; ++pnl)
    for (int k = 0; k < ng; ++k) {
      const double r = h * (pnl + 0.5 * (rx[static_cast<std::size_t>(k)] + 1.0));
      const double wr = 0.5 * h * rw[static_cast<std::size_t>(k)] * r * r;
      for (std::size_t g = 0; g < na; ++g)
        for (int d = 0; d < 3; ++d) pts[3 * g + d] = c.position[d] + r * u[3 * g + d];
      ao_values(b, na, pts.data(), 0, V.data());
      // the angular integrals of one radial node are summed separately before they are added to M (rounding)
      std::fill(Nd.begin(), Nd.end(), 0.0);
      const double ul = radial_fn(c.potential.local, r);
      if (ul != 0.0)
        for (std::size_t g = 0; g < na; ++g) {
          const double f = ul * wa[g];
          const double* v = &V[g * n];
          for (std::size_t m = 0; m < n; ++m)
            for (std::size_t q = 0; q < n; ++q) Nd[m * n + q] += f * v[m] * v[q];
        }
      for (int l = 0; l < L; ++l) {
        const double us = radial_fn(c.potential.semilocal[static_cast<std::size_t>(l)], r);
        if (us == 0.0) continue;
        const std::size_t nm = static_cast<std::size_t>(2 * l + 1), y0 = static_cast<std::size_t>(l * l);
        P.assign(nm * n, 0.0);
        for (std::size_t g = 0; g < na; ++g)
          for (std::size_t m = 0; m < nm; ++m) {
            const double f = wa[g] * Y[g * ny + y0 + m];
            for (std::size_t q = 0; q < n; ++q) P[m * n + q] += f * V[g * n + q];
          }
        for (std::size_t m = 0; m < nm; ++m)
          for (std::size_t a = 0; a < n; ++a)
            for (std::size_t q = 0; q < n; ++q) Nd[a * n + q] += us * P[m * n + a] * P[m * n + q];
      }
      for (std::size_t e = 0; e < n * n; ++e) M[e] += wr * Nd[e];
    }
  return M;
}

// Runs the oracle at two grid sizes (radial and angular refined together), requires them to agree to 5e-13
// (relative to max|U|), then compares the library with the finer one to 1e-12.
void check_against_oracle(const std::string& what, const Basis& b, const EcpCenter& c) {
  const DVec o1 = oracle(b, c, 24, 16, 36, 72);
  const DVec o2 = oracle(b, c, 36, 20, 48, 96);
  const DVec u = ecp(b, std::span<const EcpCenter>(&c, 1), ExecOptions{});
  const double s = maxabs(o2);
  const double conv = maxdiff(o1, o2) / s, dev = maxdiff(u, o2) / s;
  MESSAGE(what << ": max|U| = " << s << ", oracle self-agreement " << conv << ", library vs oracle " << dev);
  CHECK(s > 1e-3);
  CHECK(conv < 5e-13);
  CHECK(dev < 1e-12);
}

double trace(const DVec& A, const DVec& B, std::size_t n) {  // Tr(A B)
  double t = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k) t += A[i * n + k] * B[k * n + i];
  return t;
}

DVec inverse(DVec A, std::size_t n) {  // Gauss-Jordan with partial pivoting
  DVec I(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) I[i * n + i] = 1.0;
  for (std::size_t c = 0; c < n; ++c) {
    std::size_t p = c;
    for (std::size_t r = c + 1; r < n; ++r)
      if (std::abs(A[r * n + c]) > std::abs(A[p * n + c])) p = r;
    for (std::size_t k = 0; k < n; ++k) {
      std::swap(A[c * n + k], A[p * n + k]);
      std::swap(I[c * n + k], I[p * n + k]);
    }
    const double d = A[c * n + c];
    for (std::size_t k = 0; k < n; ++k) {
      A[c * n + k] /= d;
      I[c * n + k] /= d;
    }
    for (std::size_t r = 0; r < n; ++r)
      if (r != c) {
        const double f = A[r * n + c];
        for (std::size_t k = 0; k < n; ++k) {
          A[r * n + k] -= f * A[c * n + k];
          I[r * n + k] -= f * I[c * n + k];
        }
      }
  }
  return I;
}

DVec matmul(const DVec& A, const DVec& B, std::size_t n) {
  DVec C(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t j = 0; j < n; ++j) C[i * n + j] += A[i * n + k] * B[k * n + j];
  return C;
}

const Vec3 kA{0.3, -0.4, 0.2}, kB{-1.1, 0.9, 1.3}, kC{0.8, 1.0, -0.9};

// Mixed basis on A and B: general contraction, tight and diffuse exponents.
std::vector<Shell> mixed_shells(int lmax_basis) {
  std::vector<Shell> s;
  s.push_back(shell(0, kA, {3200.0, 140.0, 8.0, 0.9}, {0.05, 0.3, 0.6, 0.2, 0.0, -0.2, 0.5, 0.9}, 2, 0));
  s.push_back(shell(1, kA, {12.0, 1.4, 0.05}, {0.3, 0.7, 0.4}, 1, 0));
  s.push_back(shell(2, kB, {2.2, 0.35}, {0.6, 0.5, -0.3, 1.0}, 2, 1));
  for (int l = 3; l <= lmax_basis; ++l) s.push_back(shell(l, l % 2 ? kA : kB, {1.1 + 0.2 * l}, {1.0}, 1, l % 2 ? 0 : 1));
  s.push_back(shell(0, kC, {0.4, 0.02}, {0.7, 0.3}, 1, 2));
  return s;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------
TEST_CASE("ecp: real spherical harmonics of the kernel are orthonormal") {
  // exact product rule (24 Gauss-Legendre points in cos theta x 47 in phi) for degree <= 46
  DVec tx, tw;
  gauss_legendre(24, tx, tw);
  const int L = 22;
  DVec G((L + 1) * (L + 1) * (L + 1) * (L + 1), 0.0), y((L + 1) * (L + 1));
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 47; ++j) {
      const double ct = tx[static_cast<std::size_t>(i)], st = std::sqrt(1 - ct * ct), ph = 2 * kPi * j / 47;
      ecpk::real_ylm(L, st * std::cos(ph), st * std::sin(ph), ct, y.data());
      const double w = tw[static_cast<std::size_t>(i)] * 2 * kPi / 47;
      for (std::size_t p = 0; p < y.size(); ++p)
        for (std::size_t q = 0; q < y.size(); ++q) G[p * y.size() + q] += w * y[p] * y[q];
    }
  double err = 0.0;
  for (std::size_t p = 0; p < y.size(); ++p)
    for (std::size_t q = 0; q < y.size(); ++q) err = std::max(err, std::abs(G[p * y.size() + q] - (p == q ? 1.0 : 0.0)));
  CHECK(err < 1e-12);
}

TEST_CASE("ecp: purely local power-2 potential equals c times the three-centre overlap (exact)") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::vector<Shell> sh = mixed_shells(6);
    sh.push_back(shell(4, kC, {25000.0, 0.03}, {0.4, 0.8}, 1, 2));
    sh.push_back(shell(8, kC, {3.0}, {1.0}, 1, 2));    // the library maximum l = 10 and a tight-ish l = 8
    sh.push_back(shell(10, kB, {0.9}, {1.0}, 1, 1));
    const Basis b(sh, ang);
    // one-, two- and three-centre: ECP at A, at C (one function centre each) and elsewhere; tight and diffuse zeta
    const std::vector<std::pair<Vec3, double>> cases = {{kA, 0.7}, {kC, 4000.0}, {{0.5, 0.1, 2.0}, 0.05}, {kB, 33.0}};
    for (const auto& entry : cases) {
      const auto& pos = entry.first;
      const double zeta = entry.second;
      const double coef = -1.7;
      const EcpCenter c = center(pos, -1, 2, {{2, zeta, coef}}, {{}, {}});
      const DVec u = ecp(b, std::span<const EcpCenter>(&c, 1));
      const Basis aux({shell(0, pos, {zeta}, {1.0})}, ang, Normalization::Raw);
      const DVec t = overlap_3c(b, aux);
      const double f = coef * (ang == Angular::Spherical ? std::sqrt(4.0 * kPi) : 1.0);
      DVec ref(t.size());
      for (std::size_t i = 0; i < t.size(); ++i) ref[i] = f * t[i];
      const double dev = maxdiff(u, ref) / maxabs(ref);
      INFO("zeta=" << zeta << " sph=" << (ang == Angular::Spherical));
      MESSAGE("local power 2 vs overlap_3c, zeta " << zeta << ": " << dev);
      CHECK(dev < 1e-12);
    }
  }
}

TEST_CASE("ecp: one-centre channels and analytic radial integrals for powers 0, 1, 2 (exact)") {
  // Normalised spherical primitives N r^l Y_lm exp(-a r^2) at the ECP centre, N = sqrt(2 (2a)^(l+3/2) / Gamma(l+3/2)):
  //   <l m| c r^(n-2) e^{-z r^2} |l' m'> = delta_ll' delta_mm' N N' c Gamma(l + (n+1)/2) / (2 p^(l + (n+1)/2)),
  // p = a + a' + z, for the local part (any l) and for the channel l only (semi-local).
  const Vec3 C{0.2, -0.3, 0.5};
  std::vector<Shell> sh;
  const double ex[] = {9000.0, 0.03, 1.3, 0.6, 2.5, 0.8, 1.1};
  for (int l = 0; l <= 6; ++l) sh.push_back(shell(l, C, {ex[l]}, {1.0}));
  sh.push_back(shell(1, C, {0.25}, {1.0}));
  sh.push_back(shell(10, C, {1.7}, {1.0}));
  const Basis b(sh, Angular::Spherical);
  auto nrad = [](int l, double a) { return std::sqrt(2.0 * std::pow(2.0 * a, l + 1.5) / std::tgamma(l + 1.5)); };
  const std::size_t n = b.nbf();
  auto ref = [&](int channel, const EcpTerm& t) {  // channel -1: local
    DVec r(n * n, 0.0);
    for (std::size_t i = 0; i < b.nshell(); ++i)
      for (std::size_t j = 0; j < b.nshell(); ++j) {
        const ShellView x = b.shell(i), y = b.shell(j);
        if (x.l != y.l || (channel >= 0 && x.l != channel)) continue;
        const double p = x.exps[0] + y.exps[0] + t.exponent, e = x.l + 0.5 * (t.power + 1);
        const double v = nrad(x.l, x.exps[0]) * nrad(y.l, y.exps[0]) * t.coefficient * std::tgamma(e) / (2.0 * std::pow(p, e));
        for (int m = 0; m < 2 * x.l + 1; ++m) r[(x.offset + m) * n + y.offset + m] = v;
      }
    return r;
  };
  for (int power = 0; power <= 2; ++power) {
    const EcpTerm t{power, 0.9 + power, 1.0 - 0.6 * power};
    {
      const EcpCenter c = center(C, -1, 0, {t}, {});
      const DVec u = ecp(b, std::span<const EcpCenter>(&c, 1)), r = ref(-1, t);
      CHECK(maxdiff(u, r) / maxabs(r) < 1e-12);
    }
    for (int ch = 0; ch < 5; ++ch) {
      std::vector<std::vector<EcpTerm>> semi(5);
      semi[static_cast<std::size_t>(ch)] = {t};
      const EcpCenter c = center(C, -1, 5, {}, semi);
      const DVec u = ecp(b, std::span<const EcpCenter>(&c, 1)), r = ref(ch, t);
      INFO("power " << power << " channel " << ch);
      CHECK(maxdiff(u, r) / maxabs(r) < 1e-12);
    }
  }
}

TEST_CASE("ecp: semi-local and local parts against the brute-force oracle") {
  // three-centre, spherical, basis l <= 4, lmax 4, powers 0, 1, 2 (oracle exponents moderate: <= 3)
  {
    const std::vector<Shell> sh = {shell(0, kA, {2.5, 0.3}, {0.4, 0.8}), shell(1, kA, {1.2, 0.25}, {0.6, 0.5, -0.4, 1.0}, 2),
                                   shell(2, kB, {0.9}, {1.0}), shell(3, kA, {0.7}, {1.0}), shell(4, kB, {1.4}, {1.0})};
    check_against_oracle("3-centre sph l<=4 lmax=4", Basis(sh, Angular::Spherical), mixed_center(kC, -1, 4));
  }
  // two-centre (ECP on A), cartesian, basis up to l = 6, lmax 5
  {
    const std::vector<Shell> sh = {shell(0, kA, {1.5}, {1.0}), shell(2, kB, {0.8, 0.3}, {0.5, 0.6}),
                                   shell(5, kA, {1.2}, {1.0}), shell(6, kB, {1.6}, {1.0})};
    check_against_oracle("2-centre cart l<=6 lmax=5", Basis(sh, Angular::Cartesian), mixed_center(kA, -1, 5));
  }
  // lmax 1 .. 4, one-, two- and three-centre in one basis (functions on A, B and at the ECP centre)
  DVec previous;
  for (int lmax = 1; lmax <= 4; ++lmax) {
    const std::vector<Shell> sh = {shell(1, kA, {1.1}, {1.0}), shell(2, kB, {0.7}, {1.0}), shell(0, kC, {1.9, 0.4}, {0.5, 0.7}),
                                   shell(3, kC, {0.9}, {1.0})};
    const Basis b(sh, Angular::Spherical);
    const EcpCenter c = mixed_center(kC, -1, lmax);
    check_against_oracle("lmax=" + std::to_string(lmax), b, c);
    const DVec u = ecp(b, std::span<const EcpCenter>(&c, 1));
    if (!previous.empty()) CHECK(maxdiff(u, previous) > 1e-3 * maxabs(u));  // the new channel contributes
    previous = u;
  }
  // the real def2 Rb ECP with Rb-like functions on the ECP centre and a neighbour 3 bohr away
  {
    const Vec3 rb{0, 0, 0}, nb{0.0, 1.8, 2.4};
    const std::vector<Shell> sh = {shell(0, rb, {2.9, 0.5}, {-0.3, 1.0}), shell(1, rb, {1.6, 0.3}, {0.4, 0.7}),
                                   shell(2, rb, {0.45}, {1.0}), shell(0, nb, {1.2, 0.2}, {0.5, 0.6}), shell(1, nb, {0.8}, {1.0})};
    check_against_oracle("def2 Rb ECP", Basis(sh, Angular::Spherical), rb_center(rb, -1));
  }
}

TEST_CASE("ecp: hermiticity, rotation and translation invariance, threads") {
  std::mt19937_64 rng(4711);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::vector<Shell> sh = mixed_shells(4);
    const std::vector<EcpCenter> cs = {mixed_center(kA, 0, 4), mixed_center(kC, 2, 2), rb_center({1.0, -1.2, 0.4}, 3)};
    const Basis b(sh, ang);
    const std::size_t n = b.nbf();
    ExecOptions o1, o4;
    o1.nthreads = 1;
    o4.nthreads = 4;
    const DVec u = ecp(b, cs, o1), u4 = ecp(b, cs, o4);
    CHECK(std::memcmp(u.data(), u4.data(), u.size() * sizeof(double)) == 0);
    bool sym = true;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) sym = sym && u[i * n + j] == u[j * n + i];
    CHECK(sym);

    // rigid translation: elementwise equal
    const Vec3 t{0.7, -2.1, 1.4};
    std::vector<EcpCenter> ct = cs;
    for (auto& c : ct)
      for (int d = 0; d < 3; ++d) c.position[d] += t[d];
    const DVec ut = ecp(Basis(testing::transformed(sh, testing::identity3(), t), ang), ct);
    CHECK(maxdiff(ut, u) / maxabs(u) < 1e-12);

    // rigid rotation: Tr(S^-1 U) and Tr(S^-1 U S^-1 U) are invariant (any basis transformation T: U -> T U T^T)
    const Mat3 R = testing::random_rotation(rng);
    std::vector<EcpCenter> cr = cs;
    for (auto& c : cr) c.position = testing::rotate_vec(R, c.position);
    const Basis br(testing::transformed(sh, R, Vec3{0, 0, 0}), ang);
    const DVec ur = ecp(br, cr);
    const DVec si = inverse(overlap(b), n), sir = inverse(overlap(br), n);
    const DVec x = matmul(si, u, n), xr = matmul(sir, ur, n);
    double t1 = 0, t1r = 0;
    for (std::size_t i = 0; i < n; ++i) {
      t1 += x[i * n + i];
      t1r += xr[i * n + i];
    }
    const double t2 = trace(x, x, n), t2r = trace(xr, xr, n);
    MESSAGE("rotation: Tr(S^-1 U) " << t1 << " vs " << t1r << ", Tr((S^-1 U)^2) " << t2 << " vs " << t2r);
    CHECK(std::abs(t1 - t1r) < 1e-12 * maxabs(u) * n);
    CHECK(std::abs(t2 - t2r) < 1e-11 * std::abs(t2));
  }
}

TEST_CASE("ecp: fused derivative shell blocks agree with separate quadratures") {
  const Basis basis({shell(3, {0.0, 0.0, 0.0}, {0.2, 12.0}, {0.75, -0.5, 0.1, 0.25}, 2),
                     shell(2, {0.7, -0.15, 0.25}, {0.35, 18.0}, {0.8, 0.2})}, Angular::Cartesian);
  const auto entries = [](const ShellView& a, const ShellView& b) {
    return static_cast<std::size_t>(ncart(a.l) * a.ncontr) * static_cast<std::size_t>(ncart(b.l) * b.ncontr);
  };
  ecpk::Scratch fused, separate;
  for (Vec3 position : {Vec3{0.0, 0.0, 0.0}, Vec3{0.7, -0.15, 0.25}, Vec3{1.25, 0.45, -0.35}}) {
    const EcpCenter c = mixed_center(position, -1, 4);
    for (int side : {0, 1}) {
      auto a = basis.shell(0), b = basis.shell(1);
      auto& raised = side == 0 ? a : b;
      auto lowered = raised;
      ++raised.l;
      --lowered.l;
      DVec coeff(raised.coefs, raised.coefs + raised.nprim * raised.ncontr);
      for (std::size_t p = 0; p < coeff.size(); ++p) coeff[p] *= 2.0 * raised.exps[p % raised.nprim];
      raised.coefs = coeff.data();
      const auto& al = side == 0 ? lowered : a;
      const auto& bl = side == 1 ? lowered : b;
      DVec high(entries(a, b)), low(entries(al, bl)), ref_high(high.size()), ref_low(low.size());
      ecpk::cart_block(a, b, c.potential, c.position.data(), ref_high.data(), separate);
      ecpk::cart_block(al, bl, c.potential, c.position.data(), ref_low.data(), separate);
      ecpk::cart_block_shifted(a, b, lowered, side, c.potential, c.position.data(), high.data(), low.data(), fused);
      CAPTURE(side);
      CHECK(maxdiff(high, ref_high) <= 1e-14 + 2e-12 * maxabs(ref_high));
      CHECK(maxdiff(low, ref_low) <= 1e-14 + 2e-12 * maxabs(ref_low));
    }
  }
}

TEST_CASE("ecp: gradient against finite differences, translational invariance, threads") {
  std::mt19937_64 rng(99);
  bite::testing::uniform_real_distribution<double> ud(-1.0, 1.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    // atoms 0 (A), 1 (B), 2 (C); atom 3 carries only an ECP (all three powers). Rb ECP on atom 2.
    const std::vector<Shell> sh = {shell(0, kA, {40.0, 2.0, 0.3}, {0.2, 0.6, 0.4}, 1, 0),
                                   shell(1, kA, {1.4, 0.25}, {0.6, 0.5, -0.4, 1.0}, 2, 0),
                                   shell(2, kB, {1.1}, {1.0}, 1, 1), shell(3, kC, {0.8}, {1.0}, 1, 2),
                                   shell(0, kC, {0.5}, {1.0}, 1, 2)};
    const Vec3 p3{1.5, -1.0, 0.6};
    std::vector<EcpCenter> cs = {mixed_center(kA, 0, 2), mixed_center(p3, 3, 3), rb_center(kC, 2)};
    const Basis b(sh, ang);
    const std::size_t n = b.nbf();
    DVec D(n * n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = ud(rng);
    ExecOptions o1, o4;
    o1.nthreads = 1;
    o4.nthreads = 4;
    const DVec g = ecp_gradient(b, cs, D, o1), g4 = ecp_gradient(b, cs, D, o4);
    REQUIRE(g.size() == 12);
    CHECK(std::memcmp(g.data(), g4.data(), g.size() * sizeof(double)) == 0);
    auto energy = [&](int atom, int x, double h) {
      std::vector<Shell> s2 = sh;
      for (auto& s : s2)
        if (s.atom == atom) s.center[x] += h;
      std::vector<EcpCenter> c2 = cs;
      for (auto& c : c2)
        if (c.atom == atom) c.position[x] += h;
      const DVec u = ecp(Basis(s2, ang), c2);
      double e = 0.0;
      for (std::size_t i = 0; i < n * n; ++i) e += D[i] * u[i];
      return e;
    };
    const double h = 1e-3;
    DVec fd(g);  // cartesian: finite differences for atoms 0 and 3 only (the rest shares the code path)
    for (int atom = 0; atom < 4; ++atom)
      for (int x = 0; x < 3; ++x)
        if (ang == Angular::Spherical || atom == 0 || atom == 3)
          fd[3 * atom + x] =
              (8.0 * (energy(atom, x, h) - energy(atom, x, -h)) - (energy(atom, x, 2 * h) - energy(atom, x, -2 * h))) / (12.0 * h);
    const double dev = maxdiff(g, fd) / maxabs(fd);
    MESSAGE("gradient vs 4-point FD (sph " << (ang == Angular::Spherical) << "): " << dev << ", max|g| " << maxabs(g));
    CHECK(dev < 1e-9);
    for (int x = 0; x < 3; ++x) {  // translational invariance
      const double s = g[x] + g[3 + x] + g[6 + x] + g[9 + x];
      CHECK(std::abs(s) < 1e-12 * maxabs(g));
    }
    // a centre without atom: its derivative is dropped, the other atoms are unchanged (same arithmetic)
    cs[1].atom = -1;
    const DVec g3 = ecp_gradient(b, cs, D, o4);
    REQUIRE(g3.size() == 9);
    CHECK(std::memcmp(g3.data(), g.data(), 9 * sizeof(double)) == 0);
  }
}

TEST_CASE("ecp: input validation and limits") {
  const Basis b({shell(1, kA, {1.0}, {1.0}, 1, 0)}, Angular::Spherical);
  auto bad = [&](EcpCenter c) { CHECK_THROWS_AS((void)ecp(b, std::span<const EcpCenter>(&c, 1)), std::invalid_argument); };
  bad(center(kA, 0, 6, {}, std::vector<std::vector<EcpTerm>>(6)));
  bad(center(kA, 0, 2, {}, {{}}));
  bad(center(kA, 0, 0, {{3, 1.0, 1.0}}, {}));
  bad(center(kA, 0, 0, {{2, 0.0, 1.0}}, {}));
  bad(center(kA, 0, 0, {{2, 1.0, NAN}}, {}));
  const std::vector<EcpCenter> none;
  CHECK(maxabs(ecp(b, none)) == 0.0);
  const Basis noatom({shell(1, kA, {1.0}, {1.0})}, Angular::Spherical);
  const EcpCenter c = mixed_center(kB, -1, 1);
  CHECK_THROWS_AS((void)ecp_gradient(noatom, std::span<const EcpCenter>(&c, 1), DVec(9, 0.0)), std::invalid_argument);
}

// ------------------------------------------------------------------------------------------------------------
// Real def2-SVP functions and def2 ECPs (I, Rb from tests/unit/data/def2_svp_ecp_I_Rb.gbs; H, C, Cl from
// data/basis/def2-svp.gbs) at many distances: regression for "radial quadrature did not converge".
namespace {
struct Def2 {
  BasisSet basis;
  EcpSet ecps;
  Def2() {
    const std::string root = BITE_SOURCE_DIR;
    const BasisSet heavy = load_gaussian94(root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs");
    basis = load_gaussian94(root + "/data/basis/def2-svp.gbs");
    for (int z : heavy.elements()) {
      const auto s = heavy.shells(z);
      basis.set_element(z, std::vector<ElementShell>(s.begin(), s.end()));
    }
    ecps = load_gaussian94_ecp(root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs");
  }
};
const Def2& def2() {
  static const Def2 d;
  return d;
}
std::vector<Atom> diatomic(int z1, int z2, double r) {  // atom 1 along a skewed direction
  return {{z1, {0.0, 0.0, 0.0}}, {z2, {0.0, 0.3 * r, std::sqrt(0.91) * r}}};
}

// The same element data with every primitive of exponent > cap(Z) removed (shells left empty are dropped), and only
// the last (most diffuse) shell of every l kept: the brute-force oracle cannot resolve very tight functions away
// from the grid centre, and its cost grows with nbf^2.
BasisSet capped(const BasisSet& in, double cap_heavy, double cap_light) {
  BasisSet out;
  for (int z : in.elements()) {
    const double cap = z > 18 ? cap_heavy : cap_light;
    std::vector<ElementShell> keep;
    for (const ElementShell& s : in.shells(z)) {
      ElementShell t = s;
      t.exponents.clear();
      t.coefficients.clear();
      for (std::size_t p = 0; p < s.exponents.size(); ++p)
        if (s.exponents[p] <= cap) {
          t.exponents.push_back(s.exponents[p]);
          t.coefficients.push_back(s.coefficients[p]);
        }
      if (t.exponents.empty()) continue;
      bool replaced = false;
      for (ElementShell& k : keep)
        if (k.l == t.l) {
          k = t;
          replaced = true;
        }
      if (!replaced) keep.push_back(t);
    }
    out.set_element(z, keep);
  }
  return out;
}

// Exponent caps for the oracle: 30 on the ECP atom if the partner is light, 3 elsewhere (an off-centre function
// needs angular resolution ~ 1/sqrt(2 a d r)).
BasisSet oracle_basis(const BasisSet& in, int partner) { return capped(in, partner > 18 ? 3.0 : 30.0, 3.0); }

DVec random_density(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> ud(-1.0, 1.0);
  DVec D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = ud(rng);
  return D;
}

double contract(const DVec& D, const DVec& U) {
  double e = 0.0;
  for (std::size_t i = 0; i < D.size(); ++i) e += D[i] * U[i];
  return e;
}

// Tr(D U) of the diatomic with atom 1 moved by h along the bond, and its derivative from ecp_gradient.
struct BondScan {
  int z1, z2;
  const BasisSet& basis;
  const EcpSet& ecps;
  DVec D;
  double energy(double r) const {
    const std::vector<Atom> at = diatomic(z1, z2, r);
    return contract(D, ecp(make_basis(at, basis, Angular::Spherical), make_ecp(at, ecps)));
  }
  double slope(double r) const {
    const std::vector<Atom> at = diatomic(z1, z2, r);
    const DVec g = ecp_gradient(make_basis(at, basis, Angular::Spherical), make_ecp(at, ecps), D);
    return g[3 + 1] * 0.3 + g[3 + 2] * std::sqrt(0.91);
  }
};

const std::vector<std::pair<int, int>> kPairs = {{53, 1}, {53, 6}, {53, 53}, {37, 17}};

}  // namespace

// Formerly "radial quadrature did not converge with 1024 points" (negligible integrals compared against their own
// rounding noise / denormal values). Short version for the suite; the long scan below covered more.
TEST_CASE("ecp: real def2 ECPs at formerly failing and extreme distances") {
  const Def2& d = def2();
  ExecOptions o1, o4;
  o1.nthreads = 1;
  o4.nthreads = 4;
  // I-H 7.5 and I-C / I-I / Rb-Cl 3.8 bohr failed before; 0.5 and 30 bohr are the extremes of the long scan.
  // (I-C and I-I at 3.8 are also computed by the gradient check below.)
  struct Case {
    int z1, z2;
    double r;
    bool threads;
  };
  for (const Case& k : {Case{53, 1, 7.5, false}, Case{53, 6, 3.8, true}, Case{53, 53, 0.5, false},
                        Case{53, 53, 30.0, false}, Case{37, 17, 3.8, false}}) {
    INFO("Z " << k.z1 << "-" << k.z2 << " r " << k.r);
    const std::vector<Atom> at = diatomic(k.z1, k.z2, k.r);
    const Basis b = make_basis(at, d.basis, Angular::Spherical);
    const std::vector<EcpCenter> c = make_ecp(at, d.ecps);
    DVec u, u4;
    REQUIRE_NOTHROW(u = ecp(b, c, o1));
    if (k.threads) {
      REQUIRE_NOTHROW(u4 = ecp(b, c, o4));
      CHECK(std::memcmp(u.data(), u4.data(), u.size() * sizeof(double)) == 0);
    }
  }
  // oracle at the formerly failing I-C and I-I geometries, centre on atom 0 (basis capped, see oracle_basis())
  for (const auto& [z1, z2] : {std::pair{53, 6}, std::pair{53, 53}}) {
    const std::vector<Atom> at = diatomic(z1, z2, 3.8);
    const Basis b = make_basis(at, oracle_basis(d.basis, z2), Angular::Spherical);
    check_against_oracle("def2 Z " + std::to_string(z1) + "-" + std::to_string(z2) + " r 3.8", b,
                         make_ecp(at, d.ecps)[0]);
  }
  // gradient: 4-point finite differences along the bond at the two formerly failing geometries (full def2 basis)
  for (const auto& [z1, z2] : {std::pair{53, 6}, std::pair{53, 53}}) {
    const std::size_t n = make_basis(diatomic(z1, z2, 3.8), d.basis, Angular::Spherical).nbf();
    const BondScan s{z1, z2, d.basis, d.ecps, random_density(n, 7)};
    const double h = 1e-3, r = 3.8;
    const double fd = (8.0 * (s.energy(r + h) - s.energy(r - h)) - (s.energy(r + 2 * h) - s.energy(r - 2 * h))) / (12.0 * h);
    const double g = s.slope(r);
    MESSAGE("def2 Z " << z1 << "-" << z2 << " r 3.8: dE/dr " << g << ", 4-point FD " << fd << ", rel " << std::abs(g - fd) / std::abs(g));
    CHECK(std::abs(g - fd) < 1e-9 * std::abs(g));
  }
}

// Long version (skipped in the suite; run with  -tc="*long scan*" --no-skip): distances 0.5 .. 30 bohr in steps of
// 0.1 for I-H, I-C, I-I, Rb-Cl: no exception; continuity at every 4th point, i.e. the central difference
// E(r+d) - E(r-d) (d = 1e-6) equals 2 d dE/dr to 1e-12 of the scale (a jump of the quadrature would show there);
// the capped-basis oracle every 2.5 bohr; iodobenzene at C-I 2.07 .. 2.14 A and two HI molecules 10 A apart.
TEST_CASE("ecp: real def2 ECPs, long scan" * doctest::skip()) {
  const Def2& d = def2();
  double worst_cont = 0.0;
  for (const auto& entry : kPairs) {
    const int z1 = entry.first, z2 = entry.second;
    const std::size_t n = make_basis(diatomic(z1, z2, 1.0), d.basis, Angular::Spherical).nbf();
    const BondScan s{z1, z2, d.basis, d.ecps, random_density(n, 11)};
    double sumD = 0.0;
    for (double x : s.D) sumD += std::abs(x);
    for (int k = 0; k <= 295; ++k) {
      const double r = 0.5 + 0.1 * k;
      INFO("Z " << z1 << "-" << z2 << " r " << r);
      double e = 0.0;
      REQUIRE_NOTHROW(e = s.energy(r));
      if (k % 4 == 0) {
        const double dl = 1e-6;
        const double diff = s.energy(r + dl) - s.energy(r - dl), g = s.slope(r);
        const double scale = std::max({std::abs(e), sumD, std::abs(g)});
        worst_cont = std::max(worst_cont, std::abs(diff - 2 * dl * g) / scale);
        CHECK(std::abs(diff - 2 * dl * g) <= 1e-12 * scale);
      }
      if (k % 25 == 0) {
        const std::vector<Atom> at = diatomic(z1, z2, r);
        const Basis b = make_basis(at, oracle_basis(d.basis, z2), Angular::Spherical);
        for (const EcpCenter& c : make_ecp(at, d.ecps))
          check_against_oracle("long scan Z " + std::to_string(z1) + "-" + std::to_string(z2) + " r " + std::to_string(r), b, c);
      }
    }
  }
  MESSAGE("worst continuity defect " << worst_cont);
  const double A = bohr_per_angstrom;
  for (double dci : {2.07, 2.08, 2.09, 2.10, 2.11, 2.12, 2.13, 2.14}) {
    std::vector<Atom> at;
    const double R = 1.39 * A;
    for (int k = 0; k < 6; ++k) {
      const double ph = 2.0 * kPi * k / 6.0, c = std::cos(ph), sn = std::sin(ph);
      at.push_back({6, {R * c, R * sn, 0.0}});
      if (k == 0) at.push_back({53, {(R + dci * A) * c, 0.0, 0.0}});
      else at.push_back({1, {(R + 1.08 * A) * c, (R + 1.08 * A) * sn, 0.0}});
    }
    INFO("iodobenzene C-I " << dci);
    CHECK_NOTHROW((void)ecp(make_basis(at, d.basis, Angular::Spherical), make_ecp(at, d.ecps)));
  }
  const std::vector<Atom> hi2 = {{1, {0, 0, 0}}, {53, {0, 0, 1.61 * A}}, {1, {10 * A, 0, 0}}, {53, {10 * A, 0, 1.61 * A}}};
  CHECK_NOTHROW((void)ecp(make_basis(hi2, d.basis, Angular::Spherical), make_ecp(hi2, d.ecps)));
}

// ------------------------------------------------------------------------------------------------------------
// Screening (backlog 12).
namespace {
ExecOptions no_screen(int nt = 1) {
  ExecOptions o;
  o.nthreads = nt;
  o.screening = Screening::off();
  return o;
}
}  // namespace

// Screening per (shell pair, ECP centre): every element of the screened matrix is within the threshold of the
// unscreened one (rigorous bound, see src/drivers/ecp.cpp); gradient components within (number of shell pairs) x
// threshold. Loose thresholds make the bound do real work (a wrong bound would show as an error above it).
// Formerly "radial quadrature did not converge with 1024 points" (41 of these 192 cases, I52): s and p primitives of
// exponent 1e7 / 3e7 at 2 to 20 bohr from the ECP centre. The rules had converged to their rounding floor (eps r times
// the condition number ~ r sqrt(p) of the integrand: changes of 1e-13 to 1.3e-12 between 512 and 1024 points against
// kRadTol = 1e-13); the kernel now accepts a change below that floor at the last level (ecp_kernel.cpp, kRadRound).
// Reference: the same quadrature with fixed 4096-point radial rules (no convergence test), AKL007 2026-12-11; the
// tight shell's diagonal of ze = 0.1, exponent 1e7, p at 4 bohr (formerly failing) agrees to 3.7e-13 of the element
// (the 2048-point rule: 1.5e-14), formerly converged cases of the same exponents only to 4e-12 (rounding of rules of
// 64 to 256 points; reference noise <= 1.7e-12).
TEST_CASE("ecp: tight s and p functions far from the ECP centre (radial rounding floor)") {
  std::size_t ncase = 0;
  for (double ze : {0.1, 0.3, 1.0, 3.0, 10.0, 100.0})
    for (double be : {1e7, 3e7})
      for (double d : {2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0})
        for (int l : {0, 1}) {
          INFO("ze " << ze << " exponent " << be << " d " << d << " l " << l);
          const Basis b({shell(l, {0.0, 0.0, d}, {be}, {1.0}, 1, 0),
                         shell(1, {0.0, d, 0.0}, {std::fmin(0.7 * be, 1e5)}, {1.0}, 1, 0),
                         shell(1, {0.0, 0.0, 0.0}, {0.5}, {1.0}, 1, 1)},
                        Angular::Spherical);
          const std::vector<std::vector<EcpTerm>> semi = {
              {{2, ze, 5.0}, {0, 2.0 * ze, 1.0}}, {{2, 0.3 * ze, 4.0}}, {{2, 1.7 * ze, -3.0}}};
          const std::vector<EcpCenter> c{center({0.0, 0.0, 0.0}, 1, 3, {{2, ze, -2.0}, {1, 0.5 * ze, 3.0}}, semi)};
          const std::size_t n = b.nbf();
          DVec U, g;
          REQUIRE_NOTHROW(U = ecp(b, c));
          REQUIRE_NOTHROW(g = ecp_gradient(b, c, DVec(n * n, 0.01)));
          for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
              REQUIRE(std::isfinite(U[i * n + j]));
              CHECK(U[i * n + j] == U[j * n + i]);
            }
          for (double x : g) REQUIRE(std::isfinite(x));
          if (ze == 0.1 && be == 1e7 && d == 4.0 && l == 1) {
            const double ref[3] = {-0.066796312200624861, -0.066796290769584654, -0.066796312200624847};
            for (std::size_t i = 0; i < 3; ++i) CHECK(std::abs(U[i * n + i] - ref[i]) <= 2e-12 * std::abs(ref[i]));
          }
          ++ncase;
        }
  CHECK(ncase == 192);
}

// I54: two radial rules agreed by chance. Case 884 of the random p52 family B (two ECP centres with up to seven
// mixed-sign terms per channel, a tight d (exponent 2e6) 1.8 bohr from the first centre): the gradient terms of the
// d function converged at 128 / 256 points, whose rules carried rounding noise of eps r sqrt(2 p) ~ 1.5e-12 of their
// absolute contributions (r - r0 and r - d formed by cancellation), and two successive rules happened to agree within
// kRadTol. The gradient was off by 1.1e-9 (1.4e-10 of max|g|). The offsets are now formed without cancellation
// (ecp_kernel.cpp, Node). Reference: fixed 32768-point radial rules per term (AKL007 2026-12-11; 8192 points agree to
// 3e-12 of max|g|); the kernel now agrees to 2.4e-12 of max|g| and to 1.6e-14 of max|U|.
TEST_CASE("ecp: no chance agreement of noisy radial rules (I54, p52 case B884)") {
  std::vector<EcpCenter> c(2);
  c[0].position = {0.0, 0.0, 0.0};
  c[0].atom = 0;
  c[0].potential.lmax = 4;
  c[0].potential.local = {{1, 37.803825026134085, 13.999334751321577}, {2, 0.87020900954612712, 5.3329616835744034},
                          {1, 110.22743646626309, 45.588305293541879}, {2, 0.22942772153927268, 8.9773369441489805},
                          {2, 44.114485012321069, 36.53764706680073}, {2, 2.1668776014812567, -6.4937329614151587}};
  c[0].potential.semilocal = {
      {{2, 0.087036508971295376, 58.160800610132071}, {2, 21.907261262500942, -10.368741323950601},
       {2, 9.0072293978221989, 54.312064886347216}, {1, 103.38471462682463, 14.733469720715114},
       {1, 0.42941492584647262, -16.995820560604777}, {1, 14.078612363534427, 57.753650307419036},
       {0, 5.2898716357475797, 34.053275167041008}},
      {{2, 3.2527234239004694, 44.435950744968366}, {0, 217.77655146705166, 57.429952356639774},
       {1, 0.46822861414313088, 26.347716943278421}},
      {{1, 284.10137930427379, -9.0828427737123896}, {2, 384.39741228550139, 12.793815174288063},
       {2, 3.7985647682524504, 59.460531282492354}, {0, 1045.2420201373038, 43.767981473464886}},
      {{0, 99.682692833661818, -27.847713885157642}, {2, 9.3852196592943837, 48.777758745681226},
       {1, 1332.9493017657633, 29.880062258175776}, {2, 1.6429608358829186, -26.070493962878853},
       {0, 1.5680718429641751, 49.429709047120397}, {2, 1.827555546380041, 17.454685680980276},
       {1, 1281.2527744354461, 50.754938592157828}}};
  c[1].position = {-1.3886282395027341, 1.6437855466419107, 9.5361942583471251};
  c[1].atom = 1;
  c[1].potential.lmax = 1;
  c[1].potential.local = {{2, 267.95745739775231, -9.3488352296327015}, {0, 118.38136566020268, -25.549973494795712},
                          {2, 1715.0433216828769, 33.716904778700624}};
  c[1].potential.semilocal = {{{2, 1201.4550554008249, -24.280976076248454}, {1, 1.6355037326620019, 12.775423325411815}}};
  std::vector<Shell> sh(3);
  sh[0].atom = 2;
  sh[0].l = 2;
  sh[0].center = {-0.31481701276951962, -1.7616490268486207, -0.16299881622228987};
  sh[0].exponents = {2083450.3699738076};
  sh[0].coefficients = {0.96002322898901293};
  sh[1].atom = 3;
  sh[1].l = 0;
  sh[1].center = {2.6194668145208162, -3.5231687309166198, 12.441039591378544};
  sh[1].exponents = {415508.58073339198};
  sh[1].coefficients = {0.27916375202808541};
  sh[2].atom = 4;
  sh[2].l = 0;
  sh[2].center = {0.0, 0.0, 0.0};
  sh[2].exponents = {0.8463968930337975};
  sh[2].coefficients = {0.39899627193262854};
  const Basis b(sh, Angular::Spherical);
  const std::size_t n = b.nbf();
  REQUIRE(n == 7);
  DVec D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(1 + i + j);
  const double Uref[28] = {
      4.5947471548031995, 1.8573139188007615e-07, 4.5947468922441157, -6.8910330264947629e-07,
      -2.5162914437776653e-07, 4.594747280780906, 9.1966009368747651e-08, 1.3344390398638149e-07,
      -4.4967604569641677e-08, 4.5947461693676326, -9.1485652477819539e-07, -5.3438733097449522e-07,
      1.8664643381547058e-06, -7.3798375748916271e-08, 4.5947492949619786, 0, 0, 0, 0, 0, 1.0601387398283227e-13,
      1.2336678429907071e-10, 6.3874056954079137e-11, -2.0223442183582054e-10, 1.1414668653288411e-11,
      -3.3414395409674461e-10, 0, 114.02547055497325};
  const double gref[15] = {-1.4048771883467801,     -7.8613939876691337,    -0.72738586389832049,
                           0, 0, 0,
                           1.404877188311251,       7.8613939876372125,     0.7273858638676246,
                           -4.6872917274806325e-15, 6.3043820808912832e-15, -2.2262080830615495e-14,
                           3.5533880787132634e-11,  3.1915045699947788e-11, 3.0718236051365003e-11};
  const DVec U = ecp(b, c), g = ecp_gradient(b, c, D);
  REQUIRE(g.size() == 15);
  double eu = 0.0, eg = 0.0;
  for (std::size_t i = 0, k = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j, ++k) eu = std::max(eu, std::abs(U[i * n + j] - Uref[k]));
  for (std::size_t k = 0; k < 15; ++k) eg = std::max(eg, std::abs(g[k] - gref[k]));
  MESSAGE("B884: max|U - ref| " << eu << ", max|g - ref| " << eg << " (formerly 1.1e-9)");
  CHECK(eu <= 1e-13 * 114.02547055497325);
  CHECK(eg <= 2e-11 * 7.8613939876691337);  // formerly 1.4e-10 of max|g|
}

TEST_CASE("ecp: screening stays below its threshold; off is exact") {
  const Def2& d = def2();
  const double A = bohr_per_angstrom;
  // two HI molecules 10 A apart: the far iodine's ECP is negligible for most pairs of the other molecule
  const std::vector<Atom> hi2 = {{1, {0, 0, 0}}, {53, {0, 0, 1.61 * A}}, {1, {10 * A, 0, 0}}, {53, {10 * A, 0, 1.61 * A}}};
  const Basis b = make_basis(hi2, d.basis, Angular::Spherical);
  const std::vector<EcpCenter> c = make_ecp(hi2, d.ecps);
  const DVec ref = ecp(b, c, no_screen(4));
  ExecOptions o4;
  o4.nthreads = 4;
  for (double tau : {0.0, 1e-14, 1e-10, 1e-6, 1e-3}) {
    ExecOptions o = o4;
    if (tau > 0.0) o.screening.threshold = tau;  // 0: the default
    const DVec u = ecp(b, c, o), u1 = ecp(b, c, [&] { ExecOptions x = o; x.nthreads = 1; return x; }());
    const double t = tau > 0.0 ? tau : Screening{}.threshold;
    std::size_t zeroed = 0;
    for (std::size_t i = 0; i < u.size(); ++i) zeroed += u[i] != ref[i];
    const double dev = maxdiff(u, ref);
    MESSAGE("HI dimer, threshold " << t << ": max|screened - unscreened| " << dev << ", elements changed " << zeroed << " of "
                                   << u.size());
    CHECK(dev < t);
    CHECK(std::memcmp(u.data(), u1.data(), u.size() * sizeof(double)) == 0);
    if (t >= 1e-6) CHECK(zeroed > 0);
  }
  // gradient: HI with a far hydrogen; random density with |D| <= 1
  const std::vector<Atom> at = {{53, {0, 0, 0}}, {1, {0, 0.4 * A, 1.55 * A}}, {1, {7 * A, 1 * A, 0}}};
  const Basis gb = make_basis(at, d.basis, Angular::Spherical);
  const std::vector<EcpCenter> gc = make_ecp(at, d.ecps);
  const DVec D = random_density(gb.nbf(), 9);
  const DVec gref = ecp_gradient(gb, gc, D, no_screen(4));
  const double npairs = 0.5 * static_cast<double>(gb.nshell() * (gb.nshell() + 1));
  for (double tau : {1e-14, 1e-9, 1e-5}) {
    ExecOptions o = o4;
    o.screening.threshold = tau;
    const DVec g = ecp_gradient(gb, gc, D, o);
    const double dev = maxdiff(g, gref);
    MESSAGE("HI + H gradient, threshold " << tau << ": max|screened - unscreened| " << dev << " (limit " << npairs * tau << ")");
    CHECK(dev < npairs * tau);
    if (tau >= 1e-5) CHECK(dev > 0.0);  // something was skipped
  }
}
