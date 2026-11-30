// Exact cross-class identities: they link independent code paths of the library and involve no
// external reference. The factor shells are ordinary (unit-normalised) shells; the product shell e is built from their
// INTERNAL coefficients and used as a Raw shell, so all integrals are O(1).
//
// Conventions used (bite/basis.hpp): a Raw cartesian s function is  c exp(-a r^2);  a Raw spherical s
// function is  c Y_00 exp(-a r^2)  with Y_00 = 1/sqrt(4 pi). With f = 1 (cartesian) or 1/sqrt(4 pi)
// (spherical) the product of two s functions on one centre,
//     (f c1 e^{-a r^2}) (f c2 e^{-b r^2}) = f c1 c2 * [ f e^{-(a+b) r^2} ],
// is f times a Raw s function with exponent a+b and coefficient c1 c2 (general contractions give the
// shell "e" built by product_shell()). Hence
//     (ab|cd)  = f   (ab|e),     (cd s-shells on one centre)
//     (ab|c)   = f   (e|c),      (ab s-shells on one centre)
//     <abc>    = f   <a|e>,      (bc s-shells on one centre)
//     (ab|cd)  = f^2 (e1|e2),    (ab and cd both s pairs on one centre).
// Tolerances: product identities 1e-12 of the block maximum; closed forms 1e-12 relative per element.
#include <doctest.h>

#include <cmath>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/geometry.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }
double sfac(Angular a) { return a == Angular::Spherical ? 1.0 / std::sqrt(4.0 * kPi) : 1.0; }

OpSpec mk(Op op, int order = 0, double omega = 0.0) {
  OpSpec s;
  s.op = op;
  s.order = order;
  s.omega = omega;
  return s;
}

/// s shell product e = c*d from the INTERNAL coefficients of two s-shell views on one centre (so the
/// normalisation of c, d is already folded in and every integral is O(1)):
/// ncontr = nc*nd, nprim = np*nq, e.exponents[p*nq+q] = a_p + b_q,
/// e.coefficients[(kc*nd+kd)*np*nq + p*nq+q] = c[kc][p] d[kd][q]. Use with Normalization::Raw.
Shell product_shell(const ShellView& c, const ShellView& d) {
  REQUIRE(c.l == 0);
  REQUIRE(d.l == 0);
  const std::size_t np = static_cast<std::size_t>(c.nprim), nq = static_cast<std::size_t>(d.nprim);
  Shell e;
  e.l = 0;
  e.center = {c.center[0], c.center[1], c.center[2]};
  e.ncontr = c.ncontr * d.ncontr;
  for (std::size_t p = 0; p < np; ++p)
    for (std::size_t q = 0; q < nq; ++q) e.exponents.push_back(c.exps[p] + d.exps[q]);
  e.coefficients.assign(static_cast<std::size_t>(e.ncontr) * np * nq, 0.0);
  for (int kc = 0; kc < c.ncontr; ++kc)
    for (int kd = 0; kd < d.ncontr; ++kd)
      for (std::size_t p = 0; p < np; ++p)
        for (std::size_t q = 0; q < nq; ++q)
          e.coefficients[static_cast<std::size_t>(kc * d.ncontr + kd) * np * nq + p * nq + q] =
              c.coefs[static_cast<std::size_t>(kc) * np + p] * d.coefs[static_cast<std::size_t>(kd) * nq + q];
  return e;
}

Shell rnd_shell(std::mt19937_64& rng, ShellSpec sp, double box = 2.0) { return random_shell(rng, sp, box); }

DVec scaled(DVec v, double f) {
  for (double& x : v) x *= f;
  return v;
}

double rnd_exp(std::mt19937_64& rng, double lo, double hi) {
  bite::testing::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
  return std::exp(u(rng));
}

// F0(T) = int_0^1 exp(-T t^2) dt
double F0(double T) {
  if (T < 1e-6) return 1.0 - T / 3.0 + T * T / 10.0 - T * T * T / 42.0;
  return 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
}

// Coulomb interaction of two normalised-free s Gaussian densities
//   rho1 = K1 exp(-p |r-P|^2), rho2 = K2 exp(-q |r-Q|^2) with kernel (omega convention of the library):
//   K1 K2 (pi/p)^{3/2} (pi/q)^{3/2} (2/sqrt(pi)) [ sqrt(r) F0(r R^2) ]  with r = pq/(p+q)  (omega = 0);
//   erf(w r)/r: r -> r' = r w^2 / (r + w^2);  erfc: Coulomb minus erf(|w| r)/r.
double gauss_coulomb(double K1, double p, double K2, double q, double R2, double omega) {
  const double rho = p * q / (p + q);
  const auto G = [&](double r) { return std::sqrt(r) * F0(r * R2); };
  double g;
  if (omega == 0.0) g = G(rho);
  else {
    const double w2 = omega * omega, rp = rho * w2 / (rho + w2);
    g = omega > 0 ? G(rp) : G(rho) - G(rp);
  }
  return K1 * K2 * std::pow(kPi / p, 1.5) * std::pow(kPi / q, 1.5) * (2.0 / std::sqrt(kPi)) * g;
}

double dist2(const Vec3& a, const Vec3& b) {
  double s = 0;
  for (int i = 0; i < 3; ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
  return s;
}

}  // namespace

// ---- product-of-s identities ----------------------------------------------------------------------

TEST_CASE("identity: (ab|cd) = f (ab|e),  c d s-shells on one centre (general contractions, l <= 6)") {
  std::mt19937_64 rng(4242);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la : {0, 1, 3, 6})
      for (int lb : {0, 2, 5}) {
        Shell a = rnd_shell(rng, {la, unp(rng), unc(rng)}), b = rnd_shell(rng, {lb, unp(rng), unc(rng)});
        Shell c = rnd_shell(rng, {0, unp(rng), unc(rng)}), d = rnd_shell(rng, {0, unp(rng), unc(rng)});
        d.center = c.center;
        const Basis bs({a, b, c, d}, ang);
        const Basis be({product_shell(bs.shell(2), bs.shell(3))}, ang, Normalization::Raw);
        for (double w : {0.0, 0.3, -0.3}) {
          const DVec r4 = evaluate(ws, mk(Op::Coulomb4c, 0, w), bs, {0, 1, 2, 3});
          const std::vector<ShellView> v3 = {bs.shell(0), bs.shell(1), be.shell(0)};
          const DVec r3 = evaluate(ws, mk(Op::Coulomb3c, 0, w), v3, ang);
          expect_close("product (ab|cd)=f(ab|e)", std::string(ang_name(ang)) + " la=" + std::to_string(la) +
                       " lb=" + std::to_string(lb) + " w=" + std::to_string(w), r4, scaled(r3, sfac(ang)), 1e-12);
        }
      }
}

TEST_CASE("identity: (ab|c) = f (e|c),  a b s-shells on one centre (c up to l=8)") {
  std::mt19937_64 rng(4243);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int lc : {0, 1, 2, 4, 6, 8}) {
      Shell a = rnd_shell(rng, {0, unp(rng), unc(rng)}), b = rnd_shell(rng, {0, unp(rng), unc(rng)});
      b.center = a.center;
      const Shell c = rnd_shell(rng, {lc, unp(rng), unc(rng)});
      const Basis bs({a, b, c}, ang);
      const Basis be({product_shell(bs.shell(0), bs.shell(1))}, ang, Normalization::Raw);
      for (double w : {0.0, 0.01, 0.3, 5.0, -0.3, -5.0}) {
        const DVec r3 = evaluate(ws, mk(Op::Coulomb3c, 0, w), bs, {0, 1, 2});
        const std::vector<ShellView> v2 = {be.shell(0), bs.shell(2)};
        const DVec r2 = evaluate(ws, mk(Op::Coulomb2c, 0, w), v2, ang);
        expect_close("product (ab|c)=f(e|c)", std::string(ang_name(ang)) + " lc=" + std::to_string(lc) +
                     " w=" + std::to_string(w), r3, scaled(r2, sfac(ang)), 1e-12);
      }
    }
}

TEST_CASE("identity: <abc> = f <a|e>,  b c s-shells on one centre (a up to l=8)") {
  std::mt19937_64 rng(4244);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la : {0, 1, 2, 4, 6, 8}) {
      const Shell a = rnd_shell(rng, {la, unp(rng), unc(rng)});
      Shell b = rnd_shell(rng, {0, unp(rng), unc(rng)}), c = rnd_shell(rng, {0, unp(rng), unc(rng)});
      c.center = b.center;
      const Basis bs({a, b, c}, ang);
      const Basis be({product_shell(bs.shell(1), bs.shell(2))}, ang, Normalization::Raw);
      const DVec r3 = evaluate(ws, mk(Op::Overlap3c), bs, {0, 1, 2});
      const std::vector<ShellView> v2 = {bs.shell(0), be.shell(0)};
      const DVec r2 = evaluate(ws, mk(Op::Overlap), v2, ang);
      expect_close("product <abc>=f<a|e>", std::string(ang_name(ang)) + " la=" + std::to_string(la), r3,
                   scaled(r2, sfac(ang)), 1e-12);
    }
}

TEST_CASE("identity: (ab|cd) = f^2 (e1|e2),  both pairs s-shells on one centre") {
  std::mt19937_64 rng(4245);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int rep = 0; rep < 4; ++rep) {
      Shell a = rnd_shell(rng, {0, unp(rng), unc(rng)}), b = rnd_shell(rng, {0, unp(rng), unc(rng)});
      Shell c = rnd_shell(rng, {0, unp(rng), unc(rng)}), d = rnd_shell(rng, {0, unp(rng), unc(rng)});
      b.center = a.center;
      d.center = c.center;
      const Basis bs({a, b, c, d}, ang);
      const Basis e1({product_shell(bs.shell(0), bs.shell(1))}, ang, Normalization::Raw),
          e2({product_shell(bs.shell(2), bs.shell(3))}, ang, Normalization::Raw);
      for (double w : {0.0, 0.3, -0.3, 5.0}) {
        const DVec r4 = evaluate(ws, mk(Op::Coulomb4c, 0, w), bs, {0, 1, 2, 3});
        const std::vector<ShellView> v2 = {e1.shell(0), e2.shell(0)};
        const DVec r2 = evaluate(ws, mk(Op::Coulomb2c, 0, w), v2, ang);
        expect_close("product (ab|cd)=f^2(e1|e2)", std::string(ang_name(ang)) + " w=" + std::to_string(w), r4,
                     scaled(r2, sfac(ang) * sfac(ang)), 1e-12);
      }
    }
}

// ---- multipoles --------------------------------------------------------------------------------------

TEST_CASE("identity: multipole order 0 == overlap") {
  std::mt19937_64 rng(31337);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la : {0, 1, 3, 6})
      for (int lb : {0, 2, 6, 8}) {
        const Basis bs({rnd_shell(rng, {la, unp(rng), unc(rng)}), rnd_shell(rng, {lb, unp(rng), unc(rng)})}, ang);
        OpSpec m = mk(Op::Multipole, 0);
        m.origin = random_vec(rng, 3.0);
        expect_close("multipole0 == overlap", std::string(ang_name(ang)) + " " + std::to_string(la) + "," + std::to_string(lb),
                     evaluate(ws, m, bs, {0, 1}), evaluate(ws, mk(Op::Overlap), bs, {0, 1}), 1e-13);
      }
}

TEST_CASE("identity: exact origin-shift law of multipole moments, orders 1..4") {
  // M_p(O') = sum_{q <= p} prod_d C(p_d,q_d) (-d_d)^{p_d-q_d} M_q(O),  d = O' - O  (r-O' = (r-O) - d)
  std::mt19937_64 rng(31338);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  const auto binom = [](int n, int k) { double r = 1; for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i; return r; };
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& ls : std::vector<std::pair<int, int>>{{0, 0}, {1, 0}, {2, 3}, {5, 1}, {6, 4}}) {
      const Basis bs({rnd_shell(rng, {ls.first, unp(rng), unc(rng)}), rnd_shell(rng, {ls.second, unp(rng), unc(rng)})}, ang);
      const ShellView a = bs.shell(0), b = bs.shell(1);
      const std::size_t per = bdim(a, ang) * bdim(b, ang);
      const Vec3 O = random_vec(rng, 2.0), O2 = random_vec(rng, 3.0);
      const Vec3 d = {O2[0] - O[0], O2[1] - O[1], O2[2] - O[2]};
      std::vector<DVec> M, M2;
      for (int o = 0; o <= 4; ++o) {
        OpSpec m = mk(Op::Multipole, o);
        m.origin = O;
        M.push_back(evaluate(ws, m, bs, {0, 1}));
        m.origin = O2;
        M2.push_back(evaluate(ws, m, bs, {0, 1}));
      }
      for (int n = 1; n <= 4; ++n) {
        DVec pred(M[static_cast<std::size_t>(n)].size(), 0.0);
        for (int c = 0; c < kernel::multipole_ncomp(n); ++c) {
          int px, py, pz;
          cart_powers(n, c, px, py, pz);
          for (int qx = 0; qx <= px; ++qx)
            for (int qy = 0; qy <= py; ++qy)
              for (int qz = 0; qz <= pz; ++qz) {
                const int qn = qx + qy + qz;
                const double w = binom(px, qx) * std::pow(-d[0], px - qx) * binom(py, qy) * std::pow(-d[1], py - qy) *
                                 binom(pz, qz) * std::pow(-d[2], pz - qz);
                const double* src = &M[static_cast<std::size_t>(qn)][static_cast<std::size_t>(cart_index(qx, qy, qz)) * per];
                for (std::size_t x = 0; x < per; ++x) pred[static_cast<std::size_t>(c) * per + x] += w * src[x];
              }
        }
        expect_close("multipole origin shift", std::string(ang_name(ang)) + " order " + std::to_string(n) + " l=(" +
                     std::to_string(ls.first) + "," + std::to_string(ls.second) + ")", M2[static_cast<std::size_t>(n)], pred, 1e-11);
      }
    }
}

// ---- range separation --------------------------------------------------------------------------------

TEST_CASE("identity: erf(wr)/r + erfc(wr)/r == 1/r for 2c, 3c, 4c") {
  std::mt19937_64 rng(555);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2);
  const std::vector<std::vector<int>> l2 = {{0, 0}, {2, 1}, {6, 3}, {4, 7}};
  const std::vector<std::vector<int>> l3 = {{0, 0, 0}, {1, 2, 3}, {5, 2, 4}, {2, 6, 1}};
  const std::vector<std::vector<int>> l4 = {{0, 0, 0, 0}, {1, 2, 0, 3}, {3, 2, 4, 1}, {5, 1, 2, 2}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.01, 0.3, 5.0}) {
      for (const auto& ls : l2) {
        const Basis bs({rnd_shell(rng, {ls[0], unp(rng), unc(rng)}), rnd_shell(rng, {ls[1], unp(rng), unc(rng)})}, ang);
        const DVec full = evaluate(ws, mk(Op::Coulomb2c, 0, 0.0), bs, {0, 1});
        DVec sum = evaluate(ws, mk(Op::Coulomb2c, 0, w), bs, {0, 1});
        const DVec lr = evaluate(ws, mk(Op::Coulomb2c, 0, -w), bs, {0, 1});
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += lr[i];
        expect_close("erf+erfc=1/r (2c)", std::string(ang_name(ang)) + " w=" + std::to_string(w), sum, full, 1e-11);
      }
      for (const auto& ls : l3) {
        std::vector<Shell> sh;
        for (int l : ls) sh.push_back(rnd_shell(rng, {l, unp(rng), unc(rng)}));
        const Basis bs(sh, ang);
        const DVec full = evaluate(ws, mk(Op::Coulomb3c, 0, 0.0), bs, {0, 1, 2});
        DVec sum = evaluate(ws, mk(Op::Coulomb3c, 0, w), bs, {0, 1, 2});
        const DVec lr = evaluate(ws, mk(Op::Coulomb3c, 0, -w), bs, {0, 1, 2});
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += lr[i];
        expect_close("erf+erfc=1/r (3c)", std::string(ang_name(ang)) + " w=" + std::to_string(w), sum, full, 1e-11);
      }
      for (const auto& ls : l4) {
        std::vector<Shell> sh;
        for (int l : ls) sh.push_back(rnd_shell(rng, {l, unp(rng), unc(rng)}));
        const Basis bs(sh, ang);
        const DVec full = evaluate(ws, mk(Op::Coulomb4c, 0, 0.0), bs, {0, 1, 2, 3});
        DVec sum = evaluate(ws, mk(Op::Coulomb4c, 0, w), bs, {0, 1, 2, 3});
        const DVec lr = evaluate(ws, mk(Op::Coulomb4c, 0, -w), bs, {0, 1, 2, 3});
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += lr[i];
        expect_close("erf+erfc=1/r (4c)", std::string(ang_name(ang)) + " w=" + std::to_string(w), sum, full, 1e-11);
      }
    }
}

TEST_CASE("identity: omega -> 1e4 (erf) approaches the full Coulomb operator as 1/omega^2") {
  // The deviation of erf(w r)/r from 1/r is erfc(w r)/r, which for smooth densities scales like
  // pi/w^2 * (overlap of the two densities); exponents are kept <= 3 so that 1e4 gives ~1e-7.
  std::mt19937_64 rng(556);
  kernel::Workspace ws;
  const auto mkshell = [&](int l) {
    Shell s;
    s.l = l;
    s.ncontr = 1;
    s.exponents = {rnd_exp(rng, 0.2, 3.0)};
    s.coefficients = {1.0};
    s.center = random_vec(rng, 1.0);
    return s;
  };
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& ls : std::vector<std::vector<int>>{{0, 0, 0, 0}, {1, 0, 1, 0}, {1, 1, 0, 0}, {2, 1, 1, 2}}) {
      std::vector<Shell> sh;
      for (int l : ls) sh.push_back(mkshell(l));
      const Basis bs(sh, ang);
      const DVec full = evaluate(ws, mk(Op::Coulomb4c, 0, 0.0), bs, {0, 1, 2, 3});
      const DVec e3 = evaluate(ws, mk(Op::Coulomb4c, 0, 1e3), bs, {0, 1, 2, 3});
      const DVec e4 = evaluate(ws, mk(Op::Coulomb4c, 0, 1e4), bs, {0, 1, 2, 3});
      const double d3 = rel_dev(e3, full), d4 = rel_dev(e4, full);
      note_worst("omega->1e4 (erf vs 1/r)", d4);
      INFO(ang_name(ang) << ": rel dev w=1e3 " << d3 << ", w=1e4 " << d4);
      CHECK(d4 < 1e-5);
      CHECK(d4 < 0.05 * d3 + 1e-13);  // 1/w^2 convergence: 100x smaller deviation per decade (5% margin x5)
      // 2c and 3c as well
      const DVec f2 = evaluate(ws, mk(Op::Coulomb2c, 0, 0.0), bs, {0, 1});
      expect_close("omega->1e4 (erf vs 1/r)", "2c", evaluate(ws, mk(Op::Coulomb2c, 0, 1e4), bs, {0, 1}), f2, 1e-5);
      const DVec f3 = evaluate(ws, mk(Op::Coulomb3c, 0, 0.0), bs, {0, 1, 2});
      expect_close("omega->1e4 (erf vs 1/r)", "3c", evaluate(ws, mk(Op::Coulomb3c, 0, 1e4), bs, {0, 1, 2}), f3, 1e-5);
    }
}

// ---- kinetic energy via the exponent-raising relation (exact) ----------------------------------------

TEST_CASE("identity: kinetic energy from overlaps of raised/lowered primitives (exact relation)") {
  // For a cartesian primitive g_n = x^i y^j z^k exp(-b r^2) (n = (i,j,k)):
  //   -1/2 Laplacian g_n = b(2|n|+3) g_n - 2 b^2 sum_d g_{n+2e_d} - 1/2 sum_d n_d (n_d-1) g_{n-2e_d}
  // so  T[a][n] = b(2l+3) S[a][n] - 2 b^2 sum_d S[a][n+2e_d] - 1/2 sum_d n_d(n_d-1) S[a][n-2e_d]
  // uses only the overlap kernel on shells with l+2 and l-2. Exact up to rounding (tolerance 1e-11).
  std::mt19937_64 rng(98765);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  const Angular ang = Angular::Cartesian;
  for (int la : {0, 1, 2, 4})
    for (int lb : {0, 1, 2, 3, 5, 6}) {
      const Shell a = rnd_shell(rng, {la, unp(rng), unc(rng)});
      Shell bfull;  // multi-primitive Raw shell used by the kinetic kernel
      bfull.l = lb;
      bfull.ncontr = 1;
      bfull.center = random_vec(rng, 2.0);
      const int nb = 1 + (la + lb) % 3;
      for (int p = 0; p < nb; ++p) {
        bfull.exponents.push_back(rnd_exp(rng, 0.1, 15.0) * (1.0 + 0.2 * p));
        bfull.coefficients.push_back(0.3 + 0.4 * p * ((p % 2) ? -1.0 : 1.0));
      }
      const Basis ba({a}, ang), bb({bfull}, ang, Normalization::Raw);
      const ShellView va = ba.shell(0);
      const std::size_t da = bdim(va, ang), n0 = static_cast<std::size_t>(ncart(lb));
      DVec pred(da * n0, 0.0);
      for (int p = 0; p < nb; ++p) {
        const double beta = bfull.exponents[static_cast<std::size_t>(p)], w = bfull.coefficients[static_cast<std::size_t>(p)];
        const auto prim = [&](int l) {
          Shell s;
          s.l = l;
          s.ncontr = 1;
          s.center = bfull.center;
          s.exponents = {beta};
          s.coefficients = {1.0};
          return s;
        };
        const Basis b0({prim(lb)}, ang, Normalization::Raw), bu({prim(lb + 2)}, ang, Normalization::Raw);
        DVec S0(da * n0), Su(da * static_cast<std::size_t>(ncart(lb + 2))), Sd;
        kernel::overlap(va, b0.shell(0), ang, ws, S0.data());
        kernel::overlap(va, bu.shell(0), ang, ws, Su.data());
        const std::size_t nu = static_cast<std::size_t>(ncart(lb + 2));
        std::size_t ndn = 0;
        if (lb >= 2) {
          const Basis bd({prim(lb - 2)}, ang, Normalization::Raw);
          ndn = static_cast<std::size_t>(ncart(lb - 2));
          Sd.resize(da * ndn);
          kernel::overlap(va, bd.shell(0), ang, ws, Sd.data());
        }
        for (std::size_t r = 0; r < da; ++r)
          for (int c = 0; c < ncart(lb); ++c) {
            int n[3];
            cart_powers(lb, c, n[0], n[1], n[2]);
            double t = beta * (2 * lb + 3) * S0[r * n0 + static_cast<std::size_t>(c)];
            for (int d = 0; d < 3; ++d) {
              int m[3] = {n[0], n[1], n[2]};
              m[d] += 2;
              t -= 2.0 * beta * beta * Su[r * nu + static_cast<std::size_t>(cart_index(m[0], m[1], m[2]))];
              if (n[d] >= 2) {
                m[d] -= 4;
                t -= 0.5 * n[d] * (n[d] - 1) * Sd[r * ndn + static_cast<std::size_t>(cart_index(m[0], m[1], m[2]))];
              }
            }
            pred[r * n0 + static_cast<std::size_t>(c)] += w * t;
          }
      }
      DVec T(da * n0, std::nan(""));
      kernel::kinetic(va, bb.shell(0), ang, ws, T.data());
      expect_close("kinetic via raising relation", "la=" + std::to_string(la) + " lb=" + std::to_string(lb), T, pred, 1e-11);
    }
}

// ---- closed forms for s primitives -------------------------------------------------------------------

TEST_CASE("closed forms: s primitives (S, T, V, (s|s), (ss|s), (ss|ss), <sss>), cartesian and spherical") {
  std::mt19937_64 rng(2468);
  kernel::Workspace ws;
  bite::testing::uniform_real_distribution<double> uc(0.3, 1.3);
  const auto prim = [&](double alpha, const Vec3& c, double coef) {
    Shell s;
    s.l = 0;
    s.ncontr = 1;
    s.exponents = {alpha};
    s.coefficients = {coef};
    s.center = c;
    return s;
  };
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const double f = sfac(ang);
    for (int rep = 0; rep < 24; ++rep) {
      const bool far = rep % 6 == 5;  // widely separated (100 bohr): erf -> 1, overlaps underflow
      const double c1 = uc(rng), c2 = -uc(rng), c3 = uc(rng), c4 = uc(rng);
      const double al = rnd_exp(rng, 0.05, 30), be = rnd_exp(rng, 0.05, 30), ga = rnd_exp(rng, 0.05, 30), de = rnd_exp(rng, 0.05, 30);
      const Vec3 A = random_vec(rng, 2.0);
      Vec3 B = random_vec(rng, 2.0), C = random_vec(rng, 2.0), D = random_vec(rng, 2.0);
      if (far) {
        B = {A[0] + 100.0, A[1] - 30.0, A[2] + 20.0};
        C ={A[0] - 50.0, A[1] + 90.0, A[2] - 80.0};
        D = {C[0] - 60.0, C[1] + 70.0, C[2] + 10.0};
      }
      const Basis bs({prim(al, A, c1), prim(be, B, c2), prim(ga, C, c3), prim(de, D, c4)}, ang, Normalization::Raw);
      const std::string lab = std::string(ang_name(ang)) + (far ? " far " : " near ") + "rep " + std::to_string(rep);
      const double tol = far ? 1e-10 : 1e-12, tiny = 1e-290;
      const double pab = al + be, mu = al * be / pab, R2 = dist2(A, B);
      const Vec3 P = {(al * A[0] + be * B[0]) / pab, (al * A[1] + be * B[1]) / pab, (al * A[2] + be * B[2]) / pab};
      const double Kab = std::exp(-mu * R2);
      const double amp2 = f * f * c1 * c2;
      // overlap, kinetic
      const double S = amp2 * std::pow(kPi / pab, 1.5) * Kab;
      expect_close_scalar("closed form overlap", lab, evaluate(ws, mk(Op::Overlap), bs, {0, 1})[0], S, tol, tiny);
      expect_close_scalar("closed form kinetic", lab, evaluate(ws, mk(Op::Kinetic), bs, {0, 1})[0],
                          S * mu * (3.0 - 2.0 * mu * R2), tol, tiny * 100);
      // nuclear attraction with two charges
      OpSpec nuc = mk(Op::Nuclear);
      nuc.charges = {{2.0, C}, {-0.5, D}};
      double V = 0.0;
      for (const PointCharge& q : nuc.charges)
        V -= q.charge * amp2 * (2.0 * kPi / pab) * Kab * F0(pab * dist2(P, q.position));
      // (cancellation between the two charges is mild; compare to the larger term via abs tolerance)
      expect_close_scalar("closed form nuclear", lab, evaluate(ws, nuc, bs, {0, 1})[0], V, tol * 10, tiny * 100);
      // omega variants of (a|b), (ab|c), (ab|cd)
      for (double w : {0.0, 0.7, -0.7}) {
        // erfc = (1/r) - erf is a difference of O(1/R) terms: the closed form itself carries ~1e-14 relative-to-full noise
        const auto atol = [&](double full) { return w < 0 ? 1e-14 * std::abs(full) : tiny; };
        const double ab2 = f * f * c1 * c3;  // (a|c): amplitudes f c1 and f c3
        expect_close_scalar("closed form (a|b)", lab + " w=" + std::to_string(w),
                            evaluate(ws, mk(Op::Coulomb2c, 0, w), bs, {0, 2})[0],
                            ab2 * gauss_coulomb(1.0, al, 1.0, ga, dist2(A, C), w), tol,
                            atol(ab2 * gauss_coulomb(1.0, al, 1.0, ga, dist2(A, C), 0.0)));
        expect_close_scalar("closed form (ab|c)", lab + " w=" + std::to_string(w),
                            evaluate(ws, mk(Op::Coulomb3c, 0, w), bs, {0, 1, 2})[0],
                            f * f * f * c1 * c2 * c3 * gauss_coulomb(Kab, pab, 1.0, ga, dist2(P, C), w), tol,
                            atol(f * f * f * c1 * c2 * c3 * gauss_coulomb(Kab, pab, 1.0, ga, dist2(P, C), 0.0)));
        const double qd = ga + de, muc = ga * de / qd;
        const Vec3 Q = {(ga * C[0] + de * D[0]) / qd, (ga * C[1] + de * D[1]) / qd, (ga * C[2] + de * D[2]) / qd};
        expect_close_scalar("closed form (ab|cd)", lab + " w=" + std::to_string(w),
                            evaluate(ws, mk(Op::Coulomb4c, 0, w), bs, {0, 1, 2, 3})[0],
                            f * f * f * f * c1 * c2 * c3 * c4 *
                                gauss_coulomb(Kab, pab, std::exp(-muc * dist2(C, D)), qd, dist2(P, Q), w),
                            tol,
                            atol(f * f * f * f * c1 * c2 * c3 * c4 *
                                 gauss_coulomb(Kab, pab, std::exp(-muc * dist2(C, D)), qd, dist2(P, Q), 0.0)));
      }
      // three-centre overlap
      const double s3 = al + be + ga;
      const double K3 = std::exp(-(al * be * dist2(A, B) + al * ga * dist2(A, C) + be * ga * dist2(B, C)) / s3);
      expect_close_scalar("closed form <abc>", lab, evaluate(ws, mk(Op::Overlap3c), bs, {0, 1, 2})[0],
                          f * f * f * c1 * c2 * c3 * std::pow(kPi / s3, 1.5) * K3, tol, tiny);
    }
  }
}

// ---- limits -----------------------------------------------------------------------------------------

TEST_CASE("limit: point charge at 1e6 bohr gives -q S/R, corrected at first order by the dipole") {
  // 1/|r - C| = 1/R + n.r/R^2 + O(R^-3), C = R n, origin at 0:  V = -q (S/R + n.D/R^2).
  std::mt19937_64 rng(1357);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& ls : std::vector<std::pair<int, int>>{{0, 0}, {0, 1}, {1, 1}, {2, 0}, {2, 3}, {4, 2}, {6, 6}}) {
      const Basis bs({rnd_shell(rng, {ls.first, unp(rng), unc(rng)}, 1.5), rnd_shell(rng, {ls.second, unp(rng), unc(rng)}, 1.5)}, ang);
      Vec3 n = random_vec(rng, 1.0);
      const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      for (double& x : n) x /= nn;
      const double R = 1e6, q = 1.7;
      OpSpec nuc = mk(Op::Nuclear);
      nuc.charges = {{q, {R * n[0], R * n[1], R * n[2]}}};
      OpSpec dip = mk(Op::Multipole, 1);  // origin (0,0,0)
      const DVec V = evaluate(ws, nuc, bs, {0, 1}), S = evaluate(ws, mk(Op::Overlap), bs, {0, 1}),
                 D = evaluate(ws, dip, bs, {0, 1});
      const std::size_t per = S.size();
      DVec lead(per), corr(per);
      for (std::size_t i = 0; i < per; ++i) {
        lead[i] = -q * S[i] / R;
        corr[i] = lead[i] - q * (n[0] * D[i] + n[1] * D[per + i] + n[2] * D[2 * per + i]) / (R * R);
      }
      const std::string lab = std::string(ang_name(ang)) + " l=(" + std::to_string(ls.first) + "," + std::to_string(ls.second) + ")";
      expect_close("far charge: leading -qS/R", lab, V, lead, 1e-4, 1e-300);
      expect_close("far charge: with dipole term", lab, V, corr, 1e-9, 1e-300);
    }
}

TEST_CASE("limit: (ab|c) with a very tight normalised s function c approaches the point-charge integral") {
  // c = Raw s Gaussian with exponent g at the charge position C: (ab|c) -> m * (-<a|V_{q=1 at C}|b>) with
  // m = int c = f (pi/g)^{3/2}. The finite-size error is O(alpha/g); it must shrink ~100x from g=1e6 to 1e8.
  std::mt19937_64 rng(1358);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& ls : std::vector<std::pair<int, int>>{{0, 0}, {1, 0}, {1, 2}, {3, 1}, {2, 2}}) {
      Shell a = rnd_shell(rng, {ls.first, unp(rng), unc(rng)}, 1.0), b = rnd_shell(rng, {ls.second, unp(rng), unc(rng)}, 1.0);
      for (double& e : a.exponents) e = std::min(e, 8.0);  // keep the density smooth on the 1e-4 scale
      for (double& e : b.exponents) e = std::min(e, 8.0);
      const Basis ab({a, b}, ang);
      const Vec3 C = random_vec(rng, 1.0);
      OpSpec nuc = mk(Op::Nuclear);
      nuc.charges = {{1.0, C}};
      const DVec V = evaluate(ws, nuc, ab, {0, 1});
      double dev[2];
      int k = 0;
      for (double g : {1e6, 1e8}) {
        Shell c;
        c.l = 0;
        c.ncontr = 1;
        c.center = C;
        c.exponents = {g};
        c.coefficients = {1.0};
        const Basis cb({c}, ang, Normalization::Raw);
        std::vector<ShellView> v = {ab.shell(0), ab.shell(1), cb.shell(0)};
        DVec r = evaluate(ws, mk(Op::Coulomb3c), v, ang);
        const double m = sfac(ang) * std::pow(kPi / g, 1.5);
        DVec expect(V.size());
        for (std::size_t i = 0; i < V.size(); ++i) { r[i] /= m; expect[i] = -V[i]; }
        dev[k++] = rel_dev(r, expect);
        const std::string lab = std::string(ang_name(ang)) + " l=(" + std::to_string(ls.first) + "," + std::to_string(ls.second) + ") g=" + std::to_string(g);
        expect_close("tight s -> point charge", lab, r, expect, g == 1e6 ? 1e-4 : 1e-5);
      }
      INFO("deviation g=1e6: " << dev[0] << ", g=1e8: " << dev[1]);
      CHECK(dev[1] < 0.2 * dev[0] + 1e-11);
    }
}

TEST_CASE("identities: report tolerances") {
  report_worst("identities");
  CHECK(true);
}
