// Derivative blocks vs central finite differences of the (independently validated) energy kernels, for
// every integral class and every centre, including point-charge positions and the multipole origin.
// No libcint involved.
//
// Stencil: 5-point central difference, h = 1e-4 bohr (truncation O(h^4 f^(5)) ~ 1e-12 of the block scale for
// exponents up to 60; rounding ~ eps S / h ~ 1e-12). Criterion: max |deriv - fd| <= 1e-8 * S, with S the
// largest |element| of the derivative block (plus an absolute 1e-13 floor for negligible blocks).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
constexpr double kStep = 1e-4;
constexpr double kTol = 1e-8;

std::map<std::string, double>& worst_table() {
  static std::map<std::string, double> t;
  return t;
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// ShellViews with private, movable centres
struct Movable {
  std::vector<ShellView> v;
  std::vector<std::array<double, 3>> c;
  explicit Movable(const Basis& b) {
    for (std::size_t i = 0; i < b.nshell(); ++i) {
      v.push_back(b.shell(i));
      c.push_back({v.back().center[0], v.back().center[1], v.back().center[2]});
    }
    for (std::size_t i = 0; i < v.size(); ++i) v[i].center = c[i].data();
  }
};

using EnergyFn = std::function<Vec()>;

// 5-point derivative of f with respect to coordinate *x
Vec fd(const EnergyFn& f, double* x) {
  const double x0 = *x;
  *x = x0 - 2 * kStep;
  const Vec m2 = f();
  *x = x0 - kStep;
  const Vec m1 = f();
  *x = x0 + kStep;
  const Vec p1 = f();
  *x = x0 + 2 * kStep;
  const Vec p2 = f();
  *x = x0;
  Vec d(m2.size());
  for (std::size_t i = 0; i < d.size(); ++i) d[i] = (m2[i] - 8 * m1[i] + 8 * p1[i] - p2[i]) / (12 * kStep);
  return d;
}

// coords[c] = pointer to the 3 coordinates of centre c of the derivative block (layout [ncen][3][rest])
void check_fd(const std::string& group, const std::string& label, const Vec& deriv, const EnergyFn& f,
              const std::vector<double*>& coords) {
  const std::size_t ncen = coords.size();
  REQUIRE(deriv.size() % (3 * ncen) == 0);
  const std::size_t blk = deriv.size() / (3 * ncen);
  const double S = maxabs(deriv);
  double worst = 0.0;
  for (std::size_t c = 0; c < ncen; ++c)
    for (std::size_t x = 0; x < 3; ++x) {
      const Vec d = fd(f, coords[c] + x);
      REQUIRE(d.size() == blk);
      for (std::size_t e = 0; e < blk; ++e) worst = std::max(worst, std::abs(deriv[(c * 3 + x) * blk + e] - d[e]));
    }
  const double rel = worst / std::max(S, 1e-300);
  double& w = worst_table()[group];
  if (S > 1e-10) w = std::max(w, rel);
  INFO(label << ": max|deriv - fd| = " << worst << ", S = " << S << ", rel = " << rel);
  CHECK(worst <= kTol * S + 1e-13);
}

std::size_t dim(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }
const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

}  // namespace

TEST_CASE("deriv fd: overlap, kinetic, nuclear (+charges), multipole (+origin), (a|b)") {
  std::mt19937_64 rng(77);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= 4; ++lb, ++cls) {
      const Angular ang = cls % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      const Basis b({random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})}, ang);
      Movable m(b);
      const ShellView &a = m.v[0], &bb = m.v[1];
      const std::size_t n2 = dim(a, ang) * dim(bb, ang);
      const std::string l = "(" + std::to_string(la) + "," + std::to_string(lb) + ") " + an(ang);
      const std::vector<double*> AB = {m.c[0].data(), m.c[1].data()};
      Vec d(6 * n2);
      kernel::overlap_deriv(a, bb, ang, ws, d.data());
      check_fd("overlap", "overlap " + l, d, [&] { Vec o(n2); kernel::overlap(a, bb, ang, ws, o.data()); return o; }, AB);
      kernel::kinetic_deriv(a, bb, ang, ws, d.data());
      check_fd("kinetic", "kinetic " + l, d, [&] { Vec o(n2); kernel::kinetic(a, bb, ang, ws, o.data()); return o; }, AB);
      // nuclear with charges at a general point and on centre A: function centres and charge positions
      std::vector<PointCharge> q = {{1.7, {0.3, -0.8, 1.1}}, {-0.6, m.c[0]}};
      Vec dn((2 + q.size()) * 3 * n2);
      kernel::nuclear_deriv_all(a, bb, q, ang, ws, dn.data());
      check_fd("nuclear", "nuclear_all " + l, dn,
               [&] { Vec o(n2); kernel::nuclear(a, bb, q, ang, ws, o.data()); return o; },
               {m.c[0].data(), m.c[1].data(), q[0].position.data(), q[1].position.data()});
      kernel::nuclear_deriv(a, bb, q, ang, ws, d.data());
      {  // function-centre part: per-charge sum (nuclear_deriv_all) vs all charges at once (nuclear_deriv)
        double dd = 0.0;
        for (std::size_t e = 0; e < 6 * n2; ++e) dd = std::max(dd, std::abs(dn[e] - d[e]));
        INFO("nuclear_deriv vs nuclear_deriv_all " << l << ": " << dd);
        CHECK(dd <= 1e-12 * maxabs(d) + 1e-14);
      }
      // multipoles order 1..2 incl. origin derivative = -(A + B)
      for (int order = 1; order <= 2; ++order) {
        std::array<double, 3> O = {0.2, -0.3, 0.5};
        const std::size_t nc = static_cast<std::size_t>(kernel::multipole_ncomp(order));
        Vec dm(6 * nc * n2);
        kernel::multipole_deriv(a, bb, O.data(), order, ang, ws, dm.data());
        const EnergyFn fm = [&] { Vec o(nc * n2); kernel::multipole(a, bb, O.data(), order, ang, ws, o.data()); return o; };
        check_fd("multipole", "multipole order " + std::to_string(order) + " " + l, dm, fm, AB);
        Vec dO(3 * nc * n2);
        for (std::size_t e = 0; e < dO.size(); ++e) dO[e] = -(dm[e] + dm[dO.size() + e]);
        check_fd("multipole", "multipole origin order " + std::to_string(order) + " " + l, dO, fm, {O.data()});
      }
      for (double omega : {0.0, 0.3, -0.3}) {
        kernel::coulomb_2c_deriv(a, bb, omega, ang, ws, d.data());
        check_fd("coulomb_2c", "(a|b) " + l + " omega " + std::to_string(omega), d,
                 [&] { Vec o(n2); kernel::coulomb_2c(a, bb, omega, ang, ws, o.data()); return o; }, AB);
      }
    }
}

TEST_CASE("deriv fd: (ab|c), int abc, all centres") {
  std::mt19937_64 rng(78);
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2), ulc(0, 7);
  kernel::Workspace ws;
  const double omegas[] = {0.0, 0.3, -0.3};
  int cls = 0;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= la; ++lb, ++cls) {
      const Angular ang = cls % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      const double omega = omegas[cls % 3];
      std::vector<Shell> sh = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)}),
                               random_shell(rng, {ulc(rng), unp(rng), unc(rng)})};
      if (cls % 4 == 1) sh[2].center = sh[0].center;
      const Basis b(sh, ang);
      Movable m(b);
      const ShellView &a = m.v[0], &bb = m.v[1], &c = m.v[2];
      const std::size_t n3 = dim(a, ang) * dim(bb, ang) * dim(c, ang);
      const std::string l = "(" + std::to_string(la) + "," + std::to_string(lb) + "," + std::to_string(c.l) + ") " + an(ang);
      const std::vector<double*> ABC = {m.c[0].data(), m.c[1].data(), m.c[2].data()};
      Vec d(9 * n3);
      kernel::coulomb_3c_deriv(a, bb, c, omega, ang, 7u, ws, d.data());
      check_fd("coulomb_3c", "(ab|c) " + l + " omega " + std::to_string(omega), d,
               [&] { Vec o(n3); kernel::coulomb_3c(a, bb, c, omega, ang, ws, o.data()); return o; }, ABC);
      kernel::overlap_3c_deriv(a, bb, c, ang, 7u, ws, d.data());
      check_fd("overlap_3c", "<abc> " + l, d,
               [&] { Vec o(n3); kernel::overlap_3c(a, bb, c, ang, ws, o.data()); return o; }, ABC);
    }
}

TEST_CASE("deriv fd: (ab|cd), all centres") {
  std::mt19937_64 rng(79);
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2), ul(0, 3);
  kernel::Workspace ws;
  const double omegas[] = {0.0, 0.3, -0.3};
  for (int t = 0; t < 16; ++t) {
    const Angular ang = t % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
    const double omega = omegas[t % 3];
    int ls[4] = {ul(rng), ul(rng), ul(rng), ul(rng)};
    if (t >= 14) ls[t % 4] = 4 + t % 2;
    std::vector<Shell> sh;
    for (int l : ls) sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}));
    if (t % 3 == 1) sh[3].center = sh[0].center;
    const Basis b(sh, ang);
    Movable m(b);
    std::size_t n4 = 1;
    for (const ShellView& s : m.v) n4 *= dim(s, ang);
    Vec d(12 * n4);
    kernel::coulomb_4c_deriv(m.v[0], m.v[1], m.v[2], m.v[3], omega, ang, 15u, ws, d.data());
    check_fd("coulomb_4c",
             "(ab|cd) (" + std::to_string(ls[0]) + std::to_string(ls[1]) + std::to_string(ls[2]) + std::to_string(ls[3]) +
                 ") " + an(ang) + " omega " + std::to_string(omega),
             d,
             [&] {
               Vec o(n4);
               kernel::coulomb_4c(m.v[0], m.v[1], m.v[2], m.v[3], omega, ang, ws, o.data());
               return o;
             },
             {m.c[0].data(), m.c[1].data(), m.c[2].data(), m.c[3].data()});
  }
}

TEST_CASE("deriv fd: report worst deviations") {
  for (const auto& [k, v] : worst_table()) MESSAGE("worst max|deriv - fd| / max|deriv| " << k << ": " << v);
}
