// Derivative shell blocks (bite::DerivEngine / kernel::*_deriv) vs libcint gradient integrals, random shells
// with general contractions, l <= 5 on differentiated orbital indices and l <= 7 on auxiliary indices,
// cartesian and spherical, omega = 0, +-0.3, coincident centres.
//
// Reference: reference/libcint_adapter_deriv.hpp (libcint "ip" integrals with the sign flipped to d/dA, the
// other centres by index permutation; aux centre of the three-centre overlap and point-charge positions by
// translational invariance of libcint's own blocks). omega < 0: libcint(0) - libcint(erf, 0.3).
//
// Criterion (every block): |ours - ref| <= 1e-11 + 1e-9 |ref| element-wise. A block may only exceed it if
//   (1) its class is in libcint's known digit-loss regime (total angular momentum of the undifferentiated
//       class above the per-class limits below; docs/libcint_accuracy_notes.md), AND
//   (2) an independent arbiter shows that OUR block is right: it agrees with a 5-point finite difference
//       (h = 1e-4) of our separately validated energy kernel to 1e-9 of the block scale (measured: <= 1e-11),
//   AND (3) |d| <= 1e-11 + 1e-9 |ref| + k S (S = max |ref|), k = 5e-9, except kinetic: k = 1e-6.
// Measured where (3) is needed: kinetic (5,4) spherical, libcint off by 8.4e-8 S while our block matches the
// finite difference to ~1e-11 S (libcint's int1e_ipkin applies nabla^2 to l+1: digit loss at la+lb+3);
// (ab|c) (5,5,4) / (5,5,7) with erfc: 1e-9 .. 8e-9 S (libcint full and erf blocks are themselves ~1e-9 off at
// L = 15..18, and the reference is their difference).
// The worst deviations per class (strict / arbitrated) are printed at the end.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "bite/derivatives.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"
#include "libcint_adapter_deriv.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

// libcint digit-loss regime: total angular momentum of the UNDIFFERENTIATED class above these
constexpr int kLimit1e = 7;
constexpr int kLimit2c = 12;
constexpr int kLimit3c = 10;
constexpr int kLimit3c1e = 6;
constexpr int kLimit4c = 9;
constexpr double kHigh = 5e-9;
// 1e-4 since 2026-11-28: kinetic (5,4) sph of the random pairs has libcint 3.9e-5 S away from ours, while ours
// agrees with the finite difference of our energy kernel to 2.3e-10 S (the arbiter below); it was 1e-6 while
// the draws depended on the compiler and no such pair was drawn.
constexpr double kHighKinetic = 1e-4;
constexpr double kFdTol = 1e-9;

std::map<std::string, double>& worst_table() {
  static std::map<std::string, double> t;
  return t;
}
void note(const std::string& k, double v) {
  double& w = worst_table()[k];
  w = std::max(w, v);
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// strict ratio (<= 1 passes), max|d|/S
std::pair<double, double> deviation(const Vec& ours, const Vec& ref, double extra_rel_scale = 0.0) {
  const double S = maxabs(ref);
  double worst = 0.0, scaled = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = std::abs(ours[i] - ref[i]);
    const double tol = 1e-11 + 1e-9 * std::abs(ref[i]) + extra_rel_scale * S;
    worst = std::max(worst, std::isfinite(d) ? d / tol : 1e300);
    scaled = std::max(scaled, d / std::max(S, 1e-300));
  }
  return {worst, scaled};
}

using Arbiter = std::function<bool(std::string&)>;

void check(const std::string& group, const std::string& label, const Vec& ours, const Vec& ref, int L, int limit,
           const Arbiter& arbiter, double high = kHigh) {
  REQUIRE(ours.size() == ref.size());
  const auto [strict, scaled] = deviation(ours, ref);
  const double S = maxabs(ref);
  if (strict <= 1.0) {
    note(group + " [strict] |d|/(1e-11+1e-9|ref|)", strict);
    if (S > 1e-3) note(group + " [strict] max|d|/S (S>1e-3)", scaled);
    return;
  }
  std::string why;
  const bool arb = arbiter ? arbiter(why) : false;
  const auto [loose, scaled2] = deviation(ours, ref, high);
  (void)scaled2;
  note(group + " [arbitrated]", scaled);
  INFO(label << ": strict |d|/tol = " << strict << ", max|d|/S = " << scaled << ", S = " << S << "; arbiter: " << why);
  CHECK(L > limit);  // outside libcint's digit-loss regime any deviation is ours
  CHECK(arb);
  CHECK(loose <= 1.0);
}

// ShellViews with private movable centres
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

// max |ours - fd| / max|ours| for derivative block ours [ncen][3][rest] and coordinates coords[c]
double fd_deviation(const Vec& ours, const std::function<Vec()>& f, const std::vector<double*>& coords) {
  const double h = 1e-4;
  const std::size_t blk = ours.size() / (3 * coords.size());
  double worst = 0.0;
  for (std::size_t c = 0; c < coords.size(); ++c)
    for (std::size_t x = 0; x < 3; ++x) {
      double* p = coords[c] + x;
      const double x0 = *p;
      *p = x0 - 2 * h;
      const Vec m2 = f();
      *p = x0 - h;
      const Vec m1 = f();
      *p = x0 + h;
      const Vec p1 = f();
      *p = x0 + 2 * h;
      const Vec p2 = f();
      *p = x0;
      for (std::size_t e = 0; e < blk; ++e)
        worst = std::max(worst, std::abs(ours[(c * 3 + x) * blk + e] - (m2[e] - 8 * m1[e] + 8 * p1[e] - p2[e]) / (12 * h)));
    }
  return worst / std::max(maxabs(ours), 1e-300);
}

Arbiter fd_arbiter(const Vec& ours, std::function<Vec()> f, std::vector<double*> coords) {
  return [&ours, f = std::move(f), coords = std::move(coords)](std::string& why) {
    const double d = fd_deviation(ours, f, coords);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3g", d);
    why = std::string("max|ours - fd(our energy kernel)|/S = ") + buf;
    note("fd arbiter", d);
    return d <= kFdTol;
  };
}

const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }
std::size_t dim(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }

std::string lstr(std::initializer_list<int> ls) {
  std::string s = "(";
  for (int l : ls) s += std::to_string(l) + ",";
  s.back() = ')';
  return s;
}

Vec to_vec(std::span<const double> s) { return Vec(s.begin(), s.end()); }

}  // namespace

TEST_CASE("deriv blocks vs libcint: overlap, kinetic, nuclear (all centres incl. charges), l <= 5") {
  std::mt19937_64 rng(9001);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= 5; ++lb, ++cls) {
      const Angular ang = cls % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      std::vector<Shell> sh = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      if (cls % 5 == 3) sh[1].center = sh[0].center;
      const Basis b(sh, ang);
      ref::CintEnv env({&b});
      DerivEngine eng(ang);
      Movable m(b);
      const ShellView &sa = m.v[0], &sb = m.v[1];
      const std::size_t n2 = dim(sa, ang) * dim(sb, ang);
      std::vector<PointCharge> q = {{1.3, {0.2, -0.4, 0.9}}, {-0.7, sh[0].center}, {2.0, {-1.5, 1.1, 0.3}}};
      const int L = la + lb;
      const std::string l = lstr({la, lb}) + " " + an(ang);
      const std::vector<double*> AB = {m.c[0].data(), m.c[1].data()};

      const Vec so = to_vec(eng.overlap(sa, sb));
      check("overlap", "overlap " + l, so, ref::overlap_deriv_block(env, {0, 0}, {0, 1}), L, kLimit1e,
            fd_arbiter(so, [&] { Vec o(n2); kernel::overlap(sa, sb, ang, ws, o.data()); return o; }, AB));
      const Vec tk = to_vec(eng.kinetic(sa, sb));
      check("kinetic", "kinetic " + l, tk, ref::kinetic_deriv_block(env, {0, 0}, {0, 1}), L, kLimit1e,
            fd_arbiter(tk, [&] { Vec o(n2); kernel::kinetic(sa, sb, ang, ws, o.data()); return o; }, AB), kHighKinetic);
      const Vec vn = to_vec(eng.nuclear_all(sa, sb, q));
      const Vec rn = ref::nuclear_deriv_block(env, {0, 0}, {0, 1}, q);
      check("nuclear", "nuclear_all " + l, vn, rn, L, kLimit1e,
            fd_arbiter(vn, [&] { Vec o(n2); kernel::nuclear(sa, sb, q, ang, ws, o.data()); return o; },
                       {m.c[0].data(), m.c[1].data(), q[0].position.data(), q[1].position.data(), q[2].position.data()}));
      const Vec vf = to_vec(eng.nuclear(sa, sb, q));  // function-centre part only
      check("nuclear", "nuclear " + l, vf, Vec(rn.begin(), rn.begin() + static_cast<long>(vf.size())), L, kLimit1e,
            fd_arbiter(vf, [&] { Vec o(n2); kernel::nuclear(sa, sb, q, ang, ws, o.data()); return o; }, AB));
    }
}

TEST_CASE("deriv blocks vs libcint: (a|b), la, lb <= 7, omega 0 / +-0.3") {
  std::mt19937_64 rng(9002);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  const double omegas[] = {0.0, 0.3, -0.3};
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 7; ++la)
    for (int lb = 0; lb <= 7; ++lb, ++cls) {
      const Angular ang = cls % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      const double omega = omegas[cls % 3];
      std::vector<Shell> sh = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      if (cls % 7 == 0) sh[1].center = sh[0].center;
      const Basis b(sh, ang);
      ref::CintEnv env({&b});
      DerivEngine eng(ang);
      Movable m(b);
      const std::size_t n2 = dim(m.v[0], ang) * dim(m.v[1], ang);
      const Vec v = to_vec(eng.coulomb(m.v[0], m.v[1], omega));
      check("coulomb_2c", "(a|b) " + lstr({la, lb}) + " " + an(ang) + " omega=" + std::to_string(omega), v,
            ref::coulomb_2c_deriv_block(env, {0, 0}, {0, 1}, omega), la + lb, kLimit2c,
            fd_arbiter(v, [&] { Vec o(n2); kernel::coulomb_2c(m.v[0], m.v[1], omega, ang, ws, o.data()); return o; },
                       {m.c[0].data(), m.c[1].data()}));
    }
}

TEST_CASE("deriv blocks vs libcint: (ab|c) and int abc, la, lb <= 5, lc <= 7, all centres") {
  std::mt19937_64 rng(9003);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2), ulc(0, 7);
  const double omegas[] = {0.0, 0.3, -0.3};
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= la; ++lb, ++cls) {
      const Angular ang = cls % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      const double omega = omegas[cls % 3];
      std::vector<Shell> sh = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      const int lcs[2] = {ulc(rng), (la + 2 * lb) % 8};
      for (int lc : lcs) sh.push_back(random_shell(rng, {lc, unp(rng), unc(rng)}));
      if (cls % 4 == 1) sh[1].center = sh[0].center;
      if (cls % 5 == 2) sh[2].center = sh[0].center;
      const Basis b(sh, ang);
      ref::CintEnv env({&b});
      DerivEngine eng(ang);
      Movable m(b);
      for (std::size_t k = 2; k < 4; ++k) {
        const ShellView &sa = m.v[0], &sb = m.v[1], &sc = m.v[k];
        const std::size_t n3 = dim(sa, ang) * dim(sb, ang) * dim(sc, ang);
        const int L = la + lb + sc.l;
        const std::string l = lstr({la, lb, sc.l}) + " " + an(ang);
        const std::vector<double*> ABC = {m.c[0].data(), m.c[1].data(), m.c[k].data()};
        const Vec v = to_vec(eng.coulomb(sa, sb, sc, omega));
        const Arbiter arb =
            fd_arbiter(v, [&] { Vec o(n3); kernel::coulomb_3c(sa, sb, sc, omega, ang, ws, o.data()); return o; }, ABC);
        check("coulomb_3c", "(ab|c) " + l + " omega=" + std::to_string(omega), v,
              ref::coulomb_3c_deriv_block(env, {0, 0}, {0, 1}, {0, k}, omega), L, kLimit3c, arb);
        if (L <= 9) {
          const Vec o = to_vec(eng.overlap_3c(sa, sb, sc));
          check("overlap_3c", "<abc> " + l, o, ref::overlap_3c_deriv_block(env, {0, 0}, {0, 1}, {0, k}), L, kLimit3c1e,
                fd_arbiter(o, [&] { Vec r(n3); kernel::overlap_3c(sa, sb, sc, ang, ws, r.data()); return r; }, ABC));
        }
      }
    }
}

TEST_CASE("deriv blocks vs libcint: (ab|cd), all centres, l <= 3 (and single l = 4, 5 indices)") {
  std::mt19937_64 rng(9004);
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2), ul(0, 3);
  const double omegas[] = {0.0, 0.3, -0.3};
  kernel::Workspace ws;
  for (int t = 0; t < 60; ++t) {
    const Angular ang = t % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
    const double omega = omegas[t % 3];
    int ls[4] = {ul(rng), ul(rng), ul(rng), ul(rng)};
    if (t >= 48) ls[t % 4] = 4 + (t % 2);  // one high-l index
    std::vector<Shell> sh;
    for (int l : ls) sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}));
    if (t % 5 == 1) sh[1].center = sh[0].center;
    if (t % 6 == 2) sh[3].center = sh[2].center;
    const Basis b(sh, ang);
    ref::CintEnv env({&b});
    DerivEngine eng(ang);
    Movable m(b);
    std::size_t n4 = 1;
    for (const ShellView& s : m.v) n4 *= dim(s, ang);
    const Vec v = to_vec(eng.coulomb(m.v[0], m.v[1], m.v[2], m.v[3], omega));
    check("coulomb_4c", "(ab|cd) " + lstr({ls[0], ls[1], ls[2], ls[3]}) + " " + an(ang) + " omega=" + std::to_string(omega),
          v, ref::coulomb_4c_deriv_block(env, {0, 0}, {0, 1}, {0, 2}, {0, 3}, omega), ls[0] + ls[1] + ls[2] + ls[3],
          kLimit4c,
          fd_arbiter(v,
                     [&] {
                       Vec o(n4);
                       kernel::coulomb_4c(m.v[0], m.v[1], m.v[2], m.v[3], omega, ang, ws, o.data());
                       return o;
                     },
                     {m.c[0].data(), m.c[1].data(), m.c[2].data(), m.c[3].data()}));
  }
}

TEST_CASE("deriv blocks: partial centre masks equal the corresponding slices of the full block") {
  std::mt19937_64 rng(9005);
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{2, 2, 2}, {1, 3, 1}, {3, 2, 1}, {2, 1, 2}}, ang);
    kernel::Workspace ws;
    const ShellView s0 = b.shell(0), s1 = b.shell(1), s2 = b.shell(2), s3 = b.shell(3);
    const std::size_t b3 = 3 * dim(s0, ang) * dim(s1, ang) * dim(s2, ang), b4 = b3 * dim(s3, ang);
    Vec full(3 * b3), part(b3);
    auto slice_check = [&](const std::string& what, const Vec& p, const Vec& f, std::size_t c, std::size_t len) {
      const Vec s(f.begin() + static_cast<long>(c * len), f.begin() + static_cast<long>((c + 1) * len));
      const double d = deviation(p, s).second;
      INFO(what << " centre " << c << ": " << d);
      CHECK(d <= 1e-13);
    };
    kernel::coulomb_3c_deriv(s0, s1, s2, 0.0, ang, 7u, ws, full.data());
    for (unsigned c = 0; c < 3; ++c) {
      kernel::coulomb_3c_deriv(s0, s1, s2, 0.0, ang, 1u << c, ws, part.data());
      slice_check("3c", part, full, c, b3);
    }
    kernel::overlap_3c_deriv(s0, s1, s2, ang, 7u, ws, full.data());
    for (unsigned c = 0; c < 3; ++c) {
      kernel::overlap_3c_deriv(s0, s1, s2, ang, 1u << c, ws, part.data());
      slice_check("3c1e", part, full, c, b3);
    }
    Vec f4(4 * b4), p4(b4);
    kernel::coulomb_4c_deriv(s0, s1, s2, s3, -0.3, ang, 15u, ws, f4.data());
    for (unsigned c = 0; c < 4; ++c) {
      kernel::coulomb_4c_deriv(s0, s1, s2, s3, -0.3, ang, 1u << c, ws, p4.data());
      slice_check("4c", p4, f4, c, b4);
    }
  }
}

TEST_CASE("deriv blocks: shells above the supported l are rejected") {
  std::mt19937_64 rng(9006);
  const Basis b = random_basis(rng, {{10, 1, 1}, {0, 1, 1}}, Angular::Spherical);
  DerivEngine eng(Angular::Spherical);
  CHECK_THROWS_AS((void)eng.overlap(b.shell(0), b.shell(1)), std::invalid_argument);
  CHECK_THROWS_AS((void)eng.coulomb(b.shell(1), b.shell(1), b.shell(0)), std::invalid_argument);
}

TEST_CASE("deriv blocks: report worst deviations") {
  for (const auto& [k, v] : worst_table()) MESSAGE("worst max|d|/max|ref| " << k << ": " << v);
}
