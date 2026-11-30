// ShellPairData: screening safety, zero-coefficient padding, coincident centres, consistency of the
// Hermite -> AO matrix with the overlap kernel, steady-state allocation; component timings (skipped).
#include <doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
constexpr double kPi = 3.14159265358979323846;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

std::size_t dim(const ShellView& s, Angular ang) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }

// Shell with exponents log-uniform over [lo, hi] (sorted descending, like basis-set files).
Shell wide_shell(std::mt19937_64& rng, int l, int nprim, int ncontr, double lo, double hi, double box) {
  bite::testing::uniform_real_distribution<double> ulog(std::log(lo), std::log(hi)), uc(-1.0, 1.0), ux(-box, box);
  Shell s;
  s.l = l;
  s.ncontr = ncontr;
  for (int i = 0; i < nprim; ++i) s.exponents.push_back(std::exp(ulog(rng)));
  std::sort(s.exponents.rbegin(), s.exponents.rend());
  s.coefficients.resize(static_cast<std::size_t>(nprim * ncontr));
  for (double& c : s.coefficients) {
    do { c = uc(rng); } while (std::abs(c) < 0.05);
  }
  s.center = {ux(rng), ux(rng), ux(rng)};
  return s;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F>
double time_ns(F&& f, int reps) {
  double best = 1e300;
  for (int r = 0; r < 5; ++r) {
    const double t0 = now();
    for (int i = 0; i < reps; ++i) f();
    best = std::min(best, (now() - t0) / reps);
  }
  return best * 1e9;
}

}  // namespace

TEST_CASE("pair screening never drops a significant primitive pair (wide exponents, large separations)") {
  std::mt19937_64 rng(99);
  kernel::Workspace ws;
  double worst = 0.0;  // max (|screened - unscreened| - 4 round-off) / max |block|
  double worst_s = 0.0;     // same relative to the Cauchy-Schwarz scale
  double worst_supp = 0.0;  // relative to max|block| for far-field-suppressed blocks
  int screened_cases = 0, total = 0;
  for (int it = 0; it < 240; ++it) {
    const int la = it % 5, lb = (it / 5) % 4, lc = (it / 3) % 6;
    const Angular ang = (it % 2) ? Angular::Cartesian : Angular::Spherical;
    const double sep = 0.5 + 0.06 * it;  // up to ~15 bohr
    Shell a = wide_shell(rng, la, 8, 1 + it % 3, 1e-2, 1e6, 0.0);
    Shell b = wide_shell(rng, lb, 7, 1 + (it / 2) % 2, 3e-2, 3e5, 0.0);
    b.center = {sep * 0.6, -sep * 0.48, sep * 0.64};
    // auxiliary: very tight or very diffuse, sitting on A, on B or in between
    const double cexp_lo = (it % 3 == 0) ? 1e3 : 1e-2, cexp_hi = (it % 3 == 0) ? 1e5 : 10.0;
    Shell c = wide_shell(rng, lc, 3, 1, cexp_lo, cexp_hi, 0.0);
    const double f = (it % 4) / 3.0;
    for (int x = 0; x < 3; ++x) c.center[static_cast<std::size_t>(x)] = f * b.center[static_cast<std::size_t>(x)];
    // the same shells with the primitives of a in reverse order: an unscreened block summed in another
    // order measures the round-off level of the block (it can exceed 1e-16 max|block| by far when the
    // contributions of the primitive pairs cancel)
    Shell arev = a;
    std::reverse(arev.exponents.begin(), arev.exponents.end());
    for (int cc = 0; cc < a.ncontr; ++cc)
      std::reverse(arev.coefficients.begin() + cc * 8, arev.coefficients.begin() + (cc + 1) * 8);
    const Basis bs({a, b, c}, ang), bsr({arev, b, c}, ang);
    const ShellView sa = bs.shell(0), sb = bs.shell(1), sc = bs.shell(2);
    kernel::Workspace::Scope scope(ws);
    const kernel::ShellPairData scr = kernel::make_shell_pair_data(sa, sb, ang, ws);
    const kernel::ShellPairData all = kernel::make_shell_pair_data(sa, sb, ang, ws, 0.0);
    const kernel::ShellPairData rev = kernel::make_shell_pair_data(bsr.shell(0), bsr.shell(1), ang, ws, 0.0);
    CHECK(scr.nprim <= all.nprim);
    screened_cases += scr.nprim < all.nprim;
    ++total;
    const std::size_t n = dim(sa, ang) * dim(sb, ang) * dim(sc, ang);
    Vec v1(n), v2(n), v3(n);
    for (double omega : {0.0, -0.3}) {
      kernel::coulomb_3c(scr, sc, omega, ws, v1.data());
      kernel::coulomb_3c(all, sc, omega, ws, v2.data());
      kernel::coulomb_3c(rev, sc, omega, ws, v3.data());
      const double scale = maxabs(v2);
      double d = 0.0, noise = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        d = std::max(d, std::abs(v1[i] - v2[i]));
        noise = std::max(noise, std::abs(v3[i] - v2[i]));
      }
      const double excess = std::max(0.0, d - 4.0 * noise);  // screening error beyond round-off
      const double rel = scale > 0.0 ? excess / scale : excess;
      // Cauchy-Schwarz scale of the block: sqrt(max (ab|ab)) sqrt(max (c|c))
      Vec q4(dim(sa, ang) * dim(sb, ang) * dim(sa, ang) * dim(sb, ang)), q2(dim(sc, ang) * dim(sc, ang));
      kernel::coulomb_4c(sa, sb, sa, sb, omega, ang, ws, q4.data());
      kernel::coulomb_2c(sc, sc, omega, ang, ws, q2.data());
      const double schwarz = std::sqrt(maxabs(q4) * maxabs(q2));
      worst_s = std::max(worst_s, excess / schwarz);
      INFO("it=" << it << " l=(" << la << lb << "|" << lc << ") sep=" << sep << " kept " << scr.nprim << "/"
                 << all.nprim << " scale=" << scale << " schwarz=" << schwarz << " maxdiff=" << d << " round-off=" << noise);
      // (1) every block: screening error <= 1e-18 of its Cauchy-Schwarz scale
      CHECK(excess <= 1e-18 * schwarz);
      // (2) relative to the block itself, unless the block is a far-field remainder more than 1e6 below
      //     its Schwarz scale (there the value itself is ~1e-14 absolute and the relative measure meaningless)
      if (scale >= 1e-6 * schwarz) {
        worst = std::max(worst, rel);
        CHECK(rel <= 1e-14);
      } else {
        worst_supp = std::max(worst_supp, rel);
      }
    }
  }
  std::printf("[pair_data] screening: %d of %d pairs screened, worst (|screened - unscreened| - 4 round-off) / max|block| = %.3e\n",
              screened_cases, total, worst);
  std::printf("[pair_data] screening: worst excess / Schwarz scale = %.3e; far-field-suppressed blocks: worst excess / "
              "max|block| = %.3e\n",
              worst_s, worst_supp);
  CHECK(screened_cases > total / 4);  // the test really exercises the screening
}

TEST_CASE("pair data drops zero-coefficient padding primitives; results unchanged") {
  std::mt19937_64 rng(5);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int l = 0; l <= 3; ++l) {
      // shell with ncontr = 2 and primitives 1 and 3 zero in both contractions (basis-file padding)
      Shell a = random_shell(rng, l, 5, 2);
      for (int c = 0; c < 2; ++c) a.coefficients[static_cast<std::size_t>(c * 5 + 1)] = a.coefficients[static_cast<std::size_t>(c * 5 + 3)] = 0.0;
      Shell a2 = a;  // same functions without the padding primitives
      a2.exponents = {a.exponents[0], a.exponents[2], a.exponents[4]};
      a2.coefficients.clear();
      for (int c = 0; c < 2; ++c)
        for (int p : {0, 2, 4}) a2.coefficients.push_back(a.coefficients[static_cast<std::size_t>(c * 5 + p)]);
      const Shell b = random_shell(rng, (l + 1) % 3, 2, 1), c = random_shell(rng, l, 2, 1);
      // Raw normalisation: identical internal coefficients for a and a2
      const Basis B1({a, b, c}, ang, Normalization::Raw), B2({a2, b, c}, ang, Normalization::Raw);
      kernel::Workspace::Scope scope(ws);
      const kernel::ShellPairData p1 = kernel::make_shell_pair_data(B1.shell(0), B1.shell(1), ang, ws, 0.0);
      const kernel::ShellPairData p2 = kernel::make_shell_pair_data(B2.shell(0), B2.shell(1), ang, ws, 0.0);
      CHECK(p1.nprim == 3 * 2);
      CHECK(p2.nprim == 3 * 2);
      const kernel::ShellPairData o1 = kernel::make_one_centre_data(B1.shell(0), ang, ws);
      CHECK(o1.nprim == 3);
      for (int k = 0; k < o1.nprim; ++k) CHECK(o1.prim_a[k] != 1);
      const std::size_t n3 = dim(B1.shell(0), ang) * dim(B1.shell(1), ang) * dim(B1.shell(2), ang);
      Vec v1(n3), v2(n3);
      kernel::coulomb_3c(p1, B1.shell(2), 0.0, ws, v1.data());
      kernel::coulomb_3c(p2, B2.shell(2), 0.0, ws, v2.data());
      for (std::size_t i = 0; i < n3; ++i) CHECK(v1[i] == doctest::Approx(v2[i]).epsilon(1e-14));
      const std::size_t n2 = dim(B1.shell(0), ang) * dim(B1.shell(2), ang);
      Vec w1(n2), w2(n2);
      kernel::coulomb_2c(o1, kernel::make_one_centre_data(B1.shell(2), ang, ws), 0.0, ws, w1.data());
      kernel::coulomb_2c(kernel::make_one_centre_data(B2.shell(0), ang, ws), kernel::make_one_centre_data(B2.shell(2), ang, ws),
                         0.0, ws, w2.data());
      for (std::size_t i = 0; i < n2; ++i) CHECK(w1[i] == doctest::Approx(w2[i]).epsilon(1e-14));
    }
}

// The Hermite -> AO matrix integrates to the overlap:  <a|b>[row] = sum_k E[k][h=0][row] (pi/p_k)^(3/2).
TEST_CASE("pair data Hermite matrix reproduces the overlap kernel (general contraction, coincident centres)") {
  std::mt19937_64 rng(17);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 5; ++la)
      for (int lb = 0; lb <= 4; ++lb) {
        std::vector<Shell> sh = {random_shell(rng, la, 3, 2), random_shell(rng, lb, 2, 2)};
        const bool coincident = (la + lb) % 3 == 0;
        if (coincident) sh[1].center = sh[0].center;
        const Basis b(sh, ang);
        const ShellView sa = b.shell(0), sb = b.shell(1);
        kernel::Workspace::Scope scope(ws);
        const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, ang, ws, 0.0);
        REQUIRE(pd.nprim == 6);
        CHECK(pd.nrows == static_cast<int>(dim(sa, ang) * dim(sb, ang)));
        CHECK(pd.nrows_pad % 4 == 0);
        Vec ov(dim(sa, ang) * dim(sb, ang));
        kernel::overlap(sa, sb, ang, ws, ov.data());
        double worst = 0.0;
        for (int r = 0; r < pd.nrows; ++r) {
          double s = 0.0;
          for (int k = 0; k < pd.nprim; ++k) {
            const double f = kPi / pd.p[k];
            s += pd.E[static_cast<std::size_t>(k) * static_cast<std::size_t>(pd.nherm * pd.nrows_pad) + static_cast<std::size_t>(r)] *
                 f * std::sqrt(f);
          }
          worst = std::max(worst, std::abs(s - ov[static_cast<std::size_t>(r)]));
        }
        INFO("la=" << la << " lb=" << lb << (coincident ? " coincident" : ""));
        CHECK(worst <= 1e-13 * std::max(1.0, maxabs(ov)));
        // padding rows are zero
        for (int k = 0; k < pd.nprim; ++k)
          for (int h = 0; h < pd.nherm; ++h)
            for (int r = pd.nrows; r < pd.nrows_pad; ++r)
              CHECK(pd.E[(static_cast<std::size_t>(k) * static_cast<std::size_t>(pd.nherm) + static_cast<std::size_t>(h)) *
                             static_cast<std::size_t>(pd.nrows_pad) +
                         static_cast<std::size_t>(r)] == 0.0);
        if (coincident)
          for (int k = 0; k < pd.nprim; ++k) {
            CHECK(pd.Kab[k] == 1.0);
            CHECK(pd.Px[k] == doctest::Approx(sa.center[0]));
          }
        // one-centre variant with Hermite data: <a|1> style check through its E (h = 0)
        const kernel::ShellPairData oc = kernel::make_one_centre_data(sa, ang, ws, true);
        CHECK(oc.one_centre);
        CHECK(oc.nj == (ang == Angular::Spherical ? 1 : la / 2 + 1));
        REQUIRE(oc.E != nullptr);
      }
}

TEST_CASE("pair data and 2c/3c kernels do not allocate in steady state") {
  std::mt19937_64 rng(8);
  const Basis b = random_basis(rng, {{3, 4, 2}, {2, 3, 1}, {4, 2, 1}}, Angular::Spherical);
  kernel::Workspace ws;
  Vec out(8192);
  auto round = [&] {
    kernel::Workspace::Scope s(ws);
    const kernel::ShellPairData pd = kernel::make_shell_pair_data(b.shell(0), b.shell(1), Angular::Spherical, ws);
    const kernel::ShellPairData cd = kernel::make_one_centre_data(b.shell(2), Angular::Spherical, ws);
    kernel::coulomb_3c(pd, cd, 0.0, ws, out.data());
    kernel::coulomb_2c(cd, cd, 0.0, ws, out.data());
  };
  round();
  round();
  const std::size_t cap = ws.capacity();
  for (int i = 0; i < 50; ++i) round();
  CHECK(ws.capacity() == cap);
}

TEST_CASE("pair data component timings (informational)" * doctest::skip()) {
  std::mt19937_64 rng(7);
  const int cls[][4] = {{0, 0, 0, 1}, {1, 1, 2, 1}, {2, 2, 3, 1}, {0, 0, 0, 3}, {1, 1, 2, 3}, {2, 2, 4, 1}, {2, 1, 1, 1}};
  for (const auto& c : cls) {
    const Basis b = random_basis(rng, {{c[0], c[3], 1}, {c[1], c[3], 1}, {c[2], c[3], 1}}, Angular::Spherical);
    const ShellView sa = b.shell(0), sb = b.shell(1), sc = b.shell(2);
    kernel::Workspace ws, wp, wc;
    Vec out(4096);
    const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, Angular::Spherical, wp);
    const kernel::ShellPairData cd = kernel::make_one_centre_data(sc, Angular::Spherical, wc);
    const int reps = 20000;
    const double t_pair = time_ns(
        [&] {
          kernel::Workspace::Scope s(ws);
          kernel::make_shell_pair_data(sa, sb, Angular::Spherical, ws);
        },
        reps);
    const double t_one = time_ns(
        [&] {
          kernel::Workspace::Scope s(ws);
          kernel::make_one_centre_data(sc, Angular::Spherical, ws);
        },
        reps);
    const double t_core = time_ns([&] { kernel::coulomb_3c(pd, cd, 0.0, ws, out.data()); }, reps);
    const double t_full = time_ns([&] { kernel::coulomb_3c(sa, sb, sc, 0.0, Angular::Spherical, ws, out.data()); }, reps);
    const double t_2c = time_ns([&] { kernel::coulomb_2c(cd, cd, 0.0, ws, out.data()); }, reps);
    std::printf("(%d%d|%d) K=%d  pair %.1f ns  one-centre %.1f ns  core %.1f ns  full %.1f ns  2c(cc) %.1f ns\n", c[0],
                c[1], c[2], c[3], t_pair, t_one, t_core, t_full, t_2c);
  }
}

