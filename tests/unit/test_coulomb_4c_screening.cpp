// coulomb_4c primitive screening (pair data threshold kPairThreshold + quartet threshold kQuartetThreshold)
// vs fully unscreened evaluation on adversarial shells: exponents spread over 1e-2..1e6, separations up to
// ~15 bohr between and within the pairs, general contractions, l <= 3, 1/r and erfc.
// Measures the screening error beyond round-off (round-off level = difference between two unscreened
// evaluations with the primitives summed in different orders) relative to
//   (1) the Cauchy-Schwarz scale sqrt(max|(ab|ab)| max|(cd|cd)|) of the block, and
//   (2) max|block| for every block that is not a far-field remainder more than 1e6 below its Schwarz scale.
#include <doctest.h>

#include <algorithm>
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

namespace {

using Vec = std::vector<double>;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

std::size_t dim(const ShellView& s, Angular ang) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }

// Shell with exponents log-uniform over [lo, hi] (sorted descending, like basis-set files).
Shell wide_shell(std::mt19937_64& rng, int l, int nprim, int ncontr, double lo, double hi) {
  bite::testing::uniform_real_distribution<double> ulog(std::log(lo), std::log(hi)), uc(-1.0, 1.0);
  Shell s;
  s.l = l;
  s.ncontr = ncontr;
  for (int i = 0; i < nprim; ++i) s.exponents.push_back(std::exp(ulog(rng)));
  std::sort(s.exponents.rbegin(), s.exponents.rend());
  s.coefficients.resize(static_cast<std::size_t>(nprim * ncontr));
  for (double& c : s.coefficients) {
    do { c = uc(rng); } while (std::abs(c) < 0.05);
  }
  return s;
}

Shell reversed(const Shell& s) {
  Shell r = s;
  const int np = static_cast<int>(s.exponents.size());
  std::reverse(r.exponents.begin(), r.exponents.end());
  for (int c = 0; c < s.ncontr; ++c) std::reverse(r.coefficients.begin() + c * np, r.coefficients.begin() + (c + 1) * np);
  return r;
}

}  // namespace

TEST_CASE("coulomb_4c screening never drops a significant contribution (wide exponents, large separations)") {
  std::mt19937_64 rng(4444);
  kernel::Workspace ws;
  double worst_s = 0.0;     // max excess / Schwarz scale
  double worst = 0.0;       // max excess / max|block| (blocks within 1e6 of their Schwarz scale)
  double worst_supp = 0.0;  // the same for far-field-suppressed blocks (informational)
  double raw_s = 0.0, raw = 0.0;  // raw max|screened - unscreened| / Schwarz scale, / max|block| (incl. round-off)
  int quartet_screened = 0, pair_screened = 0, total = 0;
  for (int it = 0; it < 96; ++it) {
    const int la = it % 4, lb = (it / 4) % 3, lc = (it / 2) % 4, ld = (it / 3) % 2;
    const Angular ang = (it % 2) ? Angular::Cartesian : Angular::Spherical;
    const double sep_ab = 0.3 + 0.08 * (it % 12);  // within the pairs: 0.3 .. 1.2 bohr
    const double sep = 0.5 + 0.15 * it;            // between the pairs: up to ~15 bohr
    Shell a = wide_shell(rng, la, 7, 1 + it % 3, 1e-2, 1e6);
    Shell b = wide_shell(rng, lb, 5, 1 + (it / 2) % 2, 3e-2, 3e5);
    Shell c = wide_shell(rng, lc, 6, 1 + (it / 3) % 2, (it % 3 == 0) ? 1e2 : 1e-2, (it % 3 == 0) ? 1e6 : 1e3);
    Shell d = wide_shell(rng, ld, 4, 1, 1e-2, 1e4);
    a.center = {0.0, 0.0, 0.0};
    b.center = {sep_ab * 0.6, -sep_ab * 0.48, sep_ab * 0.64};
    c.center = {sep * 0.36, sep * 0.48, -sep * 0.8};
    d.center = (it % 4 == 0) ? c.center : std::array<double, 3>{c.center[0] - 0.7, c.center[1] + 0.2, c.center[2]};
    const Basis bs({a, b, c, d}, ang), br({reversed(a), b, reversed(c), d}, ang);
    const ShellView sa = bs.shell(0), sb = bs.shell(1), sc = bs.shell(2), sd = bs.shell(3);
    kernel::Workspace::Scope scope(ws);
    const kernel::ShellPairData ab = kernel::make_shell_pair_data(sa, sb, ang, ws);
    const kernel::ShellPairData cd = kernel::make_shell_pair_data(sc, sd, ang, ws);
    const kernel::ShellPairData ab0 = kernel::make_shell_pair_data(sa, sb, ang, ws, 0.0);
    const kernel::ShellPairData cd0 = kernel::make_shell_pair_data(sc, sd, ang, ws, 0.0);
    const kernel::ShellPairData abr = kernel::make_shell_pair_data(br.shell(0), br.shell(1), ang, ws, 0.0);
    const kernel::ShellPairData cdr = kernel::make_shell_pair_data(br.shell(2), br.shell(3), ang, ws, 0.0);
    pair_screened += (ab.nprim < ab0.nprim) || (cd.nprim < cd0.nprim);
    const std::size_t n = dim(sa, ang) * dim(sb, ang) * dim(sc, ang) * dim(sd, ang);
    Vec v(n), vq0(n), v0(n), vr(n);
    for (double omega : {0.0, -0.3}) {
      ++total;
      kernel::coulomb_4c(ab, cd, omega, ws, v.data());          // default screening
      kernel::coulomb_4c(ab, cd, omega, ws, vq0.data(), 0.0);   // pair screening only
      kernel::coulomb_4c(ab0, cd0, omega, ws, v0.data(), 0.0);  // no screening at all
      kernel::coulomb_4c(abr, cdr, omega, ws, vr.data(), 0.0);  // no screening, other summation order
      quartet_screened += (v != vq0);
      double diff = 0.0, noise = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        diff = std::max(diff, std::abs(v[i] - v0[i]));
        noise = std::max(noise, std::abs(vr[i] - v0[i]));
      }
      const double excess = std::max(0.0, diff - 4.0 * noise);
      Vec qab(dim(sa, ang) * dim(sb, ang) * dim(sa, ang) * dim(sb, ang));
      Vec qcd(dim(sc, ang) * dim(sd, ang) * dim(sc, ang) * dim(sd, ang));
      kernel::coulomb_4c(ab0, ab0, omega, ws, qab.data(), 0.0);
      kernel::coulomb_4c(cd0, cd0, omega, ws, qcd.data(), 0.0);
      const double schwarz = std::sqrt(maxabs(qab) * maxabs(qcd));
      const double scale = maxabs(v0);
      worst_s = std::max(worst_s, excess / schwarz);
      raw_s = std::max(raw_s, diff / schwarz);
      if (scale >= 1e-6 * schwarz) raw = std::max(raw, diff / scale);
      INFO("it=" << it << " l=(" << la << lb << "|" << lc << ld << ") " << (ang == Angular::Spherical ? "sph" : "cart")
                 << " omega=" << omega << " pairs kept " << ab.nprim << "/" << ab0.nprim << ", " << cd.nprim << "/"
                 << cd0.nprim << " max|block|=" << scale << " schwarz=" << schwarz << " max|d|=" << diff
                 << " round-off=" << noise);
      CHECK(excess <= 1e-14 * schwarz);
      if (scale >= 1e-6 * schwarz) {
        const double rel = scale > 0.0 ? excess / scale : excess;
        worst = std::max(worst, rel);
        CHECK(rel <= 1e-14);
      } else {
        worst_supp = std::max(worst_supp, scale > 0.0 ? excess / scale : excess);
      }
    }
  }
  std::printf("[coulomb_4c screening] %d blocks: quartet screening active in %d, pair screening in %d (of %d shell sets)\n",
              total, quartet_screened, pair_screened, total / 2);
  std::printf("[coulomb_4c screening] worst (|screened - unscreened| - 4 round-off): %.3e of the Schwarz scale, "
              "%.3e of max|block| (blocks within 1e6 of their Schwarz scale); far-field-suppressed blocks %.3e\n",
              worst_s, worst, worst_supp);
  std::printf("[coulomb_4c screening] raw max|screened - unscreened| (round-off included): %.3e of the Schwarz scale, "
              "%.3e of max|block|\n",
              raw_s, raw);
  std::fflush(stdout);
  CHECK(quartet_screened >= total / 6);  // the test really exercises the quartet screening
}

// The output scale of coulomb_4c (StoredJK's orbit factor) is one multiplication of the finished element, and the
// extremes the two-centre pair builder stores for the quartet pre-test equal what the kernel computes without them:
// both bit-identical to the plain call, over l <= 3 (incl. (ss|ss)), general contractions, both angular types, erfc.
TEST_CASE("coulomb_4c output scale and stored primitive extremes are exact") {
  std::mt19937_64 rng(6565);
  kernel::Workspace ws;
  int scaled = 0;
  for (int it = 0; it < 48; ++it) {
    const int la = it % 4, lb = (it / 4) % 3, lc = (it / 2) % 4, ld = (it / 3) % 2;
    const Angular ang = (it % 2) ? Angular::Cartesian : Angular::Spherical;
    Shell a = wide_shell(rng, la, 1 + it % 6, 1 + it % 2, 1e-1, 1e4);
    Shell b = wide_shell(rng, lb, 1 + (it / 2) % 4, 1, 1e-1, 1e3);
    Shell c = wide_shell(rng, lc, 1 + (it / 3) % 5, 1 + (it / 5) % 2, 1e-1, 1e4);
    Shell d = wide_shell(rng, ld, 1 + it % 3, 1, 1e-1, 1e3);
    a.center = {0.0, 0.0, 0.0};
    b.center = {0.4, -0.3, 0.5};
    c.center = {1.1 + 0.1 * it, 0.7, -0.9};
    d.center = (it % 4 == 0) ? c.center : std::array<double, 3>{c.center[0] - 0.7, c.center[1] + 0.2, c.center[2]};
    const Basis bs({a, b, c, d}, ang);
    kernel::Workspace::Scope scope(ws);
    const kernel::ShellPairData ab = kernel::make_shell_pair_data(bs.shell(0), bs.shell(1), ang, ws);
    const kernel::ShellPairData cd = kernel::make_shell_pair_data(bs.shell(2), bs.shell(3), ang, ws);
    // stored extremes = the extremes of the arrays
    for (const kernel::ShellPairData* d : {&ab, &cd}) {
      REQUIRE(d->ext_n == d->nprim);
      REQUIRE(d->ext_p == d->p);
      REQUIRE(d->ext_bound == d->bound);
      CHECK(d->ext_bmin == *std::min_element(d->bound, d->bound + d->nprim));
      CHECK(d->ext_bmax == *std::max_element(d->bound, d->bound + d->nprim));
      CHECK(d->ext_pmin == *std::min_element(d->p, d->p + d->nprim));
      CHECK(d->ext_pmax == *std::max_element(d->p, d->p + d->nprim));
    }
    kernel::ShellPairData ab_plain = ab, cd_plain = cd;  // copies without the stored extremes
    ab_plain.ext_n = -1;
    cd_plain.ext_p = nullptr;
    const std::size_t n = dim(bs.shell(0), ang) * dim(bs.shell(1), ang) * dim(bs.shell(2), ang) * dim(bs.shell(3), ang);
    Vec v(n), w(n), x(n);
    for (double omega : {0.0, -0.4}) {
      for (double thr : {kernel::kQuartetThreshold, 1e-6}) {
        kernel::coulomb_4c(ab, cd, omega, ws, v.data(), thr);
        kernel::coulomb_4c(ab_plain, cd_plain, omega, ws, w.data(), thr);
        CHECK(v == w);
        for (double s : {2.0, 8.0, 3.0, -0.5}) {
          kernel::coulomb_4c(ab, cd, omega, ws, x.data(), thr, s);
          bool same = true;
          for (std::size_t i = 0; i < n; ++i) same = same && (x[i] == v[i] * s);
          CHECK(same);
          ++scaled;
        }
      }
    }
  }
  CHECK(scaled == 48 * 2 * 2 * 4);
}
