// Screening of coulomb_3c_hessian (bite/hessians.hpp; docs/implementation.md part 2, section 5.5):
//  * screening off (Screening::off(), enabled = false, threshold 0, negative, NaN, infinite) is one computation:
//    bit-identical results, every visited triple computed. Against the code before screening existed (3b5a79f)
//    the off result was compared bit for bit once (docs/verification.md);
//  * every element of a screened Hessian deviates from the unscreened one by at most (skipped triples) x tau, at
//    tau = 1e-14 (default) .. 1e-4, spherical and cartesian, omega 0 / erfc 0.3, butane def2-SVP + jkfit with the
//    core-Hamiltonian density; screened results bit-identical for 1, 3 and 8 threads and exactly symmetric;
//  * the bound of a single triple is never below its largest Hessian element (random shells l <= 4 / aux l <= 6,
//    contracted, three atoms or the pair on one atom, omega 0 / +-0.3): one triple per Hessian, tau = max|H|
//    must keep it; the bound itself is found by bisection (decision skip iff bound < tau) and its tightness
//    max|H| / bound reported;
//  * "measure:" (skipped; --no-skip): skip fraction, time and error on decane and eicosane def2-SVP + jkfit
//    (docs/benchmarks.md, docs/verification.md).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/hessians.hpp"
#include "common/contracted.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "drivers/hessians_3c_detail.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

ExecOptions sopts(int nthreads, double omega, Screening s) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  o.screening = s;
  return o;
}
Screening thr(double t) {
  Screening s;
  s.threshold = t;
  return s;
}

int natom_of(const Basis& a, const Basis& b) {
  int n = 0;
  for (const Basis* x : {&a, &b})
    for (std::size_t s = 0; s < x->nshell(); ++s) n = std::max(n, x->shell(s).atom + 1);
  return n;
}

Vec random_vec(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}

struct Run {
  Vec H;
  bite::detail::Hess3cCount n;
};
Run run(const Basis& orb, const Basis& aux, const Vec& D, const Vec& c, const ExecOptions& o) {
  const int na = natom_of(orb, aux);
  Run r;
  r.H.assign(9 * static_cast<std::size_t>(na) * static_cast<std::size_t>(na), 0.0);
  r.n = bite::detail::coulomb_3c_hessian_counted(orb, aux, D.data(), c.data(), na, r.H.data(), o);
  return r;
}

std::string tag(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

}  // namespace

TEST_CASE("coulomb_3c_hessian screening off: one computation for every way of switching it off") {
  const auto atoms = alkane(4);
  const Basis orb = load_basis(atoms, "def2-svp"), aux = load_basis(atoms, "def2-universal-jkfit");
  const Vec D = core_density(orb, atoms), c = random_vec(aux.nbf(), 71);
  for (const double omega : {0.0, -0.3}) {
    const Run off = run(orb, aux, D, c, sopts(0, omega, Screening::off()));
    CHECK(off.n.visited > 0);
    CHECK(off.n.computed == off.n.visited);
    Screening dis = thr(1e-3);
    dis.enabled = false;
    for (const Screening s : {thr(0.0), thr(-1.0), thr(std::numeric_limits<double>::quiet_NaN()),
                              thr(std::numeric_limits<double>::infinity()), dis}) {
      const Run r = run(orb, aux, D, c, sopts(0, omega, s));
      CHECK(bit_equal(r.H, off.H));
      CHECK(r.n.computed == off.n.visited);
    }
    // the public entry points give the same bits
    CHECK(bit_equal(coulomb_3c_hessian(orb, aux, D, c, sopts(3, omega, Screening::off())), off.H));
  }
}

TEST_CASE("coulomb_3c_hessian screening: error <= skipped x tau, threads bit-identical, exact symmetry") {
  const auto atoms = alkane(4);
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = load_basis(atoms, "def2-svp", ang), aux = load_basis(atoms, "def2-universal-jkfit", ang);
    const int na = static_cast<int>(atoms.size());
    const Vec D = core_density(orb, atoms), c = random_vec(aux.nbf(), 72);
    for (const double omega : {0.0, -0.3}) {
      const Run off = run(orb, aux, D, c, sopts(0, omega, Screening::off()));
      const double hmax = max_abs(off.H);
      std::size_t last_skip = 0;
      for (const double tau : {Screening{}.threshold, 1e-10, 1e-7, 1e-4}) {
        const Run s1 = run(orb, aux, D, c, sopts(1, omega, thr(tau)));
        const Run s3 = run(orb, aux, D, c, sopts(3, omega, thr(tau)));
        const Run s8 = run(orb, aux, D, c, sopts(8, omega, thr(tau)));
        CHECK(bit_equal(s1.H, s3.H));
        CHECK(bit_equal(s1.H, s8.H));
        CHECK(s1.n.visited == off.n.visited);
        CHECK(s1.n.computed == s8.n.computed);
        CHECK(max_asymmetry(s1.H, na) == 0.0);
        const std::size_t skip = s1.n.visited - s1.n.computed;
        CHECK(skip >= last_skip);
        last_skip = skip;
        const double err = max_abs_diff(s1.H, off.H);
        // rounding: the chunk cut differs with screening (summation order), 1e-13 max|H| covers it
        CHECK(err <= static_cast<double>(skip) * tau + 1e-13 * hmax);
        MESSAGE("butane " << tag(ang) << " omega " << omega << " tau " << tau << ": skipped "
                          << 100.0 * static_cast<double>(skip) / static_cast<double>(s1.n.visited) << " % of "
                          << s1.n.visited << " triples, max|H - H_off| = " << err << " = " << err / tau
                          << " tau (max|H| " << hmax << ")");
      }
      CHECK(last_skip > 0);
    }
  }
}

TEST_CASE("coulomb_3c_hessian screening: the bound of one triple is never below its largest element") {
  std::mt19937_64 rng(20261212);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  double tmin = 1e300, tmax = 0.0;
  int ntri = 0;
  for (int trial = 0; trial < 48; ++trial) {
    const Angular ang = trial % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
    const double omega = trial % 3 == 0 ? 0.0 : (trial % 3 == 1 ? 0.3 : -0.3);
    const bool one_atom = trial % 4 == 3;  // pair on one atom (i > j there as well)
    auto spec = [&](int lmax) {
      return ShellSpec{static_cast<int>(u(rng) * (lmax + 1)) % (lmax + 1), 1 + static_cast<int>(u(rng) * 3) % 3,
                       1 + static_cast<int>(u(rng) * 2) % 2};
    };
    std::array<double, 3> pos[3];
    for (int a = 0; a < 3; ++a) {
      const double r = a == 0 ? 0.0 : 0.5 + 6.0 * u(rng);
      const double ct = 2.0 * u(rng) - 1.0, ph = 6.283185307179586 * u(rng), st = std::sqrt(1.0 - ct * ct);
      pos[a] = {r * st * std::cos(ph), r * st * std::sin(ph), r * ct};
    }
    std::vector<Shell> so, sx;
    for (int s = 0; s < 2; ++s) {
      Shell sh = random_shell(rng, spec(4));
      sh.atom = one_atom ? 0 : s;
      sh.center = pos[sh.atom];
      so.push_back(sh);
    }
    Shell p = random_shell(rng, spec(6));
    p.atom = 2;
    p.center = pos[2];
    sx.push_back(p);
    const Basis orb(so, ang), aux(sx, ang);
    const std::size_t n = orb.nbf();
    // density only in the block (shell 1, shell 0): one pair, one triple
    Vec D(n * n, 0.0);
    const ShellView a = orb.shell(1), b = orb.shell(0);
    const Vec r = random_vec(static_cast<std::size_t>(a.nfunc * b.nfunc), 100 + static_cast<unsigned>(trial));
    for (int x = 0; x < a.nfunc; ++x)
      for (int y = 0; y < b.nfunc; ++y)
        D[(a.offset + static_cast<std::size_t>(x)) * n + b.offset + static_cast<std::size_t>(y)] =
            r[static_cast<std::size_t>(x * b.nfunc + y)];
    const Vec c = random_vec(aux.nbf(), 200 + static_cast<unsigned>(trial));
    const Run off = run(orb, aux, D, c, sopts(1, omega, Screening::off()));
    REQUIRE(off.n.visited == 1);
    const double hmax = max_abs(off.H);
    if (hmax == 0.0) continue;
    // rigorous: at tau = max|H| the triple is kept
    CHECK(run(orb, aux, D, c, sopts(1, omega, thr(hmax))).n.computed == 1);
    // the bound: kept at lo, skipped at hi
    double lo = hmax, hi = hmax;
    while (run(orb, aux, D, c, sopts(1, omega, thr(hi))).n.computed == 1) hi *= 16.0;
    for (int it = 0; it < 40; ++it) {
      const double mid = std::sqrt(lo * hi);
      (run(orb, aux, D, c, sopts(1, omega, thr(mid))).n.computed == 1 ? lo : hi) = mid;
    }
    const double t = hmax / lo;
    tmin = std::min(tmin, t);
    tmax = std::max(tmax, t);
    ++ntri;
  }
  MESSAGE(ntri << " single triples: max|H| / bound in [" << tmin << ", " << tmax << "]");
  CHECK(ntri >= 40);
  CHECK(tmax <= 1.0);
}

TEST_CASE("measure: coulomb_3c_hessian screening on decane / eicosane def2-SVP + def2-universal-jkfit" *
          doctest::skip()) {
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    bool random_d;
  };
  for (const Sys& s : {Sys{"decane random D", decane(), true}, Sys{"decane core D", decane(), false},
                       Sys{"eicosane core D", alkane(20), false}}) {
    const Basis orb = load_basis(s.atoms, "def2-svp"), aux = load_basis(s.atoms, "def2-universal-jkfit");
    const int na = static_cast<int>(s.atoms.size());
    Vec D, c;
    if (s.random_d) {
      D = random_vec(orb.nbf() * orb.nbf(), 61);  // the benchmark of docs/benchmarks.md (S6-4)
      c = random_vec(aux.nbf(), 62);
    } else {
      D = core_density(orb, s.atoms);
      c = fit_density(orb, aux, D);
    }
    for (const int nt : {1, 8}) {
      auto best = [&](int reps, auto&& f) {
        double t = 1e300;
        for (int r = 0; r < reps; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          f();
          t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return t;
      };
      const int reps = nt == 1 ? 2 : 3;
      Run off, on;
      const double t0 = best(reps, [&] { off = run(orb, aux, D, c, sopts(nt, 0.0, Screening::off())); });
      const double t1 = best(reps, [&] { on = run(orb, aux, D, c, sopts(nt, 0.0, Screening{})); });
      const double tg = best(reps, [&] { (void)coulomb_3c_gradient(orb, aux, D, c, sopts(nt, 0.0, Screening{})); });
      const double err = max_abs_diff(on.H, off.H);
      // tau = 1e-300 skips only triples whose bound underflows (contributions below 1e-300) but cuts the chunks by
      // the screened cost model: the deviation is that of the summation order
      const Run tiny = run(orb, aux, D, c, sopts(nt, 0.0, thr(1e-300)));
      const double err_round = max_abs_diff(tiny.H, off.H);
      MESSAGE(std::string(s.label) << " (" << na << " atoms, " << orb.nbf() << " / " << aux.nbf() << " bf), " << nt
                      << " thr: hessian off " << t0 * 1e3 << " ms, default " << t1 * 1e3 << " ms (ratio " << t1 / t0
                      << "), skipped " << 100.0 * static_cast<double>(on.n.visited - on.n.computed) /
                                              static_cast<double>(on.n.visited)
                      << " % of " << on.n.visited << " triples; max|H - H_off| " << err << " (summation order alone, tau 1e-300 with "
                      << tiny.n.visited - tiny.n.computed << " skipped: " << err_round << "; max|H| "
                      << max_abs(off.H) << "); gradient (default) " << tg * 1e3 << " ms, hessian = " << t1 / tg
                      << " gradients");
    }
  }
}
