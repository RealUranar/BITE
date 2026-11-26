// Regression tests of the numerics round after the stress tool (docs/verification.md):
//   * direct erfc: exponentially small short-range integrals are accurate relative to THEMSELVES (closed form
//     with std::erfc), and erfc blocks obey their own Schwarz bound at large |omega| (1/r - erf did not);
//   * build_jk buffer cap (ExecOptions::buffer_bytes): capped runs are bit-identical to uncapped ones;
//   * coulomb_3c_deriv with an l = 10 auxiliary shell that is not differentiated.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "gtoint/gtoint.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

using namespace gtoint;

namespace {

Shell mk(int l, std::array<double, 3> c, std::vector<double> e) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = std::move(e);
  s.coefficients.assign(s.exponents.size(), 1.0);
  return s;
}

}  // namespace

TEST_CASE("erfc (s|s): exponentially small values accurate relative to themselves") {
  // (s_a|s_b)_erfc / (s_a|s_b)_1/r = (erfc(sqrt(uT)) - erfc(sqrt T)) / erf(sqrt T), T = rho R^2,
  // u = w^2/(rho + w^2); compared where that closed form has no cancellation (erfc(sqrt T) <= erfc(sqrt uT)/2)
  Engine e(Angular::Cartesian);
  double worst = 0.0;
  int n = 0;
  for (double w : {-0.3, -2.0, -20.0}) {
    for (double R : {1.0, 3.0, 8.0, 20.0, 40.0}) {
      for (double a : {0.05, 0.8, 30.0}) {
        const double b = 0.6;
        const Basis bs({mk(0, {0, 0, 0}, {a}), mk(0, {0, 0.3 * R, 0.954 * R}, {b})}, Angular::Cartesian,
                       Normalization::Raw);
        const double R2 = 0.09 * R * R + 0.954 * 0.954 * R * R;
        const double rho = a * b / (a + b), T = rho * R2, u = w * w / (rho + w * w);
        const double e1 = std::erfc(std::sqrt(u * T)), e2 = std::erfc(std::sqrt(T));
        if (!(e1 > 1e-290) || e2 > 0.5 * e1) continue;
        const double full = e.coulomb(bs.shell(0), bs.shell(1), 0.0)[0];
        const double sr = e.coulomb(bs.shell(0), bs.shell(1), w)[0];
        const double ref = (e1 - e2) / std::erf(std::sqrt(T));
        const double rel = std::abs(sr / full - ref) / ref;
        // std::erfc ~1 ulp, amplified by d ln erfc(x) / d ln x ~ 2 uT through the rounding of T
        CHECK_MESSAGE(rel <= 1e-13 + 4.4e-16 * u * T, "omega " << w << " R " << R << " a " << a << " rel " << rel
                                                             << " value " << sr);
        worst = std::max(worst, rel);
        ++n;
      }
    }
  }
  CHECK(n >= 15);
  MESSAGE("erfc (s|s) closed form: " << n << " cases, worst relative error " << worst);
}

TEST_CASE("erfc blocks obey their own Schwarz bound at large |omega| and separation") {
  // (ab|cd)_erfc <= sqrt((ab|ab)(cd|cd)) with the erfc diagonals; with 1/r - erf the absolute noise of
  // ~1e-16 of the 1/r integral exceeded this bound by orders of magnitude for omega = -1000.
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis bs({mk(1, {0, 0, 0}, {0.3}), mk(2, {0.4, 0.1, -0.2}, {0.9}), mk(0, {6.0, 1.0, 2.0}, {0.5}),
                    mk(1, {6.5, 0.8, 2.3}, {1.4})},
                   ang);
    Engine eng(ang);
    for (double w : {-30.0, -1000.0}) {
      // (Engine results are views of its buffer: copy before the next call)
      auto get = [&](int i, int j, int k, int l) {
        const auto v = eng.coulomb(bs.shell(i), bs.shell(j), bs.shell(k), bs.shell(l), w);
        return std::vector<double>(v.begin(), v.end());
      };
      const std::vector<double> blk = get(0, 1, 2, 3), ab = get(0, 1, 0, 1), cd = get(2, 3, 2, 3);
      const std::size_t nab = static_cast<std::size_t>(std::sqrt(static_cast<double>(ab.size())) + 0.5);
      const std::size_t ncd = static_cast<std::size_t>(std::sqrt(static_cast<double>(cd.size())) + 0.5);
      for (std::size_t i = 0; i < nab; ++i)
        for (std::size_t j = 0; j < ncd; ++j) {
          const double bound = std::sqrt(ab[i * nab + i] * cd[j * ncd + j]);
          CHECK(std::abs(blk[i * ncd + j]) <= bound * (1 + 1e-12));
        }
    }
  }
}

TEST_CASE("build_jk: capped chunk-buffer memory gives bit-identical J and K") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp");
  const std::size_t n2 = orb.nbf() * orb.nbf();
  testing::Vec D = testing::random_density(orb, 3);
  const testing::Vec D2 = testing::random_density(orb, 5, false);
  D.insert(D.end(), D2.begin(), D2.end());
  ExecOptions ref_opt;
  ref_opt.nthreads = 1;
  const JKResult ref = build_jk(orb, D, true, true, ref_opt);
  const std::size_t one = 2 * 2 * n2 * sizeof(double);  // one chunk buffer: J and K for 2 densities
  for (std::size_t cap : {std::size_t{1}, one, 2 * one + 7, 3 * one}) {
    for (int nt : {1, 4, 13}) {
      ExecOptions o;
      o.nthreads = nt;
      o.buffer_bytes = cap;
      const JKResult r = build_jk(orb, D, true, true, o);
      INFO("cap " << cap << " threads " << nt);
      CHECK(testing::bit_equal(r.J, ref.J));
      CHECK(testing::bit_equal(r.K, ref.K));
    }
  }
}

TEST_CASE("Estimate screening of erfc (ab|P): skipped blocks below 10 x threshold (raw auxiliary, omega -1000)") {
  // drv_3c case 528 (seed 23) of the first stress round: a skipped erfc block "held" 2.2e-11 against an allowed
  // 1e-13. That value was the 1/r - erf rounding noise (~1e-16 of the 1/r integral, here > 1e3 for a raw diffuse
  // auxiliary function), not an integral: with the direct erfc evaluation the same block is < 1e-20 and the
  // estimate's guarantee (error <= 10 x threshold, measured) holds. Same situation in miniature:
  const Basis orb({mk(0, {0, 0, 0}, {1.0}), mk(1, {0, 0, 1.0}, {0.5}), mk(2, {0.5, 0.3, 0.0}, {0.8})},
                  Angular::Cartesian);
  const Basis aux({mk(0, {8.0, 0, 0}, {0.02}), mk(2, {0, 8.0, 0}, {0.05}), mk(1, {0.2, 0.1, 0.3}, {0.3})},
                  Angular::Cartesian, Normalization::Raw);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  std::vector<double> off(n * n * m), est(n * n * m), full(n * n * m);
  ExecOptions o;
  o.omega = -1000.0;
  o.screening = Screening::off();
  coulomb_3c(orb, aux, off.data(), o);
  o.screening.enabled = true;
  o.screening.threshold = 1e-14;
  o.screening.mode = Screening::Mode::Estimate;
  coulomb_3c(orb, aux, est.data(), o);
  ExecOptions f;
  f.omega = 0.0;
  f.screening = Screening::off();
  coulomb_3c(orb, aux, full.data(), f);
  double d = 0.0;
  for (std::size_t i = 0; i < off.size(); ++i) d = std::max(d, std::abs(est[i] - off[i]));
  CHECK(testing::max_abs(full) > 1e2);  // 1/r - erf noise would be ~1e-14 here, above the allowed 1e-13 / 10
  CHECK(d <= 10 * 1e-14);
}

// Manual timing (skipped by default; run: gtoint_tests_unit --source-file=*test_numerics_fixes* --no-skip
// -tc="timing*"): single-thread drivers with 1/r, erf and erfc for the same basis.
TEST_CASE("timing: erfc vs erf vs 1/r drivers" * doctest::skip()) {
  const auto at = testing::benzene();
  const Basis orb = testing::load_basis(at, "def2-svp"), aux = testing::load_basis(at, "def2-universal-jkfit");
  const Basis orb4 = testing::load_basis(testing::water(), "def2-tzvp");
  const std::size_t n = orb.nbf(), m = aux.nbf(), n4 = orb4.nbf();
  std::vector<double> t3(n * n * m), t4(n4 * n4 * n4 * n4), t2(m * m);
  auto run = [&](const char* what, auto&& f) {
    for (double w : {0.0, 0.33, -0.33, 5.0, -5.0}) {
      ExecOptions o;
      o.nthreads = 1;
      o.omega = w;
      double best = 1e300;
      for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        f(o);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      MESSAGE(std::string(what) << " omega " << w << ": " << best * 1e3 << " ms");
    }
  };
  run("(P|Q)", [&](const ExecOptions& o) { coulomb_2c(aux, t2.data(), o); });
  run("(ab|P)", [&](const ExecOptions& o) { coulomb_3c(orb, aux, t3.data(), o); });
  run("(ab|cd) water/def2-tzvp", [&](const ExecOptions& o) { coulomb_4c(orb4, t4.data(), o); });
}

TEST_CASE("coulomb_3c_deriv: l = 10 auxiliary shell that is not differentiated") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis bs({mk(1, {0.1, 0.2, -0.3}, {1.1}), mk(2, {-0.4, 0.3, 0.2}, {0.7}), mk(10, {0.3, -0.5, 0.6}, {0.9})},
                   ang);
    const ShellView a = bs.shell(0), b = bs.shell(1), c = bs.shell(2);
    kernel::Workspace ws;
    const std::size_t blk = static_cast<std::size_t>(kernel::block_dim(a, ang) * kernel::block_dim(b, ang) *
                                                     kernel::block_dim(c, ang));
    std::vector<double> d(2 * 3 * blk);
    REQUIRE_NOTHROW(kernel::coulomb_3c_deriv(a, b, c, 0.0, ang, kernel::kDerivA | kernel::kDerivB, ws, d.data()));
    CHECK_THROWS_AS(kernel::coulomb_3c_deriv(a, b, c, 0.0, ang, kernel::kDerivC, ws, d.data()), std::invalid_argument);
    // d/dA_x by a 4-point central difference of the energy integrals
    const double h = 1e-3;
    std::vector<double> fp1(blk), fm1(blk), fp2(blk), fm2(blk);
    double worst = 0.0, scale = 0.0;
    for (int x = 0; x < 3; ++x) {
      auto shifted = [&](double s, std::vector<double>& out) {
        Shell sa = mk(1, {0.1, 0.2, -0.3}, {1.1});
        sa.center[static_cast<std::size_t>(x)] += s;
        const Basis bx({sa, mk(2, {-0.4, 0.3, 0.2}, {0.7}), mk(10, {0.3, -0.5, 0.6}, {0.9})}, ang);
        kernel::coulomb_3c(bx.shell(0), bx.shell(1), bx.shell(2), 0.0, ang, ws, out.data());
      };
      shifted(h, fp1);
      shifted(-h, fm1);
      shifted(2 * h, fp2);
      shifted(-2 * h, fm2);
      for (std::size_t i = 0; i < blk; ++i) {
        const double fd = (8 * (fp1[i] - fm1[i]) - (fp2[i] - fm2[i])) / (12 * h);
        worst = std::max(worst, std::abs(fd - d[static_cast<std::size_t>(x) * blk + i]));
        scale = std::max(scale, std::abs(fd));
      }
    }
    CHECK(worst <= 1e-6 * scale);  // O(h^4) truncation and cancellation of the difference quotient
  }
}
