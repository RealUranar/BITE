// Input validation and edge inputs at the public entry points (i51, audit/NEXT_W10.md items 1, 3, 4):
//   * ExecOptions::omega / the engines' per-call omega: NaN, +-inf and |omega| > max_abs_omega throw
//     std::invalid_argument at every Coulomb-class entry point (they used to give all-zero integrals); the
//     limit itself works (erf -> 1/r, erfc -> 0); drivers that do not use omega do not check it;
//   * Screening::threshold: NaN throws where a driver screens; +inf and <= 0 keep meaning "off";
//   * Basis: exponents above max_exponent(l) throw (the kernels returned NaN / inf above it); exponents at the
//     limit give finite integrals in every class, the Hessians (l <= 8, second derivatives reach l + 2) included;
//   * the Coulomb Hessians (coulomb_2c_hessian, coulomb_3c_hessian; pointer, vector and C forms) check omega as
//     every Coulomb-class driver; the S / T / V / ECP Hessians and the deriv_atoms helpers ignore it;
//   * edge inputs that must keep working: empty bases, naux = 0, l = 10 through the consumer entry points,
//     NaN propagation (no crash, not hidden), mo_eri with nmo = 0;
//   * nthreads (and DensityFitter metric_threads) above max_nthreads throw; the limit itself works (i58).
#include <doctest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"

using namespace bite;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

Shell sh(int l, double a, std::array<double, 3> c = {0, 0, 0}, int atom = 0) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = {a};
  s.coefficients = {1.0};
  s.atom = atom;
  return s;
}

Basis orb_basis() {
  return Basis({sh(0, 3.0), sh(1, 0.8), sh(2, 0.5), sh(0, 1.2, {0, 1.4, 1.1}, 1), sh(1, 0.4, {0, 1.4, 1.1}, 1)},
               Angular::Spherical);
}
Basis aux_basis() {
  return Basis({sh(0, 4.0), sh(1, 1.0), sh(2, 0.7), sh(0, 2.0, {0, 1.4, 1.1}, 1), sh(1, 0.6, {0, 1.4, 1.1}, 1)},
               Angular::Spherical);
}

std::vector<double> dens(std::size_t n) {
  std::vector<double> D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(1 + i + j);
  return D;
}

bool all_finite(const std::vector<double>& x) {
  for (double v : x)
    if (!std::isfinite(v)) return false;
  return true;
}
std::size_t count_nan(const std::vector<double>& x) {
  std::size_t n = 0;
  for (double v : x) n += std::isnan(v) ? 1 : 0;
  return n;
}

EcpCenter small_ecp() {
  EcpCenter c;
  c.position = {0, 0, 0.5};
  c.potential.lmax = 1;
  c.potential.local = {{2, 1.0, 1.0}};
  c.potential.semilocal = {{{2, 2.0, 3.0}}};
  return c;
}

}  // namespace

TEST_CASE("omega: NaN, inf and |omega| > max_abs_omega throw at every Coulomb entry point") {
  const Basis o = orb_basis(), x = aux_basis();
  const std::size_t n = o.nbf(), m = x.nbf();
  const auto D = dens(n);
  const std::vector<double> cvec(m, 0.1), pts{0.1, 0.2, 0.3, 0, 0, 1.0};
  const std::vector<ShellPair> pairs{{0, 0}, {1, 0}};
  const std::vector<double> one{1.0};
  std::vector<double> C(n * 2, 0.1), mo_out(16);
  const MOCoefficients c2{2, C};
  const double above = std::nextafter(max_abs_omega, kInf);
  for (double w : {kNaN, kInf, -kInf, 1e300, -1e300, above, -above}) {
    CAPTURE(w);
    ExecOptions opt;
    opt.omega = w;
    FitOptions fo;
    fo.exec = opt;
    CHECK_THROWS_AS((void)coulomb_2c(x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_2c(x, o, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c(o, x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_packed(o, x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_pairs(o, x, pairs, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_significant_pairs(o, x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_4c(o, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)mo_eri(o, c2, c2, c2, c2, mo_out, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)build_jk(o, std::span<const double>(D), true, true, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)contract_3c_density(o, x, FitMetric::Coulomb, std::span<const double>(D), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)contract_3c_coefficients(o, x, FitMetric::Coulomb, std::span<const double>(cvec), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)DensityFitter(x, fo), std::invalid_argument);
    CHECK_THROWS_AS((void)StoredJK::bytes_needed(o, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)StoredJK::create(o, opt, std::size_t{1} << 26), std::invalid_argument);
    CHECK_THROWS_AS((void)point_potential(o, std::span<const double>(pts), opt), std::invalid_argument);
    CHECK_THROWS_AS((void)point_potential_hessian(o, std::span<const double>(pts), opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_2c_deriv(x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_deriv_orb(o, x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_deriv_aux(o, x, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_4c_deriv(o, opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_gradient(o, x, std::span<const double>(D), std::span<const double>(cvec), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_2c_gradient(x, std::span<const double>(cvec), std::span<const double>(cvec), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_4c_gradient(o, std::span<const double>(D), std::span<const double>(D),
                                              std::span<const double>(one), std::span<const double>(one), opt),
                    std::invalid_argument);
    std::vector<double> hess(9 * 2 * 2);
    CHECK_THROWS_AS((void)coulomb_2c_hessian(x, std::span<const double>(cvec), std::span<const double>(cvec), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS(coulomb_2c_hessian(x, cvec.data(), cvec.data(), 2, hess.data(), opt), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c_hessian(o, x, std::span<const double>(D), std::span<const double>(cvec), opt),
                    std::invalid_argument);
    CHECK_THROWS_AS(coulomb_3c_hessian(o, x, D.data(), cvec.data(), 2, hess.data(), opt), std::invalid_argument);
    Engine e(Angular::Spherical);
    CHECK_THROWS_AS((void)e.coulomb(x.shell(0), x.shell(1), w), std::invalid_argument);
    CHECK_THROWS_AS((void)e.coulomb(o.shell(0), o.shell(0), x.shell(0), w), std::invalid_argument);
    CHECK_THROWS_AS((void)e.coulomb(o.shell(0), o.shell(1), o.shell(2), o.shell(0), w), std::invalid_argument);
    DerivEngine de(Angular::Spherical);
    CHECK_THROWS_AS((void)de.coulomb(x.shell(0), x.shell(1), w), std::invalid_argument);
    CHECK_THROWS_AS((void)de.coulomb(o.shell(0), o.shell(1), x.shell(0), w), std::invalid_argument);
    CHECK_THROWS_AS((void)de.coulomb(o.shell(0), o.shell(1), o.shell(2), o.shell(0), w), std::invalid_argument);
  }
  // the message names the entry point and the rule
  ExecOptions bad;
  bad.omega = kNaN;
  try {
    (void)coulomb_4c(o, bad);
    FAIL("no throw");
  } catch (const std::invalid_argument& ex) {
    const std::string msg = ex.what();
    CHECK(msg.find("bite::coulomb_4c") != std::string::npos);
    CHECK(msg.find("omega") != std::string::npos);
  }
}

TEST_CASE("omega: the C API reports an invalid omega as BITE_ERR_INVALID_ARGUMENT") {
  const Basis x = aux_basis();
  std::vector<int> l, np, nc;
  std::vector<double> ctr, ex, co;
  for (const Shell& s : x.input_shells()) {
    l.push_back(s.l);
    np.push_back(1);
    nc.push_back(1);
    ctr.insert(ctr.end(), s.center.begin(), s.center.end());
    ex.push_back(s.exponents[0]);
    co.push_back(s.coefficients[0]);
  }
  bite_basis* b = nullptr;
  REQUIRE(bite_basis_create(&b, static_cast<int64_t>(l.size()), l.data(), ctr.data(), np.data(), nc.data(), ex.data(),
                            static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()), 1,
                            BITE_NORM_UNIT) == BITE_OK);
  bite_exec_options opts;
  REQUIRE(bite_exec_options_init(&opts) == BITE_OK);
  std::vector<double> out(x.nbf() * x.nbf());
  opts.omega = kNaN;
  CHECK(bite_coulomb_2c(b, out.data(), static_cast<int64_t>(out.size()), &opts) == BITE_ERR_INVALID_ARGUMENT);
  opts.omega = 0.3;
  CHECK(bite_coulomb_2c(b, out.data(), static_cast<int64_t>(out.size()), &opts) == BITE_OK);
  // the Coulomb Hessians (the same basis as orb and aux of the three-index term)
  std::vector<int64_t> atom;
  for (const Shell& s : x.input_shells()) atom.push_back(s.atom);
  const int64_t natom = 2, nb = static_cast<int64_t>(x.nbf());
  const std::vector<double> c(x.nbf(), 0.1), D = dens(x.nbf());
  std::vector<double> h(9 * natom * natom);
  const int64_t nh = static_cast<int64_t>(h.size());
  for (double w : {kNaN, kInf, -1e300}) {
    CAPTURE(w);
    opts.omega = w;
    CHECK(bite_coulomb_2c_hessian(b, atom.data(), natom, c.data(), nb, c.data(), nb, h.data(), nh, &opts) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian(b, atom.data(), b, atom.data(), natom, D.data(), nb * nb, c.data(), nb, h.data(), nh,
                                  &opts) == BITE_ERR_INVALID_ARGUMENT);
  }
  opts.omega = -0.3;
  CHECK(bite_coulomb_2c_hessian(b, atom.data(), natom, c.data(), nb, c.data(), nb, h.data(), nh, &opts) == BITE_OK);
  CHECK(bite_coulomb_3c_hessian(b, atom.data(), b, atom.data(), natom, D.data(), nb * nb, c.data(), nb, h.data(), nh,
                                &opts) == BITE_OK);
  CHECK(all_finite(h));
  bite_basis_destroy(b);
}

TEST_CASE("omega: +-max_abs_omega is accepted (erf -> 1/r, erfc -> 0); one-electron drivers ignore omega") {
  const Basis o = orb_basis(), x = aux_basis();
  const ExecOptions off{.screening = Screening::off()};
  ExecOptions lr = off, sr = off;
  lr.omega = max_abs_omega;
  sr.omega = -max_abs_omega;
  const auto ref2 = coulomb_2c(x, off), lr2 = coulomb_2c(x, lr), sr2 = coulomb_2c(x, sr);
  const auto ref4 = coulomb_4c(o, off), lr4 = coulomb_4c(o, lr), sr4 = coulomb_4c(o, sr);
  double d2 = 0, d4 = 0, s2 = 0, s4 = 0;
  for (std::size_t i = 0; i < ref2.size(); ++i) {
    d2 = std::fmax(d2, std::fabs(lr2[i] - ref2[i]));
    s2 = std::fmax(s2, std::fabs(sr2[i]));
  }
  for (std::size_t i = 0; i < ref4.size(); ++i) {
    d4 = std::fmax(d4, std::fabs(lr4[i] - ref4[i]));
    s4 = std::fmax(s4, std::fabs(sr4[i]));
  }
  CHECK(d2 <= 1e-13);
  CHECK(d4 <= 1e-13);
  CHECK(s2 <= 1e-13);
  CHECK(s4 <= 1e-13);
  Engine e(Angular::Spherical);
  CHECK(std::isfinite(e.coulomb(x.shell(0), x.shell(1), -max_abs_omega)[0]));

  // omega is not an input of these: no check, no change
  ExecOptions nan_w;
  nan_w.omega = kNaN;
  const std::vector<PointCharge> q{{1.0, {0, 0, 0.3}}};
  CHECK_NOTHROW((void)overlap(o, nan_w));
  CHECK_NOTHROW((void)kinetic(o, nan_w));
  CHECK_NOTHROW((void)nuclear(o, q, nan_w));
  CHECK_NOTHROW((void)overlap_3c(o, x, nan_w));
  CHECK_NOTHROW((void)contract_3c_density(o, x, FitMetric::Overlap, std::span<const double>(dens(o.nbf())), nan_w));
  const std::vector<EcpCenter> ecps{small_ecp()};
  CHECK_NOTHROW((void)ecp(o, ecps, nan_w));
  // StoredJK: the omega of the contraction call is ignored (fixed at build time)
  auto sj = StoredJK::create(o, {}, std::size_t{1} << 26);
  REQUIRE(sj.has_value());
  const auto D = dens(o.nbf());
  std::vector<double> J(D.size()), K(D.size());
  CHECK_NOTHROW(sj->contract(1, D.data(), J.data(), K.data(), nan_w));
  // the one-electron Hessians and the per-atom derivative matrices ignore omega as well
  const std::vector<int> atoms{0, 1}, no_charge_atom;
  CHECK_NOTHROW((void)overlap_hessian(o, std::span<const double>(D), nan_w));
  CHECK_NOTHROW((void)kinetic_hessian(o, std::span<const double>(D), nan_w));
  CHECK_NOTHROW((void)nuclear_hessian(o, q, std::span<const double>(D), no_charge_atom, nan_w));
  CHECK_NOTHROW((void)ecp_hessian(o, ecps, std::span<const double>(D), nan_w));
  CHECK_NOTHROW((void)nuclear_deriv_atoms(o, q, no_charge_atom, atoms, nan_w));
  CHECK_NOTHROW((void)ecp_deriv_atoms(o, ecps, atoms, nan_w));
}

TEST_CASE("omega: the Coulomb Hessians accept +-max_abs_omega (erf -> 1/r, erfc -> 0)") {
  const Basis o = orb_basis(), x = aux_basis();
  const std::vector<double> c(x.nbf(), 0.1), D = dens(o.nbf());
  ExecOptions lr, sr;
  lr.omega = max_abs_omega;
  sr.omega = -max_abs_omega;
  const auto sc = [](const std::vector<double>& v) {
    double m = 0;
    for (double e : v) m = std::fmax(m, std::fabs(e));
    return m;
  };
  const auto diff = [](const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
  };
  const std::span<const double> cs(c), Ds(D);
  const auto r2 = coulomb_2c_hessian(x, cs, cs), r3 = coulomb_3c_hessian(o, x, Ds, cs);
  const auto l2 = coulomb_2c_hessian(x, cs, cs, lr), l3 = coulomb_3c_hessian(o, x, Ds, cs, lr);
  const auto s2 = coulomb_2c_hessian(x, cs, cs, sr), s3 = coulomb_3c_hessian(o, x, Ds, cs, sr);
  REQUIRE(sc(r2) > 0.0);
  REQUIRE(sc(r3) > 0.0);
  CHECK(diff(l2, r2) <= 1e-13 * sc(r2));
  CHECK(diff(l3, r3) <= 1e-13 * sc(r3));
  CHECK(sc(s2) <= 1e-13 * sc(r2));
  CHECK(sc(s3) <= 1e-13 * sc(r3));
}

TEST_CASE("screening threshold: NaN throws where a driver screens; +inf and <= 0 mean off") {
  const Basis o = orb_basis(), x = aux_basis();
  const auto D = dens(o.nbf());
  ExecOptions nan_t;
  nan_t.screening.threshold = kNaN;
  CHECK_THROWS_AS((void)coulomb_4c(o, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)coulomb_3c(o, x, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)overlap_3c(o, x, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)overlap_3c_deriv_orb(o, x, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)build_jk(o, std::span<const double>(D), true, true, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)contract_3c_density(o, x, FitMetric::Overlap, std::span<const double>(D), nan_t),
                  std::invalid_argument);
  const std::vector<EcpCenter> ecps{small_ecp()};
  CHECK_THROWS_AS((void)ecp(o, ecps, nan_t), std::invalid_argument);
  CHECK_THROWS_AS((void)ecp_gradient(o, ecps, std::span<const double>(D), nan_t), std::invalid_argument);
  auto sj = StoredJK::create(o, {}, std::size_t{1} << 26);
  REQUIRE(sj.has_value());
  std::vector<double> J(D.size()), K(D.size());
  CHECK_THROWS_AS(sj->contract(1, D.data(), J.data(), K.data(), nan_t), std::invalid_argument);
  FitOptions fo;
  fo.exec = nan_t;
  CHECK_THROWS_AS((void)DensityFitter(x, fo), std::invalid_argument);

  // a NaN threshold is not read when screening is disabled
  nan_t.screening.enabled = false;
  CHECK_NOTHROW((void)coulomb_4c(o, nan_t));
  // +inf, 0 and negative thresholds: screening off, bit-identical to Screening::off()
  const auto ref = coulomb_4c(o, ExecOptions{.screening = Screening::off()});
  for (double t : {kInf, 0.0, -1.0, -kInf}) {
    CAPTURE(t);
    ExecOptions e;
    e.screening.threshold = t;
    const auto v = coulomb_4c(o, e);
    REQUIRE(v.size() == ref.size());
    bool same = true;
    for (std::size_t i = 0; i < v.size(); ++i) same = same && v[i] == ref[i];
    CHECK(same);
  }
}

TEST_CASE("Basis: exponents above max_exponent(l) throw, at the limit every class is finite") {
  // the limit is monotone in l and leaves every real basis set alone (largest exponents of the DUSK / NoSpherA2
  // basis libraries: s 6.6e7, p/d/f 9.9e6, g 2.1e4, h 1.0e3, i 200, k 54, l 18)
  const std::array<double, 9> real_max{6.6e7, 9.9e6, 9.9e6, 9.9e6, 2.1e4, 1.0e3, 200, 54, 18};
  for (int l = 0; l <= max_angular_momentum; ++l) {
    CAPTURE(l);
    if (l > 0) CHECK(max_exponent(l) <= max_exponent(l - 1));
    if (l < static_cast<int>(real_max.size())) CHECK(max_exponent(l) >= 100.0 * real_max[static_cast<std::size_t>(l)]);
    const double lim = max_exponent(l), above = std::nextafter(lim, kInf);
    CHECK_NOTHROW(Basis({sh(0, 1.0), sh(l, lim)}, Angular::Spherical));
    CHECK_NOTHROW(Basis({sh(0, 1.0), sh(l, lim)}, Angular::Cartesian));
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      try {
        Basis b({sh(0, 1.0), sh(l, above)}, ang);
        FAIL("no throw for l = " << l);
      } catch (const std::invalid_argument& ex) {
        const std::string msg = ex.what();
        CHECK(msg.find("shell 1") != std::string::npos);
        CHECK(msg.find("exponent") != std::string::npos);
      }
    }
    // a contracted shell with one primitive above the limit
    Shell c = sh(l, 1.0);
    c.exponents = {0.5, above};
    c.coefficients = {1.0, 1.0};
    CHECK_THROWS_AS(Basis({c}, Angular::Spherical), std::invalid_argument);
  }
}

TEST_CASE("Basis: integrals with every shell at max_exponent(l) are finite") {
  // A sample of the full scan (every pair l1, l2 = 0..10, both angular types, 1x and 10x the limit, all classes:
  // scratch probe of i51): the four-centre classes fail first, and they fail for MIXED pairs (a tight low-l shell
  // raises the pair exponent that the high-l shell's angular momentum multiplies), so pairs are what is checked.
  const ExecOptions off{.screening = Screening::off()};
  const std::vector<std::array<int, 2>> pairs{{0, 0}, {0, 10}, {0, 9}, {1, 8}, {2, 7}, {3, 6}, {4, 5}, {6, 6}, {10, 10}};
  for (const auto& [l1, l2] : pairs) {
    CAPTURE(l1);
    CAPTURE(l2);
    // same centre (the worst case) and a tight pair on two centres with a diffuse function
    const Basis b1({sh(l1, max_exponent(l1)), sh(l2, max_exponent(l2))}, Angular::Spherical);
    const Basis b({sh(l1, max_exponent(l1)), sh(l2, max_exponent(l2), {0, 0, 0.4}, 1), sh(1, 0.3, {0, 0, 1}, 2)},
                  Angular::Spherical);
    const std::vector<PointCharge> q{{3.0, {0, 0, 0.1}}};
    const std::vector<double> pts{0, 0, 0.01, 0.1, 0.2, 0.3};
    CHECK(all_finite(overlap(b)));
    CHECK(all_finite(kinetic(b)));
    CHECK(all_finite(nuclear(b, q)));
    for (double w : {0.0, -0.3, max_abs_omega}) {
      CAPTURE(w);
      ExecOptions e = off;
      e.omega = w;
      CHECK(all_finite(coulomb_2c(b, e)));
      CHECK(all_finite(coulomb_3c(b, b, e)));
      CHECK(all_finite(coulomb_4c(b1, e)));
      CHECK(all_finite(point_potential(b, std::span<const double>(pts), e)));
    }
    if (l1 <= 9 && l2 <= 9) {
      CHECK(all_finite(nuclear_deriv(b, q)));
      CHECK(all_finite(coulomb_2c_deriv(b, off)));
      CHECK(all_finite(coulomb_3c_deriv_orb(b, b, off)));
      if (b1.nbf() <= 24) CHECK(all_finite(coulomb_4c_deriv(b1, off)));
    }
  }
}

TEST_CASE("Basis: Hessians with every shell at max_exponent(l) are finite (l <= 8, derivatives to l + 2)") {
  // The Hessians differentiate twice, so a shell of l = 8 (hess_max_l) enters the kernels as l = 10 with its own
  // limit max_exponent(8) = 1e7, 100 x max_exponent(10), and gains factors (2a)^2 ~ 4e14 from the derivatives.
  // Scan of every pair (l1, l2 = 0..8, both angular types, coincident and separated centres on different atoms,
  // every Hessian class, omega 0 / -0.3 / 1e100; scratch probe of w11 on a build without the Basis limit): finite
  // at 1, 10, ..., 1e5 x max_exponent(l), so the per-l limit of the integrals also covers the Hessians. A sample:
  const std::vector<std::array<int, 2>> pairs{{0, 0}, {0, 8}, {1, 8}, {2, 6}, {4, 4}, {8, 8}};
  for (const auto& [l1, l2] : pairs)
    for (double z : {0.0, 0.4}) {
      CAPTURE(l1);
      CAPTURE(l2);
      CAPTURE(z);
      // z = 0: two atoms at the same point (the worst case; shells of one atom cancel and are skipped)
      const Basis b({sh(l1, max_exponent(l1)), sh(l2, max_exponent(l2), {0, 0, z}, 1), sh(1, 0.3, {0, 0, 1}, 2)},
                    Angular::Spherical);
      const auto D = dens(b.nbf());
      const std::vector<double> c(b.nbf(), 0.1);
      const std::span<const double> Ds(D), cs(c);
      const std::vector<PointCharge> q{{3.0, {0, 0, 0.1}}};
      const std::vector<int> qa{2};
      EcpCenter e = small_ecp();
      e.atom = 2;
      const std::vector<EcpCenter> ecps{e};
      CHECK(all_finite(overlap_hessian(b, Ds)));
      CHECK(all_finite(kinetic_hessian(b, Ds)));
      CHECK(all_finite(nuclear_hessian(b, q, Ds, qa)));
      CHECK(all_finite(ecp_hessian(b, ecps, Ds)));
      for (double w : {0.0, -0.3, max_abs_omega}) {
        CAPTURE(w);
        ExecOptions opt;
        opt.omega = w;
        CHECK(all_finite(coulomb_2c_hessian(b, cs, cs, opt)));
        CHECK(all_finite(coulomb_3c_hessian(b, b, Ds, cs, opt)));
      }
    }
}

TEST_CASE("edge inputs: empty bases and naux = 0") {
  const Basis empty({}, Angular::Spherical), o = orb_basis();
  const std::size_t n = o.nbf();
  const auto D = dens(n);
  // empty orbital basis
  CHECK(overlap(empty).empty());
  CHECK(coulomb_4c(empty).empty());
  const std::vector<double> none, pts{0, 0, 0};
  const JKResult jk = build_jk(empty, std::span<const double>(none));
  CHECK(jk.J.empty());
  CHECK(point_potential(empty, std::span<const double>(pts)).empty());
  std::vector<double> ao;
  CHECK_NOTHROW(ao_values(empty, 1, pts.data(), 0, ao.data()));
  CHECK(StoredJK::create(empty, {}, std::size_t{1} << 20).has_value());
  // empty auxiliary basis
  CHECK(coulomb_3c(o, empty).empty());
  CHECK(coulomb_3c_packed(o, empty).empty());
  CHECK(coulomb_3c_significant_pairs(o, empty).empty());
  CHECK(contract_3c_density(o, empty, FitMetric::Coulomb, std::span<const double>(D)).empty());
  const DensityFitter f(empty);
  CHECK(f.naux() == 0);
  CHECK(f.fit(o, std::span<const double>(D)).empty());
  CHECK(f.b_tensor_packed(o).empty());
  std::vector<double> J(n * n, 1.0);
  f.coulomb_matrix(o, 1, D.data(), J.data());
  for (double v : J) CHECK(v == 0.0);
}

TEST_CASE("edge inputs: l = 10 through the consumer entry points") {
  const Basis b({sh(10, 0.9), sh(10, 0.7, {0, 0, 1}, 1)}, Angular::Spherical);
  const std::vector<PointCharge> q{{3.0, {0, 0, 0.4}}};
  const auto D = dens(b.nbf());
  CHECK(all_finite(overlap(b)));
  CHECK(all_finite(multipole(b, {0, 0, 0}, 4)));
  CHECK(all_finite(nuclear(b, q)));
  std::vector<double> p{0.1, 0.2, 0.3, 1, 1, 1}, ao(10 * b.nbf() * 2);
  ao_values(b, 2, p.data(), 2, ao.data());
  CHECK(all_finite(ao));
  CHECK(all_finite(coulomb_4c(b)));
  CHECK(all_finite(coulomb_3c(b, b)));
  const std::vector<double> pt{0, 0, 0.3};
  CHECK(all_finite(point_potential(b, std::span<const double>(pt))));
  const std::vector<WaveVector> k{{0.1, 0.2, 0.3}, {3, 0, 0}};
  std::vector<std::complex<double>> fo(2);
  contract_fourier_overlap(b, k, D, fo);
  for (const auto& z : fo) CHECK((std::isfinite(z.real()) && std::isfinite(z.imag())));
  const std::vector<EcpCenter> ecps{small_ecp()};
  CHECK(all_finite(ecp(b, ecps)));
  const JKResult jk = build_jk(b, std::span<const double>(D));
  CHECK(all_finite(jk.J));
  CHECK(all_finite(jk.K));
  const DensityFitter fit(b);
  CHECK(std::isfinite(fit.info().condition));
  // derivatives stop at l = 9, with an error
  CHECK_THROWS_AS((void)nuclear_gradient(b, q, std::span<const double>(D)), std::invalid_argument);
}

TEST_CASE("edge inputs: NaN inputs propagate (no crash, not hidden), mo_eri with nmo = 0") {
  const Basis o = orb_basis(), x = aux_basis();
  const std::size_t n = o.nbf();
  // NaN charge: NaN potential matrix
  const std::vector<PointCharge> q{{1.0, {0, 0, 0}}, {kNaN, {0, 0, 1}}};
  CHECK(count_nan(nuclear(o, q)) > 0);
  // NaN density: NaN in J and K of build_jk and StoredJK, and in the J-engine gamma
  auto D = dens(n);
  D[3] = kNaN;
  D[n * 3] = kNaN;
  const JKResult jk = build_jk(o, std::span<const double>(D));
  CHECK(count_nan(jk.J) > 0);
  CHECK(count_nan(jk.K) > 0);
  auto sj = StoredJK::create(o, {}, std::size_t{1} << 26);
  REQUIRE(sj.has_value());
  std::vector<double> J(n * n), K(n * n);
  sj->contract(1, D.data(), J.data(), K.data());
  CHECK(count_nan(J) > 0);
  CHECK(count_nan(K) > 0);
  CHECK(count_nan(contract_3c_density(o, x, FitMetric::Coulomb, std::span<const double>(D))) > 0);
  // a NaN grid point gives NaN rows for that point only; the finite point keeps its values (a one-point call
  // takes another code path, so equal up to rounding)
  const std::vector<double> good{0.1, 0.2, 0.3}, mixed{0.1, 0.2, 0.3, kNaN, 0, 0};
  const auto pp1 = point_potential(o, std::span<const double>(good));
  const auto pp2 = point_potential(o, std::span<const double>(mixed));
  REQUIRE(pp2.size() == 2 * pp1.size());
  double scale = 0.0, diff = 0.0;
  for (std::size_t i = 0; i < pp1.size(); ++i) {
    scale = std::fmax(scale, std::fabs(pp1[i]));
    diff = std::fmax(diff, std::fabs(pp2[i] - pp1[i]));  // NaN in pp2 keeps diff unchanged: checked below
  }
  CHECK(all_finite(std::vector<double>(pp2.begin(), pp2.begin() + static_cast<std::ptrdiff_t>(pp1.size()))));
  CHECK(diff <= 1e-14 * scale);
  CHECK(count_nan(std::vector<double>(pp2.begin() + static_cast<std::ptrdiff_t>(pp1.size()), pp2.end())) > 0);
  std::vector<double> ao1(n), ao2(2 * n);
  ao_values(o, 1, good.data(), 0, ao1.data());
  ao_values(o, 2, mixed.data(), 0, ao2.data());
  bool ao_same = true;
  for (std::size_t i = 0; i < n; ++i) ao_same = ao_same && ao2[i] == ao1[i];
  CHECK(ao_same);
  // mo_eri with an empty MO set: nothing to write, no error
  std::vector<double> C(n * 2, 0.1);
  const MOCoefficients c0{0, std::span<const double>()}, c2{2, C};
  std::vector<double> out;
  CHECK_NOTHROW(mo_eri(o, c0, c2, c2, c2, out));
  CHECK_NOTHROW(mo_eri(o, c2, c2, c2, c0, out));
}

TEST_CASE("nthreads: above max_nthreads throws (C API: BITE_ERR_INVALID_ARGUMENT); the limit itself works") {
  // i58: 1e5 threads made libomp abort the process ("OMP: Error #34"); every build rejects them up front
  const Basis o = orb_basis(), x = aux_basis();
  const std::size_t n = o.nbf();
  const std::vector<double> D = dens(n);
  ExecOptions one;
  one.nthreads = 1;
  const std::vector<double> S1 = overlap(o, one), V1 = coulomb_2c(x, one), T1 = coulomb_3c(o, x, one);
  const JKResult jk1 = build_jk(o, D, true, true, one);
  for (int bad : {max_nthreads + 1, 100000, std::numeric_limits<int>::max()}) {
    CAPTURE(bad);
    ExecOptions e;
    e.nthreads = bad;
    CHECK_THROWS_AS((void)overlap(o, e), std::invalid_argument);  // one-electron: checked in resolve_threads
    CHECK_THROWS_AS((void)coulomb_2c(x, e), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_3c(o, x, e), std::invalid_argument);
    CHECK_THROWS_AS((void)coulomb_4c(o, e), std::invalid_argument);
    CHECK_THROWS_AS((void)build_jk(o, D, true, true, e), std::invalid_argument);
    FitOptions f;
    f.exec = e;
    CHECK_THROWS_AS((void)DensityFitter(x, f), std::invalid_argument);
    CHECK_THROWS_AS((void)DensityFitter(x, FitOptions{}, bad), std::invalid_argument);
  }
  // the limit and the "default" values are accepted and give the same bits (small bases: few tasks, few threads)
  for (int ok : {max_nthreads, 0, -5}) {
    CAPTURE(ok);
    ExecOptions e;
    e.nthreads = ok;
    CHECK(overlap(o, e) == S1);
    CHECK(coulomb_2c(x, e) == V1);
    CHECK(coulomb_3c(o, x, e) == T1);
    const JKResult jk = build_jk(o, D, true, true, e);
    CHECK(jk.J == jk1.J);
    CHECK(jk.K == jk1.K);
  }
  CHECK_NOTHROW((void)DensityFitter(x, FitOptions{}, max_nthreads));

  bite_basis* b = nullptr;
  {
    std::vector<int> l, np, nc;
    std::vector<double> ctr, ex, co;
    for (const Shell& s : x.input_shells()) {
      l.push_back(s.l);
      np.push_back(1);
      nc.push_back(1);
      ctr.insert(ctr.end(), s.center.begin(), s.center.end());
      ex.push_back(s.exponents[0]);
      co.push_back(s.coefficients[0]);
    }
    REQUIRE(bite_basis_create(&b, static_cast<int64_t>(l.size()), l.data(), ctr.data(), np.data(), nc.data(),
                              ex.data(), static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()), 1,
                              BITE_NORM_UNIT) == BITE_OK);
  }
  bite_exec_options opts;
  REQUIRE(bite_exec_options_init(&opts) == BITE_OK);
  std::vector<double> out(x.nbf() * x.nbf());
  const int64_t nout = static_cast<int64_t>(out.size());
  opts.nthreads = 100000;
  CHECK(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_overlap(b, out.data(), nout, &opts) == BITE_ERR_INVALID_ARGUMENT);
  opts.nthreads = max_nthreads;
  CHECK(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_OK);
  CHECK(out == V1);
  bite_basis_destroy(b);
}
