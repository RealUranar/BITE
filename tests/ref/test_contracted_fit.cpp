// DensityFitter / fit_density / coulomb_matrix_ri / function_integrals:
//   * M c = gamma residual (Cholesky path) and the fit against an explicit dense solve;
//   * exact charge conservation (Lagrange) to 1e-12, also through solve() with given charges;
//   * Coulomb-metric fit: (rho_fit|rho_fit) = c^T M c <= (rho|rho) = Tr(D J[D]) (variational bound) and
//     the error norm >= 0;
//   * overlap metric reproduces an exactly representable density (products of same-centre Gaussians);
//   * near-singular metric: Auto falls back to the eigen pseudo-inverse with a condition report, Solver::
//     Cholesky reports the failure, Solver::Eigen forced;
//   * reuse across densities, several densities at once == one at a time;
//   * function_integrals against closed forms (spherical and cartesian);
//   * C ABI round trip.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

struct CBasis {  // C handle + the equivalent C++ basis
  gtoint_basis* h = nullptr;
  Basis basis;
  CBasis(const std::vector<Atom>& at, const char* name) : basis(load_basis(at, name)) {
    std::vector<int> Z;
    std::vector<double> xyz;
    for (const Atom& a : at) {
      Z.push_back(a.Z);
      xyz.insert(xyz.end(), a.position.begin(), a.position.end());
    }
    const std::string path = std::string(GTOINT_SOURCE_DIR) + "/data/basis/" + name + ".gbs";
    REQUIRE(gtoint_basis_from_gaussian94(&h, path.c_str(), static_cast<int64_t>(at.size()), Z.data(), xyz.data(), 1,
                                         GTOINT_NORM_UNIT) == GTOINT_OK);
  }
  ~CBasis() { gtoint_basis_destroy(h); }
  CBasis(const CBasis&) = delete;
  CBasis& operator=(const CBasis&) = delete;
};

Vec dense_solve(const Vec& M, const Vec& g, std::size_t n) {  // fallback Cholesky as an independent path
  Vec L = M, x = g;
  REQUIRE(la::fallback::cholesky(static_cast<int>(n), L.data()) == 0);
  la::fallback::cholesky_solve(static_cast<int>(n), 1, L.data(), x.data());
  return x;
}

double tr_DS(const Basis& orb, const Vec& D) {
  const Vec S = overlap(orb);
  return trace_product(D.data(), S.data(), S.size());
}

}  // namespace

TEST_CASE("DensityFitter: Coulomb metric, residual, variational bound, reuse (water, benzene, Fe(CO)5)") {
  struct C {
    std::string label;
    std::vector<Atom> at;
    const char* bas;
  };
  for (const C& cs : {C{"water/def2-tzvp", water(), "def2-tzvp"}, C{"benzene/def2-svp", benzene(), "def2-svp"},
                      C{"fe(co)5/def2-svp", fe_co5(), "def2-svp"}}) {
    const Basis orb = load_basis(cs.at, cs.bas), aux = load_basis(cs.at, "def2-universal-jkfit");
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const DensityFitter fit(aux);
    CHECK(fit.naux() == m);
    CHECK(fit.info().method == FitInfo::Method::Cholesky);
    MESSAGE(cs.label << ": Coulomb metric condition estimate " << fit.info().condition);
    Vec D = core_density(orb, cs.at);
    const Vec Dr = random_density(orb, 4);
    D.insert(D.end(), Dr.begin(), Dr.end());
    std::vector<FitResult> res;
    const Vec c = fit.fit(orb, D, &res);
    REQUIRE(res.size() == 2);
    const Vec gamma = contract_3c_density(orb, aux, FitMetric::Coulomb, D);
    const Vec M(fit.metric().begin(), fit.metric().end());
    for (int d = 0; d < 2; ++d) {
      INFO(cs.label << " d=" << d);
      CHECK(res[static_cast<std::size_t>(d)].residual <= 1e-10);
      const Vec gd(gamma.begin() + d * static_cast<std::ptrdiff_t>(m), gamma.begin() + (d + 1) * static_cast<std::ptrdiff_t>(m));
      const Vec cref = dense_solve(M, gd, m);
      // Two backward-stable Cholesky solves (MKL / fallback, different blocking and summation order) agree to
      // the first-order forward-error bound ||dc|| / ||c|| <= kappa(M) u, u = 2^-53 (dimension constant
      // omitted). Fe(CO)5 / def2-universal-jkfit has kappa ~1.3e10 -> 1.4e-6; measured 1.0e-8 (sequential
      // MKL; 0.7 % of the bound), which exceeded the former fixed 1e-8.
      const double tol = std::max(1e-12, fit.info().condition * 0x1p-53);
      CHECK(rel_err(std::span<const double>(c.data() + d * m, m), cref) <= tol);
      // variational bound (rho_fit|rho_fit) <= (rho|rho); projection == metric_norm without constraint
      const JKResult jk = build_jk(orb, std::span<const double>(D.data() + d * n * n, n * n), true, false);
      const double exact = trace_product(D.data() + d * n * n, jk.J.data(), n * n);
      const FitResult& r = res[static_cast<std::size_t>(d)];
      MESSAGE(cs.label << " d=" << d << ": (rho|rho) " << exact << ", (rho_fit|rho_fit) " << r.metric_norm
                       << ", error norm " << r.error_norm(exact));
      CHECK(r.metric_norm <= exact * (1 + 1e-13));
      CHECK(std::fabs(r.projection - r.metric_norm) <= 1e-10 * std::fabs(r.metric_norm));
      CHECK(r.error_norm(exact) >= -1e-10 * exact);
      // the core density is fitted to < 1e-4 of its self-energy; a random "density" is not a physical one
      if (d == 0) CHECK(r.error_norm(exact) <= 1e-4 * exact);
    }
    // reuse / one at a time: the screening weights of a batch are maxima over all densities, so gamma
    // differs at the 1e-15 level, amplified by the metric condition (up to ~1e10 here)
    const Vec c1 = fit.fit(orb, std::span<const double>(D.data() + n * n, n * n));
    CHECK(rel_err(std::span<const double>(c.data() + m, m), c1) <= 1e-7);
    FitOptions fx;
    fx.exec.screening = Screening::off();
    const DensityFitter fit_x(aux, fx);
    const Vec cx2 = fit_x.fit(orb, D), cx1 = fit_x.fit(orb, std::span<const double>(D.data() + n * n, n * n));
    CHECK(bit_equal(std::span<const double>(cx2.data() + m, m), cx1));
    // thread counts: gamma bit-identical, the MKL factorisation may differ in the last bits
    for (int nt : {1, 7, 32}) {
      FitOptions ft;
      ft.exec.nthreads = nt;
      const Vec ct = DensityFitter(aux, ft).fit(orb, D);
      INFO("nthreads " << nt << " rel. diff " << rel_err(ct, c));
      CHECK(rel_err(ct, c) <= 1e-16 * fit.info().condition * 100);
    }
  }
}

TEST_CASE("DensityFitter: exact charge conservation (both metrics)") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp"), aux = load_basis(at, "def2-universal-jkfit");
  const std::size_t m = aux.nbf();
  Vec D = core_density(orb, at);
  const Vec Dr = random_density(orb, 8);
  D.insert(D.end(), Dr.begin(), Dr.end());
  const std::size_t n2 = orb.nbf() * orb.nbf();
  for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap}) {
    FitOptions fo;
    fo.metric = met;
    fo.conserve_charge = true;
    const DensityFitter fit(aux, fo);
    MESSAGE(std::string(met == FitMetric::Coulomb ? "Coulomb" : "overlap") << " metric: method "
                                                                  << std::string(fit.info().method == FitInfo::Method::Cholesky ? "Cholesky" : "eigen")
                                                                  << ", condition " << fit.info().condition << ", dropped "
                                                                  << fit.info().ndropped << " " << fit.info().note);
    std::vector<FitResult> res;
    const Vec c = fit.fit(orb, D, &res);
    const std::span<const double> nP = fit.aux_integrals();
    for (int d = 0; d < 2; ++d) {
      const double N = tr_DS(orb, Vec(D.begin() + d * static_cast<std::ptrdiff_t>(n2), D.begin() + (d + 1) * static_cast<std::ptrdiff_t>(n2)));
      double q = 0.0;
      for (std::size_t P = 0; P < m; ++P) q += c[d * m + P] * nP[P];
      INFO("d=" << d << " N=" << N << " fitted charge " << q << " lambda " << res[static_cast<std::size_t>(d)].lagrange);
      CHECK(std::fabs(q - N) <= 1e-12 * std::max(1.0, std::fabs(N)));
      CHECK(std::fabs(res[static_cast<std::size_t>(d)].charge_target - N) <= 1e-12 * std::max(1.0, std::fabs(N)));
      CHECK(res[static_cast<std::size_t>(d)].residual <= 1e-8);
    }
    if (met == FitMetric::Coulomb) {
      // the core density: 42 electrons, unconstrained Coulomb fit already very close
      CHECK(std::fabs(tr_DS(orb, Vec(D.begin(), D.begin() + static_cast<std::ptrdiff_t>(n2))) - 42.0) <= 1e-10);
      // solve() with explicit charges == fit()
      const Vec gamma = contract_3c_density(orb, aux, FitMetric::Coulomb, D);  // same batch as fit()
      const double N = tr_DS(orb, Vec(D.begin(), D.begin() + static_cast<std::ptrdiff_t>(n2)));
      Vec c2(m);
      FitResult r2;
      fit.solve(1, gamma.data(), c2.data(), &N, &r2);
      CHECK(rel_err(c2, std::span<const double>(c.data(), m)) <= 1e-12);
      // without charges: unconstrained
      Vec c3(m);
      fit.solve(1, gamma.data(), c3.data());
      double q3 = 0.0;
      for (std::size_t P = 0; P < m; ++P) q3 += c3[P] * nP[P];
      MESSAGE("unconstrained Coulomb fit charge error " << q3 - N);
    }
  }
}

TEST_CASE("DensityFitter: overlap metric reproduces an exactly representable density") {
  // orbital basis: s(a1), s(a2), p(b) on one centre; auxiliary: s with all pair sums, p with s+p sums.
  // rho = sum D_ab a b with D non-zero only in the s-s and s-p blocks is exactly in the auxiliary span.
  const std::array<double, 3> R{0.3, -0.2, 0.5};
  auto sh = [&](int l, double e) {
    Shell s;
    s.l = l;
    s.center = R;
    s.exponents = {e};
    s.coefficients = {1.0};
    return s;
  };
  const double a1 = 0.8, a2 = 3.1, b = 1.7;
  const Basis orb({sh(0, a1), sh(0, a2), sh(1, b)}, Angular::Spherical);
  const Basis aux({sh(0, 2 * a1), sh(0, a1 + a2), sh(0, 2 * a2), sh(1, a1 + b), sh(1, a2 + b), sh(0, 0.4), sh(1, 0.9), sh(2, 2.5)},
                  Angular::Spherical);
  const std::size_t n = orb.nbf();
  Vec D(n * n, 0.0);
  const double ss[2][2] = {{0.7, -0.3}, {-0.3, 1.1}};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) D[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] = ss[i][j];
  for (int s = 0; s < 2; ++s)
    for (int p = 0; p < 3; ++p) {
      const double v = 0.2 * (s + 1) - 0.1 * p;
      D[static_cast<std::size_t>(s) * n + 2 + static_cast<std::size_t>(p)] = v;
      D[(2 + static_cast<std::size_t>(p)) * n + static_cast<std::size_t>(s)] = v;
    }
  FitOptions fo;
  fo.metric = FitMetric::Overlap;
  fo.exec.screening = Screening::off();
  std::vector<FitResult> res;
  const DensityFitter fit(aux, fo);
  const Vec c = fit.fit(orb, D, &res);
  // exact representation: <rho|rho> == c^T S c, i.e. zero error norm; <rho|rho> from the 4-index overlap
  // sum D_ab D_cd <a b c d> computed as <rho_ab | rho_cd> via the 3c overlap of the orbital basis with
  // itself is not available, so check (i) the residual, (ii) that the fitted density reproduces the
  // projections of rho onto a second, unrelated test basis.
  CHECK(res[0].residual <= 1e-12);
  const Basis test({sh(0, 0.5), sh(1, 1.3), sh(2, 0.7), sh(0, 6.0)}, Angular::Spherical);
  const Vec t_rho = contract_3c_density(orb, test, FitMetric::Overlap, D, fo.exec);  // <rho|t>
  const Vec Sxt = overlap(aux, test);                                                 // <P|t>
  for (std::size_t t = 0; t < test.nbf(); ++t) {
    double s = 0.0;
    for (std::size_t P = 0; P < aux.nbf(); ++P) s += c[P] * Sxt[P * test.nbf() + t];
    INFO("test function " << t << ": <rho|t> " << t_rho[t] << " fitted " << s);
    CHECK(std::fabs(s - t_rho[t]) <= 1e-12 * std::max(1.0, max_abs(t_rho)));
  }
  // and the charge integral is exact without a constraint
  const double N = tr_DS(orb, D);
  double q = 0.0;
  for (std::size_t P = 0; P < aux.nbf(); ++P) q += c[P] * fit.aux_integrals()[P];
  CHECK(std::fabs(q - N) <= 1e-12 * std::max(1.0, std::fabs(N)));
}

TEST_CASE("DensityFitter: near-singular metric -> eigen pseudo-inverse; Cholesky failure report") {
  // auxiliary basis with (nearly) duplicated functions
  const auto at = water();
  const Basis base = load_basis(at, "def2-universal-jkfit");
  std::vector<Shell> sh(base.input_shells().begin(), base.input_shells().end());
  const std::size_t nsh = sh.size();
  for (std::size_t i = 0; i < nsh; i += 3) {
    Shell s = sh[i];
    for (double& e : s.exponents) e *= 1.0 + 1e-9;
    sh.push_back(s);
  }
  const Basis aux(sh, Angular::Spherical);
  const Basis orb = load_basis(at, "def2-svp");
  const Vec D = core_density(orb, at);
  for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap}) {
    FitOptions fo;
    fo.metric = met;
    const DensityFitter fit(aux, fo);
    MESSAGE("near-singular " << std::string(met == FitMetric::Coulomb ? "Coulomb" : "overlap") << " metric: "
                             << std::string(fit.info().method == FitInfo::Method::Cholesky ? "Cholesky" : "eigen")
                             << ", condition " << fit.info().condition << ", lambda " << fit.info().lambda_min << " .. "
                             << fit.info().lambda_max << ", dropped " << fit.info().ndropped << "; " << fit.info().note);
    CHECK(fit.info().method == FitInfo::Method::EigenPseudoInverse);
    CHECK(fit.info().ndropped >= 1);
    CHECK(!fit.info().note.empty());
    std::vector<FitResult> res;
    const Vec c = fit.fit(orb, D, &res);
    for (double x : c) REQUIRE(std::isfinite(x));
    // the fit is as good as with the clean basis: compare fitted projections with the clean fit
    FitOptions fc = fo;
    const DensityFitter clean(base, fc);
    std::vector<FitResult> rc;
    clean.fit(orb, D, &rc);
    MESSAGE("  metric norm " << res[0].metric_norm << " vs clean basis " << rc[0].metric_norm);
    CHECK(res[0].metric_norm >= rc[0].metric_norm * (1 - 1e-6));
    if (met == FitMetric::Coulomb) {
      fo.solver = FitOptions::Solver::Cholesky;
      bool threw = false;
      try {
        const DensityFitter f2(aux, fo);
        // numerically PD after all: then at least the condition is reported as huge
        CHECK(f2.info().condition > 1e12);
      } catch (const std::runtime_error& e) {
        threw = true;
        MESSAGE("  Solver::Cholesky: " << std::string(e.what()));
        CHECK(std::string(e.what()).find("Cholesky failed at column") != std::string::npos);
      }
      (void)threw;
    }
  }
  // Eigen forced on a well-conditioned metric == Cholesky
  const Basis xb = load_basis(at, "def2-universal-jkfit");
  FitOptions fe;
  fe.solver = FitOptions::Solver::Eigen;
  const DensityFitter fit_e(xb, fe), fit_c(xb);
  CHECK(fit_e.info().method == FitInfo::Method::EigenPseudoInverse);
  CHECK(fit_e.info().ndropped == 0);
  CHECK(rel_err(fit_e.fit(orb, D), fit_c.fit(orb, D)) <= 1e-9);
}

TEST_CASE("function_integrals: closed forms") {
  const double a = 1.3;
  const std::array<double, 3> R{0.1, 0.2, -0.4};
  Shell s0{0, R, {a}, {1.0}, 1, -1}, s1{1, R, {a}, {1.0}, 1, -1}, s2{2, R, {a, 0.4}, {0.6, 0.5}, 1, -1};
  const double pi = std::acos(-1.0);
  {
    const Basis b({s0, s1, s2}, Angular::Spherical);
    const Vec v = function_integrals(b);
    // normalised s: N = (2a/pi)^(3/4), int = N (pi/a)^(3/2)
    CHECK(v[0] == doctest::Approx(std::pow(2 * a / pi, 0.75) * std::pow(pi / a, 1.5)).epsilon(1e-14));
    for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i] == 0.0);
  }
  {
    const Basis b({s0, s2}, Angular::Cartesian);
    const Vec v = function_integrals(b);
    CHECK(v[0] == doctest::Approx(std::pow(2 * a / pi, 0.75) * std::pow(pi / a, 1.5)).epsilon(1e-14));
    // cartesian d: xx, yy, zz non-zero and equal, xy, xz, yz zero
    CHECK(v[1] != 0.0);
    CHECK(v[2] == 0.0);
    CHECK(v[3] == 0.0);
    CHECK(v[4] == doctest::Approx(v[1]).epsilon(1e-14));
    CHECK(v[5] == 0.0);
    CHECK(v[6] == doctest::Approx(v[1]).epsilon(1e-14));
    // xx component equals <xx|1> computed via the overlap with a very diffuse unnormalised s function
    // scaled to unit height: compare with the analytic contraction
    const ShellView sv = b.shell(1);
    double ref = 0.0;
    for (int p = 0; p < sv.nprim; ++p) {
      const double e = sv.exps[p];
      ref += sv.coefs[p] * (1.0 / (2 * e)) * std::pow(pi / e, 1.5);
    }
    CHECK(v[1] == doctest::Approx(ref).epsilon(1e-14));
  }
}

TEST_CASE("contracted C ABI") {
  const auto at = water();
  CBasis orb_(at, "def2-svp"), aux_(at, "def2-universal-jkfit");
  const CBasis& orb = orb_;
  const CBasis& aux = aux_;
  const std::size_t n = orb.basis.nbf(), m = aux.basis.nbf();
  const Vec D = core_density(orb.basis, at);
  Vec gamma(m), J(n * n), K(n * n), c(m), Jri(n * n), nP(m);
  gtoint_exec_options eo;
  REQUIRE(gtoint_exec_options_init(&eo) == GTOINT_OK);
  CHECK(gtoint_contract_3c_density(orb.h, aux.h, GTOINT_METRIC_COULOMB, 1, D.data(), static_cast<int64_t>(D.size()),
                                   gamma.data(), static_cast<int64_t>(m), &eo) == GTOINT_OK);
  CHECK(bit_equal(gamma, contract_3c_density(orb.basis, aux.basis, FitMetric::Coulomb, D)));
  CHECK(gtoint_contract_3c_density(orb.h, aux.h, GTOINT_METRIC_COULOMB, 1, D.data(), static_cast<int64_t>(D.size()),
                                   gamma.data(), static_cast<int64_t>(m - 1), &eo) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(std::string(gtoint_last_error()).find("too small") != std::string::npos);
  CHECK(gtoint_contract_3c_density(orb.h, aux.h, 7, 1, D.data(), static_cast<int64_t>(D.size()), gamma.data(),
                                   static_cast<int64_t>(m), nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_contract_3c_coefficients(orb.h, aux.h, GTOINT_METRIC_OVERLAP, 1, gamma.data(),
                                        static_cast<int64_t>(m), J.data(), static_cast<int64_t>(J.size()), nullptr) == GTOINT_OK);
  CHECK(bit_equal(J, contract_3c_coefficients(orb.basis, aux.basis, FitMetric::Overlap, gamma)));
  CHECK(gtoint_function_integrals(aux.h, nP.data(), static_cast<int64_t>(m)) == GTOINT_OK);
  CHECK(bit_equal(nP, function_integrals(aux.basis)));

  gtoint_fit_options fo;
  REQUIRE(gtoint_fit_options_init(&fo) == GTOINT_OK);
  fo.conserve_charge = 1;
  gtoint_fitter* f = nullptr;
  REQUIRE(gtoint_fitter_create(&f, aux.h, &fo) == GTOINT_OK);
  int64_t na = 0;
  CHECK(gtoint_fitter_naux(f, &na) == GTOINT_OK);
  CHECK(na == static_cast<int64_t>(m));
  gtoint_fit_info info;
  CHECK(gtoint_fitter_info(f, &info) == GTOINT_OK);
  CHECK(info.method == GTOINT_FIT_CHOLESKY);
  gtoint_fit_result res;
  CHECK(gtoint_fitter_fit(f, orb.h, 1, D.data(), static_cast<int64_t>(D.size()), c.data(), static_cast<int64_t>(m), &res, 1) ==
        GTOINT_OK);
  CHECK(std::fabs(res.charge_fit - 10.0) <= 1e-11);
  CHECK(std::fabs(res.charge_target - 10.0) <= 1e-11);
  Vec c2(m);
  CHECK(gtoint_fit_density(orb.h, aux.h, 1, D.data(), static_cast<int64_t>(D.size()), c2.data(), static_cast<int64_t>(m),
                           nullptr, 0, &fo) == GTOINT_OK);
  CHECK(bit_equal(c, c2));
  CHECK(gtoint_fitter_coulomb_matrix(f, orb.h, 1, D.data(), static_cast<int64_t>(D.size()), Jri.data(),
                                     static_cast<int64_t>(Jri.size())) == GTOINT_OK);
  CHECK(gtoint_fitter_destroy(f) == GTOINT_OK);
  CHECK(gtoint_fitter_destroy(nullptr) == GTOINT_OK);
  Vec Jri2(n * n);
  CHECK(gtoint_coulomb_matrix_ri(orb.h, aux.h, 1, D.data(), static_cast<int64_t>(D.size()), Jri2.data(),
                                 static_cast<int64_t>(Jri2.size()), nullptr) == GTOINT_OK);
  CHECK(bit_equal(Jri2, coulomb_matrix_ri(orb.basis, aux.basis, D)));
  CHECK(gtoint_build_jk(orb.h, 1, D.data(), static_cast<int64_t>(D.size()), J.data(), static_cast<int64_t>(J.size()),
                        K.data(), static_cast<int64_t>(K.size()), &eo) == GTOINT_OK);
  const JKResult x = build_jk(orb.basis, D);
  CHECK(bit_equal(J, x.J));
  CHECK(bit_equal(K, x.K));
  CHECK(gtoint_build_jk(orb.h, 1, D.data(), static_cast<int64_t>(D.size()), nullptr, 0, K.data(),
                        static_cast<int64_t>(K.size()), &eo) == GTOINT_OK);
  CHECK(gtoint_build_jk(orb.h, 1, D.data(), static_cast<int64_t>(D.size() - 1), nullptr, 0, K.data(),
                        static_cast<int64_t>(K.size()), &eo) == GTOINT_ERR_INVALID_ARGUMENT);
  {  // buffer_bytes: default from init = ExecOptions default; a tiny cap (one buffer) gives identical J / K
    CHECK(eo.buffer_bytes == static_cast<int64_t>(ExecOptions{}.buffer_bytes));
    gtoint_exec_options small = eo;
    small.buffer_bytes = 1;
    small.nthreads = 4;
    Vec J1(n * n), K1(n * n);
    CHECK(gtoint_build_jk(orb.h, 1, D.data(), static_cast<int64_t>(D.size()), J1.data(), static_cast<int64_t>(J1.size()),
                          K1.data(), static_cast<int64_t>(K1.size()), &small) == GTOINT_OK);
    CHECK(bit_equal(J1, x.J));
    CHECK(bit_equal(K1, x.K));
    small.buffer_bytes = -1;
    CHECK(gtoint_build_jk(orb.h, 1, D.data(), static_cast<int64_t>(D.size()), J1.data(), static_cast<int64_t>(J1.size()),
                          K1.data(), static_cast<int64_t>(K1.size()), &small) == GTOINT_ERR_INVALID_ARGUMENT);
  }
  gtoint_fitter* bad = reinterpret_cast<gtoint_fitter*>(1);
  fo.solver = 9;
  CHECK(gtoint_fitter_create(&bad, aux.h, &fo) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(bad == nullptr);
}
