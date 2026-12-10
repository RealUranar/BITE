// ri_jk_gradient (RI-J/K nuclear gradient at fixed densities, any omega), no libcint:
//  * J only at omega 0: equal to the existing coulomb_3c_gradient / coulomb_2c_gradient composition;
//  * K vs an explicit dense contraction of the whole derivative tensors (coulomb_3c_deriv_orb / _aux,
//    coulomb_2c_deriv) with M^-1 = X X^T of the fitter, omega 0, 0.3, -0.3, spherical and cartesian;
//  * vs central finite differences (Richardson) of the RI energy sum_t cj Tr(D J) + ck Tr(D K) built from
//    DensityFitter::coulomb_matrix and b_tensor_packed at displaced geometries (densities fixed), H2 / water /
//    ammonia, def2-SVP / def2-universal-jkfit, omega 0, 0.3, -0.3; sum over atoms = 0;
//  * 1 vs 4 threads bit-identical; argument checks.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}
double maxdiff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

std::vector<int> bf_atoms(const Basis& b) {
  std::vector<int> a(b.nbf());
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) a[v.offset + static_cast<std::size_t>(f)] = v.atom;
  }
  return a;
}

// rank-k positive semidefinite density C C^T / k
Vec psd_density(std::size_t n, std::size_t k, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec C(n * k), D(n * n, 0.0);
  for (double& x : C) x = u(rng);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b) {
      double s = 0.0;
      for (std::size_t i = 0; i < k; ++i) s += C[a * k + i] * C[b * k + i];
      D[a * n + b] = s / static_cast<double>(k);
    }
  return D;
}
// indefinite, NOT symmetric (only the symmetric part enters)
Vec random_density(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-0.2, 0.2);
  Vec D(n * n);
  for (double& x : D) x = u(rng);
  return D;
}

FitOptions fit_options(double omega) {
  FitOptions fo;
  fo.exec.omega = omega;
  return fo;
}
ExecOptions exec(double omega, int nthreads = 0) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nthreads;
  return o;
}

struct Terms {
  Vec D, cj, ck;  // D: nterm * n^2
};
Terms two_terms(std::size_t n) {
  Terms t;
  t.D = psd_density(n, 4, 31);
  const Vec D2 = random_density(n, 32);
  t.D.insert(t.D.end(), D2.begin(), D2.end());
  t.cj = {0.5, 0.3};
  t.ck = {-0.25, -0.5};
  return t;
}

// RI energy sum_t cj Tr(D J[D]) + ck Tr(D K[D]) at fixed D (J from coulomb_matrix, K from the B tensor)
double ri_energy(const Basis& b, const DensityFitter& fit, const Terms& t) {
  const std::size_t n = b.nbf(), nn = n * n, na = fit.naux(), nterm = t.D.size() / nn;
  const Vec B = fit.b_tensor_packed(b);
  double e = 0.0;
  Vec J(nn), BQ(nn), T1(nn);
  for (std::size_t k = 0; k < nterm; ++k) {
    Vec D(nn);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t c = 0; c < n; ++c) D[a * n + c] = 0.5 * (t.D[k * nn + a * n + c] + t.D[k * nn + c * n + a]);
    if (t.cj[k] != 0.0) {
      fit.coulomb_matrix(b, 1, D.data(), J.data());
      double s = 0.0;
      for (std::size_t i = 0; i < nn; ++i) s += D[i] * J[i];
      e += t.cj[k] * s;
    }
    if (t.ck[k] != 0.0) {
      double s = 0.0;  // sum_Q Tr(D B_Q D B_Q)
      for (std::size_t Q = 0; Q < na; ++Q) {
        for (std::size_t a = 0; a < n; ++a)
          for (std::size_t c = 0; c <= a; ++c) BQ[a * n + c] = BQ[c * n + a] = B[packed_pair_index(a, c) * na + Q];
        for (std::size_t a = 0; a < n; ++a)  // T1 = D B_Q
          for (std::size_t c = 0; c < n; ++c) {
            double x = 0.0;
            for (std::size_t l = 0; l < n; ++l) x += D[a * n + l] * BQ[l * n + c];
            T1[a * n + c] = x;
          }
        for (std::size_t a = 0; a < n; ++a)
          for (std::size_t c = 0; c < n; ++c) s += T1[a * n + c] * T1[c * n + a];
      }
      e += t.ck[k] * s;
    }
  }
  return e;
}

// K part (ck only) by explicit contraction of the dense derivative tensors, M^-1 = X X^T of the fitter
Vec dense_k_reference(const Basis& b, const DensityFitter& fit, const Terms& t, int natom, double omega) {
  const Basis& aux = fit.aux();
  const std::size_t n = b.nbf(), nn = n * n, m = aux.nbf(), nterm = t.D.size() / nn;
  ExecOptions o = exec(omega);
  o.screening = Screening::off();
  const Vec I3 = coulomb_3c(b, aux, o), T = coulomb_3c_deriv_orb(b, aux, o), U = coulomb_3c_deriv_aux(b, aux, o),
            dM = coulomb_2c_deriv(aux, o);
  const std::span<const double> X = fit.inverse_root();
  // Z[ml][P] = sum_Q ((ml|.) X)_Q X[P][Q]: X applied twice (an explicit M^-1 = X X^T loses digits with the
  // condition number of the metric)
  Vec Y(nn * m, 0.0), Z(nn * m, 0.0);
  for (std::size_t r = 0; r < nn; ++r)
    for (std::size_t Q = 0; Q < m; ++Q) {
      const double v = I3[r * m + Q];
      if (v == 0.0) continue;
      for (std::size_t R = 0; R < m; ++R) Y[r * m + R] += v * X[Q * m + R];
    }
  for (std::size_t r = 0; r < nn; ++r)
    for (std::size_t P = 0; P < m; ++P) {
      double s = 0.0;
      for (std::size_t R = 0; R < m; ++R) s += Y[r * m + R] * X[P * m + R];
      Z[r * m + P] = s;
    }
  const std::vector<int> ao = bf_atoms(b), ax = bf_atoms(aux);
  Vec g(3 * static_cast<std::size_t>(natom), 0.0);
  for (std::size_t k = 0; k < nterm; ++k) {
    if (t.ck[k] == 0.0) continue;
    Vec D(nn);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t c = 0; c < n; ++c) D[a * n + c] = 0.5 * (t.D[k * nn + a * n + c] + t.D[k * nn + c * n + a]);
    // Gam[m][l][P] = sum_ns D_mn Z[ns][P] D_sl
    Vec Gam(nn * m, 0.0), tmp(nn * m, 0.0);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t s = 0; s < n; ++s)
        for (std::size_t c = 0; c < n; ++c)
          for (std::size_t P = 0; P < m; ++P) tmp[(a * n + s) * m + P] += D[a * n + c] * Z[(c * n + s) * m + P];
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t l = 0; l < n; ++l)
        for (std::size_t s = 0; s < n; ++s)
          for (std::size_t P = 0; P < m; ++P) Gam[(a * n + l) * m + P] += tmp[(a * n + s) * m + P] * D[s * n + l];
    // G[P][Q] = sum_ml Z[ml][P] Gam[ml][Q]
    Vec G(m * m, 0.0);
    for (std::size_t r = 0; r < nn; ++r)
      for (std::size_t P = 0; P < m; ++P)
        for (std::size_t Q = 0; Q < m; ++Q) G[P * m + Q] += Z[r * m + P] * Gam[r * m + Q];
    const double f = t.ck[k];
    for (std::size_t x = 0; x < 3; ++x) {
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t P = 0; P < m; ++P) {
            const std::size_t e = ((x * n + mu) * n + nu) * m + P;
            const double w = 2.0 * f * Gam[(mu * n + nu) * m + P];
            // total derivative: d/dA_mu (T), d/dA_nu (T with mu <-> nu, Gam symmetric), d/dC_P (U)
            g[3 * static_cast<std::size_t>(ao[mu]) + x] += 2.0 * w * T[e];
            g[3 * static_cast<std::size_t>(ax[P]) + x] += w * U[e];
          }
      for (std::size_t P = 0; P < m; ++P)
        for (std::size_t Q = 0; Q < m; ++Q)
          g[3 * static_cast<std::size_t>(ax[P]) + x] -= f * 2.0 * G[P * m + Q] * dM[(x * m + P) * m + Q];
    }
  }
  return g;
}

double net_force(const Vec& g) {
  double f = 0.0;
  for (std::size_t x = 0; x < 3; ++x) {
    double s = 0.0;
    for (std::size_t a = 0; a < g.size() / 3; ++a) s += g[3 * a + x];
    f = std::max(f, std::abs(s));
  }
  return f;
}

}  // namespace

TEST_CASE("ri_jk_gradient: J only at omega 0 equals the coulomb_3c / coulomb_2c gradient composition") {
  const auto atoms = water();
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const DensityFitter fit(aux, fit_options(0.0));
  const Vec D = psd_density(b.nbf(), 5, 3);
  const Vec c = fit.fit(b, D);
  const Vec r3 = coulomb_3c_gradient(b, aux, D, c), r2 = coulomb_2c_gradient(aux, c, c);
  Vec ref(r3.size());
  for (std::size_t i = 0; i < ref.size(); ++i) ref[i] = r3[i] - 0.5 * r2[i];
  const Vec g = ri_jk_gradient(b, fit, D, std::vector<double>{0.5}, {});
  const double d = maxdiff(g, ref);
  MESSAGE("J only, omega 0: max |ri_jk_gradient - existing| = " << d << " (scale " << maxabs(ref) << ")");
  CHECK(d <= 1e-14 * maxabs(ref));
}

TEST_CASE("ri_jk_gradient: K vs dense contraction of the derivative tensors") {
  const auto atoms = water();
  const int natom = static_cast<int>(atoms.size());
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const double omega : {0.0, 0.3, -0.3}) {
      const Basis b = make_basis(atoms, load("def2-svp"), ang);
      const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
      const DensityFitter fit(aux, fit_options(omega));
      Terms t = two_terms(b.nbf());
      t.cj = {0.0, 0.0};
      const Vec ref = dense_k_reference(b, fit, t, natom, omega);
      ExecOptions o = exec(omega);
      o.screening = Screening::off();
      const Vec g = ri_jk_gradient(b, fit, t.D, t.cj, t.ck, o);
      const Vec gs = ri_jk_gradient(b, fit, t.D, t.cj, t.ck, exec(omega));  // default screening
      const double d = maxdiff(g, ref), ds = maxdiff(gs, ref), S = maxabs(ref);
      MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << " (condition "
                                                                      << fit.info().condition << ", dropped "
                                                                      << fit.info().ndropped << "): K vs dense max|d| = "
                                                                      << d << ", screened " << ds << ", scale " << S);
      // eigen path (omega 0.3): X carries 1/sqrt of eigenvalues down to lambda_max / 1e12, rounding of the two
      // contraction orders differs by ~1e-8 relative there (measured 1.7e-8 / 2.0e-8)
      const double tol = fit.info().ndropped == 0 ? 1e-11 : 1e-7;
      CHECK(d <= tol * S);
      CHECK(ds <= tol * S);
    }
}

TEST_CASE("ri_jk_gradient: finite differences of the RI energy, translational invariance") {
  const BasisSet set = load("def2-svp"), auxset = load("def2-universal-jkfit");
  struct Mol {
    const char* name;
    std::vector<Atom> atoms;
  };
  const std::vector<Mol> mols = {{"H2", h2()}, {"water", water()}, {"ammonia", ammonia()}};
  for (const Mol& mol : mols)
    for (const double omega : {0.0, 0.3, -0.3}) {
      const Basis b0 = make_basis(mol.atoms, set, Angular::Spherical);
      const Basis a0 = make_basis(mol.atoms, auxset, Angular::Spherical);
      const DensityFitter fit0(a0, fit_options(omega));
      const Terms t = two_terms(b0.nbf());
      const Vec g = ri_jk_gradient(b0, fit0, t.D, t.cj, t.ck, exec(omega));
      auto energy = [&](const std::vector<Atom>& at) {
        const Basis b = make_basis(at, set, Angular::Spherical);
        const DensityFitter fit(make_basis(at, auxset, Angular::Spherical), fit_options(omega));
        return ri_energy(b, fit, t);
      };
      const double h = 2e-3;
      double worst = 0.0;
      for (std::size_t a = 0; a < mol.atoms.size(); ++a)
        for (std::size_t x = 0; x < 3; ++x) {
          double f[4];
          const double st[4] = {-2 * h, -h, h, 2 * h};
          for (int s = 0; s < 4; ++s) {
            std::vector<Atom> at = mol.atoms;
            at[a].position[x] += st[s];
            f[s] = energy(at);
          }
          const double fd = (8.0 * (f[2] - f[1]) - (f[3] - f[0])) / (12.0 * h);
          worst = std::max(worst, std::abs(fd - g[3 * a + x]));
        }
      const double S = maxabs(g), tr = net_force(g);
      MESSAGE(std::string(mol.name) << " omega " << omega << " (fit "
                                    << std::string(fit0.info().method == FitInfo::Method::Cholesky ? "Cholesky" : "eigen")
                       << ", dropped " << fit0.info().ndropped << "): max|analytic - FD| = " << worst << ", |sum_A g_A| = "
                       << tr << ", max|g| = " << S);
      CHECK(tr <= 1e-11 * S);
      // measured: Cholesky path <= 7.4e-11 relative, eigen path (omega 0.3, fixed kept space) <= 7.0e-9 relative
      CHECK(worst <= (fit0.info().ndropped == 0 ? 1e-9 : 1e-7) * S);
    }
}

TEST_CASE("ri_jk_gradient: 1 vs 4 threads bit-identical") {
  const auto atoms = ammonia();
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const DensityFitter fit(aux, fit_options(-0.3), 1);
  const Terms t = two_terms(b.nbf());
  const Vec g1 = ri_jk_gradient(b, fit, t.D, t.cj, t.ck, exec(-0.3, 1));
  const Vec g4 = ri_jk_gradient(b, fit, t.D, t.cj, t.ck, exec(-0.3, 4));
  REQUIRE(g1.size() == g4.size());
  CHECK(std::memcmp(g1.data(), g4.data(), g1.size() * sizeof(double)) == 0);
}

TEST_CASE("ri_jk_gradient: argument checks") {
  const auto atoms = water();
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const Vec D = psd_density(b.nbf(), 2, 5);
  const std::vector<double> one{1.0};
  {
    const DensityFitter fit(aux, fit_options(0.3));
    CHECK_THROWS_AS((void)ri_jk_gradient(b, fit, D, one, one, exec(0.0)), std::invalid_argument);  // omega mismatch
    CHECK_NOTHROW((void)ri_jk_gradient(b, fit, D, one, one, exec(0.3)));
  }
  {
    FitOptions fo;
    fo.metric = FitMetric::Overlap;
    const DensityFitter fit(aux, fo);
    CHECK_THROWS_AS((void)ri_jk_gradient(b, fit, D, one, one), std::invalid_argument);
  }
  {
    FitOptions fo;
    fo.conserve_charge = true;
    const DensityFitter fit(aux, fo);
    CHECK_THROWS_AS((void)ri_jk_gradient(b, fit, D, one, one), std::invalid_argument);
  }
  const DensityFitter fit(aux);
  CHECK_THROWS_AS((void)ri_jk_gradient(b, fit, Vec(D.size() + 1), one, one), std::invalid_argument);
  CHECK_THROWS_AS((void)ri_jk_gradient(b, fit, D, std::vector<double>{1.0, 2.0}, {}), std::invalid_argument);
  const Basis cart = make_basis(atoms, load("def2-svp"), Angular::Cartesian);
  CHECK_THROWS_AS((void)ri_jk_gradient(cart, fit, Vec(cart.nbf() * cart.nbf()), one, one), std::invalid_argument);
  Vec out(3);  // natom 1 < atom indices 1, 2
  CHECK_THROWS_AS(ri_jk_gradient(b, fit, 1, D.data(), one.data(), one.data(), 1, out.data()), std::invalid_argument);
  // empty coefficient lists: zero gradient
  const Vec z = ri_jk_gradient(b, fit, D, {}, {});
  CHECK(maxabs(z) == 0.0);
}
