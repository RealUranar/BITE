// Density-contracted gradient helpers and whole-tensor derivative drivers (no libcint):
//  * helpers vs explicit contraction of the ip1 derivative tensors;
//  * total gradient of a rotation-invariant contraction is translation- and rotation-free
//    (sum_a G_a = 0, sum_a R_a x G_a = 0);
//  * nuclear gradient vs a finite difference of the contracted nuclear energy over whole-atom displacements;
//  * bit-identical results for different thread counts;
//  * C ABI mirrors the C++ API (values, buffer checks, error channel).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "bite/bite.h"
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

void check_close(const std::string& label, const Vec& ours, const Vec& ref, double rel = 1e-12) {
  const double d = maxdiff(ours, ref), S = maxabs(ref);
  INFO(label << ": max|d| = " << d << ", scale " << S);
  CHECK(d <= rel * S + 1e-14);
}

bool bit_equal(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

Vec random_matrix(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}
Vec random_vector(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}

std::vector<int> bf_atoms(const Basis& b) {  // atom of every basis function
  std::vector<int> a(b.nbf());
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) a[v.offset + static_cast<std::size_t>(f)] = v.atom;
  }
  return a;
}

// explicit contraction of an ip1 two-index tensor T[x][mu][nu] (symmetric operator) with M
Vec contract_ip1(const Basis& b, const Vec& T, const Vec& M, int natom) {
  const std::size_t n = b.nbf();
  const std::vector<int> at = bf_atoms(b);
  Vec g(3 * static_cast<std::size_t>(natom), 0.0);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu < n; ++nu)
        g[3 * static_cast<std::size_t>(at[mu]) + x] += (M[mu * n + nu] + M[nu * n + mu]) * T[(x * n + mu) * n + nu];
  return g;
}

// rotation-invariant "density": D_(i m),(j m') = W_ij delta_mm' for spherical shells of equal l
Vec invariant_density(const Basis& b, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  const std::size_t n = b.nbf();
  Vec D(n * n, 0.0);
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView a = b.shell(i), c = b.shell(j);
      if (a.l != c.l) continue;
      const int na = 2 * a.l + 1;
      for (int ka = 0; ka < a.ncontr; ++ka)
        for (int kc = 0; kc < c.ncontr; ++kc) {
          const double w = u(rng);
          for (int m = 0; m < na; ++m)
            D[(a.offset + static_cast<std::size_t>(ka * na + m)) * n + c.offset + static_cast<std::size_t>(kc * na + m)] = w;
        }
    }
  return D;
}
Vec s_only_vector(const Basis& b, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec c(b.nbf(), 0.0);
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    if (v.l == 0)
      for (int f = 0; f < v.nfunc; ++f) c[v.offset + static_cast<std::size_t>(f)] = u(rng);
  }
  return c;
}

void check_free(const std::string& label, const Vec& g, const std::vector<Atom>& atoms) {
  std::array<double, 3> f{}, t{};
  double scale = 0.0;
  for (std::size_t a = 0; a < atoms.size(); ++a) {
    const double* G = g.data() + 3 * a;
    const auto& R = atoms[a].position;
    for (int x = 0; x < 3; ++x) {
      f[static_cast<std::size_t>(x)] += G[x];
      scale = std::max(scale, std::abs(G[x]) * std::max(1.0, std::sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2])));
    }
    t[0] += R[1] * G[2] - R[2] * G[1];
    t[1] += R[2] * G[0] - R[0] * G[2];
    t[2] += R[0] * G[1] - R[1] * G[0];
  }
  const double fm = std::max({std::abs(f[0]), std::abs(f[1]), std::abs(f[2])});
  const double tm = std::max({std::abs(t[0]), std::abs(t[1]), std::abs(t[2])});
  INFO(label << ": |sum G| = " << fm << ", |torque| = " << tm << ", scale " << scale);
  CHECK(fm <= 1e-11 * scale);
  CHECK(tm <= 1e-11 * scale);
}

ExecOptions threads(int n, double omega = 0.0) {
  ExecOptions o;
  o.nthreads = n;
  o.omega = omega;
  return o;
}

}  // namespace

TEST_CASE("gradient helpers vs explicit contraction of the derivative tensors (water def2-SVP / jkfit)") {
  const auto atoms = water();
  const int natom = static_cast<int>(atoms.size());
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(atoms, load("def2-svp"), ang);
    const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const std::size_t n = b.nbf(), m = aux.nbf();
    const Vec W = random_matrix(n, 1), D = random_matrix(n, 2);
    check_close("overlap_gradient", overlap_gradient(b, W), contract_ip1(b, overlap_deriv(b), W, natom));
    check_close("kinetic_gradient", kinetic_gradient(b, D), contract_ip1(b, kinetic_deriv(b), D, natom));
    // nuclear: nuclei (charge k = atom k) plus one external charge whose derivative is dropped
    std::vector<PointCharge> q = nuclei(atoms);
    q.push_back({-0.5, {1.0, 0.5, -0.4}});
    const std::vector<int> qa = {0, 1, 2, -1};
    Vec ref = contract_ip1(b, nuclear_deriv(b, q), D, natom);
    const Vec qd = nuclear_charge_deriv(b, q, D);
    for (int k = 0; k < natom; ++k)
      for (int x = 0; x < 3; ++x) ref[3 * static_cast<std::size_t>(k) + static_cast<std::size_t>(x)] += qd[3 * static_cast<std::size_t>(k) + static_cast<std::size_t>(x)];
    check_close("nuclear_gradient", nuclear_gradient(b, q, D, qa), ref);
    // RI-J three-centre term
    for (double omega : {0.0, 0.3, -0.3}) {
      const Vec c = random_vector(m, 3);
      const Vec T = coulomb_3c_deriv_orb(b, aux, threads(0, omega)), U = coulomb_3c_deriv_aux(b, aux, threads(0, omega));
      const std::vector<int> ao = bf_atoms(b), ax = bf_atoms(aux);
      Vec r3(3 * static_cast<std::size_t>(natom), 0.0);
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu)
            for (std::size_t P = 0; P < m; ++P) {
              const std::size_t e = ((x * n + mu) * n + nu) * m + P;
              r3[3 * static_cast<std::size_t>(ao[mu]) + x] += (D[mu * n + nu] + D[nu * n + mu]) * c[P] * T[e];
              r3[3 * static_cast<std::size_t>(ax[P]) + x] += D[mu * n + nu] * c[P] * U[e];
            }
      check_close("coulomb_3c_gradient omega " + std::to_string(omega), coulomb_3c_gradient(b, aux, D, c, threads(0, omega)), r3, 1e-11);
      // two-centre term
      const Vec c2 = random_vector(m, 4);
      const Vec J = coulomb_2c_deriv(aux, threads(0, omega));
      Vec r2(3 * static_cast<std::size_t>(natom), 0.0);
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t P = 0; P < m; ++P)
          for (std::size_t Q = 0; Q < m; ++Q)
            r2[3 * static_cast<std::size_t>(ax[P]) + x] += (c[P] * c2[Q] + c[Q] * c2[P]) * J[(x * m + P) * m + Q];
      check_close("coulomb_2c_gradient omega " + std::to_string(omega), coulomb_2c_gradient(aux, c, c2, threads(0, omega)), r2, 1e-11);
    }
  }
}

TEST_CASE("gradient helpers: translation- and rotation-free for rotation-invariant contractions") {
  const auto atoms = water();
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const Vec D = invariant_density(b, 7);
  const Vec c = s_only_vector(aux, 8), c2 = s_only_vector(aux, 9);
  check_free("overlap_gradient", overlap_gradient(b, D), atoms);
  check_free("kinetic_gradient", kinetic_gradient(b, D), atoms);
  check_free("nuclear_gradient", nuclear_gradient(b, nuclei(atoms), D), atoms);
  check_free("coulomb_3c_gradient", coulomb_3c_gradient(b, aux, D, c), atoms);
  check_free("coulomb_2c_gradient omega 0.3", coulomb_2c_gradient(aux, c, c2, threads(0, 0.3)), atoms);
}

TEST_CASE("nuclear_gradient vs finite difference of sum D V over whole-atom displacements") {
  const auto atoms0 = water();
  const BasisSet set = load("def2-svp");
  const Basis b0 = make_basis(atoms0, set, Angular::Spherical);
  const Vec D = random_matrix(b0.nbf(), 21);
  const Vec g = nuclear_gradient(b0, nuclei(atoms0), D);
  auto energy = [&](const std::vector<Atom>& at) {
    const Basis b = make_basis(at, set, Angular::Spherical);
    const Vec V = nuclear(b, nuclei(at));
    double e = 0.0;
    for (std::size_t i = 0; i < V.size(); ++i) e += D[i] * V[i];
    return e;
  };
  const double h = 1e-4;
  double worst = 0.0;
  for (std::size_t a = 0; a < atoms0.size(); ++a)
    for (std::size_t x = 0; x < 3; ++x) {
      double f[4];
      const double st[4] = {-2 * h, -h, h, 2 * h};
      for (int s = 0; s < 4; ++s) {
        auto at = atoms0;
        at[a].position[x] += st[s];
        f[s] = energy(at);
      }
      const double fd = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h);
      worst = std::max(worst, std::abs(fd - g[3 * a + x]));
    }
  INFO("nuclear gradient vs FD: " << worst << ", scale " << maxabs(g));
  CHECK(worst <= 1e-8 * maxabs(g));
}

TEST_CASE("derivative drivers and gradient helpers: bit-identical for 1, 2 and 5 threads") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(atoms, load("def2-svp"), ang);
    const Basis aux = make_basis(atoms, load("def2-svp-rifit"), ang);
    const Vec D = random_matrix(b.nbf(), 31);
    const Vec c = random_vector(aux.nbf(), 32);
    const std::vector<PointCharge> q = nuclei(atoms);
    auto all = [&](int nt) {
      std::vector<Vec> r;
      r.push_back(overlap_deriv(b, threads(nt)));
      r.push_back(kinetic_deriv(b, threads(nt)));
      r.push_back(nuclear_deriv(b, q, threads(nt)));
      r.push_back(multipole_deriv(b, {0.1, 0.2, 0.3}, 2, threads(nt)));
      r.push_back(nuclear_charge_deriv(b, q, D, threads(nt)));
      r.push_back(coulomb_2c_deriv(aux, threads(nt, -0.3)));
      r.push_back(coulomb_3c_deriv_orb(b, aux, threads(nt, 0.3)));
      r.push_back(coulomb_3c_deriv_aux(b, aux, threads(nt)));
      r.push_back(overlap_3c_deriv_orb(b, aux, threads(nt)));
      r.push_back(overlap_3c_deriv_aux(b, aux, threads(nt)));
      r.push_back(overlap_gradient(b, D, threads(nt)));
      r.push_back(nuclear_gradient(b, q, D, {}, threads(nt)));
      r.push_back(coulomb_3c_gradient(b, aux, D, c, threads(nt)));
      r.push_back(coulomb_2c_gradient(aux, c, c, threads(nt)));
      return r;
    };
    const auto r1 = all(1), r2 = all(2), r5 = all(5);
    for (std::size_t i = 0; i < r1.size(); ++i) {
      INFO("result " << i);
      CHECK(bit_equal(r1[i], r2[i]));
      CHECK(bit_equal(r1[i], r5[i]));
    }
  }
  // four-centre (small basis)
  const Basis s = make_basis(atoms, load("sto-3g"), Angular::Spherical);
  CHECK(bit_equal(coulomb_4c_deriv(s, threads(1)), coulomb_4c_deriv(s, threads(4))));
}

TEST_CASE("gradient helpers: argument checks") {
  const auto atoms = water();
  const Basis b = make_basis(atoms, load("sto-3g"), Angular::Spherical);
  std::vector<Shell> sh(b.input_shells().begin(), b.input_shells().end());
  for (auto& s : sh) s.atom = -1;
  const Basis noatoms(sh, Angular::Spherical);
  const Vec D(b.nbf() * b.nbf(), 0.1);
  CHECK_THROWS_AS(overlap_gradient(noatoms, D), std::invalid_argument);
  CHECK_THROWS_AS(overlap_gradient(b, Vec(3)), std::invalid_argument);
  Vec out(3);
  CHECK_THROWS_AS(overlap_gradient(b, D.data(), 1, out.data()), std::invalid_argument);  // natom too small
}

TEST_CASE("C ABI derivatives mirror the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  Vec out(3 * n * n);
  CHECK(bite_overlap_deriv(hb, out.data(), static_cast<int64_t>(out.size()), nullptr) == BITE_OK);
  CHECK(bit_equal(out, overlap_deriv(b)));
  CHECK(bite_overlap_deriv(hb, out.data(), static_cast<int64_t>(out.size() - 1), nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(std::string(bite_last_error()).find("too small") != std::string::npos);
  // gradient with explicit shell atoms (here: equal to the basis' own)
  const Vec D = random_matrix(n, 41);
  std::vector<int64_t> shell_atom;
  for (std::size_t s = 0; s < b.nshell(); ++s) shell_atom.push_back(b.shell(s).atom);
  const int64_t nD = static_cast<int64_t>(D.size());
  Vec g(9);
  std::vector<double> qc = {8, 1, 1};
  CHECK(bite_nuclear_gradient(hb, shell_atom.data(), 3, 3, qc.data(), xyz.data(), nullptr, D.data(), nD, g.data(), 9,
                              nullptr) ==
        BITE_OK);
  check_close("C nuclear_gradient", g, nuclear_gradient(b, nuclei(atoms), D), 1e-15);
  CHECK(bite_kinetic_gradient(hb, nullptr, 3, D.data(), nD, g.data(), 9, nullptr) == BITE_OK);
  check_close("C kinetic_gradient", g, kinetic_gradient(b, D), 1e-15);
  CHECK(bite_kinetic_gradient(hb, nullptr, 2, D.data(), nD, g.data(), 9, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_coulomb_4c_deriv(nullptr, g.data(), 9, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  bite_basis_destroy(hb);
}
