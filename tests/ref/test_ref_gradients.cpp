// Density-contracted gradient drivers (bite/derivatives.hpp) vs gradients contracted in plain loops from
// libcint derivative integrals (reference/libcint_adapter_deriv.hpp: libcint ip integrals, sign-flipped to
// d/d centre). Independent of BITE: the only BITE objects used on the reference side are the basis and the
// libcint environment arrays; every contraction below is a loop in this file.
//   overlap_gradient   int1e_ipovlp       kinetic_gradient   int1e_ipkin
//   nuclear_gradient   int1e_iprinv per nucleus; bra/ket centre terms directly, the operator-centre (nucleus)
//                      term by translational invariance of that nucleus' own integral (adapter:
//                      dC = -(dA + dB), single-charge int1e_iprinv)
//   coulomb_2c_gradient int2c2e_ip1       coulomb_3c_gradient int3c2e_ip1 (orbital centres) + ip2 (aux centre)
//   coulomb_4c_gradient int2e_ip1 (J and K terms, two-term densities, omega 0 / erf / erfc)
// Centre derivatives of the other function indices follow from the integral symmetries (written out below).
// Tolerance, screening off: |dg| <= 1e-10 max|g_ref| (rounding of sums of ~1e5-1e7 terms).
// Default screening (threshold 1e-14, Rigorous): additionally + 1e-10 absolute (skipped contributions are
// each < 1e-14; the bound is per block / quartet, so for 4c it is an estimate, see derivatives.hpp).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "libcint_adapter.hpp"
#include "libcint_adapter_deriv.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

// four different heavy atoms (C, O, N, F) + 2 H; arbitrary but non-degenerate geometry
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}
// H-N=C=O, bent: three different heavy atoms
std::vector<Atom> hnco() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(1, -0.95, 0.80, 0.0), atom_ang(7, 0, 0.35, 0.05), atom_ang(6, 1.18, 0, -0.03),
          atom_ang(8, 2.35, -0.20, 0.0)};
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

Vec rand_vec(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}
Vec rand_sym(std::size_t n, unsigned seed) {
  Vec m = rand_vec(n * n, seed);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < i; ++j) m[i * n + j] = m[j * n + i] = 0.5 * (m[i * n + j] + m[j * n + i]);
  return m;
}

std::vector<int> bf_atom(const Basis& b) {
  std::vector<int> a(b.nbf(), -1);
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    REQUIRE(v.atom >= 0);
    for (int f = 0; f < v.nfunc; ++f) a[v.offset + f] = v.atom;
  }
  return a;
}

struct Opt {
  const char* name;
  ExecOptions o;
  bool screened;
};
std::vector<Opt> options(double omega = 0.0) {
  std::vector<Opt> r;
  for (int nt : {1, 4})
    for (bool scr : {false, true}) {
      ExecOptions o;
      o.nthreads = nt;
      o.omega = omega;
      if (!scr) o.screening = Screening::off();
      r.push_back({nt == 1 ? (scr ? "1 thread, default screening" : "1 thread, no screening")
                           : (scr ? "4 threads, default screening" : "4 threads, no screening"),
                   o, scr});
    }
  return r;
}

void check(const std::string& label, const Vec& ours, const Vec& ref, bool screened) {
  double scale = 0.0;
  for (double x : ref) scale = std::max(scale, std::abs(x));
  const double tol = 1e-10 * scale + (screened ? 1e-10 : 0.0);
  const CompareResult r = compare(ours, ref, tol, 0.0);
  std::printf("[ref_gradients] %-70s max|dg| = %.3e  (tol %.3e, max|g| %.3e)\n", label.c_str(), r.max_abs, tol, scale);
  INFO(label << ": " << describe(r, ours, ref));
  CHECK(r.ok);
}

// g[atom][x] += w * d[x][a][b] for the centre of a (T = [3][n][n]: d/d centre of the first index); the second
// index' centre uses the symmetric partner d[x][b][a] (valid for overlap, kinetic, nuclear: S, T, V symmetric).
Vec grad_1e(const Basis& b, const Vec& T, const Vec& M, std::size_t natom) {
  const std::size_t n = b.nbf();
  const std::vector<int> at = bf_atom(b);
  Vec g(3 * natom, 0.0);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t m = 0; m < n; ++m)
      for (std::size_t v = 0; v < n; ++v) {
        g[3 * at[m] + x] += M[m * n + v] * T[(x * n + m) * n + v];
        g[3 * at[v] + x] += M[m * n + v] * T[(x * n + v) * n + m];
      }
  return g;
}

struct Case1e {
  std::string name;
  std::vector<Atom> atoms;
  const char* basis;
  Angular ang;
};

}  // namespace

TEST_CASE("ref gradients: overlap, kinetic, nuclear (water + C,O,N,F molecule, cc-pVTZ; d and f)") {
  const BasisSet tz = load("cc-pvtz");
  const std::vector<Case1e> cases = {{"water sph", water(), "cc-pvtz", Angular::Spherical},
                                     {"water cart", water(), "cc-pvtz", Angular::Cartesian},
                                     {"COFNH2 sph", cofn(), "cc-pvtz", Angular::Spherical}};
  unsigned seed = 100;
  for (const Case1e& c : cases) {
    const Basis b = make_basis(c.atoms, tz, c.ang);
    const std::size_t n = b.nbf(), na = c.atoms.size();
    const Vec M = rand_sym(n, ++seed);
    const auto q = nuclei(c.atoms);
    const Vec S = grad_1e(b, ref::overlap_deriv(b), M, na);
    const Vec T = grad_1e(b, ref::kinetic_deriv(b), M, na);
    Vec V = grad_1e(b, ref::nuclear_deriv(b, q), M, na);  // bra/ket centre terms, all nuclei summed
    const Vec dC = ref::nuclear_charge_deriv(b, q);       // [nq][3][n][n], translational invariance per nucleus
    for (std::size_t k = 0; k < na; ++k)
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t e = 0; e < n * n; ++e) V[3 * k + x] += M[e] * dC[(k * 3 + x) * n * n + e];
    for (const Opt& op : options()) {
      const std::string tag = c.name + " N=" + std::to_string(n) + " " + op.name;
      check(tag + " overlap_gradient", overlap_gradient(b, M, op.o), S, false);  // one-electron: always exact
      check(tag + " kinetic_gradient", kinetic_gradient(b, M, op.o), T, false);
      check(tag + " nuclear_gradient", nuclear_gradient(b, q, M, {}, op.o), V, false);
    }
  }
}

TEST_CASE("ref gradients: coulomb_2c and coulomb_3c (cc-pVTZ / cc-pVDZ orbitals, def2-universal-jkfit), omega 0, +-0.3") {
  const BasisSet jk = load("def2-universal-jkfit");
  struct M3 {
    std::string name;
    std::vector<Atom> atoms;
    const char* orb;
  };
  const std::vector<M3> mols = {{"water/cc-pVTZ", water(), "cc-pvtz"}, {"COFNH2/cc-pVDZ", cofn(), "cc-pvdz"}};
  unsigned seed = 200;
  for (const M3& m : mols) {
    const Basis orb = make_basis(m.atoms, load(m.orb), Angular::Spherical);
    const Basis aux = make_basis(m.atoms, jk, Angular::Spherical);
    const std::size_t n = orb.nbf(), np = aux.nbf(), na = m.atoms.size();
    const std::vector<int> ao = bf_atom(orb), ax = bf_atom(aux);
    const Vec D = rand_sym(n, ++seed), c = rand_vec(np, ++seed), c2 = rand_vec(np, ++seed);
    for (double w : {0.0, 0.3, -0.3}) {
      // erfc reference = libcint(1/r) - libcint(erf, |w|)
      auto ref_w = [&](auto&& f) {
        if (w >= 0.0) return f(w);
        Vec r = f(0.0);
        const Vec e = f(-w);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
        return r;
      };
      const Vec X = ref_w([&](double o) { return ref::coulomb_2c_deriv(aux, o); });
      const Vec O = ref_w([&](double o) { return ref::coulomb_3c_deriv_orb(orb, aux, o); });
      const Vec A = ref_w([&](double o) { return ref::coulomb_3c_deriv_aux(orb, aux, o); });
      Vec g2(3 * na, 0.0), g3(3 * na, 0.0);
      for (std::size_t x = 0; x < 3; ++x) {
        for (std::size_t P = 0; P < np; ++P)
          for (std::size_t Q = 0; Q < np; ++Q) {  // d(P|Q): centre of P: X[P][Q], centre of Q: X[Q][P]
            g2[3 * ax[P] + x] += c[P] * c2[Q] * X[(x * np + P) * np + Q];
            g2[3 * ax[Q] + x] += c[P] * c2[Q] * X[(x * np + Q) * np + P];
          }
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu)
            for (std::size_t P = 0; P < np; ++P) {
              const double d = D[mu * n + nu] * c[P];
              g3[3 * ao[mu] + x] += d * O[((x * n + mu) * n + nu) * np + P];
              g3[3 * ao[nu] + x] += d * O[((x * n + nu) * n + mu) * np + P];  // (mu nu| = (nu mu|
              g3[3 * ax[P] + x] += d * A[((x * n + mu) * n + nu) * np + P];
            }
      }
      for (const Opt& op : options(w)) {
        const std::string tag = m.name + " N=" + std::to_string(n) + " naux=" + std::to_string(np) +
                                " omega=" + std::to_string(w) + " " + op.name;
        check(tag + " coulomb_2c_gradient", coulomb_2c_gradient(aux, c, c2, op.o), g2, false);  // always exact
        check(tag + " coulomb_3c_gradient", coulomb_3c_gradient(orb, aux, D, c, op.o), g3, op.screened);
      }
    }
  }
}

TEST_CASE("ref gradients: coulomb_4c J and K (water, HNCO: cc-pVDZ, N <= 47), omega 0, +-0.3") {
  struct M4 {
    std::string name;
    std::vector<Atom> atoms;
  };
  const std::vector<M4> mols = {{"water", water()}, {"HNCO", hnco()}};
  const BasisSet dz = load("cc-pvdz");
  unsigned seed = 300;
  for (const M4& m : mols) {
    const Basis b = make_basis(m.atoms, dz, Angular::Spherical);
    const std::size_t N = b.nbf(), na = m.atoms.size(), N2 = N * N;
    const std::vector<int> at = bf_atom(b);
    constexpr std::size_t nterm = 2;
    Vec Da, Db;
    for (std::size_t t = 0; t < nterm; ++t) {
      const Vec a = rand_sym(N, ++seed), d = rand_sym(N, ++seed);
      Da.insert(Da.end(), a.begin(), a.end());
      Db.insert(Db.end(), d.begin(), d.end());
    }
    const Vec cj = {0.5, -0.3}, ck = {-0.25, 0.7};
    for (double w : {0.0, 0.3, -0.3}) {
      if (m.name == "HNCO" && w != 0.0) continue;  // run time; omega covered on water
      Vec I = ref::coulomb_4c_deriv(b, w > 0 ? w : 0.0);  // [3][mu][nu][la][si], d/d centre of mu
      if (w < 0) {
        const Vec e = ref::coulomb_4c_deriv(b, -w);
        for (std::size_t i = 0; i < I.size(); ++i) I[i] -= e[i];
      }
      // g[A] = sum w_{mnls} d(mn|ls)/dR_A, w = sum_t cj Da[mn] Db[ls] + ck Da[ml] Db[ns]; (mn|ls) = (nm|ls) = (ls|mn)
      // = (sl|mn) gives the centres of nu, lambda, sigma from the tensor of the first index.
      auto contract = [&](const Vec& cjv, const Vec& ckv) {
        Vec g(3 * na, 0.0);
        auto ix = [&](std::size_t x, std::size_t a, std::size_t bb, std::size_t c, std::size_t d) {
          return (((x * N + a) * N + bb) * N + c) * N + d;
        };
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t mu = 0; mu < N; ++mu)
            for (std::size_t nu = 0; nu < N; ++nu)
              for (std::size_t la = 0; la < N; ++la)
                for (std::size_t si = 0; si < N; ++si) {
                  double wgt = 0.0;
                  for (std::size_t t = 0; t < nterm; ++t)
                    wgt += cjv[t] * Da[t * N2 + mu * N + nu] * Db[t * N2 + la * N + si] +
                           ckv[t] * Da[t * N2 + mu * N + la] * Db[t * N2 + nu * N + si];
                  g[3 * at[mu] + x] += wgt * I[ix(x, mu, nu, la, si)];
                  g[3 * at[nu] + x] += wgt * I[ix(x, nu, mu, la, si)];
                  g[3 * at[la] + x] += wgt * I[ix(x, la, si, mu, nu)];
                  g[3 * at[si] + x] += wgt * I[ix(x, si, la, mu, nu)];
                }
        return g;
      };
      const Vec gJK = contract(cj, ck);
      const Vec zero(nterm, 0.0);
      const Vec gJ = contract(cj, zero);  // empty ck span: J only
      const std::vector<Opt> all = options(w);
      for (const Opt* pop : {&all[0], &all[1], &all[3]}) {  // 1 thr off, 1 thr default, 4 thr default
        const Opt& op = *pop;
        const std::string tag = m.name + " N=" + std::to_string(N) + " omega=" + std::to_string(w) + " " + op.name;
        check(tag + " coulomb_4c_gradient J+K", coulomb_4c_gradient(b, Da, Db, cj, ck, op.o), gJK, op.screened);
        if (op.o.nthreads == 1 && w == 0.0)
          check(tag + " coulomb_4c_gradient J only", coulomb_4c_gradient(b, Da, Db, cj, {}, op.o), gJ, op.screened);
      }
    }
  }
}
