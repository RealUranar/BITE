// density_fitting.hpp end to end against libcint (int3c2e / int2c2e / int1e_ovlp / 3c overlap through the
// adapter). Every contraction, solve and transformation of the REFERENCE is a plain loop in this file
// (Gauss-Jordan inverse with partial pivoting in long double); BITE supplies only basis sets and geometry.
//   * contract_3c_density / contract_3c_coefficients: explicit contraction of the libcint tensor (both
//     metrics, non-symmetric D, 1 and 4 threads);
//   * DensityFitter::fit / solve, fit_density: c = M^-1 gamma for Coulomb and overlap metric, solver Auto /
//     Cholesky / Eigen; coulomb_matrix, coulomb_matrix_ri: J = sum_P c_P (mu nu|P);
//   * inverse_root: X X^T = V^-1; b_tensor_packed, b_tensor_pairs (list, Q range): the unique Gram matrix
//     sum_Q B[r][Q] B[r'][Q] = (r|P) V^-1 (Q|r') (B itself is only unique up to a rotation).
// Tolerances: contractions 1e-10 relative to the largest element. Coefficients c = M^-1 gamma carry the
// forward error kappa(M) u of any backward-stable solve: tol = max(1e-10, 20 kappa 2^-53) with BITE's own
// condition estimate (reported by the test); the reference is accurate to ~1e-19 (long double), so this is
// BITE's error alone. J and the Gram matrices are insensitive to the metric conditioning (the error lies
// in directions the tensor does not populate): 1e-10 relative to the largest element.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using LD = long double;

// ---- plain-loop reference ---------------------------------------------------------------------------

/// Inverse of a symmetric positive definite matrix: Gauss-Jordan with partial pivoting, long double.
std::vector<LD> inverse(const Vec& M, std::size_t n) {
  std::vector<LD> a(n * n), b(n * n, 0);
  for (std::size_t i = 0; i < n * n; ++i) a[i] = M[i];
  for (std::size_t i = 0; i < n; ++i) b[i * n + i] = 1;
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::fabs(a[i * n + k]) > std::fabs(a[p * n + k])) p = i;
    REQUIRE(a[p * n + k] != 0);
    if (p != k)
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(a[p * n + j], a[k * n + j]);
        std::swap(b[p * n + j], b[k * n + j]);
      }
    const LD inv = 1 / a[k * n + k];
    for (std::size_t j = 0; j < n; ++j) {
      a[k * n + j] *= inv;
      b[k * n + j] *= inv;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (i == k) continue;
      const LD f = a[i * n + k];
      if (f == 0) continue;
      for (std::size_t j = 0; j < n; ++j) {
        a[i * n + j] -= f * a[k * n + j];
        b[i * n + j] -= f * b[k * n + j];
      }
    }
  }
  return b;
}

struct Metric {
  FitMetric kind;
  Vec T;                // [mu][nu][P]
  Vec M;                // [P][Q]
  std::vector<LD> Minv;
};

struct System {
  Basis orb, aux;
  std::size_t n, m;
  Metric coul, ovl;
  System(const std::vector<Atom>& at, const char* obas)
      : orb(load_basis(at, obas)), aux(load_basis(at, "def2-universal-jkfit")), n(orb.nbf()), m(aux.nbf()) {
    coul.kind = FitMetric::Coulomb;
    coul.T = ref::coulomb_3c(orb, aux);
    coul.M = ref::coulomb_2c(aux);
    coul.Minv = inverse(coul.M, m);
    ovl.kind = FitMetric::Overlap;
    ovl.T = ref::overlap_3c(orb, aux);
    ovl.M = ref::overlap(aux);
    ovl.Minv = inverse(ovl.M, m);
  }
};

Vec gamma_ref(const System& s, const Metric& mt, const Vec& D, std::size_t nd) {  // symmetric part of D
  Vec g(nd * s.m, 0.0);
  for (std::size_t d = 0; d < nd; ++d)
    for (std::size_t mu = 0; mu < s.n; ++mu)
      for (std::size_t nu = 0; nu < s.n; ++nu) {
        const double w = 0.5 * (D[d * s.n * s.n + mu * s.n + nu] + D[d * s.n * s.n + nu * s.n + mu]);
        for (std::size_t P = 0; P < s.m; ++P) g[d * s.m + P] += w * mt.T[(mu * s.n + nu) * s.m + P];
      }
  return g;
}

Vec jmat_ref(const System& s, const Metric& mt, const Vec& c, std::size_t nv) {  // J = sum_P c_P T
  Vec J(nv * s.n * s.n, 0.0);
  for (std::size_t v = 0; v < nv; ++v)
    for (std::size_t r = 0; r < s.n * s.n; ++r)
      for (std::size_t P = 0; P < s.m; ++P) J[v * s.n * s.n + r] += c[v * s.m + P] * mt.T[r * s.m + P];
  return J;
}

Vec solve_ref(const System& s, const Metric& mt, const Vec& g, std::size_t nv) {
  Vec c(nv * s.m);
  for (std::size_t v = 0; v < nv; ++v)
    for (std::size_t P = 0; P < s.m; ++P) {
      LD x = 0;
      for (std::size_t Q = 0; Q < s.m; ++Q) x += mt.Minv[P * s.m + Q] * g[v * s.m + Q];
      c[v * s.m + P] = static_cast<double>(x);
    }
  return c;
}

double kappa_tol(const DensityFitter& f) { return std::max(1e-10, 20.0 * f.info().condition * 0x1p-53); }

ExecOptions threads(int nt) {
  ExecOptions e;
  e.nthreads = nt;
  return e;
}

// ---- Gram matrix of B rows ----------------------------------------------------------------------------

struct Rows {                                  // sampled rows of a B tensor
  std::vector<const double*> ptr;              // start of the row (stride-1 over its Q slice)
  std::vector<std::pair<std::size_t, std::size_t>> mn;  // (mu, nu) of the row
};

std::vector<LD> gram_bite(const Rows& r, std::size_t q) {
  const std::size_t R = r.ptr.size();
  std::vector<LD> G(R * R);
  for (std::size_t a = 0; a < R; ++a)
    for (std::size_t b = 0; b < R; ++b) {
      LD x = 0;
      for (std::size_t Q = 0; Q < q; ++Q) x += static_cast<LD>(r.ptr[a][Q]) * r.ptr[b][Q];
      G[a * R + b] = x;
    }
  return G;
}

/// max |G - (r|P) V^-1 (Q|r')| / max|ref|, reference from the libcint tensor and the long-double inverse.
double gram_err(const System& s, const Rows& r, const std::vector<LD>& G) {
  const std::size_t R = r.mn.size(), m = s.m;
  std::vector<LD> W(R * m, 0);
  for (std::size_t a = 0; a < R; ++a) {
    const double* t = &s.coul.T[(r.mn[a].first * s.n + r.mn[a].second) * m];
    for (std::size_t P = 0; P < m; ++P)
      for (std::size_t Q = 0; Q < m; ++Q) W[a * m + Q] += t[P] * s.coul.Minv[P * m + Q];
  }
  LD dmax = 0, rmax = 0;
  for (std::size_t a = 0; a < R; ++a)
    for (std::size_t b = 0; b < R; ++b) {
      const double* t = &s.coul.T[(r.mn[b].first * s.n + r.mn[b].second) * m];
      LD x = 0;
      for (std::size_t Q = 0; Q < m; ++Q) x += W[a * m + Q] * t[Q];
      rmax = std::max(rmax, std::fabs(x));
      dmax = std::max(dmax, std::fabs(x - G[a * R + b]));
    }
  return static_cast<double>(dmax / rmax);
}

void report(const char* what, const std::string& tag, double dev, double tol) {
  std::printf("[ref_fitting] %-34s %-22s dev %.3e  tol %.1e\n", what, tag.c_str(), dev, tol);
  CHECK(dev <= tol);
}

}  // namespace

TEST_CASE("ref fitting: contract_3c_density / contract_3c_coefficients vs explicit libcint contraction") {
  for (const char* ob : {"def2-svp", "def2-tzvp"}) {  // def2-tzvp has f functions on oxygen
    const System s(water(), ob);
    const Vec D = random_density(s.orb, 5, false);  // non-symmetric on purpose, 1 density
    Vec D2 = random_density(s.orb, 6, false);
    Vec DD = D;
    DD.insert(DD.end(), D2.begin(), D2.end());
    Vec c(2 * s.m);
    for (std::size_t i = 0; i < c.size(); ++i) c[i] = std::sin(1.0 + 0.37 * static_cast<double>(i));
    for (const Metric* mt : {&s.coul, &s.ovl}) {
      const std::string tag = std::string(ob) + (mt->kind == FitMetric::Coulomb ? " coul" : " ovl");
      const Vec g = gamma_ref(s, *mt, DD, 2), J = jmat_ref(s, *mt, c, 2);
      for (int nt : {1, 4}) {
        const ExecOptions e = threads(nt);
        report("contract_3c_density", tag + " nt" + std::to_string(nt),
               rel_err(contract_3c_density(s.orb, s.aux, mt->kind, DD, e), g), 1e-10);
        report("contract_3c_coefficients", tag + " nt" + std::to_string(nt),
               rel_err(contract_3c_coefficients(s.orb, s.aux, mt->kind, c, e), J), 1e-10);
      }
    }
  }
}

TEST_CASE("ref fitting: fit / solve / fit_density / coulomb_matrix / coulomb_matrix_ri vs plain-loop solve") {
  for (const char* ob : {"def2-svp", "def2-tzvp"}) {
    const System s(water(), ob);
    Vec DD = random_density(s.orb, 11);
    const Vec D2 = core_density(s.orb, water());
    DD.insert(DD.end(), D2.begin(), D2.end());
    for (const Metric* mt : {&s.coul, &s.ovl}) {
      const Vec g = gamma_ref(s, *mt, DD, 2);
      for (auto solver : {FitOptions::Solver::Auto, FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
        FitOptions fo;
        fo.metric = mt->kind;
        fo.solver = solver;
        fo.max_condition = 1e30;  // nothing may be dropped: the reference is the plain inverse
        const DensityFitter fit(s.aux, fo);
        std::string tag = std::string(ob) + (mt->kind == FitMetric::Coulomb ? " coul " : " ovl ") +
                          (solver == FitOptions::Solver::Auto ? "auto" : solver == FitOptions::Solver::Cholesky ? "chol" : "eigen");
        std::printf("[ref_fitting] %s: condition %.3e, ndropped %zu\n", tag.c_str(), fit.info().condition, fit.info().ndropped);
        const double tol = kappa_tol(fit);
        const Vec cref = solve_ref(s, *mt, g, 2);
        report("fit", tag, rel_err(fit.fit(s.orb, DD), cref), tol);
        Vec c(2 * s.m);
        fit.solve(2, g.data(), c.data());  // gamma from libcint
        report("solve", tag, rel_err(c, cref), tol);
        report("fit_density", tag, rel_err(fit_density(s.orb, s.aux, DD, fo), cref), tol);
        // RI-J: always the Coulomb three-index integrals, whatever the metric
        const Vec Jref = jmat_ref(s, s.coul, cref, 2);
        Vec J(2 * s.n * s.n);
        fit.coulomb_matrix(s.orb, 2, DD.data(), J.data());
        report("coulomb_matrix", tag, rel_err(J, Jref), 1e-10);
      }
    }
    for (int nt : {1, 4}) {
      const Vec Jref = jmat_ref(s, s.coul, solve_ref(s, s.coul, gamma_ref(s, s.coul, DD, 2), 2), 2);
      report("coulomb_matrix_ri", std::string(ob) + " nt" + std::to_string(nt),
             rel_err(coulomb_matrix_ri(s.orb, s.aux, DD, threads(nt)), Jref), 1e-10);
    }
  }
}

TEST_CASE("ref fitting: inverse_root, b_tensor_packed, b_tensor_pairs (list, Q range) vs (r|P) V^-1 (Q|r')") {
  for (const char* ob : {"def2-svp", "def2-tzvp"}) {
    const System s(water(), ob);
    const std::size_t n = s.n, m = s.m, npair = n * (n + 1) / 2;
    const std::size_t stride = n > 30 ? 37 : 5;  // sampled rows (keeps the reference cost small)
    for (auto solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
      for (int nt : {1, 4}) {
        FitOptions fo;
        fo.solver = solver;
        fo.max_condition = 1e30;
        fo.exec.nthreads = nt;
        const DensityFitter fit(s.aux, fo);
        const std::string tag = std::string(ob) + (solver == FitOptions::Solver::Cholesky ? " chol" : " eigen") + " nt" + std::to_string(nt);
        // X X^T = V^-1
        const std::span<const double> X = fit.inverse_root();
        double dmax = 0, rmax = 0;
        for (std::size_t P = 0; P < m; ++P)
          for (std::size_t R = 0; R < m; ++R) {
            LD x = 0;
            for (std::size_t Q = 0; Q < m; ++Q) x += static_cast<LD>(X[P * m + Q]) * X[R * m + Q];
            dmax = std::max(dmax, static_cast<double>(std::fabs(x - s.coul.Minv[P * m + R])));
            rmax = std::max(rmax, static_cast<double>(std::fabs(s.coul.Minv[P * m + R])));
          }
        report("inverse_root X X^T = V^-1", tag, dmax / rmax, kappa_tol(fit));
        // packed
        const Vec B = fit.b_tensor_packed(s.orb);
        REQUIRE(B.size() == npair * m);
        Rows r;
        for (std::size_t mu = 0, k = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu <= mu; ++nu, ++k)
            if (k % stride == 0) {
              r.ptr.push_back(&B[packed_pair_index(mu, nu) * m]);
              r.mn.push_back({mu, nu});
            }
        report("b_tensor_packed gram", tag, gram_err(s, r, gram_bite(r, m)), 1e-10);
        // apply_inverse_root on the libcint rows themselves (rows of zeros stay zero)
        Vec T(3 * m, 0.0);
        std::copy_n(&s.coul.T[(1 * n + 0) * m], m, T.begin());
        std::copy_n(&s.coul.T[(n - 1) * n * m + (n - 1) * m], m, T.begin() + 2 * m);
        fit.apply_inverse_root(3, T.data());
        Rows ra;
        ra.ptr = {&T[0], &T[2 * m]};
        ra.mn = {{1, 0}, {n - 1, n - 1}};
        report("apply_inverse_root gram", tag, gram_err(s, ra, gram_bite(ra, m)), 1e-10);
        CHECK(std::all_of(T.begin() + m, T.begin() + 2 * m, [](double x) { return x == 0.0; }));
        // shell-pair list (reversed, every second pair) and Q range split in two slices
        std::vector<ShellPair> all = coulomb_3c_significant_pairs(s.orb, s.aux, fo.exec), list;
        std::reverse(all.begin(), all.end());
        for (std::size_t i = 0; i < all.size(); i += 2) list.push_back(all[i]);
        REQUIRE(!list.empty());
        const std::size_t tot = pair_blocks_size(s.orb, s.aux, list);
        Vec Bp(tot);
        fit.b_tensor_pairs(s.orb, list, Bp.data());
        const std::size_t q1 = m / 3;
        const std::size_t rows_total = tot / m;
        Vec Bl(rows_total * q1), Bh(rows_total * (m - q1));
        fit.b_tensor_pairs(s.orb, list, 0, q1, Bl.data());
        fit.b_tensor_pairs(s.orb, list, q1, m, Bh.data());
        Rows rp, rl, rh;
        std::size_t row = 0, k = 0;
        for (const ShellPair& sp : list) {
          const ShellView vi = s.orb.shell(sp.i), vj = s.orb.shell(sp.j);
          for (int a = 0; a < vi.nfunc; ++a)
            for (int b = 0; b < vj.nfunc; ++b, ++row, ++k)
              if (k % (stride / 2 + 1) == 0) {
                const std::pair<std::size_t, std::size_t> mn{vi.offset + static_cast<std::size_t>(a), vj.offset + static_cast<std::size_t>(b)};
                rp.ptr.push_back(&Bp[row * m]);
                rl.ptr.push_back(&Bl[row * q1]);
                rh.ptr.push_back(&Bh[row * (m - q1)]);
                rp.mn.push_back(mn);
              }
        }
        rl.mn = rh.mn = rp.mn;
        REQUIRE(row == rows_total);
        report("b_tensor_pairs list gram", tag, gram_err(s, rp, gram_bite(rp, m)), 1e-10);
        std::vector<LD> Gl = gram_bite(rl, q1);  // two Q slices add up to the full Gram matrix
        const std::vector<LD> Gh = gram_bite(rh, m - q1);
        for (std::size_t i = 0; i < Gl.size(); ++i) Gl[i] += Gh[i];
        report("b_tensor_pairs Q-range slices", tag, gram_err(s, rl, Gl), 1e-10);
      }
    }
  }
}
