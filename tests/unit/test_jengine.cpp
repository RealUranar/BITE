// J-engine kernels (kernel::hermite_density / coulomb_3c_jdens / coulomb_3c_jpot / hermite_apply) against the
// AO blocks of the single-shell (ab|c) kernel contracted explicitly:
//   gamma[d][c_f] = sum_row Dp[d][row] (ab|c)[row][f],   J[d][row] = sum_{c,f} (ab|c)[row][f] coef[d][c_f]
// Random shells: bra l <= 4 with general contractions, auxiliary l = 0..8 (segmented, contracted segmented,
// generally contracted = AO-block fallback, contracted cartesian l >= 2 = fallback), coincident centres (a = b,
// c = a), spherical and cartesian, omega = 0 / erf / erfc, two densities / coefficient vectors at once.
// Criteria: <= 1e-12 relative to max|result| (per vector); several vectors == one at a time (bit-identical);
// gamma independent of the order / composition of the auxiliary list (bit-identical); the JAuxSet overloads
// equal to the list overloads bit for bit (sorted, unsorted and sparse selections).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include "common/portable_random.hpp"
#include <span>
#include <string>
#include <vector>

#include "bite/density_fitting.hpp"
#include "bite/drivers.hpp"
#include "common/random_shells.hpp"
#include "drivers/jaux_screen.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using kernel::ShellPairData;

// Both return NaN if any input is NaN: std::max(m, NaN) returns m and silently hid NaN results (issue #34).
double maxabs(std::span<const double> v) {
  double m = 0.0;
  for (double x : v) {
    if (std::isnan(x)) return x;
    m = std::max(m, std::fabs(x));
  }
  return m;
}
double maxdiff(std::span<const double> a, std::span<const double> b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(a[i] - b[i]);
    if (std::isnan(d)) return d;
    m = std::max(m, d);
  }
  return m;
}

struct Setup {
  Basis bra, aux;
};

Setup make_setup(Angular ang, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<Shell> b, x;
  for (const ShellSpec sp : {ShellSpec{0, 4, 1}, ShellSpec{1, 3, 2}, ShellSpec{2, 1, 1}, ShellSpec{3, 2, 1},
                             ShellSpec{4, 1, 1}, ShellSpec{2, 3, 2}})
    b.push_back(random_shell(rng, sp.l, sp.nprim, sp.ncontr, 1.5));
  b[1].center = b[0].center;  // coincident bra centres (pairs with A = B of different shells)
  for (int l = 0; l <= 8; ++l) x.push_back(random_shell(rng, l, 1, 1, 1.5));
  x.push_back(random_shell(rng, 0, 4, 1, 1.5));  // contracted segmented
  x.push_back(random_shell(rng, 2, 3, 1, 1.5));  // contracted segmented (cartesian: AO-block fallback)
  x.push_back(random_shell(rng, 1, 2, 2, 1.5));  // general contraction (AO-block fallback)
  x.push_back(random_shell(rng, 3, 1, 1, 1.5));
  x.push_back(random_shell(rng, 0, 1, 1, 1.5));
  x[0].center = b[0].center;  // auxiliary shell on the bra centre
  x[11].center = b[2].center;
  return {Basis(std::move(b), ang), Basis(std::move(x), ang)};
}

/// gamma (nd x naux) and J rows (nd x nrows) of one pair: reference (AO blocks) and J-engine
struct PairResult {
  Vec g_ref, g_je, j_ref, j_je, g_set, j_set, j_fold;
};

PairResult run_pair(const ShellPairData& ab, const std::vector<ShellPairData>& cd, const Basis& aux,
                    const std::vector<int>& order, std::size_t nd, const Vec& Dp, const Vec& coef, double omega,
                    kernel::Workspace& ws) {
  const std::size_t nrows = static_cast<std::size_t>(ab.nrows), naux = aux.nbf();
  PairResult r;
  r.g_ref.assign(nd * naux, 0.0);
  r.j_ref.assign(nd * nrows, 0.0);
  for (std::size_t k = 0; k < cd.size(); ++k) {
    const ShellView s = aux.shell(k);
    const std::size_t nc = static_cast<std::size_t>(kernel::block_dim(s, aux.angular()));
    Vec blk(nrows * nc);
    kernel::coulomb_3c(ab, cd[k], omega, ws, blk.data());
    for (std::size_t d = 0; d < nd; ++d)
      for (std::size_t row = 0; row < nrows; ++row)
        for (std::size_t f = 0; f < nc; ++f) {
          r.g_ref[d * naux + s.offset + f] += Dp[d * nrows + row] * blk[row * nc + f];
          r.j_ref[d * nrows + row] += blk[row * nc + f] * coef[d * naux + s.offset + f];
        }
  }
  std::vector<const ShellPairData*> list;
  std::vector<std::size_t> off;
  for (int k : order) {
    list.push_back(&cd[static_cast<std::size_t>(k)]);
    off.push_back(aux.shell(static_cast<std::size_t>(k)).offset);
  }
  const std::size_t ldh = static_cast<std::size_t>(ab.nprim) * static_cast<std::size_t>(ab.nherm);
  Vec Dh(nd * ldh + 1), Vh(nd * ldh + 1, 0.0);
  kernel::hermite_density(ab, nd, Dp.data(), ldh, Dh.data());
  r.g_je.assign(nd * naux, 0.0);
  kernel::coulomb_3c_jdens(ab, nd, Dh.data(), ldh, Dp.data(), list, off.data(), naux, omega, ws, r.g_je.data());
  r.j_je.assign(nd * nrows, 0.0);
  kernel::coulomb_3c_jpot(ab, nd, coef.data(), naux, list, off.data(), omega, ws, Vh.data(), ldh, r.j_je.data());
  kernel::hermite_apply(ab, nd, Vh.data(), ldh, r.j_je.data());
  // the same list as indices into a JAuxSet of all shells (driver route): bit-identical
  std::vector<const ShellPairData*> all;
  std::vector<std::size_t> aoff;
  for (std::size_t k = 0; k < cd.size(); ++k) {
    all.push_back(&cd[k]);
    aoff.push_back(aux.shell(k).offset);
  }
  const kernel::JAuxSet set = kernel::make_jaux_set(all, aoff);
  std::vector<std::uint32_t> sel;
  for (int k : order) sel.push_back(static_cast<std::uint32_t>(k));
  Vec Vs(nd * ldh + 1, 0.0);
  r.g_set.assign(nd * naux, 0.0);
  kernel::coulomb_3c_jdens(ab, nd, Dh.data(), ldh, Dp.data(), set, sel, naux, omega, ws, r.g_set.data());
  r.j_set.assign(nd * nrows, 0.0);
  kernel::coulomb_3c_jpot(ab, nd, coef.data(), naux, set, sel, omega, ws, Vs.data(), ldh, r.j_set.data());
  kernel::hermite_apply(ab, nd, Vs.data(), ldh, r.j_set.data());
  // coefficients folded once per set (driver route since I68): bit-identical to the per-chunk fold
  const kernel::JCoefFold fold = kernel::fold_jcoef(set, nd, coef.data(), naux);
  Vec Vf(nd * ldh + 1, 0.0);
  r.j_fold.assign(nd * nrows, 0.0);
  kernel::coulomb_3c_jpot(ab, nd, coef.data(), naux, set, fold, sel, omega, ws, Vf.data(), ldh, r.j_fold.data());
  kernel::hermite_apply(ab, nd, Vf.data(), ldh, r.j_fold.data());
  return r;
}

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

}  // namespace

TEST_CASE("J-engine kernels vs AO blocks: l_aux <= 8, general contractions, coincident centres, erf/erfc") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Setup su = make_setup(ang, ang == Angular::Spherical ? 11 : 12);
    kernel::Workspace ws;
    std::vector<ShellPairData> cd;
    for (std::size_t k = 0; k < su.aux.nshell(); ++k) cd.push_back(kernel::make_one_centre_data(su.aux.shell(k), ang, ws));
    std::vector<int> order(cd.size());
    for (std::size_t k = 0; k < cd.size(); ++k) order[k] = static_cast<int>(k);
    std::mt19937_64 rng(5);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    const std::size_t naux = su.aux.nbf();
    for (double omega : {0.0, 0.4, -0.4}) {
      double worst_g = 0.0, worst_j = 0.0;
      for (std::size_t i = 0; i < su.bra.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          kernel::Workspace::Scope scope(ws);
          const ShellPairData ab = kernel::make_shell_pair_data(su.bra.shell(i), su.bra.shell(j), ang, ws);
          const std::size_t nrows = static_cast<std::size_t>(ab.nrows);
          const std::size_t nd = 2;
          Vec Dp(nd * nrows), coef(nd * naux);
          for (double& v : Dp) v = u(rng);
          for (double& v : coef) v = u(rng);
          const PairResult r = run_pair(ab, cd, su.aux, order, nd, Dp, coef, omega, ws);
          CHECK(same_bits(r.g_set, r.g_je));
          CHECK(same_bits(r.j_set, r.j_je));
          CHECK(same_bits(r.j_fold, r.j_je));
          for (std::size_t d = 0; d < nd; ++d) {
            const std::span<const double> gr(r.g_ref.data() + d * naux, naux), ge(r.g_je.data() + d * naux, naux);
            const std::span<const double> jr(r.j_ref.data() + d * nrows, nrows), je(r.j_je.data() + d * nrows, nrows);
            const double eg = maxdiff(gr, ge) / std::max(maxabs(gr), 1e-300);
            const double ej = maxdiff(jr, je) / std::max(maxabs(jr), 1e-300);
            worst_g = std::max(worst_g, eg);
            worst_j = std::max(worst_j, ej);
            INFO((ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << " pair (" << i << "," << j
                                                              << ") d=" << d << " gamma " << eg << " J " << ej);
            CHECK(eg <= 1e-12);
            CHECK(ej <= 1e-12);
          }
          // one vector at a time == both at once (bit-identical)
          const Vec D1(Dp.begin() + static_cast<std::ptrdiff_t>(nrows), Dp.end());
          const Vec c1(coef.begin() + static_cast<std::ptrdiff_t>(naux), coef.end());
          const PairResult r1 = run_pair(ab, cd, su.aux, order, 1, D1, c1, omega, ws);
          CHECK(std::equal(r1.g_je.begin(), r1.g_je.end(), r.g_je.begin() + static_cast<std::ptrdiff_t>(naux)));
          CHECK(std::equal(r1.j_je.begin(), r1.j_je.end(), r.j_je.begin() + static_cast<std::ptrdiff_t>(nrows)));
          // gamma: reversed list and a sub-list give bit-identical values for the shells they contain
          std::vector<int> rev(order.rbegin(), order.rend());
          const PairResult rr = run_pair(ab, cd, su.aux, rev, nd, Dp, coef, omega, ws);
          CHECK(same_bits(rr.g_set, rr.g_je));  // unsorted selection: gathered chunks
          CHECK(same_bits(rr.j_set, rr.j_je));
          CHECK(same_bits(rr.j_fold, rr.j_je));
          CHECK(std::equal(rr.g_je.begin(), rr.g_je.end(), r.g_je.begin()));
          std::vector<int> sub;
          for (std::size_t k = 0; k < order.size(); k += 2) sub.push_back(order[k]);
          const PairResult rs = run_pair(ab, cd, su.aux, sub, nd, Dp, coef, omega, ws);
          CHECK(same_bits(rs.g_set, rs.g_je));
          CHECK(same_bits(rs.j_set, rs.j_je));
          CHECK(same_bits(rs.j_fold, rs.j_je));
          for (int k : sub) {
            const ShellView s = su.aux.shell(static_cast<std::size_t>(k));
            const std::size_t nc = static_cast<std::size_t>(kernel::block_dim(s, ang));
            for (std::size_t d = 0; d < nd; ++d)
              for (std::size_t f = 0; f < nc; ++f)
                REQUIRE(rs.g_je[d * naux + s.offset + f] == r.g_je[d * naux + s.offset + f]);
          }
        }
      MESSAGE((ang == Angular::Spherical ? "spherical" : "cartesian")
              << " omega " << omega << ": worst rel. error gamma " << worst_g << ", J " << worst_j);
    }
  }
}

// Potential side (I61: spherical kets lc >= 1 at omega = 0 use the stage-lc Hobson form, jpot_hobson; cartesian kets,
// lc = 0 and omega != 0 the full R tables): J row by row equal to the density side's gamma of the unit pair
// densities e_row contracted with the coefficients (the two sides are transposes of each other; gamma per auxiliary
// function is the reviewed I45 path), and J against the AO blocks. Auxiliary l = 0..6, one and three primitives
// (contracted segmented), bra L up to 6 (compile-time Hobson tables for L <= 3, runtime tables above).
TEST_CASE("J-engine potential side: J == gamma of unit densities contracted, l_aux 0-6, sph/cart, omega 0/+-") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(ang == Angular::Spherical ? 61 : 62);
    std::vector<Shell> b, x;
    for (const ShellSpec sp : {ShellSpec{0, 3, 1}, ShellSpec{1, 2, 1}, ShellSpec{2, 2, 1}, ShellSpec{3, 1, 1},
                               ShellSpec{3, 2, 1}})
      b.push_back(random_shell(rng, sp));
    for (int l = 0; l <= 6; ++l) {
      x.push_back(random_shell(rng, l, 1, 1, 1.5));
      x.push_back(random_shell(rng, l, 3, 1, 1.5));  // contracted segmented (cartesian l >= 2: AO-block fallback)
    }
    x[3].center = b[0].center;  // auxiliary shell on a bra centre
    const Basis bra(std::move(b), ang), aux(std::move(x), ang);
    kernel::Workspace ws;
    std::vector<ShellPairData> cd;
    for (std::size_t k = 0; k < aux.nshell(); ++k) cd.push_back(kernel::make_one_centre_data(aux.shell(k), ang, ws));
    std::vector<int> order(cd.size());
    for (std::size_t k = 0; k < cd.size(); ++k) order[k] = static_cast<int>(k);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    const std::size_t naux = aux.nbf();
    for (double omega : {0.0, 0.4, -0.4}) {
      double worst_t = 0.0, worst_r = 0.0;
      for (std::size_t i = 0; i < bra.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          kernel::Workspace::Scope scope(ws);
          const ShellPairData ab = kernel::make_shell_pair_data(bra.shell(i), bra.shell(j), ang, ws);
          const std::size_t nrows = static_cast<std::size_t>(ab.nrows);
          Vec E(nrows * nrows, 0.0), coef(naux), C(nrows * naux);
          for (std::size_t r = 0; r < nrows; ++r) E[r * nrows + r] = 1.0;
          for (double& v : coef) v = u(rng);
          for (std::size_t r = 0; r < nrows; ++r) std::copy(coef.begin(), coef.end(), C.begin() + static_cast<std::ptrdiff_t>(r * naux));
          // gamma of the nrows unit densities (rows of the integral matrix), J of the same coefficients nrows times
          const PairResult pr = run_pair(ab, cd, aux, order, nrows, E, C, omega, ws);
          double jmax = 0.0;
          for (std::size_t r = 0; r < nrows; ++r) jmax = std::max(jmax, std::fabs(pr.j_ref[r * nrows + r]));
          for (std::size_t r = 0; r < nrows; ++r) {
            double t = 0.0, mag = 0.0;
            for (std::size_t f = 0; f < naux; ++f) {
              t += pr.g_je[r * naux + f] * coef[f];
              mag += std::fabs(pr.g_je[r * naux + f] * coef[f]);
            }
            const double jr = pr.j_je[r * nrows + r];  // J of coefficient vector r at row r
            const double et = std::fabs(jr - t) / std::max(mag, 1e-300);
            const double er = std::fabs(jr - pr.j_ref[r * nrows + r]) / std::max(jmax, 1e-300);
            worst_t = std::max(worst_t, et);
            worst_r = std::max(worst_r, er);
            INFO((ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << " pair (" << i << "," << j
                                                              << ") row " << r << " transpose " << et << " AO " << er);
            CHECK(et <= 1e-14);
            CHECK(er <= 1e-13);
          }
        }
      MESSAGE((ang == Angular::Spherical ? "spherical" : "cartesian")
              << " omega " << omega << ": worst J vs gamma-transpose " << worst_t << " (of sum |terms|), J vs AO blocks "
              << worst_r << " (of max|J|)");
    }
  }
}

// High bra / auxiliary l (I61b): the Hobson form loses accuracy from bra L = la + lb = 7 on (binomially weighted
// sums that cancel, worst for a tight auxiliary shell on a bra centre), so both sides use it only for L <= 6,
// lc <= 6 (hobson_ok). Drivers as a user calls them (contract_3c_coefficients / contract_3c_density, Coulomb
// metric) against the dense tensor (coulomb_3c), error relative to max|result| over the whole matrix / vector;
// single primitives, bra exponent e on A (origin) and B (|B_i| <= 0.3), auxiliary shell on A with exponent 100.
// Measured (I61b, max of J and gamma): capped 2.5e-12 / 1.6e-13 / 2.7e-14 / 1.3e-14 / 2.6e-15 / 4.9e-15 / 2.7e-15
// in the order below; uncapped (Hobson for every L, lc as in I61) 2.0e-11 / 3.0e-12 / 3.0e-13 / 2.7e-14 / ...: the
// first three cases fail without the cap.
TEST_CASE("J-engine high l: J and gamma vs the dense tensor at full-table accuracy (Hobson cap L <= 6, lc <= 6)") {
  struct Case {
    int la, lb, lc;
    double e, tol;
  };
  auto shell1 = [](int l, std::array<double, 3> c, double e) {
    Shell s;
    s.l = l;
    s.center = c;
    s.exponents = {e};
    s.ncontr = 1;
    s.coefficients = {1.0};
    return s;
  };
  for (const Case cs : {Case{10, 10, 9, 25.0, 5e-12}, Case{10, 10, 9, 100.0, 5e-13}, Case{6, 6, 9, 25.0, 8e-14},
                        Case{6, 6, 6, 100.0, 4e-14}, Case{4, 3, 4, 100.0, 2e-14}, Case{3, 3, 6, 25.0, 2e-14},
                        Case{3, 3, 4, 100.0, 2e-14}}) {
    std::mt19937_64 rng(static_cast<std::uint64_t>(cs.la * 100 + cs.lb * 10 + cs.lc));
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    double wj = 0.0, wg = 0.0;
    for (int it = 0; it < 4; ++it) {
      const std::array<double, 3> B{0.3 * u(rng), 0.3 * u(rng), 0.3 * u(rng)};
      const Basis o(std::vector<Shell>{shell1(cs.la, {0, 0, 0}, cs.e), shell1(cs.lb, B, cs.e)}, Angular::Spherical);
      const Basis x(std::vector<Shell>{shell1(cs.lc, {0, 0, 0}, 100.0)}, Angular::Spherical);
      const std::size_t n = o.nbf(), m = x.nbf();
      Vec c(m), D(n * n), T(n * n * m), J(n * n), g(m), Jd(n * n, 0.0), gd(m, 0.0);
      for (double& v : c) v = u(rng);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = u(rng);
      ExecOptions eo;
      eo.nthreads = 1;
      eo.screening.enabled = false;
      coulomb_3c(o, x, T.data(), eo);
      for (std::size_t k = 0; k < n * n; ++k)
        for (std::size_t p = 0; p < m; ++p) {
          Jd[k] += T[k * m + p] * c[p];
          gd[p] += D[k] * T[k * m + p];
        }
      contract_3c_coefficients(o, x, FitMetric::Coulomb, 1, c.data(), J.data(), eo);
      contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), g.data(), eo);
      wj = std::max(wj, maxdiff(J, Jd) / std::max(maxabs(Jd), 1e-300));
      wg = std::max(wg, maxdiff(g, gd) / std::max(maxabs(gd), 1e-300));
    }
    INFO("(" << cs.la << " " << cs.lb << " | " << cs.lc << ") e " << cs.e << ": J " << wj << " gamma " << wg);
    MESSAGE("(" << cs.la << " " << cs.lb << " | " << cs.lc << ") e " << cs.e << ": J " << wj << " gamma " << wg);
    CHECK(wj <= cs.tol);
    CHECK(wg <= cs.tol);
  }
}

namespace {
// Fills the whole (single-block) arena with v and releases it again: by the stack discipline the next
// allocations get exactly this memory, so every uninitialised read sees v (no library hook needed).
void poison(kernel::Workspace& w, double v) {
  kernel::Workspace::Scope s(w);
  const std::size_t n = w.capacity();
  double* p = w.alloc(n);
  std::fill(p, p + n, v);
}
}  // namespace

// Regression (issue #34): lane_tables(omega = 0) left R lanes [roundup(nl, simd::width), r8(nl)) unwritten;
// the J-engine reads them (8 slots per step) multiplied by 0, so inf/NaN in reused workspace memory became NaN
// in J. Only builds with simd::width < 8 (portable 2, AVX2 4) could fail before the fix.
TEST_CASE("J-engine: results independent of the workspace contents (poisoned arena)") {
  constexpr std::size_t kArena = std::size_t{1} << 18;  // 2 MiB each; must not grow (checked below)
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Setup su = make_setup(ang, ang == Angular::Spherical ? 11 : 12);
    kernel::Workspace ws;
    std::vector<ShellPairData> cd;
    for (std::size_t k = 0; k < su.aux.nshell(); ++k) cd.push_back(kernel::make_one_centre_data(su.aux.shell(k), ang, ws));
    std::vector<int> order(cd.size());
    for (std::size_t k = 0; k < cd.size(); ++k) order[k] = static_cast<int>(k);
    std::mt19937_64 rng(7);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    const std::size_t naux = su.aux.nbf();
    kernel::Workspace w0(kArena), wi(kArena), wn(kArena);
    for (double omega : {0.0, 0.4})
      for (std::size_t i = 0; i < su.bra.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          kernel::Workspace::Scope scope(ws);
          const ShellPairData ab = kernel::make_shell_pair_data(su.bra.shell(i), su.bra.shell(j), ang, ws);
          Vec Dp(static_cast<std::size_t>(ab.nrows)), coef(naux);
          for (double& v : Dp) v = u(rng);
          for (double& v : coef) v = u(rng);
          poison(w0, 0.0);
          poison(wi, HUGE_VAL);
          poison(wn, std::nan(""));
          const PairResult r0 = run_pair(ab, cd, su.aux, order, 1, Dp, coef, omega, w0);
          const PairResult ri = run_pair(ab, cd, su.aux, order, 1, Dp, coef, omega, wi);
          const PairResult rn = run_pair(ab, cd, su.aux, order, 1, Dp, coef, omega, wn);
          REQUIRE(w0.capacity() == kArena);  // no growth: all memory handed out was poisoned
          REQUIRE(wi.capacity() == kArena);
          REQUIRE(wn.capacity() == kArena);
          INFO(std::string(ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << " pair (" << i << "," << j << ")");
          CHECK(std::all_of(r0.j_je.begin(), r0.j_je.end(), [](double x) { return std::isfinite(x); }));
          CHECK(ri.j_je == r0.j_je);
          CHECK(rn.j_je == r0.j_je);
          CHECK(ri.g_je == r0.g_je);
          CHECK(rn.g_je == r0.g_je);
        }
  }
}

// Coefficients folded once per call (kernel::fold_jcoef, the J driver's route since I68) against the per-chunk
// fold of the list overload: the same bits also for NaN / infinite / zero / extreme coefficients (NaN and inf
// propagate through the same operations in the same order), every route (Hobson and full-table kets,
// spherical / cartesian, omega 0 / erf), and a fold built for more vectors than the call uses.
TEST_CASE("J-engine potential side: coefficients folded once per call, bit-identical, NaN / inf / zero coef") {
  const double inf = HUGE_VAL, nan = std::nan("");
  const std::vector<double> special = {nan, inf, -inf, 0.0, -0.0, 1e300, 1e-300, 4.9e-324};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Setup su = make_setup(ang, ang == Angular::Spherical ? 21 : 22);
    kernel::Workspace ws;
    std::vector<ShellPairData> cd;
    for (std::size_t k = 0; k < su.aux.nshell(); ++k) cd.push_back(kernel::make_one_centre_data(su.aux.shell(k), ang, ws));
    std::vector<int> order(cd.size());
    for (std::size_t k = 0; k < cd.size(); ++k) order[k] = static_cast<int>(k);
    std::mt19937_64 rng(9);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    const std::size_t naux = su.aux.nbf(), nd = 2;
    for (int trial = 0; trial < 4; ++trial)
      for (double omega : {0.0, 0.4})
        for (std::size_t i = 0; i < su.bra.nshell(); ++i)
          for (std::size_t j = 0; j <= i; j += 2) {
            kernel::Workspace::Scope scope(ws);
            const ShellPairData ab = kernel::make_shell_pair_data(su.bra.shell(i), su.bra.shell(j), ang, ws);
            const std::size_t nrows = static_cast<std::size_t>(ab.nrows);
            Vec Dp(nd * nrows), coef(nd * naux);
            for (double& v : Dp) v = u(rng);
            for (double& v : coef) v = trial == 0 ? 0.0 : rng() % 4 == 0 ? special[rng() % special.size()] : u(rng);
            const PairResult r = run_pair(ab, cd, su.aux, order, nd, Dp, coef, omega, ws);
            INFO((ang == Angular::Spherical ? "sph" : "cart") << " trial " << trial << " omega " << omega << " pair ("
                                                              << i << "," << j << ")");
            CHECK(same_bits(r.j_fold, r.j_je));
            if (trial == 0)  // zero coefficients: J == 0 exactly
              for (double x : r.j_fold) CHECK(x == 0.0);
            // a fold of both vectors used for the first one only
            std::vector<const ShellPairData*> all;
            std::vector<std::size_t> aoff;
            for (std::size_t k = 0; k < cd.size(); ++k) {
              all.push_back(&cd[k]);
              aoff.push_back(su.aux.shell(k).offset);
            }
            const kernel::JAuxSet set = kernel::make_jaux_set(all, aoff);
            const kernel::JCoefFold fold = kernel::fold_jcoef(set, nd, coef.data(), naux);
            std::vector<std::uint32_t> sel(order.begin(), order.end());
            const std::size_t ldh = static_cast<std::size_t>(ab.nprim) * static_cast<std::size_t>(ab.nherm);
            Vec V1(ldh + 1, 0.0), J1(nrows, 0.0);
            kernel::coulomb_3c_jpot(ab, 1, coef.data(), naux, set, fold, sel, omega, ws, V1.data(), ldh, J1.data());
            kernel::hermite_apply(ab, 1, V1.data(), ldh, J1.data());
            CHECK(std::memcmp(J1.data(), r.j_je.data(), nrows * sizeof(double)) == 0);
          }
  }
}

// Driver screening of the gamma J-engine (contracted_3c.cpp aux_sel): the auxiliary list sorted by
// gamma_aux_before and scanned per l group up to the first rejected shell keeps exactly the shells the full
// test of every shell kept (compute_block: (Q_ab Q_P) w >= tau), also with NaN / infinite / zero Q_P and
// Q_ab; the order is a strict weak ordering for such keys (a plain '>' on a NaN key is not: undefined
// behaviour in std::stable_sort).
TEST_CASE("J-engine gamma screening: sorted prefix scan == full scan, NaN / inf Q_P") {
  using drv::ctr::aux_block_kept;
  using drv::ctr::gamma_aux_before;
  const double inf = HUGE_VAL, nan = std::nan("");
  const std::vector<double> special = {nan, inf, -inf, 0.0, -0.0, 1e-300, 1e300};
  std::mt19937_64 rng(7);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  for (int trial = 0; trial < 300; ++trial) {
    const int n = 1 + trial % 40;
    std::vector<int> l(static_cast<std::size_t>(n));
    std::vector<double> q(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
      l[static_cast<std::size_t>(k)] = static_cast<int>(rng() % 4);
      q[static_cast<std::size_t>(k)] =
          rng() % 3 == 0 ? special[rng() % special.size()] : std::pow(10.0, -14.0 * u(rng));
    }
    auto before = [&](int a, int b) {
      return gamma_aux_before(l[static_cast<std::size_t>(a)], q[static_cast<std::size_t>(a)],
                              l[static_cast<std::size_t>(b)], q[static_cast<std::size_t>(b)]);
    };
    if (n <= 20)  // strict weak ordering: irreflexive, asymmetric, transitive, incomparability transitive
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
          REQUIRE_FALSE(before(a, a));
          if (before(a, b)) REQUIRE_FALSE(before(b, a));
          for (int c = 0; c < n; ++c) {
            if (before(a, b) && before(b, c)) REQUIRE(before(a, c));
            const bool ab = !before(a, b) && !before(b, a), bc = !before(b, c) && !before(c, b);
            if (ab && bc) REQUIRE((!before(a, c) && !before(c, a)));
          }
        }
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) order[static_cast<std::size_t>(k)] = k;
    std::stable_sort(order.begin(), order.end(), before);
    for (const double qab : {0.0, 1e-8, 0.3, 1.0, inf, nan})
      for (const double w : {1e-3, 1.0}) {
        const double tau = 1e-10;
        std::vector<int> full, prefix;
        for (int k = 0; k < n; ++k) {
          const double bound = qab * q[static_cast<std::size_t>(k)];  // the former compute_block
          if (bound * w >= tau) full.push_back(k);
        }
        for (int t = 0; t < n;) {
          int e = t;
          while (e < n && l[static_cast<std::size_t>(order[static_cast<std::size_t>(e)])] ==
                              l[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])])
            ++e;
          for (int s = t; s < e && aux_block_kept(qab, q[static_cast<std::size_t>(order[static_cast<std::size_t>(s)])],
                                                  w, tau);
               ++s)
            prefix.push_back(order[static_cast<std::size_t>(s)]);
          t = e;
        }
        std::sort(prefix.begin(), prefix.end());
        INFO("trial " << trial << " qab " << qab << " w " << w);
        CHECK(prefix == full);
      }
  }
}
