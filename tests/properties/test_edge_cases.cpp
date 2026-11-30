// Edge cases: coincident centres in all combinations, repeated shells, extreme exponent ranges
// (1e-3 ... 1e6), widely separated centres (100 bohr), empty charge lists. Every output element must be
// finite (no NaN/Inf; the output buffers are pre-filled with NaN to detect unwritten elements).
#include <doctest.h>

#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/geometry.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

OpSpec mk(Op op, int order = 0, double omega = 0.0) {
  OpSpec s;
  s.op = op;
  s.order = order;
  s.omega = omega;
  return s;
}

// all operators with `n` shell indices
std::vector<OpSpec> ops_with(std::mt19937_64& rng, int n, const Vec3& charge_at, const Vec3& origin) {
  (void)rng;
  std::vector<OpSpec> v;
  if (n == 2) {
    v.push_back(mk(Op::Overlap));
    v.push_back(mk(Op::Kinetic));
    OpSpec nuc = mk(Op::Nuclear);
    nuc.charges = {{1.0, charge_at}, {-2.0, origin}};
    v.push_back(nuc);
    for (int o = 0; o <= 3; ++o) {
      OpSpec m = mk(Op::Multipole, o);
      m.origin = origin;
      v.push_back(m);
    }
    for (double w : {0.0, 0.3, -0.3}) v.push_back(mk(Op::Coulomb2c, 0, w));
  } else if (n == 3) {
    v.push_back(mk(Op::Overlap3c));
    for (double w : {0.0, 0.3, -0.3}) v.push_back(mk(Op::Coulomb3c, 0, w));
  } else {
    for (double w : {0.0, 0.3, -0.3}) v.push_back(mk(Op::Coulomb4c, 0, w));
  }
  return v;
}

// restricted growth strings: all set partitions of n items (site index per shell)
void partitions(int n, std::vector<int>& cur, int maxsite, std::vector<std::vector<int>>& out) {
  if (static_cast<int>(cur.size()) == n) { out.push_back(cur); return; }
  for (int s = 0; s <= maxsite + 1; ++s) {
    cur.push_back(s);
    partitions(n, cur, std::max(maxsite, s), out);
    cur.pop_back();
  }
}

}  // namespace

TEST_CASE("edge: coincident centres in every combination (all set partitions), finite + parity zeros") {
  std::mt19937_64 rng(31415);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> ul(0, 5), unp(1, 3), unc(1, 2);
  int nblocks = 0;
  for (int n : {2, 3, 4}) {
    std::vector<std::vector<int>> parts;
    std::vector<int> cur;
    partitions(n, cur, -1, parts);
    for (const auto& part : parts)
      for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
        std::vector<Vec3> site;
        for (int s = 0; s < 4; ++s) site.push_back(random_vec(rng, 1.5));
        std::vector<Shell> sh;
        int L = 0;
        for (int i = 0; i < n; ++i) {
          const int l = (n == 4) ? ul(rng) % 4 : ul(rng);
          L += l;
          Shell s = random_shell(rng, {l, unp(rng), unc(rng)}, 1.5);
          s.center = site[static_cast<std::size_t>(part[static_cast<std::size_t>(i)])];
          sh.push_back(s);
        }
        const Basis b(sh, ang);
        std::vector<std::size_t> idx;
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) idx.push_back(i);
        std::vector<ShellView> v;
        for (std::size_t i : idx) v.push_back(b.shell(i));
        const bool all_same = std::all_of(part.begin(), part.end(), [](int p) { return p == 0; });
        for (const OpSpec& op : ops_with(rng, n, site[3], site[0])) {
          const DVec r = evaluate(ws, op, v, ang);
          ++nblocks;
          INFO(op.name() << " n=" << n << " " << ang_name(ang) << " partition size " << part.size());
          CHECK(all_finite(r));
          // all centres on one point: parity under inversion kills blocks with odd total l for
          // operators without an external position (S, T, (a|b), <abc>, (ab|c), (ab|cd))
          const bool parity_op = op.op != Op::Nuclear && op.op != Op::Multipole;
          if (all_same && parity_op && (L % 2) == 1) {
            const double m = max_abs(r);
            note_worst("parity zero (abs)", m);
            INFO("odd-parity block, max |v| = " << m);
            CHECK(m <= 1e-13);
          }
        }
      }
  }
  CHECK(nblocks > 100);
}

TEST_CASE("edge: repeated shells in several slots") {
  std::mt19937_64 rng(2718);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int l : {0, 1, 2, 4, 6}) {
      const Basis b({random_shell(rng, l, 3, 2, 1.5), random_shell(rng, (l + 2) % 5, 2, 1, 1.5)}, ang);
      const std::size_t da = bdim(b.shell(0), ang);
      const std::string lab = std::string(ang_name(ang)) + " l=" + std::to_string(l);
      for (double w : {0.0, 0.4, -0.4}) {
        // (aa|aa): finite, diagonal strictly positive, equal under pair exchange
        const DVec r = evaluate(ws, mk(Op::Coulomb4c, 0, w), b, {0, 0, 0, 0});
        CHECK(all_finite(r));
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < da; ++j) CHECK(r[((i * da + j) * da + i) * da + j] > 0.0);
        // (aa|bb) = (bb|aa)^T block-wise and (ab|ab) finite
        const DVec ab = evaluate(ws, mk(Op::Coulomb4c, 0, w), b, {0, 1, 0, 1});
        CHECK(all_finite(ab));
        const DVec x = evaluate(ws, mk(Op::Coulomb4c, 0, w), b, {0, 0, 1, 1}), y = evaluate(ws, mk(Op::Coulomb4c, 0, w), b, {1, 1, 0, 0});
        const std::size_t db = bdim(b.shell(1), ang);
        DVec yt(x.size());
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < da; ++j)
            for (std::size_t k = 0; k < db; ++k)
              for (std::size_t m = 0; m < db; ++m) yt[((i * da + j) * db + k) * db + m] = y[((k * db + m) * da + i) * da + j];
        expect_close("repeated shells (aa|bb)=(bb|aa)", lab + " w=" + std::to_string(w), yt, x, 1e-12);
      }
      // 3c with a = b, and with c equal to a
      const DVec t1 = evaluate(ws, mk(Op::Coulomb3c), b, {0, 0, 1}), t2 = evaluate(ws, mk(Op::Coulomb3c), b, {0, 1, 0}),
                 t3 = evaluate(ws, mk(Op::Overlap3c), b, {0, 0, 0});
      CHECK(all_finite(t1));
      CHECK(all_finite(t2));
      CHECK(all_finite(t3));
      // the self overlap of a unit-normalised spherical shell is the identity
      if (ang == Angular::Spherical) {
        const DVec S = evaluate(ws, mk(Op::Overlap), b, {0, 0});
        const std::size_t d = bdim(b.shell(0), ang);
        const std::size_t nang = d / static_cast<std::size_t>(b.shell(0).ncontr);
        for (std::size_t i = 0; i < d; ++i)
          for (std::size_t j = 0; j < d; ++j)
            if (i / nang == j / nang)  // same contracted function: orthonormal components
              expect_close_scalar("unit self overlap", lab, S[i * d + j], i == j ? 1.0 : 0.0, 1e-12, 1e-12);
      }
    }
}

TEST_CASE("edge: exponents spanning 1e-3 ... 1e6, every output finite") {
  std::mt19937_64 rng(1618);
  kernel::Workspace ws;
  bite::testing::uniform_real_distribution<double> uc(0.2, 1.0);
  const std::vector<std::vector<double>> sets = {{1e-3, 1e6}, {1e-3, 0.5, 40.0, 1e6}, {1e6}, {1e-3}, {3.0, 3.5, 1e5, 2e5}};
  const std::vector<std::vector<int>> l2 = {{0, 0}, {1, 3}, {5, 6}, {6, 0}};
  const std::vector<std::vector<int>> l3 = {{0, 0, 0}, {1, 2, 3}, {4, 0, 6}};
  const std::vector<std::vector<int>> l4 = {{0, 0, 0, 0}, {1, 2, 0, 1}, {3, 3, 0, 2}, {4, 0, 1, 0}};
  const auto make = [&](int l, std::size_t set, bool coincident, const Vec3& c0) {
    Shell s;
    s.l = l;
    s.ncontr = 2;
    s.exponents = sets[set];
    for (int k = 0; k < 2; ++k)
      for (std::size_t p = 0; p < s.exponents.size(); ++p) s.coefficients.push_back(uc(rng) * ((p + static_cast<std::size_t>(k)) % 2 ? -1.0 : 1.0));
    s.center = coincident ? c0 : random_vec(rng, 2.0);
    return s;
  };
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (bool coincident : {false, true})
      for (int n : {2, 3, 4}) {
        const auto& lsl = n == 2 ? l2 : (n == 3 ? l3 : l4);
        for (const auto& ls : lsl)
          for (std::size_t set = 0; set < sets.size(); ++set) {
            if (n == 4 && ang == Angular::Cartesian && set == 1) continue;  // keep runtime modest
            std::vector<Shell> sh;
            for (int l : ls) sh.push_back(make(l, (set + sh.size()) % sets.size(), coincident, {0.1, -0.2, 0.3}));
            const Basis b(sh, ang);
            std::vector<ShellView> v;
            for (std::size_t i = 0; i < sh.size(); ++i) v.push_back(b.shell(i));
            for (const OpSpec& op : ops_with(rng, n, {0.5, 0.5, 0.5}, {0.0, 0.1, 0.2})) {
              const DVec r = evaluate(ws, op, v, ang);
              INFO(op.name() << " " << ang_name(ang) << " n=" << n << " set " << set << (coincident ? " coincident" : ""));
              CHECK(all_finite(r));
            }
          }
      }
}

TEST_CASE("edge: widely separated centres (100 bohr): finite, overlap-type blocks vanish, s-pair Coulomb -> S_ab S_cd / R") {
  std::mt19937_64 rng(1414);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    // 1. all kernels, random l, every shell on its own far-away site
    for (int n : {2, 3, 4}) {
      const std::vector<std::vector<int>> ls = n == 2 ? std::vector<std::vector<int>>{{0, 0}, {2, 3}, {6, 4}}
                                               : n == 3 ? std::vector<std::vector<int>>{{0, 0, 0}, {1, 2, 3}, {4, 2, 5}}
                                                        : std::vector<std::vector<int>>{{0, 0, 0, 0}, {1, 2, 3, 1}, {3, 0, 2, 4}};
      for (const auto& l : ls) {
        std::vector<Shell> sh;
        for (std::size_t i = 0; i < l.size(); ++i) {
          Shell s = random_shell(rng, {l[i], unp(rng), unc(rng)}, 1.0);
          s.center = {100.0 * static_cast<double>(i) + 1.0, -100.0 * static_cast<double>(i % 2), 70.0 * static_cast<double>(i)};
          sh.push_back(s);
        }
        const Basis b(sh, ang);
        std::vector<ShellView> v;
        for (std::size_t i = 0; i < sh.size(); ++i) v.push_back(b.shell(i));
        for (const OpSpec& op : ops_with(rng, n, {300.0, -200.0, 100.0}, {150.0, 0.0, -50.0})) {
          const DVec r = evaluate(ws, op, v, ang);
          INFO(op.name() << " " << ang_name(ang) << " n=" << n);
          CHECK(all_finite(r));
          // products of Gaussians that are 100 bohr apart: S, T, <abc> and the overlap-type multipoles
          // are essentially zero (exp(-0.04*1e4) = 1e-174 times polynomial prefactors)
          if (op.op == Op::Overlap || op.op == Op::Kinetic || op.op == Op::Overlap3c) {
            note_worst("far overlap-type (abs)", max_abs(r));
            CHECK(max_abs(r) <= 1e-100);
          }
        }
      }
    }
    // 2. (ab|cd) for s pairs on two sites 100 bohr apart is exactly the monopole interaction S_ab S_cd / R
    for (int rep = 0; rep < 4; ++rep) {
      Shell a = random_shell(rng, {0, unp(rng), unc(rng)}, 1.0), b = random_shell(rng, {0, unp(rng), unc(rng)}, 1.0);
      Shell c = random_shell(rng, {0, unp(rng), unc(rng)}, 1.0), d = random_shell(rng, {0, unp(rng), unc(rng)}, 1.0);
      const Vec3 A = random_vec(rng, 2.0);
      const Vec3 dir = {60.0, -80.0, 0.0};  // |dir| = 100
      a.center = b.center = A;
      c.center = d.center = {A[0] + dir[0], A[1] + dir[1], A[2] + dir[2]};
      const Basis bs({a, b, c, d}, ang);
      const DVec x = evaluate(ws, mk(Op::Coulomb4c), bs, {0, 1, 2, 3});
      const DVec Sab = evaluate(ws, mk(Op::Overlap), bs, {0, 1}), Scd = evaluate(ws, mk(Op::Overlap), bs, {2, 3});
      DVec expect(x.size());
      for (std::size_t i = 0; i < Sab.size(); ++i)
        for (std::size_t j = 0; j < Scd.size(); ++j) expect[i * Scd.size() + j] = Sab[i] * Scd[j] / 100.0;
      expect_close("far s-pairs (ab|cd) = S S / R", std::string(ang_name(ang)) + " rep " + std::to_string(rep), x, expect, 1e-10);
    }
  }
}

TEST_CASE("edge: nuclear attraction is linear in the charges and an empty charge list gives a zero block") {
  std::mt19937_64 rng(1729);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& ls : std::vector<std::pair<int, int>>{{0, 0}, {2, 1}, {5, 3}}) {
      const Basis b({random_shell(rng, ls.first, 2, 2, 1.5), random_shell(rng, ls.second, 3, 1, 1.5)}, ang);
      OpSpec empty = mk(Op::Nuclear);
      const DVec z = evaluate(ws, empty, b, {0, 1});
      CHECK(all_finite(z));
      CHECK(max_abs(z) == 0.0);
      OpSpec q1 = mk(Op::Nuclear), q2 = mk(Op::Nuclear), both = mk(Op::Nuclear), dbl = mk(Op::Nuclear);
      q1.charges = {{1.3, random_vec(rng, 2.0)}};
      q2.charges = {{-0.6, random_vec(rng, 2.0)}};
      both.charges = {q1.charges[0], q2.charges[0]};
      dbl.charges = {{2.6, q1.charges[0].position}};
      DVec s = evaluate(ws, q1, b, {0, 1});
      const DVec v2 = evaluate(ws, q2, b, {0, 1});
      for (std::size_t i = 0; i < s.size(); ++i) s[i] += v2[i];
      expect_close("nuclear linearity (sum of charges)", ang_name(ang), evaluate(ws, both, b, {0, 1}), s, 1e-13);
      DVec twice = evaluate(ws, q1, b, {0, 1});
      for (double& t : twice) t *= 2.0;
      expect_close("nuclear linearity (charge scaling)", ang_name(ang), evaluate(ws, dbl, b, {0, 1}), twice, 1e-13);
    }
}

TEST_CASE("edge: report tolerances") {
  report_worst("edge_cases");
  CHECK(true);
}
