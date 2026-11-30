// Hermite-method Coulomb derivative kernels (deriv_fast_*.cpp) vs the retained auxiliary-shell implementation
// (kernel::deriv_ref::*, the original kernels validated against libcint and finite differences), random shells
// with general contractions, cartesian and spherical, omega = 0, +-0.3:
//   (a|b)    la, lb <= 7                              (auxiliary range)
//   (ab|c)   la, lb <= 5, lc <= 7, every centre mask, every pair variant (da, db, da+db+dab, base only)
//   (ab|cd)  l <= 3 (plus a few l = 4, 5 quartets), masks full / single centres / B+D
//   contracted (RI-J) gradient pieces vs the explicit contraction of the full block
// Criterion: |fast - ref| <= 1e-14 + 1e-10 S + 1e-9 |ref| element-wise (S = max |ref| of the block; the absolute
// floor covers blocks that are tiny through cancellation, where both sides carry ~1e-16 absolute round-off). The worst
// deviation (in units of S) per class is printed.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include "common/portable_random.hpp"
#include <stdexcept>
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
constexpr double kAbs = 1e-14, kScale = 1e-10, kRel = 1e-9;

std::map<std::string, double>& worst() {
  static std::map<std::string, double> t;
  return t;
}

void compare(const std::string& cls, const Vec& fast, const Vec& ref) {
  REQUIRE(fast.size() == ref.size());
  double S = 0.0;
  for (double x : ref) S = std::max(S, std::abs(x));
  double bad = 0.0, dmax = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = std::abs(fast[i] - ref[i]);
    const double tol = kAbs + kScale * S + kRel * std::abs(ref[i]);
    bad = std::max(bad, std::isfinite(d) ? d / tol : 1e300);
    dmax = std::max(dmax, d);
  }
  double& w = worst()[cls];
  w = std::max(w, S > 0 ? dmax / S : dmax);
  INFO(cls << ": max|d| = " << dmax << ", S = " << S);
  CHECK(bad <= 1.0);
}

const double kOmegas[] = {0.0, 0.3, -0.3};

ShellView view(const Basis& b, std::size_t i) { return b.shell(i); }

std::size_t dim(const ShellView& s, Angular ang) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }

// extract centre slots of a full-mask block [ncen][3][blk] for a sub-mask
Vec select(const Vec& full, unsigned mask, int ncen, std::size_t b3) {
  Vec r;
  for (int i = 0; i < ncen; ++i)
    if ((mask >> i) & 1u) r.insert(r.end(), full.begin() + static_cast<std::ptrdiff_t>(i * b3),
                                   full.begin() + static_cast<std::ptrdiff_t>((i + 1) * b3));
  return r;
}

}  // namespace

TEST_CASE("deriv_fast: (a|b) Hermite shift vs auxiliary-shell reference, l <= 7") {
  std::mt19937_64 rng(9101);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 7; ++la)
      for (int lb = 0; lb <= 7; lb += (la >= 5 ? 2 : 1)) {
        const int nc = (la + lb) % 3 == 0 ? 2 : 1;
        const Basis b = random_basis(rng, {{la, 3, nc}, {lb, 2, 1}}, ang);
        const ShellView a = view(b, 0), c = view(b, 1);
        const std::size_t n = 6 * dim(a, ang) * dim(c, ang);
        for (double w : kOmegas) {
          Vec f(n), r(n);
          kernel::coulomb_2c_deriv(a, c, w, ang, ws, f.data());
          kernel::deriv_ref::coulomb_2c_deriv(a, c, w, ang, ws, r.data());
          compare("2c " + std::string(ang == Angular::Spherical ? "sph" : "cart"), f, r);
        }
      }
}

TEST_CASE("deriv_fast: (ab|c) all masks and pair variants vs reference, la,lb <= 5, lc <= 7") {
  std::mt19937_64 rng(9102);
  kernel::Workspace ws, wp;
  struct Cls {
    int la, lb, lc;
  };
  std::vector<Cls> cls;
  for (int la = 0; la <= 3; ++la)
    for (int lb = 0; lb <= la; ++lb)
      for (int lc : {0, 1, 3, 4}) cls.push_back({la, lb, lc});
  cls.push_back({5, 4, 7});
  cls.push_back({5, 5, 2});
  cls.push_back({4, 2, 6});
  cls.push_back({1, 5, 7});
  cls.push_back({0, 0, 7});
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const Cls& k : cls) {
      const int nca = (k.la + k.lc) % 2 == 0 ? 2 : 1;
      const int ncc = k.lc % 3 == 1 ? 2 : 1;
      const Basis b = random_basis(rng, {{k.la, 3, nca}, {k.lb, 2, 1}, {k.lc, 3, ncc}}, ang);
      const ShellView sa = view(b, 0), sb = view(b, 1), sc = view(b, 2);
      const std::size_t b3 = 3 * dim(sa, ang) * dim(sb, ang) * dim(sc, ang);
      const std::string tag = std::string(ang == Angular::Spherical ? "sph" : "cart");
      for (double w : kOmegas) {
        Vec ref(3 * b3);
        kernel::deriv_ref::coulomb_3c_deriv(sa, sb, sc, w, ang, 7u, ws, ref.data());
        const bool big = k.la + k.lb + k.lc > 10;
        for (unsigned mask = 1; mask <= 7; ++mask) {
          if (big && mask != 7u && mask != 1u && mask != 4u) continue;
          const int nsel = kernel::deriv_count(mask);
          const Vec want = select(ref, mask, 3, b3);
          // ShellView entry point
          {
            Vec f(static_cast<std::size_t>(nsel) * b3);
            kernel::coulomb_3c_deriv(sa, sb, sc, w, ang, mask, ws, f.data());
            compare("3c view " + tag, f, want);
          }
          // every pair variant that can serve the mask
          const unsigned needs[] = {kernel::kPairNeedA, kernel::kPairNeedB, kernel::kPairNeedA | kernel::kPairNeedB,
                                    kernel::kPairNeedBase};
          for (unsigned need : needs) {
            if ((mask & 3u) && !(need & 3u)) continue;
            kernel::Workspace::Scope scope(wp);
            const kernel::DerivPair dp = kernel::make_deriv_pair(sa, sb, ang, need, wp);
            const kernel::ShellPairData c1 = kernel::make_one_centre_data(sc, ang, wp);
            Vec f(static_cast<std::size_t>(nsel) * b3);
            kernel::coulomb_3c_deriv(dp, c1, w, mask, ws, f.data());
            compare("3c pair need=" + std::to_string(need) + " " + tag, f, want);
          }
        }
      }
    }
}

TEST_CASE("deriv_fast: (ab|c) pair without the requested bra derivative is rejected") {
  std::mt19937_64 rng(9103);
  kernel::Workspace ws;
  const Basis b = random_basis(rng, {{1, 2, 1}, {2, 2, 1}, {1, 2, 1}}, Angular::Spherical);
  const kernel::DerivPair dp = kernel::make_deriv_pair(view(b, 0), view(b, 1), Angular::Spherical, kernel::kPairNeedBase, ws);
  Vec out(9 * 3 * 5 * 3);
  CHECK_THROWS_AS(kernel::coulomb_3c_deriv(dp, view(b, 2), 0.0, kernel::kDerivA, ws, out.data()), std::logic_error);
  CHECK_NOTHROW(kernel::coulomb_3c_deriv(dp, view(b, 2), 0.0, kernel::kDerivC, ws, out.data()));
}

TEST_CASE("deriv_fast: (ab|cd) vs reference, masks full / single / B+D") {
  std::mt19937_64 rng(9104);
  kernel::Workspace ws, wp;
  struct Cls {
    int l[4];
  };
  std::vector<Cls> cls;
  for (int la = 0; la <= 2; ++la)
    for (int lb = 0; lb <= la; ++lb)
      for (int lc = 0; lc <= 2; ++lc)
        for (int ld = 0; ld <= lc; ++ld) cls.push_back({{la, lb, lc, ld}});
  cls.push_back({{3, 3, 3, 3}});
  cls.push_back({{3, 1, 2, 3}});
  cls.push_back({{4, 4, 1, 0}});
  cls.push_back({{5, 0, 2, 1}});
  cls.push_back({{0, 0, 5, 3}});
  const unsigned masks[] = {15u, 1u, 2u, 4u, 8u, 10u, 3u, 12u};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const Cls& k : cls) {
      const int nc0 = (k.l[0] + k.l[2]) % 2 == 0 ? 2 : 1;
      const Basis b = random_basis(rng, {{k.l[0], 2, nc0}, {k.l[1], 2, 1}, {k.l[2], 3, 1}, {k.l[3], 1, 1}}, ang);
      const ShellView s[4] = {view(b, 0), view(b, 1), view(b, 2), view(b, 3)};
      std::size_t blk = 1;
      for (const ShellView& v : s) blk *= dim(v, ang);
      const std::size_t b3 = 3 * blk;
      const std::string tag = std::string(ang == Angular::Spherical ? "sph" : "cart");
      const bool big = k.l[0] + k.l[1] + k.l[2] + k.l[3] > 8;
      for (double w : kOmegas) {
        if (big && w != 0.0) continue;
        Vec ref(4 * b3);
        kernel::deriv_ref::coulomb_4c_deriv(s[0], s[1], s[2], s[3], w, ang, 15u, ws, ref.data());
        for (unsigned mask : masks) {
          const Vec want = select(ref, mask, 4, b3);
          Vec f(static_cast<std::size_t>(kernel::deriv_count(mask)) * b3);
          kernel::coulomb_4c_deriv(s[0], s[1], s[2], s[3], w, ang, mask, ws, f.data());
          compare("4c view " + tag, f, want);
          // prebuilt pairs with everything (the driver / engine configuration)
          kernel::Workspace::Scope scope(wp);
          const kernel::DerivPair ab = kernel::make_deriv_pair(s[0], s[1], ang, kernel::kPairNeedAll, wp);
          const kernel::DerivPair cd = kernel::make_deriv_pair(s[2], s[3], ang, kernel::kPairNeedAll, wp);
          kernel::coulomb_4c_deriv(ab, cd, w, mask, ws, f.data());
          compare("4c pair all " + tag, f, want);
        }
      }
    }
}

TEST_CASE("deriv_fast: contracted (RI-J) gradient pieces vs explicit contraction") {
  std::mt19937_64 rng(9105);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  kernel::Workspace ws, wp;
  struct Cls {
    int la, lb, lc;
  };
  const Cls cls[] = {{0, 0, 0}, {1, 0, 2}, {2, 1, 3}, {2, 2, 4}, {3, 2, 5}, {4, 4, 7}, {5, 3, 1}, {1, 1, 6}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const Cls& k : cls)
      for (double w : kOmegas) {
        const Basis b = random_basis(rng, {{k.la, 3, k.la % 2 + 1}, {k.lb, 2, 1}, {k.lc, 3, k.lc % 2 + 1}}, ang);
        const ShellView sa = view(b, 0), sb = view(b, 1), sc = view(b, 2);
        const std::size_t nab = dim(sa, ang) * dim(sb, ang), nc = dim(sc, ang), blk = nab * nc;
        Vec D(nab), cv(nc);
        for (double& x : D) x = u(rng);
        for (double& x : cv) x = u(rng);
        Vec full(9 * blk);
        kernel::deriv_ref::coulomb_3c_deriv(sa, sb, sc, w, ang, 7u, ws, full.data());
        Vec ref(9, 0.0);
        for (std::size_t cx = 0; cx < 9; ++cx)
          for (std::size_t r = 0; r < nab; ++r)
            for (std::size_t f = 0; f < nc; ++f) ref[cx] += D[r] * cv[f] * full[cx * blk + r * nc + f];
        kernel::Workspace::Scope scope(wp);
        const kernel::DerivPair dp = kernel::make_deriv_pair(sa, sb, ang, kernel::kPairNeedA, wp);
        const kernel::ContractedBra cb = kernel::contract_deriv_bra(dp, D.data(), wp);
        const kernel::ShellPairData c1 = kernel::make_one_centre_data(sc, ang, wp);
        double g[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        kernel::coulomb_3c_deriv_contracted(cb, c1, cv.data(), w, ws, g);
        Vec got(9);
        for (int i = 0; i < 9; ++i) got[static_cast<std::size_t>(i)] = g[i / 3][i % 3];
        // scale of the contraction: sum |D||c||block|
        double S = 0.0;
        for (std::size_t cx = 0; cx < 9; ++cx)
          for (std::size_t r = 0; r < nab; ++r)
            for (std::size_t f = 0; f < nc; ++f) S += std::abs(D[r] * cv[f] * full[cx * blk + r * nc + f]);
        double dmax = 0.0;
        for (int i = 0; i < 9; ++i) dmax = std::max(dmax, std::abs(got[static_cast<std::size_t>(i)] - ref[static_cast<std::size_t>(i)]));
        double& wv = worst()["3c contracted " + std::string(ang == Angular::Spherical ? "sph" : "cart")];
        wv = std::max(wv, dmax / std::max(S, 1e-300));
        INFO("class " << k.la << k.lb << k.lc << " omega " << w << ": max|d| " << dmax << " scale " << S);
        CHECK(dmax <= 1e-12 * S + 1e-14);
      }
}

TEST_CASE("deriv_fast: report of the worst deviations") {
  std::printf("[deriv_fast] worst |fast - ref| / max|block| per class (contracted: / sum|terms|):\n");
  for (const auto& [k, v] : worst()) std::printf("  %-34s %.2e\n", k.c_str(), v);
  CHECK(true);
}
