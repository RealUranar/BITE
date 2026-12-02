// Three-centre overlap, pair-reusing entry points (kernel::make_overlap_pair_data + overlap_3c(pair, c)
// and the list form overlap_3c(pair, span<c>)): bit-identity with the ShellView kernel, and accuracy
// vs libcint (int3c1e) and vs an independent double-double reference.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp), as in
// test_overlap_3c.cpp: strict against libcint for L = la+lb+lc <= 7 and for molecular tensors, strict
// against the double-double reference everywhere (libcint loses digits for larger L, see there).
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
#include "common/random_shells.hpp"
#include "bite/basis_io.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
constexpr int kStrictL = 7;

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

std::size_t bdim(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }

// ---- double-double reference (cartesian; independent of the kernel's Gauss-Hermite route) ---------
// Product Gaussian at G = (aA + bB + cC)/s, binomial expansion of the polynomial about G, Gaussian
// moments I_n = (n-1)!!/(2s)^(n/2); polynomial and contraction in double-double, the positive
// prefactor K sqrt(pi/s) in double (same construction as test_overlap_3c.cpp).
struct DD {
  double hi = 0.0, lo = 0.0;
};
DD dd_quick(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}
DD dd_two_sum(double a, double b) {
  const double s = a + b, bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}
DD operator+(DD a, DD b) {
  DD s = dd_two_sum(a.hi, b.hi);
  s.lo += a.lo + b.lo;
  return dd_quick(s.hi, s.lo);
}
DD operator-(DD a) { return {-a.hi, -a.lo}; }
DD operator-(DD a, DD b) { return a + (-b); }
DD operator*(DD a, DD b) {
  const double p = a.hi * b.hi;
  double e = std::fma(a.hi, b.hi, -p);
  e += a.hi * b.lo + a.lo * b.hi;
  return dd_quick(p, e);
}
DD operator/(DD a, DD b) {
  const double q1 = a.hi / b.hi;
  const DD r = a - b * DD{q1, 0.0};
  const double q2 = r.hi / b.hi;
  const DD r2 = r - b * DD{q2, 0.0};
  const double q3 = r2.hi / b.hi;
  return DD{q1, 0.0} + DD{q2, 0.0} + DD{q3, 0.0};
}
DD dd(double x) { return {x, 0.0}; }

double binom(int n, int k) {
  double r = 1.0;
  for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
  return r;
}

// T[(i*(lb+1) + j)*(lc+1) + k], prefactor included
std::vector<DD> dd_table_1d(int la, int lb, int lc, double a, double b, double c, double A, double B, double C) {
  const auto z = [](int n) { return static_cast<std::size_t>(n); };
  const DD s = dd_two_sum(a, b) + dd(c);
  const DD G = (dd(a) * dd(A) + dd(b) * dd(B) + dd(c) * dd(C)) / s;
  const DD XG[3] = {G - dd(A), G - dd(B), G - dd(C)};
  const double sd = a + b + c;
  const double K = std::exp(-(a * b * (A - B) * (A - B) + a * c * (A - C) * (A - C) + b * c * (B - C) * (B - C)) / sd);
  const double pref = K * std::sqrt(3.14159265358979323846 / sd);
  const int nmax = la + lb + lc;
  std::vector<DD> I(z(nmax + 1));
  {
    const DD twos = s + s;
    DD pw = dd(1.0);
    double df = 1.0;
    for (int n = 0; n <= nmax; n += 2) {
      if (n > 0) {
        df *= (n - 1);
        pw = pw * twos;
      }
      I[z(n)] = dd(df) / pw;
    }
  }
  const int lmax = std::max({la, lb, lc});
  std::vector<DD> pw[3];
  for (int d = 0; d < 3; ++d) {
    pw[d].resize(z(lmax + 1));
    pw[d][0] = dd(1.0);
    for (int e = 1; e <= lmax; ++e) pw[d][z(e)] = pw[d][z(e - 1)] * XG[d];
  }
  const int nab = la + lb;
  std::vector<DD> J(z((lc + 1) * (nab + 1)));
  for (int k = 0; k <= lc; ++k)
    for (int n = 0; n <= nab; ++n) {
      DD acc;
      for (int u = 0; u <= k; ++u)
        if ((n + u) % 2 == 0) acc = acc + dd(binom(k, u)) * pw[2][z(k - u)] * I[z(n + u)];
      J[z(k * (nab + 1) + n)] = acc;
    }
  std::vector<DD> Kq(z((lb + 1) * (lc + 1) * (la + 1)));
  for (int j = 0; j <= lb; ++j)
    for (int k = 0; k <= lc; ++k)
      for (int r = 0; r <= la; ++r) {
        DD acc;
        for (int q = 0; q <= j; ++q) acc = acc + dd(binom(j, q)) * pw[1][z(j - q)] * J[z(k * (nab + 1) + r + q)];
        Kq[z((j * (lc + 1) + k) * (la + 1) + r)] = acc;
      }
  std::vector<DD> T(z((la + 1) * (lb + 1) * (lc + 1)));
  for (int i = 0; i <= la; ++i)
    for (int j = 0; j <= lb; ++j)
      for (int k = 0; k <= lc; ++k) {
        DD acc;
        for (int r = 0; r <= i; ++r)
          acc = acc + dd(binom(i, r)) * pw[0][z(i - r)] * Kq[z((j * (lc + 1) + k) * (la + 1) + r)];
        T[z((i * (lb + 1) + j) * (lc + 1) + k)] = acc * dd(pref);
      }
  return T;
}

Vec dd_block(const ShellView& sa, const ShellView& sb, const ShellView& sc, Angular ang, kernel::Workspace& ws) {
  const auto z = [](int n) { return static_cast<std::size_t>(n); };
  const int la = sa.l, lb = sb.l, lc = sc.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
  const int da = sa.ncontr * na, db = sb.ncontr * nb, dc = sc.ncontr * nc;
  std::vector<DD> acc(z(da * db * dc));
  std::vector<int> pa(z(3 * na)), pb(z(3 * nb)), pc(z(3 * nc));
  for (int c = 0; c < na; ++c) cart_powers(la, c, pa[z(3 * c)], pa[z(3 * c + 1)], pa[z(3 * c + 2)]);
  for (int c = 0; c < nb; ++c) cart_powers(lb, c, pb[z(3 * c)], pb[z(3 * c + 1)], pb[z(3 * c + 2)]);
  for (int c = 0; c < nc; ++c) cart_powers(lc, c, pc[z(3 * c)], pc[z(3 * c + 1)], pc[z(3 * c + 2)]);
  for (int ia = 0; ia < sa.nprim; ++ia)
    for (int ib = 0; ib < sb.nprim; ++ib)
      for (int ic = 0; ic < sc.nprim; ++ic) {
        std::vector<DD> T[3];
        for (int d = 0; d < 3; ++d)
          T[d] = dd_table_1d(la, lb, lc, sa.exps[ia], sb.exps[ib], sc.exps[ic], sa.center[d], sb.center[d],
                             sc.center[d]);
        for (int ca = 0; ca < na; ++ca)
          for (int cb = 0; cb < nb; ++cb)
            for (int cc = 0; cc < nc; ++cc) {
              DD v = dd(1.0);
              for (int d = 0; d < 3; ++d)
                v = v * T[d][z((pa[z(3 * ca + d)] * (lb + 1) + pb[z(3 * cb + d)]) * (lc + 1) + pc[z(3 * cc + d)])];
              for (int ka = 0; ka < sa.ncontr; ++ka)
                for (int kb = 0; kb < sb.ncontr; ++kb)
                  for (int kc = 0; kc < sc.ncontr; ++kc) {
                    const double w = sa.coefs[ka * sa.nprim + ia] * sb.coefs[kb * sb.nprim + ib] *
                                     sc.coefs[kc * sc.nprim + ic];
                    DD& t = acc[z(((ka * na + ca) * db + kb * nb + cb) * dc + kc * nc + cc)];
                    t = t + dd(w) * v;
                  }
            }
      }
  Vec cart(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) cart[i] = acc[i].hi + acc[i].lo;
  if (ang == Angular::Cartesian) return cart;
  Vec sph(bdim(sa, ang) * bdim(sb, ang) * bdim(sc, ang));
  kernel::cart_to_sph_3(1, sa, sb, sc, cart.data(), sph.data(), ws);
  return sph;
}

struct Worst {
  double dd = 0.0, cint = 0.0;  // max |d| / (1e-12 + 1e-10 |ref|)
  std::string dd_where, cint_where;
};
Worst g;

double max_ratio(const Vec& x, const Vec& ref) {
  double r = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) r = std::max(r, std::abs(x[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i])));
  return r;
}

// ours (pair entry point) vs double-double (strict) and libcint (strict for L <= kStrictL)
void check_triple(const std::string& label, const ShellView& sa, const ShellView& sb, const ShellView& sc, Angular ang,
                  const Vec& cint, kernel::Workspace& ws) {
  Vec ours(cint.size(), std::nan(""));
  {
    kernel::Workspace::Scope scope(ws);
    const kernel::OverlapPairData pd = kernel::make_overlap_pair_data(sa, sb, ang, ws);
    kernel::overlap_3c(pd, sc, ws, ours.data());
  }
  const Vec exact = dd_block(sa, sb, sc, ang, ws);
  {
    const CompareResult res = compare(ours, exact);
    const double r = max_ratio(ours, exact);
    if (r > g.dd) {
      g.dd = r;
      g.dd_where = label;
    }
    INFO(label << " vs double-double: " << describe(res, ours, exact));
    CHECK(res.ok);
  }
  if (sa.l + sb.l + sc.l > kStrictL) return;
  const CompareResult res = compare(ours, cint);
  const double r = max_ratio(ours, cint);
  if (r > g.cint) {
    g.cint = r;
    g.cint_where = label;
  }
  INFO(label << " vs libcint: " << describe(res, ours, cint));
  CHECK(res.ok);
}

}  // namespace

TEST_CASE("overlap_3c pair entry points: bit-identical to the ShellView kernel (incl. list form)") {
  std::mt19937_64 rng(4711);
  bite::testing::uniform_int_distribution<int> ul(0, 6), unp(1, 4), unc(1, 3);
  kernel::Workspace ws, wp;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int rep = 0; rep < 12; ++rep) {
      std::vector<Shell> shells;
      for (int k = 0; k < 6; ++k) shells.push_back(random_shell(rng, {ul(rng), unp(rng), unc(rng)}));
      if (rep % 3 == 1) shells[1].center = shells[0].center;
      const Basis b(shells, ang);
      const ShellView sa = b.shell(0), sb = b.shell(1);
      std::vector<ShellView> cs;
      std::size_t total = 0;
      for (std::size_t k = 2; k < b.nshell(); ++k) {
        cs.push_back(b.shell(k));
        total += bdim(sa, ang) * bdim(sb, ang) * bdim(b.shell(k), ang);
      }
      kernel::Workspace::Scope scope(wp);
      const kernel::OverlapPairData pd = kernel::make_overlap_pair_data(sa, sb, ang, wp);
      Vec list(total, std::nan(""));
      kernel::overlap_3c(pd, std::span<const ShellView>(cs), ws, list.data());
      std::size_t off = 0;
      for (const ShellView& c : cs) {
        const std::size_t n = bdim(sa, ang) * bdim(sb, ang) * bdim(c, ang);
        Vec ref(n), one(n);
        kernel::overlap_3c(sa, sb, c, ang, ws, ref.data());
        kernel::overlap_3c(pd, c, ws, one.data());
        CAPTURE(rep);
        CHECK(one == ref);
        CHECK(Vec(list.begin() + static_cast<std::ptrdiff_t>(off), list.begin() + static_cast<std::ptrdiff_t>(off + n)) ==
              ref);
        off += n;
      }
    }
}

TEST_CASE("overlap_3c strided list matches separate blocks and leaves padding untouched") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{1, {}, {0.7}, {1.0}},
                       {1, {0.3, -0.2, 0.5}, {1.2}, {1.0}},
                       {1, {0.2, 0.1, 0.0}, {0.8}, {1.0}},
                       {1, {-0.3, 0.1, 0.2}, {0.9}, {1.0}},
                       {1, {0.5, 0.1, -0.6}, {1.0}, {1.0}},
                       {1, {0.2, 0.6, 0.7}, {2.1}, {1.0}},
                       {0, {0.0, 0.7, 0.6}, {0.9}, {1.0}},
                       {0, {0.7, 0.4, 0.2}, {0.6}, {1.0}},
                       {0, {200.0, 0.0, 0.0}, {1.3}, {1.0}},
                       {2, {0.0, 0.3, 0.5}, {1.0, 0.8}, {1.0, 0.5}}}, angular);
    kernel::Workspace ws;
    const auto a = basis.shell(0), b = basis.shell(1);
    const auto pair = kernel::make_overlap_pair_data(a, b, angular, ws);
    const std::size_t rows = bdim(a, angular) * bdim(b, angular);
    std::vector<ShellView> kets;
    std::size_t cols = 0;
    for (std::size_t j = 2; j < basis.nshell(); ++j) {
      kets.push_back(basis.shell(j));
      cols += bdim(kets.back(), angular);
    }
    const auto ld = cols + 3;
    Vec batch(rows * ld, 17.0);
    kernel::overlap_3c(pair, kets, ld, ws, batch.data());
    std::size_t off = 0;
    for (const auto& c : kets) {
      const auto nc = bdim(c, angular);
      Vec single(rows * nc);
      kernel::overlap_3c(pair, c, ws, single.data());
      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t col = 0; col < nc; ++col)
          CHECK(batch[row * ld + off + col] == single[row * nc + col]);
      off += nc;
    }
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t col = cols; col < ld; ++col) CHECK(batch[row * ld + col] == 17.0);
  }
}

TEST_CASE("overlap_3c pair entry point vs libcint/double-double: random triples l <= 8, general contractions") {
  std::mt19937_64 rng(8086);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2), ul(0, 8);
  kernel::Workspace ws;
  // all classes with l <= 4 plus random high classes up to (8,8,8)
  std::vector<std::array<int, 3>> classes;
  for (int la = 0; la <= 4; ++la)
    for (int lb = 0; lb <= 4; ++lb)
      for (int lc = 0; lc <= 4; ++lc) classes.push_back({la, lb, lc});
  for (int k = 0; k < 40; ++k) classes.push_back({ul(rng), ul(rng), ul(rng)});
  classes.push_back({8, 8, 8});
  classes.push_back({8, 0, 8});
  int cls = 0;
  for (const auto& l : classes) {
    const Angular ang = (cls % 2 == 0) ? Angular::Spherical : Angular::Cartesian;
    const bool big = l[0] + l[1] + l[2] > 16;  // keep the double-double reference affordable
    std::vector<Shell> shells = {random_shell(rng, {l[0], big ? 1 : unp(rng), unc(rng)}),
                                 random_shell(rng, {l[1], big ? 2 : unp(rng), unc(rng)}),
                                 random_shell(rng, {l[2], big ? 1 : unp(rng), unc(rng)})};
    switch (cls % 6) {
      case 1: shells[1].center = shells[0].center; break;
      case 2: shells[2].center = shells[0].center; break;
      case 3: shells[2].center = shells[1].center; break;
      case 4: shells[1].center = shells[2].center = shells[0].center; break;
      default: break;
    }
    ++cls;
    const Basis b(shells, ang);
    ref::CintEnv env({&b});
    const std::string label = "<abc> pair l=(" + std::to_string(l[0]) + "," + std::to_string(l[1]) + "," +
                              std::to_string(l[2]) + ") " + ang_name(ang);
    check_triple(label, b.shell(0), b.shell(1), b.shell(2), ang,
                 env.block(ref::RefOp::Overlap3c, {{0, 0}, {0, 1}, {0, 2}}), ws);
  }
}

TEST_CASE("overlap_3c pair entry point vs double-double: wide exponent range and large separations") {
  // exponents 1e-2 .. 1e5 (ratio up to 1e7 within a triple), centres up to 6 bohr apart
  std::mt19937_64 rng(31337);
  bite::testing::uniform_real_distribution<double> ule(std::log(1e-2), std::log(1e5)), ux(-3.0, 3.0), uc(0.3, 1.0);
  kernel::Workspace ws;
  const int ls[][3] = {{0, 0, 0}, {1, 1, 2}, {2, 2, 2}, {3, 2, 4}, {4, 4, 0}, {5, 0, 5}, {6, 6, 2}, {7, 7, 0}, {3, 3, 6}};
  int rep = 0;
  for (const auto& l : ls)
    for (int k = 0; k < 4; ++k, ++rep) {
      std::vector<Shell> shells;
      for (int s = 0; s < 3; ++s) {
        Shell sh;
        sh.l = l[s];
        sh.ncontr = 1 + (s + k) % 2;
        const int np = 2;
        for (int p = 0; p < np; ++p) sh.exponents.push_back(std::exp(ule(rng)));
        for (int c = 0; c < np * sh.ncontr; ++c) sh.coefficients.push_back(uc(rng) * ((c % 3) ? 1.0 : -1.0));
        sh.center = {ux(rng), ux(rng), ux(rng)};
        shells.push_back(sh);
      }
      const Angular ang = rep % 2 ? Angular::Cartesian : Angular::Spherical;
      const Basis b(shells, ang, Normalization::Raw);
      ref::CintEnv env({&b});
      const std::string label = "<abc> wide l=(" + std::to_string(l[0]) + "," + std::to_string(l[1]) + "," +
                                std::to_string(l[2]) + ") rep " + std::to_string(k) + " " + ang_name(ang);
      // raw shells with extreme exponents: double-double only (libcint is not reliable there)
      Vec ours(bdim(b.shell(0), ang) * bdim(b.shell(1), ang) * bdim(b.shell(2), ang));
      {
        kernel::Workspace::Scope scope(ws);
        const kernel::OverlapPairData pd = kernel::make_overlap_pair_data(b.shell(0), b.shell(1), ang, ws);
        kernel::overlap_3c(pd, b.shell(2), ws, ours.data());
      }
      const Vec exact = dd_block(b.shell(0), b.shell(1), b.shell(2), ang, ws);
      double mx = 0.0;
      for (double v : exact) mx = std::max(mx, std::abs(v));
      // element-wise criterion relative to the block scale (raw shells: blocks span many decades)
      double worst = 0.0;
      for (std::size_t i = 0; i < exact.size(); ++i)
        worst = std::max(worst, std::abs(ours[i] - exact[i]) / (1e-12 * mx + 1e-10 * std::abs(exact[i]) + 1e-300));
      INFO(label << ": max|ref|=" << mx << " worst |d|/(1e-12 max|ref| + 1e-10|ref|) = " << worst);
      CHECK(worst <= 1.0);
    }
}

TEST_CASE("overlap_3c pair entry point vs libcint: molecular tensors (pair data reused over all aux shells)") {
  const BasisSet svp = load("def2-svp"), tz = load("cc-pvtz"), jk = load("def2-universal-jkfit");
  struct M {
    const char* name;
    std::vector<Atom> atoms;
    const BasisSet* orb;
  };
  for (const M& m : {M{"water/def2-svp", water(), &svp}, M{"water/cc-pvtz", water(), &tz}})
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      const Basis orb = make_basis(m.atoms, *m.orb, ang);
      const Basis aux = make_basis(m.atoms, jk, ang);
      const std::size_t n = orb.nbf(), naux = aux.nbf();
      std::vector<ShellView> cs;
      for (std::size_t k = 0; k < aux.nshell(); ++k) cs.push_back(aux.shell(k));
      Vec t(n * n * naux, std::nan("")), blk;
      kernel::Workspace ws, wp;
      for (std::size_t i = 0; i < orb.nshell(); ++i)
        for (std::size_t j = 0; j < orb.nshell(); ++j) {
          const ShellView si = orb.shell(i), sj = orb.shell(j);
          const std::size_t di = bdim(si, ang), dj = bdim(sj, ang);
          kernel::Workspace::Scope scope(wp);
          const kernel::OverlapPairData pd = kernel::make_overlap_pair_data(si, sj, ang, wp);
          blk.assign(di * dj * naux, std::nan(""));
          kernel::overlap_3c(pd, std::span<const ShellView>(cs), ws, blk.data());  // blocks one after another
          std::size_t off = 0;
          for (const ShellView& sk : cs) {
            const std::size_t dk = bdim(sk, ang);
            for (std::size_t x = 0; x < di; ++x)
              for (std::size_t y = 0; y < dj; ++y)
                for (std::size_t z = 0; z < dk; ++z)
                  t[((si.offset + x) * n + sj.offset + y) * naux + sk.offset + z] = blk[off + (x * dj + y) * dk + z];
            off += di * dj * dk;
          }
        }
      const Vec r = ref::overlap_3c(orb, aux);
      const CompareResult res = compare(t, r);
      const std::string label = std::string("<abc> ") + m.name + "/jkfit " + ang_name(ang);
      const double rr = max_ratio(t, r);
      if (rr > g.cint) {
        g.cint = rr;
        g.cint_where = label;
      }
      INFO(label << ": " << describe(res, t, r));
      CHECK(res.ok);
    }
}

TEST_CASE("overlap_3c pair entry points: report") {
  std::printf("[overlap_3c fast] vs double-double: max |d|/tol = %.3e at %s\n", g.dd, g.dd_where.c_str());
  std::printf("[overlap_3c fast] vs libcint (L <= %d, molecular): max |d|/tol = %.3e at %s\n", kStrictL, g.cint,
              g.cint_where.c_str());
  std::fflush(stdout);
  CHECK(true);
}
