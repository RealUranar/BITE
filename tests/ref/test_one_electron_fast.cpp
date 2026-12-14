// One-electron overlap / kinetic / multipole kernels (Gauss-Hermite implementation, one_body_gh.cpp):
//   * multipole orders 3 and 4 against libcint int1e_rrr / int1e_rrrr (until now only checked
//     through identities), molecules and random pairs, both angular types;
//   * overlap, kinetic, multipoles 1..4 against a double-double reference, l <= 8, general
//     contractions, both angular types, including a wide exponent range (1e-2 .. 1e6);
//   * spherical multipoles equal cart_to_sph_2 of the cartesian block bit for bit (all l <= 5);
//   * kinetic energy symmetric under exchange of the shells.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp), as in
// test_one_electron.cpp: strict against the double-double reference everywhere and against libcint for
// molecules and low total angular momentum; the libcint-limited tolerance
// 1e-12 + 1e-10|ref| + 1e-6 max|ref| where libcint loses digits (see kStrictMpL).
#include <doctest.h>

#include <algorithm>
#include <array>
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
// libcint_adapter.hpp must come BEFORE cint.h (function-like macros atm/bas clash with its members)
#include "ref/libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using Origin = std::array<double, 3>;
constexpr double kLibcintHighL = 1e-6;
// libcint's int1e_rrr / int1e_rrrr lose digits already at moderate total angular momentum (origin
// shifts): on random pairs (exponents 0.08..60, origin within 2 bohr) up to ~1e-9 relative to an element
// for la + lb + order = 7 while ours agrees with the double-double reference to ~1e-15. Random pairs
// with la + lb + order > kStrictMpL therefore use the libcint-limited tolerance (our accuracy is
// established by the double-double test case); molecular matrices are compared strictly.
constexpr int kStrictMpL = 6;
const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }
std::size_t bdim(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

struct Worst {
  double r = 0.0;
  std::string where;
  void add(double v, const std::string& w) {
    if (v > r) {
      r = v;
      where = w;
    }
  }
};
Worst g_cint[5], g_dd[6];  // cint: orders 3, 4 (strict) and 3, 4 (high l, |d|/max|ref|); dd: S, T, M1..M4

double max_ratio(const Vec& x, const Vec& ref) {
  double r = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) r = std::max(r, std::abs(x[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i])));
  return r;
}

// ---- libcint multipoles of order 3 / 4 ------------------------------------------------------------
// int1e_rrr: 27 components r_i r_j r_k, comp = 9 i + 3 j + k (first operator slowest, as int1e_rr);
// int1e_rrrr: 81 components, comp = 27 i + 9 j + 3 k + l. Our component (ex, ey, ez) = x^ex y^ey z^ez
// is any ordering of the axis list (0 x ex, 1 x ey, 2 x ez); the sorted one is used and all
// permutations are checked to agree inside the libcint output. libcint block layout: bra fastest.
Vec cint_multipole(const ref::CintEnv& env, const Origin& o, int order, std::size_t ia, std::size_t ib, Angular ang,
                   double* perm_asym) {
  std::vector<int> atm = (env.atm)(), bas = (env.bas)();  // (parentheses: cint.h defines atm/bas macros)
  std::vector<double> e = env.env();
  for (int d = 0; d < 3; ++d) e[PTR_COMMON_ORIG + d] = o[static_cast<std::size_t>(d)];
  const ShellView sa = env.basis(0).shell(ia), sb = env.basis(0).shell(ib);
  const std::size_t da = bdim(sa, ang), db = bdim(sb, ang);
  const int nl = order == 3 ? 27 : 81;
  Vec raw(static_cast<std::size_t>(nl) * da * db);
  int shls[2] = {env.shell_index(0, ia), env.shell_index(0, ib)};
  CINTIntegralFunction* f = order == 3 ? (ang == Angular::Spherical ? int1e_rrr_sph : int1e_rrr_cart)
                                       : (ang == Angular::Spherical ? int1e_rrrr_sph : int1e_rrrr_cart);
  // An explicit cache instead of cache == NULL. With NULL, CINT1e_drv mallocs int1e_cache_size() doubles
  // and never checks the result; that size counts the gctrj buffer as nf * (nf * nctr_i * nctr_j) * n_comp,
  // nf times what CINT1e_loop uses (nf * nctr_i * nctr_j * n_comp). For la = lb = 8 with general
  // contractions and 81 components that is up to ~10 GB per call (peak resident memory of the whole test:
  // ~70 MB). Where such a request fails (no overcommit on Windows on a busy machine, ulimit -v) malloc
  // returns NULL and libcint writes through it: SIGSEGV in CINTOpt_log_max_pgto_coeff (backlog F3,
  // reproduced deterministically with ulimit -v 8000000).
  // shortcut: the size below mirrors int1e_cache_size / CINT1e_loop / c2s_*_1e of the libcint fork at bffd551
  // (the overcounted term replaced by the one actually used, plus slack); ASan runs of this test check it.
  const auto ncart_of = [&](int k) {
    const int l = bas[static_cast<std::size_t>(BAS_SLOTS * shls[k] + ANG_OF)];
    return static_cast<std::size_t>((l + 1) * (l + 2) / 2);
  };
  const std::size_t nf = ncart_of(0) * ncart_of(1),
                    nctr = static_cast<std::size_t>(bas[static_cast<std::size_t>(BAS_SLOTS * shls[0] + NCTR_OF)]) *
                           static_cast<std::size_t>(bas[static_cast<std::size_t>(BAS_SLOTS * shls[1] + NCTR_OF)]),
                    ncomp_cint = static_cast<std::size_t>(nl);
  const auto query = static_cast<std::size_t>(
      f(nullptr, nullptr, shls, atm.data(), env.natm(), bas.data(), env.nbas(), e.data(), nullptr, nullptr));
  const std::size_t over = (nf - 1) * nf * nctr * ncomp_cint;  // overcounted part of the gctrj term
  const std::size_t need = std::max(query > over ? query - over : query, nf * nctr * ncomp_cint + 16 * nf) + 64;
  std::vector<double> cache(std::min(need, query));
  f(raw.data(), nullptr, shls, atm.data(), env.natm(), bas.data(), env.nbas(), e.data(), nullptr, cache.data());
  const int nc = kernel::multipole_ncomp(order);
  Vec out(static_cast<std::size_t>(nc) * da * db);
  double mx = 0.0;
  for (double v : raw) mx = std::max(mx, std::abs(v));
  double asym = 0.0;
  for (int c = 0; c < nc; ++c) {
    int p[3];
    cart_powers(order, c, p[0], p[1], p[2]);
    int axes[4], na = 0;
    for (int d = 0; d < 3; ++d)
      for (int k = 0; k < p[d]; ++k) axes[na++] = d;
    // all orderings of the axis list -> libcint component indices
    std::sort(axes, axes + na);
    int first = -1;
    do {
      int comp = 0;
      for (int k = 0; k < na; ++k) comp = comp * 3 + axes[k];
      if (first < 0) {
        first = comp;
        for (std::size_t x = 0; x < da; ++x)
          for (std::size_t y = 0; y < db; ++y)
            out[(static_cast<std::size_t>(c) * da + x) * db + y] = raw[static_cast<std::size_t>(comp) * da * db + x + da * y];
      } else {
        for (std::size_t i = 0; i < da * db; ++i)
          asym = std::max(asym, std::abs(raw[static_cast<std::size_t>(comp) * da * db + i] -
                                         raw[static_cast<std::size_t>(first) * da * db + i]));
      }
    } while (std::next_permutation(axes, axes + na));
  }
  if (perm_asym) *perm_asym = std::max(*perm_asym, mx > 0 ? asym / mx : asym);
  return out;
}

// whole multipole matrix [comp][mu][nu] of ours (kernel) or libcint
Vec assemble_mp(const Basis& b, const Origin& o, int order, bool libcint, double* asym) {
  const Angular ang = b.angular();
  const std::size_t n = b.nbf();
  const int nc = kernel::multipole_ncomp(order);
  Vec m(static_cast<std::size_t>(nc) * n * n);
  ref::CintEnv env({&b});
  kernel::Workspace ws;
  Vec blk;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView si = b.shell(i), sj = b.shell(j);
      const std::size_t di = bdim(si, ang), dj = bdim(sj, ang);
      if (libcint) {
        blk = cint_multipole(env, o, order, i, j, ang, asym);
      } else {
        blk.assign(static_cast<std::size_t>(nc) * di * dj, std::nan(""));
        kernel::multipole(si, sj, o.data(), order, ang, ws, blk.data());
      }
      for (int c = 0; c < nc; ++c)
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y)
            m[(static_cast<std::size_t>(c) * n + si.offset + x) * n + sj.offset + y] =
                blk[(static_cast<std::size_t>(c) * di + x) * dj + y];
    }
  return m;
}

double g_cint_perm_asym = 0.0;

void check_mp_vs_cint(const std::string& what, const Basis& b, const Origin& o, int order, bool high) {
  const Vec ours = assemble_mp(b, o, order, false, nullptr);
  const Vec r = assemble_mp(b, o, order, true, &g_cint_perm_asym);
  const std::string label = what + " multipole order " + std::to_string(order) + " " + ang_name(b.angular());
  double refmax = 0.0;
  for (double v : r) refmax = std::max(refmax, std::abs(v));
  if (high) {
    double worst = 0.0, scaled = 0.0;
    for (std::size_t i = 0; i < r.size(); ++i) {
      const double d = std::abs(ours[i] - r[i]);
      worst = std::max(worst, d / (1e-12 + 1e-10 * std::abs(r[i]) + kLibcintHighL * refmax));
      scaled = std::max(scaled, d / std::max(refmax, 1e-300));
    }
    g_cint[order == 3 ? 2 : 3].add(scaled, label);
    INFO(label << " (libcint-limited tolerance): |d|/max|ref| = " << scaled);
    CHECK(worst <= 1.0);
    return;
  }
  const CompareResult res = compare(ours, r);
  g_cint[order == 3 ? 0 : 1].add(max_ratio(ours, r), label);
  INFO(label << ": " << describe(res, ours, r) << "; max|ref|=" << refmax);
  CHECK(res.ok);
}

// ---- double-double reference: overlap, kinetic, multipoles up to order 4 (cartesian) ----------------
// 1-D: int x_A^i x_B^j x_O^e exp(-a x_A^2 - b x_B^2) dx
//   = exp(-mu X_AB^2) sqrt(pi/p) sum C(i,k) C(j,m) C(e,r) X_PA^(i-k) X_PB^(j-m) X_PO^(e-r) I_{k+m+r},
// I_n = (n-1)!!/(2p)^(n/2); kinetic by the ket-derivative form (exact in this arithmetic).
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

// D[(e*(la+1)+i)*(lbx+1)+j], e <= emax
std::vector<DD> dd_table_1d(int la, int lbx, int emax, double a, double b, double A, double B, double O) {
  const auto z = [](int n) { return static_cast<std::size_t>(n); };
  const DD p = dd_two_sum(a, b);
  const DD X = dd_two_sum(A, -B);
  const DD XPA = -(dd(b) * X) / p, XPB = (dd(a) * X) / p;
  const DD XPO = XPA + dd_two_sum(A, -O);
  const double pref = std::exp(-(a * b / (a + b)) * (A - B) * (A - B)) * std::sqrt(3.14159265358979323846 / (a + b));
  const int nmax = la + lbx + emax;
  std::vector<DD> I(z(nmax + 1));
  {
    const DD twop = p + p;
    DD pw = dd(1.0);
    double df = 1.0;
    for (int n = 0; n <= nmax; n += 2) {
      if (n > 0) {
        df *= (n - 1);
        pw = pw * twop;
      }
      I[z(n)] = dd(df) / pw;
    }
  }
  auto powdd = [](DD x, int e) {
    DD r = dd(1.0);
    for (int i = 0; i < e; ++i) r = r * x;
    return r;
  };
  std::vector<DD> D(z((emax + 1) * (la + 1) * (lbx + 1)));
  for (int e = 0; e <= emax; ++e)
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lbx; ++j) {
        DD acc;
        for (int k = 0; k <= i; ++k)
          for (int m = 0; m <= j; ++m)
            for (int r = 0; r <= e; ++r) {
              const int n = k + m + r;
              if (n % 2) continue;
              acc = acc + dd(binom(i, k) * binom(j, m) * binom(e, r)) * powdd(XPA, i - k) * powdd(XPB, j - m) *
                              powdd(XPO, e - r) * I[z(n)];
            }
        D[z((e * (la + 1) + i) * (lbx + 1) + j)] = acc * dd(pref);
      }
  return D;
}

// op 0 overlap, 1 kinetic, 2 multipole of order `order`; block [comp][a][b] in `ang`
// absmax (optional): max over the block of sum_prims |w v| (the natural scale when primitives cancel)
Vec dd_block(const ShellView& sa, const ShellView& sb, int op, int order, const Origin& o, Angular ang,
             kernel::Workspace& ws, double* absmax = nullptr) {
  const auto z = [](int n) { return static_cast<std::size_t>(n); };
  const int la = sa.l, lb = sb.l, lbx = lb + 2, emax = op == 2 ? order : 0;
  const int nca = ncart(la), ncb = ncart(lb), ncomp = op == 2 ? kernel::multipole_ncomp(order) : 1;
  const int da = sa.ncontr * nca, db = sb.ncontr * ncb;
  std::vector<DD> acc(z(ncomp * da * db));
  std::vector<double> absacc(acc.size(), 0.0);
  for (int ia = 0; ia < sa.nprim; ++ia)
    for (int ib = 0; ib < sb.nprim; ++ib) {
      const double a = sa.exps[ia], b = sb.exps[ib];
      std::vector<DD> T[3];
      for (int d = 0; d < 3; ++d)
        T[d] = dd_table_1d(la, lbx, emax, a, b, sa.center[d], sb.center[d], o[z(d)]);
      auto Dv = [&](int d, int e, int i, int j) { return T[d][z((e * (la + 1) + i) * (lbx + 1) + j)]; };
      auto Tk = [&](int d, int i, int j) {
        // (b(2j+1) and 2b^2 formed in double-double: the ket form cancels for tight kets)
        DD v = dd(b) * dd(2.0 * j + 1.0) * Dv(d, 0, i, j) - dd(2.0 * b) * dd(b) * Dv(d, 0, i, j + 2);
        if (j >= 2) v = v - dd(0.5 * j * (j - 1)) * Dv(d, 0, i, j - 2);
        return v;
      };
      for (int c = 0; c < ncomp; ++c) {
        int pe[3] = {0, 0, 0};
        if (op == 2) cart_powers(order, c, pe[0], pe[1], pe[2]);
        for (int ca = 0; ca < nca; ++ca)
          for (int cb = 0; cb < ncb; ++cb) {
            int x[3], y[3];
            cart_powers(la, ca, x[0], x[1], x[2]);
            cart_powers(lb, cb, y[0], y[1], y[2]);
            DD v;
            if (op == 1) {
              const DD s0 = Dv(0, 0, x[0], y[0]), s1 = Dv(1, 0, x[1], y[1]), s2 = Dv(2, 0, x[2], y[2]);
              v = Tk(0, x[0], y[0]) * s1 * s2 + s0 * Tk(1, x[1], y[1]) * s2 + s0 * s1 * Tk(2, x[2], y[2]);
            } else {
              v = dd(1.0);
              for (int d = 0; d < 3; ++d) v = v * Dv(d, pe[d], x[d], y[d]);
            }
            for (int ka = 0; ka < sa.ncontr; ++ka)
              for (int kb = 0; kb < sb.ncontr; ++kb) {
                const double w = sa.coefs[ka * sa.nprim + ia] * sb.coefs[kb * sb.nprim + ib];
                const std::size_t idx = z((c * da + ka * nca + ca) * db + kb * ncb + cb);
                acc[idx] = acc[idx] + dd(w) * v;
                absacc[idx] += std::abs(w * v.hi);
              }
          }
      }
    }
  Vec cart(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) cart[i] = acc[i].hi + acc[i].lo;
  if (absmax) *absmax = *std::max_element(absacc.begin(), absacc.end());
  if (ang == Angular::Cartesian) return cart;
  Vec sph(static_cast<std::size_t>(ncomp) * bdim(sa, ang) * bdim(sb, ang));
  kernel::cart_to_sph_2(ncomp, sa, sb, cart.data(), sph.data(), ws);
  return sph;
}

Vec ours_block(const ShellView& sa, const ShellView& sb, int op, int order, const Origin& o, Angular ang,
               kernel::Workspace& ws) {
  const int ncomp = op == 2 ? kernel::multipole_ncomp(order) : 1;
  Vec v(static_cast<std::size_t>(ncomp) * bdim(sa, ang) * bdim(sb, ang), std::nan(""));
  if (op == 0) kernel::overlap(sa, sb, ang, ws, v.data());
  if (op == 1) kernel::kinetic(sa, sb, ang, ws, v.data());
  if (op == 2) kernel::multipole(sa, sb, o.data(), order, ang, ws, v.data());
  return v;
}

}  // namespace

TEST_CASE("multipole orders 3 and 4 vs libcint int1e_rrr / int1e_rrrr: molecules") {
  const BasisSet svp = load("def2-svp"), tz = load("cc-pvtz");
  const Origin o = {0.27, -0.61, 0.95};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis w1 = make_basis(water(), svp, ang);
    const Basis w2 = make_basis(water(), tz, ang);
    for (int order : {3, 4}) {
      check_mp_vs_cint("water/def2-svp", w1, o, order, false);
      check_mp_vs_cint("water/cc-pvtz", w2, o, order, false);
    }
  }
}

TEST_CASE("multipole orders 3 and 4 vs libcint: random pairs la, lb <= 8, general contractions") {
  std::mt19937_64 rng(2025);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 8; ++la)
      for (int lb = 0; lb <= 8; ++lb) {
        if ((la + lb) % 2 == (ang == Angular::Spherical ? 1 : 0) && la + lb > 4) continue;  // halve the work
        std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
        if ((la + lb) % 5 == 0) shells[1].center = shells[0].center;
        const Basis b(shells, ang);
        const Origin o = {ux(rng), ux(rng), ux(rng)};
        const std::string what = "random pair la=" + std::to_string(la) + " lb=" + std::to_string(lb);
        for (int order : {3, 4}) check_mp_vs_cint(what, b, o, order, la + lb + order > kStrictMpL);
      }
}

TEST_CASE("one-electron vs double-double: overlap, kinetic, multipoles 1..4; l <= 8, both angular types") {
  std::mt19937_64 rng(1618);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 8; ++la)
    for (int lb = 0; lb <= 8; ++lb, ++cls) {
      const Angular ang = cls % 2 ? Angular::Cartesian : Angular::Spherical;
      std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      if (cls % 7 == 3) shells[1].center = shells[0].center;
      const Basis b(shells, ang);
      const Origin o = {ux(rng), ux(rng), ux(rng)};
      const ShellView sa = b.shell(0), sb = b.shell(1);
      for (int op = 0; op < 6; ++op) {
        if (op >= 2 && la + lb > 12 && op != 2 + (cls % 4)) continue;  // multipoles: one order per high class
        const int kop = op < 2 ? op : 2, order = op < 2 ? 0 : op - 1;
        const Vec exact = dd_block(sa, sb, kop, order, o, ang, ws);
        const Vec ours = ours_block(sa, sb, kop, order, o, ang, ws);
        const CompareResult res = compare(ours, exact);
        const std::string label = "la=" + std::to_string(la) + " lb=" + std::to_string(lb) + " op=" + std::to_string(op) +
                                  " " + ang_name(ang);
        g_dd[op].add(max_ratio(ours, exact), label);
        INFO(label << ": " << describe(res, ours, exact));
        CHECK(res.ok);
      }
    }
}

TEST_CASE("one-electron vs double-double: wide exponent range (1e-2 .. 1e6) and separations up to 6 bohr") {
  std::mt19937_64 rng(2718);
  bite::testing::uniform_real_distribution<double> ule(std::log(1e-2), std::log(1e6)), ux(-3.0, 3.0), uc(0.3, 1.0);
  kernel::Workspace ws;
  int rep = 0;
  for (int la = 0; la <= 6; la += 2)
    for (int lb = 0; lb <= 7; lb += 1)
      for (int k = 0; k < 2; ++k, ++rep) {
        std::vector<Shell> shells;
        for (int s = 0; s < 2; ++s) {
          Shell sh;
          sh.l = s == 0 ? la : lb;
          sh.ncontr = 1 + (s + k) % 2;
          for (int p = 0; p < 3; ++p) sh.exponents.push_back(std::exp(ule(rng)));
          for (int c = 0; c < 3 * sh.ncontr; ++c) sh.coefficients.push_back(uc(rng) * ((c % 2) ? -1.0 : 1.0));
          sh.center = {ux(rng), ux(rng), ux(rng)};
          shells.push_back(sh);
        }
        const Angular ang = rep % 2 ? Angular::Cartesian : Angular::Spherical;
        const Basis b(shells, ang, Normalization::Raw);
        const Origin o = {ux(rng), ux(rng), ux(rng)};
        for (int op = 0; op < 4; ++op) {
          const int kop = op < 2 ? op : 2, order = op < 2 ? 0 : op;  // overlap, kinetic, M2, M3
          double mx = 0.0, worst = 0.0;  // mx: natural scale (raw primitives with alternating signs cancel)
          const Vec exact = dd_block(b.shell(0), b.shell(1), kop, order, o, ang, ws, &mx);
          const Vec ours = ours_block(b.shell(0), b.shell(1), kop, order, o, ang, ws);
          for (std::size_t i = 0; i < exact.size(); ++i)
            worst = std::max(worst, std::abs(ours[i] - exact[i]) / (1e-12 * mx + 1e-10 * std::abs(exact[i]) + 1e-300));
          INFO("wide la=" << la << " lb=" << lb << " op=" << op << " " << ang_name(ang) << ": scale=" << mx
                          << " worst |d|/(1e-12 scale + 1e-10|ref|) = " << worst);
          CHECK(worst <= 1.0);
        }
      }
}

TEST_CASE("spherical multipoles equal cart_to_sph_2 of the cartesian block, bit for bit") {
  std::mt19937_64 rng(97);
  bite::testing::uniform_real_distribution<double> ux(-1.5, 1.5);
  kernel::Workspace ws;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= 5; ++lb) {
      const Basis bs = random_basis(rng, {{la, 2, 1 + (la + lb) % 2}, {lb, 3, 1 + la % 2}}, Angular::Spherical);
      const ShellView s0 = bs.shell(0), s1 = bs.shell(1);
      const Origin o = {ux(rng), ux(rng), ux(rng)};
      for (int order = 0; order <= 4; ++order) {
        const int nc = kernel::multipole_ncomp(order);
        Vec cart(static_cast<std::size_t>(nc) * static_cast<std::size_t>(kernel::cart_block_dim(s0)) *
                 static_cast<std::size_t>(kernel::cart_block_dim(s1)));
        Vec sph(static_cast<std::size_t>(nc) * bdim(s0, Angular::Spherical) * bdim(s1, Angular::Spherical)), sph2(sph.size());
        kernel::multipole(s0, s1, o.data(), order, Angular::Cartesian, ws, cart.data());
        kernel::multipole(s0, s1, o.data(), order, Angular::Spherical, ws, sph.data());
        kernel::cart_to_sph_2(nc, s0, s1, cart.data(), sph2.data(), ws);
        CAPTURE(la);
        CAPTURE(lb);
        CAPTURE(order);
        if (order == 0) {  // order 0 is the overlap kernel (folded l <= 1 factors): agreement to rounding
          double worst = 0.0;
          for (std::size_t i = 0; i < sph.size(); ++i) worst = std::max(worst, std::abs(sph[i] - sph2[i]));
          CHECK(worst <= 1e-14);
        } else {
          CHECK(sph == sph2);
        }
      }
    }
}

TEST_CASE("kinetic energy is symmetric under exchange of the shells") {
  std::mt19937_64 rng(555);
  kernel::Workspace ws;
  double worst = 0.0;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 8; ++la)
      for (int lb = 0; lb <= la; ++lb) {
        const Basis b = random_basis(rng, {{la, 3, 2}, {lb, 2, 1}}, ang);
        const ShellView s0 = b.shell(0), s1 = b.shell(1);
        const std::size_t d0 = bdim(s0, ang), d1 = bdim(s1, ang);
        Vec t01(d0 * d1), t10(d0 * d1);
        kernel::kinetic(s0, s1, ang, ws, t01.data());
        kernel::kinetic(s1, s0, ang, ws, t10.data());
        double mx = 0.0;
        for (double v : t01) mx = std::max(mx, std::abs(v));
        for (std::size_t x = 0; x < d0; ++x)
          for (std::size_t y = 0; y < d1; ++y)
            worst = std::max(worst, std::abs(t01[x * d1 + y] - t10[y * d0 + x]) /
                                        (1e-13 + 1e-14 * mx + 1e-12 * std::abs(t01[x * d1 + y])));
      }
  INFO("kinetic asymmetry in units of (1e-13 + 1e-14 max|T| + 1e-12 |T|): " << worst);
  CHECK(worst <= 1.0);
  std::printf("[one-electron fast] kinetic asymmetry in units of (1e-13 + 1e-14 max|T| + 1e-12 |T|) = %.3e\n", worst);
}

TEST_CASE("one-electron fast: report") {
  const char* dn[6] = {"overlap", "kinetic", "dipole", "second moment", "order 3", "order 4"};
  for (int k = 0; k < 6; ++k)
    std::printf("[one-electron fast] vs double-double %-14s max |d|/tol = %.3e at %s\n", dn[k], g_dd[k].r,
                g_dd[k].where.c_str());
  std::printf("[one-electron fast] vs libcint int1e_rrr  (strict) max |d|/tol = %.3e at %s\n", g_cint[0].r,
              g_cint[0].where.c_str());
  std::printf("[one-electron fast] vs libcint int1e_rrrr (strict) max |d|/tol = %.3e at %s\n", g_cint[1].r,
              g_cint[1].where.c_str());
  std::printf("[one-electron fast] vs libcint la+lb+order > %d: order 3 |d|/max|ref| = %.3e, order 4 = %.3e\n", kStrictMpL,
              g_cint[2].r, g_cint[3].r);
  std::printf("[one-electron fast] libcint permutation asymmetry of r_i r_j (r_k r_l) components: %.3e\n",
              g_cint_perm_asym);
  std::fflush(stdout);
  CHECK(true);
}
