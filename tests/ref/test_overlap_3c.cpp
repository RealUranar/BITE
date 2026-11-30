// Three-centre overlap int a b c: vs libcint (int3c1e), vs an independent double-double reference,
// and permutational symmetry.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp).
//
// libcint's int3c1e is NOT a reliable reference beyond small total angular momentum (independent
// check with exact rational arithmetic: docs/libcint_accuracy_notes.md). Its error grows smoothly with
// L = la + lb + lc (roughly x10 per unit of L at generic geometry) and with the spread of exponents /
// distances (its recurrence builds moments about one centre and shifts them to the others); there is
// no cliff at any particular L. Separately, a hard-coded EXPCUTOFF = 60 in cint3c1e.c (the user
// cutoff in env is ignored) drops primitive triples with exponent sum (ab r_ab^2 + ac r_ac^2 +
// bc r_bc^2)/(a+b+c) > 60, which makes negligible blocks (max |value| < ~1e-25) relatively wrong, up to
// O(1) of their own maximum. Against the double-double reference below libcint therefore exceeds the
// criterion for some random classes from L = 8 on, while our kernel agrees with the double-double
// reference to ~1e-13 relative everywhere (the report test case prints both numbers).
// Molecular basis sets (water def2-SVP and cc-pVTZ with def2-universal-jkfit, L <= 10) agree with
// libcint to the strict criterion. Therefore:
//   * L <= kStrictL: strict comparison with libcint AND with the double-double reference;
//   * L >  kStrictL: strict comparison with the double-double reference (the oracle); the libcint
//     deviation (relative to the block maximum) is only recorded and reported.
//   * whole molecular tensors: strict comparison with libcint.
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

struct Stats {
  double cint_abs = 0.0, cint_rel_of_tol = 0.0;  // ours vs libcint, strict regime
  std::string cint_where;
  double dd_rel_of_tol = 0.0;  // ours vs double-double, units of the strict tolerance
  std::string dd_where;
  double cint_vs_dd_by_L[41] = {};  // libcint vs double-double: max |d|/max(max|ref|, 1e-8) per total L
  double cint_tol_by_L[41] = {};    // libcint vs double-double: max |d|/(1e-12 + 1e-10|ref|) per L
};
Stats g;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

double max_ratio(const Vec& x, const Vec& ref) {
  double r = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) r = std::max(r, std::abs(x[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i])));
  return r;
}

// ---- double-double reference (cartesian) ----------------------------------------------------------
// Independent of the MD route: the product of the three Gaussians is one Gaussian at
// G = (aA + bB + cC)/s, s = a + b + c, with prefactor K = exp(-(ab X_AB^2 + ac X_AC^2 + bc X_BC^2)/s),
// and the polynomial is expanded binomially about G:
//   int x_A^i x_B^j x_C^k e^{...} dx = K sqrt(pi/s) sum_{r,q,u} C(i,r) C(j,q) C(k,u)
//                                       X_GA^(i-r) X_GB^(j-q) X_GC^(k-u) I_{r+q+u},
//   I_n = (n-1)!!/(2s)^(n/2) (n even), 0 (n odd),
// evaluated as nested partial sums (J over u, then K over q, then T over r). The polynomial (where
// all cancellation happens) and the contraction are evaluated in double-double arithmetic; the
// positive prefactor K sqrt(pi/s) in double.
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

// T[(i*(lb+1) + j)*(lc+1) + k]
std::vector<DD> dd_table_1d(int la, int lb, int lc, double a, double b, double c, double A, double B, double C) {
  const DD s = dd_two_sum(a, b) + dd(c);
  const DD G = (dd(a) * dd(A) + dd(b) * dd(B) + dd(c) * dd(C)) / s;
  const DD XG[3] = {G - dd(A), G - dd(B), G - dd(C)};
  const double sd = a + b + c;
  const double K = std::exp(-(a * b * (A - B) * (A - B) + a * c * (A - C) * (A - C) + b * c * (B - C) * (B - C)) / sd);
  const double pref = K * std::sqrt(3.14159265358979323846 / sd);
  const int nmax = la + lb + lc;
  const auto z = [](int n) { return static_cast<std::size_t>(n); };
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
  std::vector<DD> pw[3];  // powers of X_GA, X_GB, X_GC
  for (int d = 0; d < 3; ++d) {
    pw[d].resize(z(lmax + 1));
    pw[d][0] = dd(1.0);
    for (int e = 1; e <= lmax; ++e) pw[d][z(e)] = pw[d][z(e - 1)] * XG[d];
  }
  // J[k][n] = sum_u C(k,u) X_GC^(k-u) I_{n+u},  n <= la+lb
  const int nab = la + lb;
  std::vector<DD> J(z((lc + 1) * (nab + 1)));
  for (int k = 0; k <= lc; ++k)
    for (int n = 0; n <= nab; ++n) {
      DD acc;
      for (int u = 0; u <= k; ++u)
        if ((n + u) % 2 == 0) acc = acc + dd(binom(k, u)) * pw[2][z(k - u)] * I[z(n + u)];
      J[z(k * (nab + 1) + n)] = acc;
    }
  // Kq[j][k][r] = sum_q C(j,q) X_GB^(j-q) J[k][r+q],  r <= la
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

// Contracted block [a][b][c] in the output representation `ang` (spherical: the double-double
// cartesian block rounded to double, then kernel::cart_to_sph_3).
Vec dd_block(const ShellView& sa, const ShellView& sb, const ShellView& sc, Angular ang, kernel::Workspace& ws) {
  const int la = sa.l, lb = sb.l, lc = sc.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
  const int da = sa.ncontr * na, db = sb.ncontr * nb, dc = sc.ncontr * nc;
  std::vector<DD> acc(static_cast<std::size_t>(da * db * dc));
  std::vector<int> pa(static_cast<std::size_t>(3 * na)), pb(static_cast<std::size_t>(3 * nb)),
      pc(static_cast<std::size_t>(3 * nc));
  for (int c = 0; c < na; ++c) cart_powers(la, c, pa[3 * c], pa[3 * c + 1], pa[3 * c + 2]);
  for (int c = 0; c < nb; ++c) cart_powers(lb, c, pb[3 * c], pb[3 * c + 1], pb[3 * c + 2]);
  for (int c = 0; c < nc; ++c) cart_powers(lc, c, pc[3 * c], pc[3 * c + 1], pc[3 * c + 2]);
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
                v = v * T[d][static_cast<std::size_t>((pa[3 * ca + d] * (lb + 1) + pb[3 * cb + d]) * (lc + 1) +
                                                      pc[3 * cc + d])];
              for (int ka = 0; ka < sa.ncontr; ++ka)
                for (int kb = 0; kb < sb.ncontr; ++kb)
                  for (int kc = 0; kc < sc.ncontr; ++kc) {
                    const double w = sa.coefs[ka * sa.nprim + ia] * sb.coefs[kb * sb.nprim + ib] *
                                     sc.coefs[kc * sc.nprim + ic];
                    DD& t = acc[static_cast<std::size_t>(((ka * na + ca) * db + kb * nb + cb) * dc + kc * nc + cc)];
                    t = t + dd(w) * v;
                  }
            }
      }
  Vec cart(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) cart[i] = acc[i].hi + acc[i].lo;
  if (ang == Angular::Cartesian) return cart;
  Vec sph(static_cast<std::size_t>(kernel::block_dim(sa, ang) * kernel::block_dim(sb, ang) * kernel::block_dim(sc, ang)));
  kernel::cart_to_sph_3(1, sa, sb, sc, cart.data(), sph.data(), ws);
  return sph;
}

// One shell triple: ours vs the double-double reference (always, strict) and vs libcint (strict for
// L <= kStrictL, recorded otherwise).
void check_triple(const std::string& label, const ShellView& sa, const ShellView& sb, const ShellView& sc,
                  Angular ang, const Vec& cint, kernel::Workspace& ws) {
  Vec ours(cint.size());
  kernel::overlap_3c(sa, sb, sc, ang, ws, ours.data());
  const Vec exact = dd_block(sa, sb, sc, ang, ws);
  const int L = sa.l + sb.l + sc.l;
  {
    const CompareResult res = compare(ours, exact);
    const double r = max_ratio(ours, exact);
    if (r > g.dd_rel_of_tol) {
      g.dd_rel_of_tol = r;
      g.dd_where = label;
    }
    INFO(label << " vs double-double: " << describe(res, ours, exact));
    CHECK(res.ok);
  }
  double mx = 0.0, dc = 0.0;
  for (double v : exact) mx = std::max(mx, std::abs(v));
  for (std::size_t i = 0; i < exact.size(); ++i) dc = std::max(dc, std::abs(cint[i] - exact[i]) / std::max(mx, 1e-8));
  g.cint_vs_dd_by_L[L] = std::max(g.cint_vs_dd_by_L[L], dc);
  g.cint_tol_by_L[L] = std::max(g.cint_tol_by_L[L], max_ratio(cint, exact));
  if (L > kStrictL) return;
  // libcint itself outside the tolerance of the exact block (recorded above): its deviation from ours says
  // nothing, ours was checked against the exact block
  if (!compare(cint, exact).ok) return;
  const CompareResult res = compare(ours, cint);
  const double r = max_ratio(ours, cint);
  if (r > g.cint_rel_of_tol) {
    g.cint_rel_of_tol = r;
    g.cint_where = label;
  }
  g.cint_abs = std::max(g.cint_abs, res.max_abs);
  INFO(label << " vs libcint: " << describe(res, ours, cint));
  CHECK(res.ok);
}

Vec assemble(const Basis& orb, const Basis& aux) {
  kernel::Workspace ws;
  const std::size_t n = orb.nbf(), naux = aux.nbf();
  const Angular ang = orb.angular();
  Vec t(n * n * naux);
  Vec blk;
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j < orb.nshell(); ++j)
      for (std::size_t k = 0; k < aux.nshell(); ++k) {
        const ShellView si = orb.shell(i), sj = orb.shell(j), sk = aux.shell(k);
        const std::size_t di = static_cast<std::size_t>(kernel::block_dim(si, ang));
        const std::size_t dj = static_cast<std::size_t>(kernel::block_dim(sj, ang));
        const std::size_t dk = static_cast<std::size_t>(kernel::block_dim(sk, ang));
        blk.assign(di * dj * dk, std::nan(""));
        kernel::overlap_3c(si, sj, sk, ang, ws, blk.data());
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y)
            for (std::size_t z = 0; z < dk; ++z)
              t[((si.offset + x) * n + sj.offset + y) * naux + sk.offset + z] = blk[(x * dj + y) * dk + z];
      }
  return t;
}

void molecule_full(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& orbset,
                   const BasisSet& auxset, Angular ang) {
  const Basis orb = make_basis(atoms, orbset, ang);
  const Basis aux = make_basis(atoms, auxset, ang);
  const std::string label = "<abc> " + name + "/" + orbset.name() + "/" + auxset.name() + " " + ang_name(ang);
  const Vec ours = assemble(orb, aux), r = ref::overlap_3c(orb, aux);
  const CompareResult res = compare(ours, r);
  const double rr = max_ratio(ours, r);
  if (rr > g.cint_rel_of_tol) {
    g.cint_rel_of_tol = rr;
    g.cint_where = label;
  }
  g.cint_abs = std::max(g.cint_abs, res.max_abs);
  INFO(label << ": " << describe(res, ours, r));
  CHECK(res.ok);
}

void sample(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& orbset, const BasisSet& auxset,
            Angular ang, int nsample, int nhigh, std::uint64_t seed) {
  const Basis orb = make_basis(atoms, orbset, ang);
  const Basis aux = make_basis(atoms, auxset, ang);
  ref::CintEnv env({&orb, &aux});
  kernel::Workspace ws;
  std::mt19937_64 rng(seed);
  std::vector<std::size_t> top_orb, top_aux;
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    if (orb.shell(i).l == orb.max_l()) top_orb.push_back(i);
  for (std::size_t i = 0; i < aux.nshell(); ++i)
    if (aux.shell(i).l == aux.max_l()) top_aux.push_back(i);
  bite::testing::uniform_int_distribution<std::size_t> uo(0, orb.nshell() - 1), ua(0, aux.nshell() - 1);
  bite::testing::uniform_int_distribution<std::size_t> uto(0, top_orb.size() - 1), uta(0, top_aux.size() - 1);
  for (int s = 0; s < nsample + nhigh; ++s) {
    const bool top = s < nhigh;
    const std::size_t i = top ? top_orb[uto(rng)] : uo(rng);
    const std::size_t j = top ? top_orb[uto(rng)] : uo(rng);
    const std::size_t k = top ? top_aux[uta(rng)] : ua(rng);
    const ShellView si = orb.shell(i), sj = orb.shell(j), sk = aux.shell(k);
    const std::string label = "<abc> " + name + " sample (" + std::to_string(i) + "," + std::to_string(j) + "," +
                              std::to_string(k) + ") l=(" + std::to_string(si.l) + "," + std::to_string(sj.l) + "," +
                              std::to_string(sk.l) + ") " + ang_name(ang);
    check_triple(label, si, sj, sk, ang, env.block(ref::RefOp::Overlap3c, {{0, i}, {0, j}, {1, k}}), ws);
  }
}

}  // namespace

TEST_CASE("overlap_3c vs libcint: water / def2-SVP / def2-universal-jkfit (full tensor)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  molecule_full("water", water(), svp, jk, Angular::Spherical);
  molecule_full("water", water(), svp, jk, Angular::Cartesian);
}

TEST_CASE("overlap_3c vs libcint: water / cc-pVTZ / def2-universal-jkfit (full tensor)") {
  const BasisSet tz = load("cc-pvtz"), jk = load("def2-universal-jkfit");
  molecule_full("water", water(), tz, jk, Angular::Spherical);
  molecule_full("water", water(), tz, jk, Angular::Cartesian);
}

TEST_CASE("overlap_3c vs libcint/double-double: sampled triples, benzene def2-TZVP/jkfit, water cc-pV6Z/rifit") {
  const BasisSet tzvp = load("def2-tzvp"), jk = load("def2-universal-jkfit");
  const BasisSet v6z = load("cc-pv6z"), rifit = load("cc-pv6z-rifit");
  sample("benzene/def2-tzvp/jkfit", benzene(), tzvp, jk, Angular::Spherical, 150, 10, 21);
  sample("benzene/def2-tzvp/jkfit", benzene(), tzvp, jk, Angular::Cartesian, 50, 5, 22);
  sample("water/cc-pv6z/rifit", water(), v6z, rifit, Angular::Spherical, 150, 20, 23);
  sample("water/cc-pv6z/rifit", water(), v6z, rifit, Angular::Cartesian, 50, 5, 24);
}

TEST_CASE("overlap_3c vs libcint/double-double: random triples la, lb <= 6, lc <= 8 (all classes)") {
  std::mt19937_64 rng(5151);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 6; ++la)
    for (int lb = 0; lb <= 6; ++lb)
      for (int lc = 0; lc <= 8; ++lc, ++cls) {
        const Angular ang = (cls % 2 == 0) ? Angular::Spherical : Angular::Cartesian;
        std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                     random_shell(rng, {lb, unp(rng), unc(rng)}),
                                     random_shell(rng, {lc, unp(rng), unc(rng)})};
        switch (cls % 7) {  // coincident centres in all combinations
          case 1: shells[1].center = shells[0].center; break;
          case 2: shells[2].center = shells[0].center; break;
          case 3: shells[2].center = shells[1].center; break;
          case 4: shells[1].center = shells[2].center = shells[0].center; break;
          default: break;
        }
        const Basis b(shells, ang);
        ref::CintEnv env({&b});
        const std::string label = "<abc> random l=(" + std::to_string(la) + "," + std::to_string(lb) + "," +
                                  std::to_string(lc) + ") " + ang_name(ang);
        check_triple(label, b.shell(0), b.shell(1), b.shell(2), ang,
                     env.block(ref::RefOp::Overlap3c, {{0, 0}, {0, 1}, {0, 2}}), ws);
      }
}

// a and b (or all three) the same shell
TEST_CASE("overlap_3c: repeated shells vs libcint/double-double") {
  std::mt19937_64 rng(31);
  kernel::Workspace ws;
  for (int l = 0; l <= 6; ++l) {
    const Angular ang = (l % 2) ? Angular::Cartesian : Angular::Spherical;
    const Basis b = random_basis(rng, {{l, 3, 2}, {(2 * l + 1) % 9, 2, 2}}, ang);
    const ShellView s = b.shell(0), c = b.shell(1);
    ref::CintEnv env({&b});
    check_triple("<aac> l=" + std::to_string(l), s, s, c, ang, env.block(ref::RefOp::Overlap3c, {{0, 0}, {0, 0}, {0, 1}}),
                 ws);
    check_triple("<aaa> l=" + std::to_string(l), s, s, s, ang, env.block(ref::RefOp::Overlap3c, {{0, 0}, {0, 0}, {0, 0}}),
                 ws);
  }
}

// <abc> is symmetric under all 6 permutations of (a, b, c): checked on a small random basis with
// every combination of shells (including repeated shells), both angular types.
TEST_CASE("overlap_3c: full permutational symmetry") {
  std::mt19937_64 rng(77);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 2, 1}, {1, 3, 2}, {2, 2, 1}, {3, 1, 2}, {5, 2, 1}}, ang);
    const std::size_t ns = b.nshell();
    double worst = 0.0;
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j < ns; ++j)
        for (std::size_t k = 0; k < ns; ++k) {
          const ShellView s[3] = {b.shell(i), b.shell(j), b.shell(k)};
          const std::size_t d[3] = {static_cast<std::size_t>(kernel::block_dim(s[0], ang)),
                                    static_cast<std::size_t>(kernel::block_dim(s[1], ang)),
                                    static_cast<std::size_t>(kernel::block_dim(s[2], ang))};
          Vec base(d[0] * d[1] * d[2]), pv(base.size());
          kernel::overlap_3c(s[0], s[1], s[2], ang, ws, base.data());
          constexpr int perms[5][3] = {{0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
          for (const auto& p : perms) {
            kernel::overlap_3c(s[p[0]], s[p[1]], s[p[2]], ang, ws, pv.data());
            // element (x0, x1, x2) of the base block sits at (x_{p0}, x_{p1}, x_{p2}) in the permuted block
            for (std::size_t x0 = 0; x0 < d[0]; ++x0)
              for (std::size_t x1 = 0; x1 < d[1]; ++x1)
                for (std::size_t x2 = 0; x2 < d[2]; ++x2) {
                  const std::size_t x[3] = {x0, x1, x2};
                  const std::size_t pi = (x[p[0]] * d[p[1]] + x[p[1]]) * d[p[2]] + x[p[2]];
                  const double v = base[(x0 * d[1] + x1) * d[2] + x2];
                  worst = std::max(worst, std::abs(v - pv[pi]) / (1e-14 + 1e-12 * std::abs(v)));
                }
          }
        }
    INFO(ang_name(ang) << ": permutation asymmetry in units of (1e-14 + 1e-12 |x|) = " << worst);
    CHECK(worst <= 1.0);
  }
}

TEST_CASE("overlap_3c: report worst deviations") {
  std::printf("[overlap_3c] vs libcint (L <= %d and molecular tensors): max_abs=%.3e max |d|/tol=%.3e at %s\n", kStrictL,
              g.cint_abs, g.cint_rel_of_tol, g.cint_where.c_str());
  std::printf("[overlap_3c] vs double-double (all): max |d|/tol=%.3e at %s\n", g.dd_rel_of_tol, g.dd_where.c_str());
  for (int L = 0; L <= 30; ++L)
    if (g.cint_vs_dd_by_L[L] > 0.0)
      std::printf("[overlap_3c] libcint vs double-double L=%2d: max |d|/max|ref| = %.3e, max |d|/tol = %.3e\n", L,
                  g.cint_vs_dd_by_L[L], g.cint_tol_by_L[L]);
  std::fflush(stdout);
  CHECK(true);
}
