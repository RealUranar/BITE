// One-electron kernels (overlap, kinetic, nuclear, dipole, second moment) vs libcint.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp).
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
#include "oracle/kernels.hpp"
#include "oracle_arbiter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using Origin = std::array<double, 3>;

enum class Op { Overlap, Kinetic, Nuclear, Dipole, SecondMoment };
constexpr const char* kOpName[] = {"overlap", "kinetic", "nuclear", "dipole", "second_moment"};

// worst observed deviations per operator (printed by the last test case)
struct Worst {
  double abs = 0.0, rel_of_tol = 0.0;
};
Worst g_worst[5];

int op_ncomp(Op op) { return op == Op::Dipole ? 3 : op == Op::SecondMoment ? 6 : 1; }

// Whole tensor [comp][mu][nu] assembled from shell blocks.
// from_oracle: the same tensor from the frozen prototype kernels (arbiter, oracle_arbiter.hpp)
Vec assemble(const Basis& b, Op op, std::span<const PointCharge> q, const Origin& o, bool from_oracle = false) {
  kernel::Workspace ws;
  oracle::Workspace ows;
  const std::size_t n = b.nbf();
  const int nc = op_ncomp(op);
  Vec m(static_cast<std::size_t>(nc) * n * n);
  Vec blk;
  const Angular ang = b.angular();
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView si = b.shell(i), sj = b.shell(j);
      const std::size_t di = static_cast<std::size_t>(kernel::block_dim(si, ang));
      const std::size_t dj = static_cast<std::size_t>(kernel::block_dim(sj, ang));
      blk.assign(static_cast<std::size_t>(nc) * di * dj, std::nan(""));
      if (from_oracle) switch (op) {
        case Op::Overlap: oracle::overlap(si, sj, ang, ows, blk.data()); break;
        case Op::Kinetic: oracle::kinetic(si, sj, ang, ows, blk.data()); break;
        case Op::Nuclear: oracle::nuclear(si, sj, q, ang, ows, blk.data()); break;
        case Op::Dipole: oracle::multipole(si, sj, o.data(), 1, ang, ows, blk.data()); break;
        case Op::SecondMoment: oracle::multipole(si, sj, o.data(), 2, ang, ows, blk.data()); break;
      }
      else switch (op) {
        case Op::Overlap: kernel::overlap(si, sj, ang, ws, blk.data()); break;
        case Op::Kinetic: kernel::kinetic(si, sj, ang, ws, blk.data()); break;
        case Op::Nuclear: kernel::nuclear(si, sj, q, ang, ws, blk.data()); break;
        case Op::Dipole: kernel::multipole(si, sj, o.data(), 1, ang, ws, blk.data()); break;
        case Op::SecondMoment: kernel::multipole(si, sj, o.data(), 2, ang, ws, blk.data()); break;
      }
      for (int c = 0; c < nc; ++c)
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y)
            m[(static_cast<std::size_t>(c) * n + si.offset + x) * n + sj.offset + y] =
                blk[(static_cast<std::size_t>(c) * di + x) * dj + y];
    }
  return m;
}

Vec reference(const Basis& b, Op op, std::span<const PointCharge> q, const Origin& o) {
  switch (op) {
    case Op::Overlap: return ref::overlap(b);
    case Op::Kinetic: return ref::kinetic(b);
    case Op::Nuclear: return ref::nuclear(b, q);
    case Op::Dipole: return ref::dipole(b, o);
    case Op::SecondMoment: {
      // libcint: xx xy xz yx yy yz zx zy zz -> ours: xx xy xz yy yz zz
      const Vec r9 = ref::second_moment(b, o);
      const std::size_t nn = b.nbf() * b.nbf();
      constexpr int map[6] = {0, 1, 2, 4, 5, 8};
      Vec r6(6 * nn);
      for (int c = 0; c < 6; ++c)
        std::copy_n(r9.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(map[c]) * nn), nn,
                    r6.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c) * nn));
      // the symmetric partners must agree in the reference itself
      constexpr int sym[3][2] = {{1, 3}, {2, 6}, {5, 7}};
      for (const auto& s : sym)
        for (std::size_t i = 0; i < nn; ++i)
          REQUIRE(std::abs(r9[static_cast<std::size_t>(s[0]) * nn + i] - r9[static_cast<std::size_t>(s[1]) * nn + i]) <=
                  1e-12 + 1e-12 * std::abs(r9[static_cast<std::size_t>(s[0]) * nn + i]));
      return r6;
    }
  }
  return {};
}

// libcint's kinetic matrix is not exactly symmetric: for some high-l spherical pairs T(a,b) and
// T(b,a)^T differ by up to ~1e-11 (elements that are small through cancellation), while ours is
// symmetric to round-off. For kinetic we therefore accept the closer of the two libcint
// orientations as the reference element and separately require our matrix to be symmetric.
double g_libcint_kinetic_asym = 0.0;

// libcint itself loses digits for high angular momentum (checked against 70-digit Decimal
// recomputations and against the double-double reference below: e.g. la = lb = 7 overlap
// libcint error 1e-10, ours 2e-15; dipole la=7,lb=6 libcint 1.6e-8, ours 2e-15; nuclear la = lb = 7
// libcint 1.8e-9, ours 6e-15). For la + lb > kStrictL the comparison with libcint therefore
// uses the libcint-limited tolerance  1e-12 + 1e-10|ref| + kLibcintHighL * max|ref|;
// our accuracy there is established by the double-double test case.
constexpr int kStrictL = 8;
constexpr double kLibcintHighL = 1e-6;
Worst g_worst_high[5];  // la + lb > kStrictL, in units of max|ref|

void check_op(const std::string& what, const Basis& b, Op op, std::span<const PointCharge> q = {},
              const Origin& o = {0, 0, 0}, bool high_l = false) {
  const Vec ours = assemble(b, op, q, o);
  Vec r = reference(b, op, q, o);
  REQUIRE(r.size() == ours.size());
  const std::string label = what + " " + kOpName[static_cast<int>(op)] +
                            (b.angular() == Angular::Spherical ? " sph" : " cart");
  double refmax = 0.0;
  for (double v : r) refmax = std::max(refmax, std::abs(v));
  if (op == Op::Kinetic) {
    const std::size_t n = b.nbf();
    double asym_ours = 0.0;
    const Vec r0 = r;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        const double x = ours[i * n + j];
        asym_ours = std::max(asym_ours, std::abs(x - ours[j * n + i]) /
                                            (1e-13 + 1e-14 * refmax + 1e-12 * std::abs(x)));
        g_libcint_kinetic_asym = std::max(g_libcint_kinetic_asym, std::abs(r0[i * n + j] - r0[j * n + i]));
        if (std::abs(x - r0[j * n + i]) < std::abs(x - r0[i * n + j])) r[i * n + j] = r0[j * n + i];
      }
    INFO(label << ": asymmetry of our kinetic matrix in units of (1e-13 + 1e-14 max|T| + 1e-12|T|): "
               << asym_ours);
    CHECK(asym_ours <= 1.0);
  }
  if (high_l) {
    double worst_scaled = 0.0, worst_ratio = 0.0;
    std::size_t wi = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
      const double d = std::abs(ours[i] - r[i]);
      const double ratio = d / (1e-12 + 1e-10 * std::abs(r[i]) + kLibcintHighL * refmax);
      worst_scaled = std::max(worst_scaled, d / std::max(refmax, 1e-300));
      if (ratio > worst_ratio || !std::isfinite(d)) {
        worst_ratio = std::isfinite(d) ? ratio : 1e300;
        wi = i;
      }
    }
    Worst& w = g_worst_high[static_cast<int>(op)];
    w.abs = std::max(w.abs, worst_scaled);
    std::string why;
    const bool cint_off = worst_ratio > 1.0 && libcint_is_off(ours, r, assemble(b, op, q, o, true), why);
    if (cint_off) MESSAGE(label << ": libcint deviates beyond its tolerance; " << why);
    INFO(label << " (libcint-limited tolerance): worst |d|/max|ref| = " << worst_scaled << " at " << wi
               << " ours=" << ours[wi] << " ref=" << r[wi] << " max|ref|=" << refmax << "; " << why);
    CHECK((worst_ratio <= 1.0 || cint_off));
    return;
  }
  const CompareResult res = compare(ours, r);
  double rel_of_tol = 0.0;
  for (std::size_t i = 0; i < r.size(); ++i)
    rel_of_tol = std::max(rel_of_tol, std::abs(ours[i] - r[i]) / (1e-12 + 1e-10 * std::abs(r[i])));
  Worst& w = g_worst[static_cast<int>(op)];
  w.abs = std::max(w.abs, res.max_abs);
  w.rel_of_tol = std::max(w.rel_of_tol, rel_of_tol);
  std::string why;
  const bool cint_off = !res.ok && libcint_is_off(ours, r, assemble(b, op, q, o, true), why);
  if (cint_off) MESSAGE(label << ": libcint deviates beyond its tolerance; " << why);
  INFO(label << ": " << describe(res, ours, r) << "; max|ref|=" << refmax << "; " << why);
  CHECK((res.ok || cint_off));
}

// ---- double-double reference for cartesian overlap / kinetic / dipole -------------------------
// 1-D integrals int x_A^i x_B^j x_O^e exp(-a x_A^2 - b x_B^2) dx  (e <= 1)
//   = exp(-mu X_AB^2) sqrt(pi/p) sum_{k,m,r} C(i,k) C(j,m) C(e,r) X_PA^(i-k) X_PB^(j-m) X_PO^(e-r) I_{k+m+r},
//   I_n = (n-1)!!/(2p)^(n/2) (n even), 0 (n odd)
// (binomial expansion about P: independent of the MD recursions). The polynomial (where all the
// cancellation happens) and the contraction are evaluated in double-double arithmetic; the
// positive prefactor exp(..) sqrt(pi/p) in double.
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

// D[(e*(la+1)+i)*(lbx+1)+j], e <= 1
std::vector<DD> dd_table_1d(int la, int lbx, double a, double b, double A, double B, double O) {
  const DD p = dd_two_sum(a, b);
  const DD X = dd_two_sum(A, -B);
  const DD XPA = -(dd(b) * X) / p, XPB = (dd(a) * X) / p;
  const DD P = (dd(a) * dd(A) + dd(b) * dd(B)) / p;
  const DD XPO = P - dd(O);
  const double pref =
      std::exp(-(a * b / (a + b)) * (A - B) * (A - B)) * std::sqrt(3.14159265358979323846 / (a + b));
  const int nmax = la + lbx + 1;
  std::vector<DD> I(static_cast<std::size_t>(nmax + 1));
  {
    const DD twop = p + p;
    DD pw = dd(1.0);
    double df = 1.0;
    for (int n = 0; n <= nmax; n += 2) {
      if (n > 0) {
        df *= (n - 1);
        pw = pw * twop;
      }
      I[static_cast<std::size_t>(n)] = dd(df) / pw;
    }
  }
  auto powdd = [](DD x, int e) {
    DD r = dd(1.0);
    for (int i = 0; i < e; ++i) r = r * x;
    return r;
  };
  std::vector<DD> D(static_cast<std::size_t>(2 * (la + 1) * (lbx + 1)));
  for (int e = 0; e <= 1; ++e)
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lbx; ++j) {
        DD acc;
        for (int k = 0; k <= i; ++k)
          for (int m = 0; m <= j; ++m)
            for (int r = 0; r <= e; ++r) {
              const int n = k + m + r;
              if (n % 2) continue;
              acc = acc + dd(binom(i, k) * binom(j, m) * binom(e, r)) * powdd(XPA, i - k) * powdd(XPB, j - m) *
                              powdd(XPO, e - r) * I[static_cast<std::size_t>(n)];
            }
        D[static_cast<std::size_t>((e * (la + 1) + i) * (lbx + 1) + j)] = acc * dd(pref);
      }
  return D;
}

// Cartesian contracted block [comp][a][b] of overlap (op 0), kinetic (1) or dipole (2, 3 comps).
Vec dd_block(const ShellView& sa, const ShellView& sb, int op, const Origin& o) {
  const int la = sa.l, lb = sb.l, lbx = lb + 2;
  const int nca = ncart(la), ncb = ncart(lb), ncomp = op == 2 ? 3 : 1;
  const int da = sa.ncontr * nca, db = sb.ncontr * ncb;
  std::vector<DD> acc(static_cast<std::size_t>(ncomp * da * db));
  std::vector<int> pa(static_cast<std::size_t>(3 * nca)), pb(static_cast<std::size_t>(3 * ncb));
  for (int c = 0; c < nca; ++c) {
    const std::size_t k = static_cast<std::size_t>(3 * c);
    cart_powers(la, c, pa[k], pa[k + 1], pa[k + 2]);
  }
  for (int c = 0; c < ncb; ++c) {
    const std::size_t k = static_cast<std::size_t>(3 * c);
    cart_powers(lb, c, pb[k], pb[k + 1], pb[k + 2]);
  }
  for (int ia = 0; ia < sa.nprim; ++ia)
    for (int ib = 0; ib < sb.nprim; ++ib) {
      const double a = sa.exps[ia], b = sb.exps[ib];
      std::vector<DD> T[3];
      for (int d = 0; d < 3; ++d)
        T[d] = dd_table_1d(la, lbx, a, b, sa.center[d], sb.center[d], o[static_cast<std::size_t>(d)]);
      auto Dv = [&](int d, int e, int i, int j) {
        return T[d][static_cast<std::size_t>((e * (la + 1) + i) * (lbx + 1) + j)];
      };
      auto Tk = [&](int d, int i, int j) {
        DD v = dd(b * (2 * j + 1)) * Dv(d, 0, i, j) - dd(2.0 * b * b) * Dv(d, 0, i, j + 2);
        if (j >= 2) v = v - dd(0.5 * j * (j - 1)) * Dv(d, 0, i, j - 2);
        return v;
      };
      for (int comp = 0; comp < ncomp; ++comp)
        for (int ca = 0; ca < nca; ++ca)
          for (int cb = 0; cb < ncb; ++cb) {
            const int* x = &pa[static_cast<std::size_t>(3 * ca)];
            const int* y = &pb[static_cast<std::size_t>(3 * cb)];
            DD v;
            if (op == 1) {
              const DD s0 = Dv(0, 0, x[0], y[0]), s1 = Dv(1, 0, x[1], y[1]), s2 = Dv(2, 0, x[2], y[2]);
              v = Tk(0, x[0], y[0]) * s1 * s2 + s0 * Tk(1, x[1], y[1]) * s2 + s0 * s1 * Tk(2, x[2], y[2]);
            } else {
              v = dd(1.0);
              for (int d = 0; d < 3; ++d) v = v * Dv(d, (op == 2 && d == comp) ? 1 : 0, x[d], y[d]);
            }
            for (int ka = 0; ka < sa.ncontr; ++ka)
              for (int kb = 0; kb < sb.ncontr; ++kb) {
                const double w = sa.coefs[ka * sa.nprim + ia] * sb.coefs[kb * sb.nprim + ib];
                DD& t = acc[static_cast<std::size_t>((comp * da + ka * nca + ca) * db + kb * ncb + cb)];
                t = t + dd(w) * v;
              }
          }
    }
  Vec out(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) out[i] = acc[i].hi + acc[i].lo;
  return out;
}

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

// fractional charges off-nucleus: one exactly on a basis-function centre, one 1e3 bohr away
std::vector<PointCharge> extra_charges(const std::vector<Atom>& atoms) {
  const auto& p1 = atoms.size() > 1 ? atoms[1].position : atoms[0].position;
  return {{0.37, p1},
          {-0.215, {0.31, -0.83, 1.42}},
          {0.6, {1.0e3, 0.0, 0.0}},
          {1.25, {-0.2, 0.45, -0.9}}};
}

const Origin kOrigin = {0.27, -0.61, 0.95};

void molecule_suite(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& set, Angular ang,
                    bool all_ops = true) {
  const Basis b = make_basis(atoms, set, ang);
  const std::string what = name + "/" + set.name();
  const auto nuc = nuclei(atoms);
  const auto xtra = extra_charges(atoms);
  check_op(what, b, Op::Overlap);
  check_op(what, b, Op::Kinetic);
  check_op(what, b, Op::Nuclear, nuc);
  if (!all_ops) return;
  check_op(what + " (extra charges)", b, Op::Nuclear, xtra);
  check_op(what, b, Op::Dipole, {}, kOrigin);
  check_op(what, b, Op::SecondMoment, {}, kOrigin);
}

}  // namespace

TEST_CASE("one-electron vs libcint: water / def2-SVP") {
  const BasisSet set = load("def2-svp");
  molecule_suite("water", water(), set, Angular::Spherical);
  molecule_suite("water", water(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: water / cc-pVTZ") {
  const BasisSet set = load("cc-pvtz");
  molecule_suite("water", water(), set, Angular::Spherical);
  molecule_suite("water", water(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: benzene / def2-TZVP") {
  const BasisSet set = load("def2-tzvp");
  molecule_suite("benzene", benzene(), set, Angular::Spherical);
  molecule_suite("benzene", benzene(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: water / cc-pV6Z (up to i functions)") {
  const BasisSet set = load("cc-pv6z");
  molecule_suite("water", water(), set, Angular::Spherical);
  molecule_suite("water", water(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: Fe(CO)5 / def2-SVP") {
  const BasisSet set = load("def2-svp");
  molecule_suite("Fe(CO)5", fe_co5(), set, Angular::Spherical);
  molecule_suite("Fe(CO)5", fe_co5(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: far water dimer / def2-SVP") {
  const BasisSet set = load("def2-svp");
  molecule_suite("water dimer (10 A)", water_dimer_far(), set, Angular::Spherical);
  molecule_suite("water dimer (10 A)", water_dimer_far(), set, Angular::Cartesian);
}

TEST_CASE("one-electron vs libcint: random shell pairs la, lb <= 8, general contractions") {
  std::mt19937_64 rng(777);
  bite::testing::uniform_int_distribution<int> unp(1, 4), unc(1, 3);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 8; ++la)
      for (int lb = 0; lb <= 8; ++lb) {
        std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                     random_shell(rng, {lb, unp(rng), unc(rng)})};
        if ((la + lb) % 5 == 0) shells[1].center = shells[0].center;  // coincident centres
        const Basis b(shells, ang);
        const std::vector<PointCharge> q = {{1.3, shells[0].center},
                                            {-0.45, {ux(rng), ux(rng), ux(rng)}},
                                            {2.0, {ux(rng), ux(rng), ux(rng)}}};
        const Origin o = {ux(rng), ux(rng), ux(rng)};
        const std::string what = "random pair la=" + std::to_string(la) + " lb=" + std::to_string(lb);
        const bool high = la + lb > kStrictL;
        check_op(what, b, Op::Overlap, {}, {0, 0, 0}, high);
        check_op(what, b, Op::Kinetic, {}, {0, 0, 0}, high);
        check_op(what, b, Op::Nuclear, q, {0, 0, 0}, high);
        check_op(what, b, Op::Dipole, {}, o, high);
      }
}

TEST_CASE("one-electron vs double-double reference: cartesian overlap/kinetic/dipole, la, lb <= 8") {
  std::mt19937_64 rng(4242);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  kernel::Workspace ws;
  double worst_ours[3] = {0, 0, 0}, worst_cint[3] = {0, 0, 0};
  for (int la = 0; la <= 8; ++la)
    for (int lb = la % 2; lb <= 8; lb += 2) {
      std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                   random_shell(rng, {lb, unp(rng), unc(rng)})};
      const Basis b(shells, Angular::Cartesian);
      const ShellView sa = b.shell(0), sb = b.shell(1);
      const Origin o = {ux(rng), ux(rng), ux(rng)};
      ref::CintEnv env({&b});
      env.set_common_origin(o);
      for (int op = 0; op < 3; ++op) {
        const Vec exact = dd_block(sa, sb, op, o);
        Vec ours(exact.size());
        if (op == 0) kernel::overlap(sa, sb, Angular::Cartesian, ws, ours.data());
        if (op == 1) kernel::kinetic(sa, sb, Angular::Cartesian, ws, ours.data());
        if (op == 2) kernel::multipole(sa, sb, o.data(), 1, Angular::Cartesian, ws, ours.data());
        const ref::RefOp rop = op == 0 ? ref::RefOp::Overlap : op == 1 ? ref::RefOp::Kinetic : ref::RefOp::Dipole;
        const Vec cint = env.block(rop, {{0, 0}, {0, 1}});
        const CompareResult res = compare(ours, exact);
        const CompareResult rc = compare(cint, exact);
        worst_ours[op] = std::max(worst_ours[op], res.max_abs);
        worst_cint[op] = std::max(worst_cint[op], rc.max_abs);
        INFO("la=" << la << " lb=" << lb << " op=" << op << ": " << describe(res, ours, exact));
        CHECK(res.ok);
      }
    }
  for (int op = 0; op < 3; ++op)
    std::printf("[one-electron] vs double-double %-8s max_abs ours=%.3e libcint=%.3e\n",
                op == 0 ? "overlap" : op == 1 ? "kinetic" : "dipole", worst_ours[op], worst_cint[op]);
}

// Multipoles of order 3 and 4 (not available through the adapter): for a ket shell centred at the
// multipole origin O, (x-O)^i (y-O)^j (z-O)^k x_O^p y_O^q z_O^r = x_O^(i+p) y_O^(j+q) z_O^(k+r), so
// every multipole element equals an overlap with a raw cartesian shell of angular momentum lb + n at O.
TEST_CASE("one-electron: multipole orders 0..4 equal overlaps with shifted-power shells at the origin") {
  std::mt19937_64 rng(99);
  kernel::Workspace ws;
  for (int la = 0; la <= 6; la += 2)
    for (int lb = 0; lb <= 2; ++lb)
      for (int n = 0; n <= 4; ++n) {
        Shell a = random_shell(rng, la, 2, 2);
        Shell b = random_shell(rng, lb, 2, 1);
        Shell bn = b;
        bn.l = lb + n;
        const Basis basis({a, b, bn}, Angular::Cartesian, Normalization::Raw);
        const ShellView sa = basis.shell(0), sb = basis.shell(1), sbn = basis.shell(2);
        const int da = kernel::block_dim(sa, Angular::Cartesian), nb = ncart(lb), nbn = ncart(lb + n);
        const int nc = kernel::multipole_ncomp(n);
        Vec mp(static_cast<std::size_t>(nc * da * nb)), ov(static_cast<std::size_t>(da * nbn));
        kernel::multipole(sa, sb, b.center.data(), n, Angular::Cartesian, ws, mp.data());
        kernel::overlap(sa, sbn, Angular::Cartesian, ws, ov.data());
        double worst = 0.0, scale = 0.0;
        for (double v : ov) scale = std::max(scale, std::abs(v));
        for (int c = 0; c < nc; ++c) {
          int i, j, k;
          cart_powers(n, c, i, j, k);
          for (int cb = 0; cb < nb; ++cb) {
            int p, q, r;
            cart_powers(lb, cb, p, q, r);
            const int cbn = cart_index(i + p, j + q, k + r);
            for (int x = 0; x < da; ++x)
              worst = std::max(worst, std::abs(mp[static_cast<std::size_t>((c * da + x) * nb + cb)] -
                                               ov[static_cast<std::size_t>(x * nbn + cbn)]));
          }
        }
        CAPTURE(la); CAPTURE(lb); CAPTURE(n);
        CHECK(worst <= 1e-14 * std::max(scale, 1.0));
      }
  // spherical output: multipole order 3 = cart_to_sph of the cartesian result
  const Basis bs = random_basis(rng, {{3, 2, 2}, {2, 3, 1}}, Angular::Spherical);
  const Origin o = {0.3, -0.2, 0.1};
  const ShellView s0 = bs.shell(0), s1 = bs.shell(1);
  Vec cart(static_cast<std::size_t>(10 * kernel::cart_block_dim(s0) * kernel::cart_block_dim(s1)));
  Vec sph(static_cast<std::size_t>(10 * kernel::block_dim(s0, Angular::Spherical) *
                                   kernel::block_dim(s1, Angular::Spherical)));
  Vec sph2(sph.size());
  kernel::multipole(s0, s1, o.data(), 3, Angular::Cartesian, ws, cart.data());
  kernel::multipole(s0, s1, o.data(), 3, Angular::Spherical, ws, sph.data());
  kernel::cart_to_sph_2(10, s0, s1, cart.data(), sph2.data(), ws);
  for (std::size_t i = 0; i < sph.size(); ++i) CHECK(sph[i] == sph2[i]);
}

TEST_CASE("one-electron: report worst deviations from libcint") {
  for (int k = 0; k < 5; ++k) {
    std::printf("[one-electron] worst vs libcint %-14s max_abs=%.3e  max |d|/tol=%.3e\n", kOpName[k], g_worst[k].abs,
                g_worst[k].rel_of_tol);
  }
  for (int k = 0; k < 4; ++k)
    std::printf("[one-electron] random pairs la+lb > %d vs libcint %-8s max |d|/max|ref| = %.3e\n", kStrictL,
                kOpName[k], g_worst_high[k].abs);
  std::printf("[one-electron] libcint kinetic max |T(a,b) - T(b,a)| = %.3e\n", g_libcint_kinetic_asym);
  std::fflush(stdout);
  CHECK(true);
}
