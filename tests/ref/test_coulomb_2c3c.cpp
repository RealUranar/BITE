// Two-centre (a|b) and three-centre (ab|c) Coulomb kernels vs libcint.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp) where libcint is
// trustworthy; see kStrictL2c / kStrictL3c for the libcint-limited regime.
#include <doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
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
using ShellId = std::pair<int, std::size_t>;

constexpr double kOmegas[] = {0.0, 0.3, -0.3, 5.0, 0.01};

// ---- libcint-limited regime ---------------------------------------------------------------------
// Established in development (see also the "report" test case, which prints the evidence):
//  * libcint's erfc kernels (omega < 0, Rys quadrature with modified weights; libcint prints
//    "lrys_wheeler singular value" warnings for some of them) deviate from libcint's own
//    full - erf by up to ~1e2 strict tolerances for (a|b) at high l, while ours agrees with
//    libcint(full) - libcint(erf) to < 1 tolerance. For omega < 0 the reference is therefore
//    libcint(omega = 0) - libcint(omega = |omega|) (an exact identity); libcint's erfc deviation is
//    reported.
//  * libcint (ab|c) loses digits from total L = la + lb + lc = 12 on (blocks off by up to ~25
//    strict tolerances). Three offending elements (raw cartesian, same shells) were recomputed with
//    an independent 60-digit Decimal McMurchie-Davidson evaluation (Boys function by its series):
//      (4,4|7) 1/r:        exact 0.321993957944438525,  ours 0.32199395794443841,  libcint 0.32199395794508379
//      (6,5|3) erf(0.3r):  exact 0.0138530385148725507, ours 0.013853038514872563, libcint 0.013853038517365052
//      (6,6|0) erfc(0.3r): exact 1.02749661976365124e-4, ours 1.0274966197636514e-4,
//                          libcint 1.0274966197558e-4 (erfc) / 1.027496619724286e-4 (full - erf)
//    Ours is exact to ~1e-16 relative in all three; the deviations in spherical blocks are these
//    libcint errors amplified by the cancelling cart->sph combination.
//  * (a|b): the random pairs agree strictly up to L = 20, but blocks (a|a) of one shell with l = 8
//    (L = 16) contain elements that vanish by symmetry in a block with max ~6, where both codes
//    produce round-off (exact 0, ours 2.6e-13, libcint -1.1e-12) above the 1e-12 absolute floor.
//  Above kStrictL2c / kStrictL3c the comparison uses
//        |d| <= 1e-12 + 1e-10 |ref| + kLibcintHighL * S,   S = max(max|ref|, max|cartesian block|)
//  where the cartesian block is our cartesian intermediate of the same shells (for spherical
//  output it is the magnitude from which the cancelling cart->sph combination starts; libcint's
//  error scales with it, not with the possibly much smaller spherical maximum).
constexpr int kStrictL2c = 15;
constexpr int kStrictL3c = 11;
// Observed worst libcint excess over the strict tolerance in this regime: 8.8e-10 S, in the
// (6,5|3) erf block whose worst raw-cartesian element is verified above (ours exact).
constexpr double kLibcintHighL = 5e-9;

struct Worst {
  double abs = 0.0;         // strict: max |d|; high: max (|d| - strict tol)_+ / S
  double rel_of_tol = 0.0;  // strict: max |d|/(1e-12 + 1e-10|ref|)
  std::string where;
};
Worst g_strict[2], g_high[2];      // [0] = 2c, [1] = 3c
double g_ratio_by_L[2][41];        // max |d|/(1e-12 + 1e-10|ref|) per total L (all comparisons)

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// Compares one block (or tensor). kind: 0 = 2c, 1 = 3c. L: total angular momentum of the block
// (for a whole tensor: the largest in it). high: libcint-limited regime with scale S (see above).
// oracle: the same block from the frozen prototype kernels; asked only when libcint is outside the tolerance
// (oracle_arbiter.hpp).
void check_block(int kind, const std::string& label, const Vec& ours, const Vec& ref, int L, bool high,
                 double cart_scale = 0.0, const std::function<Vec()>& oracle = {}) {
  std::string why;
  const auto cint_off = [&] {
    const bool off = oracle && libcint_is_off(ours, ref, oracle(), why);
    if (off) MESSAGE(label << ": libcint deviates beyond its tolerance; " << why);
    return off;
  };
  REQUIRE(ours.size() == ref.size());
  const double refmax = maxabs(ref);
  double rel_of_tol = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    rel_of_tol = std::max(rel_of_tol, std::abs(ours[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i])));
  if (L >= 0 && L <= 40) g_ratio_by_L[kind][L] = std::max(g_ratio_by_L[kind][L], rel_of_tol);
  if (high) {
    const double S = std::max(refmax, cart_scale);
    double worst_ratio = 0.0, scaled = 0.0;
    std::size_t wi = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::abs(ours[i] - ref[i]);
      const double ratio = std::isfinite(d) ? d / (1e-12 + 1e-10 * std::abs(ref[i]) + kLibcintHighL * S) : 1e300;
      // excess over the strict tolerance, relative to S (what kLibcintHighL must cover)
      scaled = std::max(scaled, std::max(0.0, d - 1e-12 - 1e-10 * std::abs(ref[i])) / std::max(S, 1e-300));
      if (ratio > worst_ratio) {
        worst_ratio = ratio;
        wi = i;
      }
    }
    if (scaled > g_high[kind].abs) g_high[kind] = {scaled, 0.0, label};
    const bool off = worst_ratio > 1.0 && cint_off();
    INFO(label << " (libcint-limited tolerance): worst excess/S = " << scaled << " at " << wi << " ours=" << ours[wi]
               << " ref=" << ref[wi] << " max|ref|=" << refmax << " S=" << S << "; " << why);
    CHECK((worst_ratio <= 1.0 || off));
    return;
  }
  const CompareResult res = compare(ours, ref);
  Worst& w = g_strict[kind];
  if (rel_of_tol > w.rel_of_tol) w.where = label;
  w.abs = std::max(w.abs, res.max_abs);
  w.rel_of_tol = std::max(w.rel_of_tol, rel_of_tol);
  const bool off = !res.ok && cint_off();
  INFO(label << ": " << describe(res, ours, ref) << "; max|ref|=" << refmax << "; " << why);
  CHECK((res.ok || off));
}

// Symmetry partner blocks of our own kernels, same criterion as the reference comparison.
double g_sym_worst = 0.0;  // in units of 1e-12 + 1e-10|x|
void check_sym(const std::string& label, const Vec& x, const Vec& y) {
  double worst = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i)
    worst = std::max(worst, std::abs(x[i] - y[i]) / (1e-12 + 1e-10 * std::abs(x[i])));
  g_sym_worst = std::max(g_sym_worst, worst);
  INFO(label << ": asymmetry in units of (1e-12 + 1e-10|x|) = " << worst);
  CHECK(worst <= 1.0);
}

// libcint reference block. For omega < 0: libcint(0) - libcint(|omega|); the deviation of libcint's
// own erfc block from that is recorded (units of the strict tolerance).
double g_erfc_cint[2];
Vec cint_block(int kind, ref::CintEnv& env, std::initializer_list<ShellId> sh, double omega) {
  const ref::RefOp op = kind == 0 ? ref::RefOp::Coulomb2c : ref::RefOp::Coulomb3c;
  env.set_omega(omega);
  if (omega >= 0.0) return env.block(op, sh);
  const Vec erfc = env.block(op, sh);
  env.set_omega(0.0);
  Vec r = env.block(op, sh);
  env.set_omega(-omega);
  const Vec erf = env.block(op, sh);
  env.set_omega(omega);
  for (std::size_t i = 0; i < r.size(); ++i) {
    r[i] -= erf[i];
    g_erfc_cint[kind] = std::max(g_erfc_cint[kind], std::abs(erfc[i] - r[i]) / (1e-12 + 1e-10 * std::abs(r[i])));
  }
  return r;
}

// max |our cartesian block| of the same shells (scale of the libcint-limited bound)
double cart_scale_2c(const ShellView& a, const ShellView& b, double omega, kernel::Workspace& ws) {
  Vec cart(static_cast<std::size_t>(kernel::cart_block_dim(a) * kernel::cart_block_dim(b)));
  kernel::coulomb_2c(a, b, omega, Angular::Cartesian, ws, cart.data());
  return maxabs(cart);
}
double cart_scale_3c(const ShellView& a, const ShellView& b, const ShellView& c, double omega, kernel::Workspace& ws) {
  Vec cart(static_cast<std::size_t>(kernel::cart_block_dim(a) * kernel::cart_block_dim(b) * kernel::cart_block_dim(c)));
  kernel::coulomb_3c(a, b, c, omega, Angular::Cartesian, ws, cart.data());
  return maxabs(cart);
}

// ---- whole tensors ------------------------------------------------------------------------------
Vec assemble_2c(const Basis& b, double omega) {
  kernel::Workspace ws;
  const std::size_t n = b.nbf();
  const Angular ang = b.angular();
  Vec m(n * n);
  Vec blk;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView si = b.shell(i), sj = b.shell(j);
      const std::size_t di = static_cast<std::size_t>(kernel::block_dim(si, ang));
      const std::size_t dj = static_cast<std::size_t>(kernel::block_dim(sj, ang));
      blk.assign(di * dj, std::nan(""));
      kernel::coulomb_2c(si, sj, omega, ang, ws, blk.data());
      for (std::size_t x = 0; x < di; ++x)
        for (std::size_t y = 0; y < dj; ++y) m[(si.offset + x) * n + sj.offset + y] = blk[x * dj + y];
    }
  return m;
}

Vec assemble_3c(const Basis& orb, const Basis& aux, double omega) {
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
        kernel::coulomb_3c(si, sj, sk, omega, ang, ws, blk.data());
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y)
            for (std::size_t z = 0; z < dk; ++z)
              t[((si.offset + x) * n + sj.offset + y) * naux + sk.offset + z] = blk[(x * dj + y) * dk + z];
      }
  return t;
}

// our 2c matrix must be symmetric; our 3c tensor symmetric in mu <-> nu
void check_sym_2c(const std::string& label, const Vec& m, std::size_t n) {
  Vec t(m.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) t[i * n + j] = m[j * n + i];
  check_sym(label + " symmetry", m, t);
}

void check_sym_3c(const std::string& label, const Vec& t, std::size_t n, std::size_t naux) {
  Vec s(t.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t k = 0; k < naux; ++k) s[(i * n + j) * naux + k] = t[(j * n + i) * naux + k];
  check_sym(label + " a<->b symmetry", t, s);
}

// libcint whole tensors (omega < 0 through the full - erf identity, see above)
Vec cint_2c(const Basis& b, double omega) {
  if (omega >= 0.0) return ref::coulomb_2c(b, omega);
  Vec r = ref::coulomb_2c(b, 0.0);
  const Vec erf = ref::coulomb_2c(b, -omega), erfc = ref::coulomb_2c(b, omega);
  for (std::size_t i = 0; i < r.size(); ++i) {
    r[i] -= erf[i];
    g_erfc_cint[0] = std::max(g_erfc_cint[0], std::abs(erfc[i] - r[i]) / (1e-12 + 1e-10 * std::abs(r[i])));
  }
  return r;
}
Vec cint_3c(const Basis& orb, const Basis& aux, double omega) {
  if (omega >= 0.0) return ref::coulomb_3c(orb, aux, omega);
  Vec r = ref::coulomb_3c(orb, aux, 0.0);
  const Vec erf = ref::coulomb_3c(orb, aux, -omega), erfc = ref::coulomb_3c(orb, aux, omega);
  for (std::size_t i = 0; i < r.size(); ++i) {
    r[i] -= erf[i];
    g_erfc_cint[1] = std::max(g_erfc_cint[1], std::abs(erfc[i] - r[i]) / (1e-12 + 1e-10 * std::abs(r[i])));
  }
  return r;
}

void molecule_2c(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& set, Angular ang,
                 std::initializer_list<double> omegas) {
  const Basis b = make_basis(atoms, set, ang);
  for (double omega : omegas) {
    const std::string label =
        "(a|b) " + name + "/" + set.name() + " " + ang_name(ang) + " omega=" + std::to_string(omega);
    const Vec ours = assemble_2c(b, omega);
    check_block(0, label, ours, cint_2c(b, omega), 2 * b.max_l(), false);
    check_sym_2c(label, ours, b.nbf());
  }
}

void molecule_3c(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& orbset,
                 const BasisSet& auxset, Angular ang, std::initializer_list<double> omegas) {
  const Basis orb = make_basis(atoms, orbset, ang);
  const Basis aux = make_basis(atoms, auxset, ang);
  for (double omega : omegas) {
    const std::string label = "(ab|c) " + name + "/" + orbset.name() + "/" + auxset.name() + " " + ang_name(ang) +
                              " omega=" + std::to_string(omega);
    const Vec ours = assemble_3c(orb, aux, omega);
    const int L = 2 * orb.max_l() + aux.max_l();
    REQUIRE(L <= kStrictL3c);  // whole tensors are compared strictly
    check_block(1, label, ours, cint_3c(orb, aux, omega), L, false);
    check_sym_3c(label, ours, orb.nbf(), aux.nbf());
  }
}

// One (ab|c) block vs libcint; strict or libcint-limited by total L. Returns our block.
Vec compare_3c_block(const std::string& label, ref::CintEnv& env, const ShellView& sa, const ShellView& sb,
                     const ShellView& sc, std::initializer_list<ShellId> ids, double omega, Angular ang,
                     kernel::Workspace& ws) {
  Vec ours(static_cast<std::size_t>(kernel::block_dim(sa, ang) * kernel::block_dim(sb, ang) *
                                    kernel::block_dim(sc, ang)));
  kernel::coulomb_3c(sa, sb, sc, omega, ang, ws, ours.data());
  const Vec r = cint_block(1, env, ids, omega);
  const int L = sa.l + sb.l + sc.l;
  const bool high = L > kStrictL3c;
  check_block(1, label, ours, r, L, high, high ? cart_scale_3c(sa, sb, sc, omega, ws) : 0.0, [&] {
    oracle::Workspace ows;
    Vec o(ours.size());
    oracle::coulomb_3c(sa, sb, sc, omega, ang, ows, o.data());
    return o;
  });
  return ours;
}

std::string l3(const ShellView& a, const ShellView& b, const ShellView& c) {
  return "l=(" + std::to_string(a.l) + "," + std::to_string(b.l) + "|" + std::to_string(c.l) + ")";
}

// Block-wise comparison of a deterministic sample of shell triples (always including triples of
// the highest angular momenta present).
void sample_3c(const std::string& name, const std::vector<Atom>& atoms, const BasisSet& orbset,
               const BasisSet& auxset, Angular ang, int nsample, int nhigh, std::uint64_t seed) {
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
    const double omega = kOmegas[s % 5];
    const ShellView si = orb.shell(i), sj = orb.shell(j), sk = aux.shell(k);
    const std::string label = "(ab|c) " + name + " sample (" + std::to_string(i) + "," + std::to_string(j) + "|" +
                              std::to_string(k) + ") " + l3(si, sj, sk) + " " + ang_name(ang) +
                              " omega=" + std::to_string(omega);
    compare_3c_block(label, env, si, sj, sk, {{0, i}, {0, j}, {1, k}}, omega, ang, ws);
  }
}

}  // namespace

// =================================================================================================
// (a|b)
// =================================================================================================

TEST_CASE("coulomb_2c vs libcint: water and benzene / def2-universal-jkfit") {
  const BasisSet jk = load("def2-universal-jkfit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    molecule_2c("water", water(), jk, ang, {0.0, 0.3, -0.3});
    molecule_2c("benzene", benzene(), jk, ang, {0.0});
  }
}

TEST_CASE("coulomb_2c vs libcint: water / cc-pv6z-rifit (up to k functions)") {
  const BasisSet rifit = load("cc-pv6z-rifit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) molecule_2c("water", water(), rifit, ang, {0.0});
}

TEST_CASE("coulomb_2c vs libcint: random shell pairs la, lb <= 10, all omegas, symmetry") {
  std::mt19937_64 rng(2024);
  bite::testing::uniform_int_distribution<int> unp(1, 4), unc(1, 3);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 10; ++la)
      for (int lb = 0; lb <= 10; ++lb) {
        std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                     random_shell(rng, {lb, unp(rng), unc(rng)})};
        if ((la + lb) % 5 == 0) shells[1].center = shells[0].center;  // coincident centres
        const Basis b(shells, ang);
        const ShellView sa = b.shell(0), sb = b.shell(1);
        ref::CintEnv env({&b});
        const std::size_t da = static_cast<std::size_t>(kernel::block_dim(sa, ang));
        const std::size_t db = static_cast<std::size_t>(kernel::block_dim(sb, ang));
        Vec ab(da * db), ba(da * db), bat(da * db);
        for (double omega : kOmegas) {
          kernel::coulomb_2c(sa, sb, omega, ang, ws, ab.data());
          kernel::coulomb_2c(sb, sa, omega, ang, ws, ba.data());
          const Vec r = cint_block(0, env, {{0, 0}, {0, 1}}, omega);
          const std::string label = "(a|b) random la=" + std::to_string(la) + " lb=" + std::to_string(lb) + " " +
                                    ang_name(ang) + " omega=" + std::to_string(omega);
          const bool high = la + lb > kStrictL2c;
          check_block(0, label, ab, r, la + lb, high, high ? cart_scale_2c(sa, sb, omega, ws) : 0.0, [&] {
            oracle::Workspace ows;
            Vec o(ab.size());
            oracle::coulomb_2c(sa, sb, omega, ang, ows, o.data());
            return o;
          });
          for (std::size_t x = 0; x < da; ++x)
            for (std::size_t y = 0; y < db; ++y) bat[x * db + y] = ba[y * da + x];
          check_sym(label + " (a|b) vs (b|a)^T", ab, bat);
        }
      }
}

// a and b the same shell, general contraction, all omegas
TEST_CASE("coulomb_2c: a == b (same shell) vs libcint") {
  std::mt19937_64 rng(5);
  kernel::Workspace ws;
  for (int l = 0; l <= 10; ++l) {
    const Angular ang = (l % 2) ? Angular::Cartesian : Angular::Spherical;
    const Basis b = random_basis(rng, {{l, 3, 2}}, ang);
    const ShellView s = b.shell(0);
    ref::CintEnv env({&b});
    Vec ours(static_cast<std::size_t>(kernel::block_dim(s, ang) * kernel::block_dim(s, ang)));
    for (double omega : kOmegas) {
      kernel::coulomb_2c(s, s, omega, ang, ws, ours.data());
      const bool high = 2 * l > kStrictL2c;
      check_block(0, "(a|a) l=" + std::to_string(l) + " omega=" + std::to_string(omega), ours,
                  cint_block(0, env, {{0, 0}, {0, 0}}, omega), 2 * l, high, high ? cart_scale_2c(s, s, omega, ws) : 0.0);
    }
  }
}

// =================================================================================================
// (ab|c)
// =================================================================================================

TEST_CASE("coulomb_3c vs libcint: water / def2-SVP / def2-universal-jkfit (full tensor)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  molecule_3c("water", water(), svp, jk, Angular::Spherical, {0.0, 0.3, -0.3});
  molecule_3c("water", water(), svp, jk, Angular::Cartesian, {0.0, 5.0});
}

TEST_CASE("coulomb_3c vs libcint: water / cc-pVTZ / def2-universal-jkfit (full tensor)") {
  const BasisSet tz = load("cc-pvtz"), jk = load("def2-universal-jkfit");
  molecule_3c("water", water(), tz, jk, Angular::Spherical, {0.0});
  molecule_3c("water", water(), tz, jk, Angular::Cartesian, {0.0});
}

TEST_CASE("coulomb_3c vs libcint: sampled shell triples, benzene def2-TZVP/jkfit, water cc-pV6Z/cc-pv6z-rifit") {
  const BasisSet tzvp = load("def2-tzvp"), jk = load("def2-universal-jkfit");
  const BasisSet v6z = load("cc-pv6z"), rifit = load("cc-pv6z-rifit");
  sample_3c("benzene/def2-tzvp/jkfit", benzene(), tzvp, jk, Angular::Spherical, 300, 20, 11);
  sample_3c("benzene/def2-tzvp/jkfit", benzene(), tzvp, jk, Angular::Cartesian, 60, 10, 12);
  sample_3c("water/cc-pv6z/rifit", water(), v6z, rifit, Angular::Spherical, 300, 30, 13);
  sample_3c("water/cc-pv6z/rifit", water(), v6z, rifit, Angular::Cartesian, 60, 10, 14);
}

TEST_CASE("coulomb_3c vs libcint: random triples la, lb <= 6, lc <= 8, all omegas, a<->b symmetry") {
  std::mt19937_64 rng(31337);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 6; ++la)
    for (int lb = 0; lb <= 6; ++lb)
      for (int lc = 0; lc <= 8; ++lc, ++cls) {
        const Angular ang = (cls % 2 == 0) ? Angular::Spherical : Angular::Cartesian;
        const double omega = kOmegas[cls % 5];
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
        const ShellView sa = b.shell(0), sb = b.shell(1), sc = b.shell(2);
        ref::CintEnv env({&b});
        const std::string label = "(ab|c) random " + l3(sa, sb, sc) + " " + ang_name(ang) +
                                  " omega=" + std::to_string(omega);
        const Vec abc = compare_3c_block(label, env, sa, sb, sc, {{0, 0}, {0, 1}, {0, 2}}, omega, ang, ws);
        // (ab|c) = (ba|c) with the first two indices swapped
        const std::size_t da = static_cast<std::size_t>(kernel::block_dim(sa, ang));
        const std::size_t db = static_cast<std::size_t>(kernel::block_dim(sb, ang));
        const std::size_t dc = static_cast<std::size_t>(kernel::block_dim(sc, ang));
        Vec bac(abc.size()), bact(abc.size());
        kernel::coulomb_3c(sb, sa, sc, omega, ang, ws, bac.data());
        for (std::size_t x = 0; x < da; ++x)
          for (std::size_t y = 0; y < db; ++y)
            for (std::size_t z = 0; z < dc; ++z) bact[(x * db + y) * dc + z] = bac[(y * da + x) * dc + z];
        check_sym(label + " (ab|c) vs (ba|c)", abc, bact);
      }
}

// a and b the same shell (diagonal pair) with general contraction
TEST_CASE("coulomb_3c: a == b (same shell) vs libcint") {
  std::mt19937_64 rng(6);
  kernel::Workspace ws;
  for (int l = 0; l <= 6; ++l) {
    const Angular ang = (l % 2) ? Angular::Cartesian : Angular::Spherical;
    const Basis b = random_basis(rng, {{l, 3, 2}, {(l * 3) % 9, 2, 2}}, ang);
    const ShellView s = b.shell(0), c = b.shell(1);
    ref::CintEnv env({&b});
    for (double omega : kOmegas)
      compare_3c_block("(aa|c) " + l3(s, s, c) + " omega=" + std::to_string(omega), env, s, s, c,
                       {{0, 0}, {0, 0}, {0, 1}}, omega, ang, ws);
  }
}

// Informational single-thread timing of the full water def2-SVP / def2-universal-jkfit (ab|c) tensor.
TEST_CASE("coulomb_3c: timing water def2-SVP/jkfit tensor, ours vs libcint (informational)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis orb = make_basis(water(), svp, Angular::Spherical);
  const Basis aux = make_basis(water(), jk, Angular::Spherical);
  using clk = std::chrono::steady_clock;
  double t_ours = 1e300, t_cint = 1e300;
  for (int rep = 0; rep < 3; ++rep) {
    const auto t0 = clk::now();
    const Vec a = assemble_3c(orb, aux, 0.0);
    const auto t1 = clk::now();
    const Vec b = ref::coulomb_3c(orb, aux, 0.0);
    const auto t2 = clk::now();
    t_ours = std::min(t_ours, std::chrono::duration<double>(t1 - t0).count());
    t_cint = std::min(t_cint, std::chrono::duration<double>(t2 - t1).count());
    CHECK(a.size() == b.size());
  }
  std::printf("[coulomb] timing water def2-SVP/jkfit (ab|c) sph tensor (%zu x %zu x %zu): ours %.1f ms, libcint %.1f ms\n",
              orb.nbf(), orb.nbf(), aux.nbf(), 1e3 * t_ours, 1e3 * t_cint);
}

TEST_CASE("coulomb_2c/3c: report worst deviations from libcint") {
  const char* nm[2] = {"(a|b) ", "(ab|c)"};
  for (int k = 0; k < 2; ++k) {
    std::printf("[coulomb] %s strict regime: max_abs=%.3e, max |d|/tol=%.3e at %s\n", nm[k], g_strict[k].abs,
                g_strict[k].rel_of_tol, g_strict[k].where.c_str());
    std::printf("[coulomb] %s libcint-limited regime: max (|d| - strict tol)_+/S = %.3e at %s\n", nm[k], g_high[k].abs,
                g_high[k].where.c_str());
    std::printf("[coulomb] %s libcint erfc vs libcint(full - erf): max |d|/tol = %.3e\n", nm[k], g_erfc_cint[k]);
    for (int L = 0; L <= 30; ++L)
      if (g_ratio_by_L[k][L] > 0.0)
        std::printf("[coulomb] %s L=%2d max |d|/(1e-12 + 1e-10|ref|) = %.3e\n", nm[k], L, g_ratio_by_L[k][L]);
  }
  std::printf("[coulomb] worst symmetry deviation of ours (units of 1e-12 + 1e-10|x|) = %.3e\n", g_sym_worst);
  std::fflush(stdout);
  CHECK(true);
}
