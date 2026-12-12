// ao_values / ao_shell_radii vs an independent evaluation of the libcint basis functions.
// Reference (no BITE function involved): exponents, contraction coefficients and centres are read from the
// libcint atm/bas/env arrays of the adapter; function = fac_sp(l) * C2S * [x^i y^j z^k sum_p c_kp exp(-a_p r^2)]
// with libcint's Cartesian order (CINTcart_comp: lx descending, ly descending), the product-rule derivatives
// written out in plain loops, and C2S taken from libcint itself (CINTc2s_ket_sph applied to unit vectors).
// fac_sp = CINTcommon_fac_sp (sqrt(1/4pi) l=0, sqrt(3/4pi) l=1, else 1), applied by libcint to sph and cart.
// Criterion: |ours - ref| <= 1e-12 * max over points of |ref| of the same (component, basis function).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/basis_io.hpp"
#include "bite/grid.hpp"
#include "libcint_adapter.hpp"
#include "libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

constexpr int kDx[20] = {0, 1, 0, 0, 2, 1, 1, 0, 0, 0, 3, 2, 2, 1, 1, 1, 0, 0, 0, 0};
constexpr int kDy[20] = {0, 0, 1, 0, 0, 1, 0, 2, 1, 0, 0, 1, 0, 2, 1, 0, 3, 2, 1, 0};
constexpr int kDz[20] = {0, 0, 0, 1, 0, 0, 1, 0, 1, 2, 0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

// d^o/dx^o [ x^i exp(-a x^2) ], o = 0..3
double f1d(int i, double a, double x, int o) {
  const double e = std::exp(-a * x * x);
  auto pw = [&](int n) { return n < 0 ? 0.0 : std::pow(x, n); };
  if (o == 0) return pw(i) * e;
  if (o == 1) return (i * pw(i - 1) - 2 * a * pw(i + 1)) * e;
  if (o == 2) return (i * (i - 1.0) * pw(i - 2) - 2 * a * (2 * i + 1.0) * pw(i) + 4 * a * a * pw(i + 2)) * e;
  return (i * (i - 1.0) * (i - 2.0) * pw(i - 3) - 6 * a * i * i * pw(i - 1) + 12 * a * a * (i + 1.0) * pw(i + 1) -
          8 * a * a * a * pw(i + 3)) * e;
}

struct RefShell {
  int l, nprim, nctr;
  std::array<double, 3> c;
  std::vector<double> e, coef;  // coef[k*nprim+p]
  std::size_t first;            // first basis function
  std::vector<double> s2c;      // sph: [m][n] from libcint
};

std::vector<RefShell> read_env(const ref::CintEnv& ce, bool sph) {
  std::vector<RefShell> out;
  std::size_t off = 0;
  for (int s = 0; s < ce.nbas(); ++s) {
    const int* b = &(ce.bas)()[static_cast<std::size_t>(s) * BAS_SLOTS];
    const double* env = (ce.env)().data();
    RefShell r;
    r.l = b[ANG_OF];
    r.nprim = b[NPRIM_OF];
    r.nctr = b[NCTR_OF];
    const int* a = &(ce.atm)()[static_cast<std::size_t>(b[ATOM_OF]) * ATM_SLOTS];
    for (int i = 0; i < 3; ++i) r.c[static_cast<std::size_t>(i)] = env[a[PTR_COORD] + i];
    r.e.assign(env + b[PTR_EXP], env + b[PTR_EXP] + r.nprim);
    r.coef.assign(env + b[PTR_COEFF], env + b[PTR_COEFF] + r.nprim * r.nctr);
    const int nc = (r.l + 1) * (r.l + 2) / 2, ns = 2 * r.l + 1;
    if (sph) {  // matrix column n = libcint's transform of the unit Cartesian vector e_n
      r.s2c.assign(static_cast<std::size_t>(ns * nc), 0.0);
      for (int n = 0; n < nc; ++n) {
        std::vector<double> cart(static_cast<std::size_t>(nc), 0.0), sp(static_cast<std::size_t>(ns), 0.0);
        cart[static_cast<std::size_t>(n)] = 1.0;
        const double* res = CINTc2s_ket_sph(sp.data(), 1, cart.data(), r.l);  // s and p return the input pointer
        for (int m = 0; m < ns; ++m) r.s2c[static_cast<std::size_t>(m * nc + n)] = res[m];
      }
    }
    r.first = off;
    off += static_cast<std::size_t>(r.nctr * (sph ? ns : nc));
    out.push_back(std::move(r));
  }
  return out;
}

// out[comp][point][column], columns of the listed shells (all shells if `which` is empty)
std::vector<double> ref_ao(const ref::CintEnv& ce, const std::vector<std::size_t>& which, std::size_t np,
                           const std::vector<double>& pt, int deriv) {
  const bool sph = ce.angular() == Angular::Spherical;
  const std::vector<RefShell> sh = read_env(ce, sph);
  std::vector<std::size_t> list = which;
  if (list.empty())
    for (std::size_t s = 0; s < sh.size(); ++s) list.push_back(s);
  std::size_t ncol = 0;
  for (std::size_t s : list) ncol += static_cast<std::size_t>(sh[s].nctr * (sph ? 2 * sh[s].l + 1 : (sh[s].l + 1) * (sh[s].l + 2) / 2));
  const int ncomp = ao_ncomp(deriv);
  std::vector<double> out(static_cast<std::size_t>(ncomp) * np * ncol, 0.0);
  std::size_t col0 = 0;
  for (std::size_t s : list) {
    const RefShell& r = sh[s];
    const int l = r.l, nc = (l + 1) * (l + 2) / 2, nf = sph ? 2 * l + 1 : nc;
    std::vector<int> px, py, pz;  // libcint order
    for (int lx = l; lx >= 0; --lx)
      for (int ly = l - lx; ly >= 0; --ly) { px.push_back(lx); py.push_back(ly); pz.push_back(l - lx - ly); }
    const double fac = ref::cart_fac_sp(l);
    for (std::size_t p = 0; p < np; ++p) {
      const double x = pt[3 * p] - r.c[0], y = pt[3 * p + 1] - r.c[1], z = pt[3 * p + 2] - r.c[2];
      for (int q = 0; q < ncomp; ++q)
        for (int k = 0; k < r.nctr; ++k) {
          std::vector<double> cart(static_cast<std::size_t>(nc), 0.0);
          for (int n = 0; n < nc; ++n)
            for (int g = 0; g < r.nprim; ++g)
              cart[static_cast<std::size_t>(n)] +=
                  r.coef[static_cast<std::size_t>(k * r.nprim + g)] *
                  (f1d(px[static_cast<std::size_t>(n)], r.e[static_cast<std::size_t>(g)], x, kDx[q]) *
                   f1d(py[static_cast<std::size_t>(n)], r.e[static_cast<std::size_t>(g)], y, kDy[q]) *
                   f1d(pz[static_cast<std::size_t>(n)], r.e[static_cast<std::size_t>(g)], z, kDz[q]));
          for (int m = 0; m < nf; ++m) {
            double v = 0.0;
            if (sph) for (int n = 0; n < nc; ++n) v += r.s2c[static_cast<std::size_t>(m * nc + n)] * cart[static_cast<std::size_t>(n)];
            else v = cart[static_cast<std::size_t>(m)];
            out[(static_cast<std::size_t>(q) * np + p) * ncol + col0 + static_cast<std::size_t>(k * nf + m)] = fac * v;
          }
        }
    }
    col0 += static_cast<std::size_t>(r.nctr * nf);
  }
  return out;
}

struct Worst { double ratio = 0.0; };  // max |d| / (1e-12 max|ref| of column), > 1 is a failure

double compare_ao(const std::string& what, const std::vector<double>& ours, const std::vector<double>& ref,
                  std::size_t np, std::size_t ncol, int deriv, double rel = 1e-12) {
  REQUIRE(ours.size() == ref.size());
  double worst = 0.0, worst_abs = 0.0;
  for (int q = 0; q < ao_ncomp(deriv); ++q)
    for (std::size_t c = 0; c < ncol; ++c) {
      double mx = 0.0;
      for (std::size_t p = 0; p < np; ++p) mx = std::max(mx, std::abs(ref[(q * np + p) * ncol + c]));
      for (std::size_t p = 0; p < np; ++p) {
        const std::size_t i = (q * np + p) * ncol + c;
        const double d = std::abs(ours[i] - ref[i]);
        worst_abs = std::max(worst_abs, d);
        if (!(d <= rel * mx)) {
          INFO(what << " deriv " << deriv << " comp " << q << " col " << c << " pt " << p << " ours " << ours[i]
                    << " ref " << ref[i] << " colmax " << mx);
          CHECK(d <= rel * mx);
          return -1.0;
        }
        if (mx > 0) worst = std::max(worst, d / mx);
      }
    }
  MESSAGE(what << " deriv " << deriv << ": max |d|/colmax = " << worst << " (abs " << worst_abs << ")");
  return worst;
}

std::vector<double> points_around(const Basis& b, std::mt19937_64& rng, std::size_t n) {
  std::array<double, 3> lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
  for (std::size_t s = 0; s < b.nshell(); ++s)
    for (int i = 0; i < 3; ++i) {
      lo[i] = std::min(lo[i], b.shell(s).center[i]);
      hi[i] = std::max(hi[i], b.shell(s).center[i]);
    }
  std::vector<double> p;
  for (std::size_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) p.push_back(bite::testing::uniform_real_distribution<double>(lo[d] - 4.0, hi[d] + 4.0)(rng));
  for (std::size_t s = 0; s < b.nshell(); ++s)  // exactly on every centre, and 1e-3 off it
    for (int d = 0; d < 3; ++d) p.push_back(b.shell(s).center[d]);
  for (std::size_t s = 0; s < b.nshell(); ++s)
    for (int d = 0; d < 3; ++d) p.push_back(b.shell(s).center[d] + (d == 1 ? 1e-3 : 0.0));
  const double far[4][3] = {{60, 0, 0}, {0, -90, 30}, {-200, 200, 200}, {1e3, 0, 0}};  // values underflow to 0
  for (auto& f : far) p.insert(p.end(), f, f + 3);
  return p;
}

void check_basis(const std::string& what, const Basis& b, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  const std::vector<double> pt = points_around(b, rng, 300);
  const std::size_t np = pt.size() / 3, nbf = b.nbf();
  const ref::CintEnv ce({&b});
  for (int deriv = 0; deriv <= 3; ++deriv) {
    std::vector<double> ours(static_cast<std::size_t>(ao_ncomp(deriv)) * np * nbf, -7.0);
    ao_values(b, np, pt.data(), deriv, ours.data());
    compare_ao(what, ours, ref_ao(ce, {}, np, pt, deriv), np, nbf, deriv);
  }
  // shell-list form: scrambled order with a repeat
  std::vector<std::size_t> list;
  for (std::size_t s = b.nshell(); s-- > 0;) if (s % 3 != 1) list.push_back(s);
  list.push_back(0);
  const std::size_t ncol = ao_nbf(b, list);
  std::vector<double> ours(static_cast<std::size_t>(ao_ncomp(3)) * np * ncol, -7.0);
  ao_values(b, list, np, pt.data(), 3, ours.data());
  compare_ao(what + " shell list", ours, ref_ao(ce, list, np, pt, 3), np, ncol, 3);
}

void molecule(const std::string& name, const std::vector<Atom>& atoms, const char* basis, bool cart_too = true) {
  const BasisSet set =
      load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(basis) + ".gbs"));
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    if (ang == Angular::Cartesian && !cart_too) continue;
    check_basis(name + "/" + basis + (ang == Angular::Spherical ? " sph" : " cart"), make_basis(atoms, set, ang), 11);
  }
}

}  // namespace

TEST_CASE("ao_values vs libcint-convention reference: water def2-SVP, cc-pVTZ, cc-pVQZ (up to g), sph and cart") {
  molecule("water", water(), "def2-svp");
  molecule("water", water(), "cc-pvtz");
  molecule("water", water(), "cc-pvqz");
}

TEST_CASE("ao_values vs reference: ammonia def2-TZVP, methane cc-pVDZ") {
  molecule("ammonia", ammonia(), "def2-tzvp");
  molecule("methane", methane(), "cc-pvdz");
}

TEST_CASE("ao_values vs reference: random shells l = 0..7, 1-4 primitives, general contraction, sph and cart") {
  std::mt19937_64 rng(2027);
  bite::testing::uniform_int_distribution<int> unp(1, 4), unc(1, 3);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::vector<Shell> shells;
    for (int l = 0; l <= 7; ++l) shells.push_back(random_shell(rng, {l, unp(rng), unc(rng)}, 1.5));
    check_basis(std::string("random l=0..7") + (ang == Angular::Spherical ? " sph" : " cart"),
                Basis(shells, ang), 5);
  }
}

TEST_CASE("libcint normalisation convention: a unit-normalised single primitive has env coefficient CINTgto_norm") {
  for (int l = 0; l <= 5; ++l) {
    Shell s;
    s.l = l;
    s.exponents = {0.37 + l};
    s.coefficients = {1.0};
    const Basis b({s}, Angular::Spherical);
    const ref::CintEnv ce({&b});
    CHECK((ce.env)()[static_cast<std::size_t>((ce.bas)()[PTR_COEFF])] ==
          doctest::Approx(CINTgto_norm(l, s.exponents[0])).epsilon(1e-13));
  }
}

TEST_CASE("XC shell pair bounds cover products from the libcint basis evaluator") {
  const BasisSet set = load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "cc-pvtz.gbs");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(water(), set, ang);
    const ref::CintEnv ce({&b});
    const AOShellPairBounds screen(b);
    const std::vector<double> points = {0.0, 0.1, 0.2, -0.1, -0.2, 0.0, 0.2, 0.4, -0.2};
    std::vector<std::size_t> shells;
    for (std::size_t s = 0; s < b.nshell(); ++s) shells.push_back(s);
    const auto ao = ref_ao(ce, shells, points.size() / 3, points, 0);
    std::vector<double> bounds(screen.size());
    screen.evaluate(points, bounds);
    std::size_t q = 0;
    for (std::size_t i = 0; i < b.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j, ++q) {
        const auto a = b.shell(i), c = b.shell(j);
        double largest = 0.0;
        for (std::size_t g = 0; g < points.size() / 3; ++g)
          for (int u = 0; u < a.nfunc; ++u)
            for (int v = 0; v < c.nfunc; ++v) {
              const auto base = g * b.nbf();
              largest = std::max(largest, std::abs(ao[base + a.offset + static_cast<std::size_t>(u)] *
                                                   ao[base + c.offset + static_cast<std::size_t>(v)]));
            }
        CHECK(largest <= bounds[q] * (1.0 + 1e-12));
      }
  }
}

TEST_CASE("AO shell selection bounds skipped libcint values and derivatives on a grid block") {
  const auto set = load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "cc-pvtz.gbs");
  const std::vector<double> points{4.9, 0.0, 0.1, 5.1, 0.1, -0.1, 5.0, 0.0, 0.0};
  constexpr double threshold = 1e-5;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis basis = make_basis(water(), set, ang);
    const ref::CintEnv env({&basis});
    const auto radii = ao_shell_radii(basis, threshold, 2);
    const auto shells = ao_shells_in_block(basis, radii, points);
    REQUIRE_FALSE(shells.empty());
    REQUIRE(shells.size() < basis.nshell());
    const auto np = points.size() / 3;
    for (std::size_t s = 0; s < basis.nshell(); ++s) {
      if (std::binary_search(shells.begin(), shells.end(), s)) continue;
      const auto values = ref_ao(env, {s}, np, points, 2);
      for (double v : values) CHECK(std::abs(v) < threshold);
    }
  }
}

TEST_CASE("ao_shell_radii: reference values outside the radius are below the threshold; conservativeness") {
  const BasisSet set = load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "cc-pvtz.gbs");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(water(), set, ang);
    const ref::CintEnv ce({&b});
    std::mt19937_64 rng(77);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0), ulog(-6.0, 1.0);
    for (int deriv = 0; deriv <= 3; ++deriv)
      for (double thr : {1e-4, 1e-8, 1e-12}) {
        const std::vector<double> R = ao_shell_radii(b, thr, deriv);
        REQUIRE(R.size() == b.nshell());
        double ratio = 0.0;
        for (std::size_t s = 0; s < b.nshell(); ++s) {
          std::vector<double> pt;
          for (int i = 0; i < 40; ++i) {
            double d[3] = {u(rng), u(rng), u(rng)};
            const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (n < 1e-3) continue;
            const double r = R[s] + std::pow(10.0, ulog(rng)) + 1e-9;
            for (int k = 0; k < 3; ++k) pt.push_back(b.shell(s).center[k] + r * d[k] / n);
          }
          const std::size_t np = pt.size() / 3;
          const std::vector<double> v = ref_ao(ce, {s}, np, pt, deriv);
          double mx = 0.0;
          for (double x : v) mx = std::max(mx, std::abs(x));
          INFO("shell " << s << " l=" << b.shell(s).l << " R=" << R[s] << " thr=" << thr << " deriv=" << deriv);
          CHECK(mx < thr);
          ratio = std::max(ratio, mx / thr);
        }
        MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") << " deriv " << deriv << " thr " << thr
                << ": largest outside value / threshold = " << ratio);
      }
  }
}
