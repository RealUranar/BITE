// point_potential / contract_point_potential (bite/point_potential.hpp) and the multipole driver of order 3 and 4
// (bite/drivers.hpp) against libcint, with every contraction written as a plain loop here.
//   * A[g][mu][nu] = (mu nu | 1/|r - r_g|): libcint int1e_rinv with env[PTR_RINV_ORIG] = r_g. omega > 0 (erf):
//     libcint's Gaussian-charge model env[PTR_RINV_ZETA] = omega^2 (identity checked below on s primitives against
//     the closed form); omega < 0 (erfc): libcint(0) - libcint(zeta = omega^2), as the adapter does.
//   * Points: on nuclei, 1e-6 bohr from nuclei, 50 bohr away, random; 300 points = 2 blocks of 128 + 44.
//   * multipole(b, O, order 3 / 4): int1e_rrr / int1e_rrrr, component mapping and origin as test_one_electron_fast.cpp.
// Tolerance: |d| <= 1e-12 + 1e-10 |ref| per element (+ threshold-tied allowance for screened runs).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "bite/basis_io.hpp"
#include "bite/drivers.hpp"
#include "bite/point_potential.hpp"
#include "libcint_adapter.hpp"
// libcint_adapter.hpp must come BEFORE cint.h (function-like macros atm/bas clash with its members)
#include "ref/libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using P3 = std::array<double, 3>;
constexpr double kPi = 3.14159265358979323846;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

// libcint arrays copied out of the adapter's environment; calls made directly (zeta is not wrapped there)
struct Cint {
  const Basis& b;
  std::vector<int> atmv, basv;
  Vec env;
  explicit Cint(const ref::CintEnv& e) : b(e.basis(0)), atmv((e.atm)()), basv((e.bas)()), env(e.env()) {}
  bool sph() const { return b.angular() == Angular::Spherical; }
  // all (mu nu) with 1/|r-origin| of range-separation parameter zeta (0: plain Coulomb); layout [mu][nu]
  Vec rinv(const P3& origin, double zeta) {
    return blocks(origin, zeta, 1, sph() ? int1e_rinv_sph : int1e_rinv_cart);
  }
  Vec hessian(const P3& origin, double zeta) {
    const Vec aa = blocks(origin, zeta, 9, sph() ? int1e_ipiprinv_sph : int1e_ipiprinv_cart);
    const Vec ab = blocks(origin, zeta, 9, sph() ? int1e_iprinvip_sph : int1e_iprinvip_cart);
    const std::size_t n = b.nbf(), n2 = n * n;
    Vec H(6 * n2);
    const std::size_t components[] = {0, 1, 2, 4, 5, 8};
    // d_C = -(d_A + d_B). AO transposition supplies BB and BA.
    for (std::size_t c = 0; c < 6; ++c)
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          const std::size_t a = components[c] * n2 + i * n + j, t = components[c] * n2 + j * n + i;
          H[c * n2 + i * n + j] = aa[a] + aa[t] + ab[a] + ab[t];
        }
    return H;
  }
  Vec blocks(const P3& origin, double zeta, std::size_t ncomp, CINTIntegralFunction* integral) {
    for (int d = 0; d < 3; ++d) env[PTR_RINV_ORIG + d] = origin[static_cast<std::size_t>(d)];
    env[PTR_RINV_ZETA] = zeta;
    const std::size_t n = b.nbf();
    Vec A(ncomp * n * n), raw;
    for (std::size_t i = 0; i < b.nshell(); ++i)
      for (std::size_t j = 0; j < b.nshell(); ++j) {
        const ShellView si = b.shell(i), sj = b.shell(j);
        const std::size_t da = static_cast<std::size_t>(si.nfunc), db = static_cast<std::size_t>(sj.nfunc);
        raw.assign(ncomp * da * db, 0.0);
        int shls[2] = {static_cast<int>(i), static_cast<int>(j)};
        integral(raw.data(), nullptr, shls, atmv.data(), static_cast<int>(atmv.size() / 6),
                 basv.data(), static_cast<int>(basv.size() / 8), env.data(), nullptr, nullptr);
        for (std::size_t c = 0; c < ncomp; ++c)
          for (std::size_t x = 0; x < da; ++x)
            for (std::size_t y = 0; y < db; ++y)
              A[(c * n + si.offset + x) * n + sj.offset + y] = raw[(c * db + y) * da + x];
      }
    return A;
  }
};

// ---- identity: erf(sqrt(zeta) r)/r == libcint rinv with zeta, on s primitives ---------------------
double boys0(double t) { return t < 1e-14 ? 1.0 : 0.5 * std::sqrt(kPi / t) * std::erf(std::sqrt(t)); }

Shell s_prim(double e, P3 c) {
  Shell s;
  s.l = 0;
  s.center = c;
  s.exponents = {e};
  s.coefficients = {1.0};
  return s;
}

// ---- the test system -----------------------------------------------------------------------------
struct Sys {
  std::vector<Atom> atoms = water();
  Basis basis;
  std::size_t nbf;
  Vec pts;  // 3 npts
  Vec F;    // npts x nbf
  Vec A0, Az;  // libcint, [g][mu][nu]: zeta = 0 and zeta = omega^2
  static constexpr double w = 0.4;
  explicit Sys(Angular ang, std::size_t npts) : basis(make_basis(atoms, load("def2-tzvp"), ang)), nbf(basis.nbf()) {
    std::mt19937_64 rng(77 + static_cast<unsigned>(ang));
    bite::testing::uniform_real_distribution<double> ux(-4.0, 4.0), uf(-1.0, 1.0);
    auto add = [&](P3 p) { pts.insert(pts.end(), p.begin(), p.end()); };
    for (const Atom& a : atoms) add(a.position);                                         // on nuclei
    for (const Atom& a : atoms) add({a.position[0] + 1e-6, a.position[1], a.position[2]});  // 1e-6 bohr away
    add({50, 0, 0});
    add({0, -50, 0});
    add({-28.9, 28.9, 28.9});
    while (pts.size() < 3 * npts) add({ux(rng), ux(rng), ux(rng)});
    F.resize(npts * nbf);
    for (double& f : F) f = uf(rng);
    ref::CintEnv env({&basis});
    Cint c(env);
    A0.reserve(npts * nbf * nbf);
    Az.reserve(npts * nbf * nbf);
    for (std::size_t g = 0; g < npts; ++g) {
      const P3 p = {pts[3 * g], pts[3 * g + 1], pts[3 * g + 2]};
      const Vec a = c.rinv(p, 0.0), b = c.rinv(p, w * w);
      A0.insert(A0.end(), a.begin(), a.end());
      Az.insert(Az.end(), b.begin(), b.end());
    }
  }
  std::size_t npts() const { return pts.size() / 3; }
  Vec ref_A(double omega) const {
    if (omega == 0.0) return A0;
    Vec r = Az;  // erf
    if (omega < 0.0)
      for (std::size_t i = 0; i < r.size(); ++i) r[i] = A0[i] - Az[i];  // erfc
    return r;
  }
  // plain loops: G[g][mu] = sum_nu A[g][mu][nu] F[g][nu]
  Vec ref_G(const Vec& A) const {
    Vec G(npts() * nbf, 0.0);
    for (std::size_t g = 0; g < npts(); ++g)
      for (std::size_t m = 0; m < nbf; ++m) {
        double s = 0.0;
        for (std::size_t n = 0; n < nbf; ++n) s += A[(g * nbf + m) * nbf + n] * F[g * nbf + n];
        G[g * nbf + m] = s;
      }
    return G;
  }
};

ExecOptions opts(int nt, double omega, const Screening& s) {
  ExecOptions o;
  o.nthreads = nt;
  o.omega = omega;
  o.screening = s;
  return o;
}

Screening thr(double t) {
  Screening s;
  s.threshold = t;
  return s;
}

void run(const Sys& S, const char* tag) {
  for (double omega : {0.0, Sys::w, -Sys::w}) {
    const Vec A = S.ref_A(omega), G = S.ref_G(A);
    for (double t : {-1.0, 1e-14, 1e-8}) {  // -1: Screening::off()
      const Screening sc = t < 0 ? Screening::off() : thr(t);
      // stated allowance: screened-out terms are each < threshold (point_potential) / nbf * threshold (contract)
      const double allowA = t < 0 ? 0.0 : t, allowG = t < 0 ? 0.0 : static_cast<double>(S.nbf) * t;
      Vec a1, g1;
      for (int nt : {1, 4}) {
        const Vec a = point_potential(S.basis, S.pts, opts(nt, omega, sc));
        const Vec g = contract_point_potential(S.basis, S.pts, S.F, opts(nt, omega, sc));
        const CompareResult ra = compare(a, A, 1e-12 + allowA, 1e-10), rg = compare(g, G, 1e-12 + allowG, 1e-10);
        INFO(tag << " omega=" << omega << " thr=" << t << " nt=" << nt);
        INFO("A: " << describe(ra, a, A));
        INFO("G: " << describe(rg, g, G));
        CHECK(ra.ok);
        CHECK(rg.ok);
        std::printf("[ref point_potential] %s omega=%+.1f thr=%g nt=%d  max|dA|=%.2e  max|dG|=%.2e\n", tag, omega, t, nt,
                    ra.max_abs, rg.max_abs);
        if (nt == 1) {
          a1 = a;
          g1 = g;
        } else {
          CHECK(a == a1);  // header: bit-identical for every thread count
          CHECK(g == g1);
        }
      }
    }
  }
}

}  // namespace

TEST_CASE("point_potential_hessian vs libcint centre derivatives for Coulomb, erf and erfc") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis = make_basis(water(), load("cc-pvtz"), angular);
    const ref::CintEnv env({&basis});
    Cint ref(env);
    const std::array<P3, 3> samples = {{{0.0, 0.0, 0.0}, {0.35, -0.5, 0.8}, {12.0, 8.0, 9.0}}};
    Vec points;
    for (std::size_t g = 0; g < 129; ++g)
      points.insert(points.end(), samples[g % samples.size()].begin(), samples[g % samples.size()].end());
    const std::size_t nb = basis.nbf(), stride = 6 * nb * nb;
    Vec density(nb * nb);
    for (std::size_t i = 0; i < density.size(); ++i) density[i] = std::sin(0.37 * static_cast<double>(i));
    for (const double omega : {0.0, 0.4, -0.4}) {
      const auto got = point_potential_hessian(basis, points, opts(1, omega, {}));
      REQUIRE(got.size() == 129 * stride);
      CHECK(got == point_potential_hessian(basis, points, opts(4, omega, {})));
      const auto field = contract_point_potential_hessian(basis, points, density, opts(1, omega, {}));
      REQUIRE(field.size() == 129 * 6);
      CHECK(field == contract_point_potential_hessian(basis, points, density, opts(4, omega, {})));
      for (std::size_t g : {0, 1, 128}) {
        CAPTURE(g);
        CAPTURE(omega);
        auto expected = ref.hessian(samples[g % samples.size()], omega < 0.0 ? 0.0 : omega * omega);
        if (omega < 0.0) {
          const auto erf = ref.hessian(samples[g % samples.size()], omega * omega);
          for (std::size_t i = 0; i < stride; ++i) expected[i] -= erf[i];
        }
        double error = 0.0;
        for (std::size_t i = 0; i < stride; ++i) {
          const double actual = got[g * stride + i];
          error = std::max(error, std::abs(actual - expected[i]) / (1e-11 + 1e-10 * std::abs(expected[i])));
        }
        CHECK(error < 1.0);
        for (std::size_t c = 0; c < 6; ++c) {
          const double value = std::inner_product(density.begin(), density.end(), expected.data() + c * nb * nb, 0.0);
          CHECK(std::abs(field[g * 6 + c] - value) <= 1e-11 + 1e-10 * std::abs(value));
        }
      }
    }
  }
}

TEST_CASE("COSX point-potential contraction gradient vs libcint centre derivatives") {
  const auto atoms = water();
  constexpr std::size_t np = 137;
  for (const Angular ang : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis = make_basis(atoms, load("def2-svp"), ang);
    const std::size_t n = basis.nbf();
    Cint ref(ref::CintEnv({&basis}));
    std::vector<std::size_t> atom(n);
    for (std::size_t s = 0; s < basis.nshell(); ++s) {
      const auto shell = basis.shell(s);
      std::fill_n(atom.begin() + shell.offset, shell.nfunc, static_cast<std::size_t>(shell.atom));
    }
    Vec points(np * 3), left(np * n), right(np * n);
    for (std::size_t g = 0; g < np; ++g) {
      for (std::size_t x = 0; x < 3; ++x)
        points[3 * g + x] = std::sin(0.13 * static_cast<double>(3 * g + x)) + atoms[g % atoms.size()].position[x];
      for (std::size_t i = 0; i < n; ++i) {
        left[g * n + i] = 0.1 * std::cos(static_cast<double>(g + 3 * i));
        right[g * n + i] = 0.2 * std::sin(static_cast<double>(2 * g + i));
      }
    }
    for (double omega : {0.0, 0.4, -0.4}) {
      Vec atom_ref(3 * atoms.size(), 0.0), point_ref(points.size(), 0.0);
      auto ip = ang == Angular::Spherical ? int1e_iprinv_sph : int1e_iprinv_cart;
      for (std::size_t g = 0; g < np; ++g) {
        const P3 point{points[3 * g], points[3 * g + 1], points[3 * g + 2]};
        Vec first = ref.blocks(point, omega > 0 ? omega * omega : 0.0, 3, ip);
        if (omega < 0) {
          const Vec erf = ref.blocks(point, omega * omega, 3, ip);
          for (std::size_t k = 0; k < first.size(); ++k) first[k] -= erf[k];
        }
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
              const double w = (left[g * n + i] * right[g * n + j] + right[g * n + i] * left[g * n + j]);
              // libcint differentiates the electron coordinate, opposite to the AO centre.
              const double centre = -w * first[(x * n + i) * n + j];
              atom_ref[3 * atom[i] + x] += centre;
              point_ref[3 * g + x] -= centre;
            }
      }
      Vec ga(atom_ref.size(), 1.0), gp(point_ref.size(), 1.0), ga_mt(ga.size()), gp_mt(gp.size());
      ExecOptions opt{.nthreads = 1, .omega = omega};
      contract_point_potential_gradient(basis, points, left, right, ga, gp, opt);
      opt.nthreads = 4;
      contract_point_potential_gradient(basis, points, left, right, ga_mt, gp_mt, opt);
      CAPTURE(omega);
      CHECK(compare(ga, atom_ref, 1e-11, 1e-10).ok);
      CHECK(compare(gp, point_ref, 1e-11, 1e-10).ok);
      CHECK(ga == ga_mt);
      CHECK(gp == gp_mt);
    }
  }
}

TEST_CASE("libcint rinv with zeta = omega^2 is erf(omega r)/r (closed form, s primitives)") {
  const Basis b({s_prim(0.9, {0.1, -0.3, 0.2}), s_prim(0.35, {1.0, 0.4, -0.5})}, Angular::Spherical, Normalization::Raw);
  ref::CintEnv e({&b});
  Cint c(e);
  const P3 C = {0.3, 0.8, -0.6};
  const double w = 0.7, ea = 0.9, eb = 0.35, p = ea + eb;
  // overlap from libcint for the same shells (normalisation-independent ratio V/S)
  Vec ov(4), raw(1);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      int shls[2] = {i, j};
      int1e_ovlp_sph(raw.data(), nullptr, shls, c.atmv.data(), 2, c.basv.data(), 2, c.env.data(), nullptr, nullptr);
      ov[static_cast<std::size_t>(2 * i + j)] = raw[0];
    }
  const Vec V = c.rinv(C, w * w), V0 = c.rinv(C, 0.0);
  // only the (0,1) element has two DIFFERENT primitives with known exponents ea (shell 0), eb (shell 1)
  const P3 A = {0.1, -0.3, 0.2}, B = {1.0, 0.4, -0.5};
  P3 Pc;
  double R2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    Pc[static_cast<std::size_t>(d)] = (ea * A[static_cast<std::size_t>(d)] + eb * B[static_cast<std::size_t>(d)]) / p;
    R2 += (Pc[static_cast<std::size_t>(d)] - C[static_cast<std::size_t>(d)]) * (Pc[static_cast<std::size_t>(d)] - C[static_cast<std::size_t>(d)]);
  }
  const double z2 = w * w;
  const double exact_erf = 2.0 * std::sqrt(p / kPi) * std::sqrt(z2 / (p + z2)) * boys0(p * z2 / (p + z2) * R2);
  const double exact_0 = 2.0 * std::sqrt(p / kPi) * boys0(p * R2);
  const double r_erf = V[1] / ov[1], r_0 = V0[1] / ov[1];
  INFO("erf ratio " << r_erf << " vs " << exact_erf << "; plain " << r_0 << " vs " << exact_0);
  CHECK(std::abs(r_erf - exact_erf) <= 1e-12 * exact_erf);
  CHECK(std::abs(r_0 - exact_0) <= 1e-12 * exact_0);
}

TEST_CASE("point_potential / contract_point_potential vs libcint: water def2-TZVP (d, f), spherical") {
  const Sys S(Angular::Spherical, 300);
  REQUIRE(S.npts() % 128 != 0);
  run(S, "sph");
}

TEST_CASE("point_potential / contract_point_potential vs libcint: water def2-TZVP, cartesian, 130 points") {
  const Sys S(Angular::Cartesian, 130);  // 128 + 2: single-point tail block
  run(S, "cart");
}

namespace {

// ---- libcint multipoles of order 3 / 4 (mapping as in test_one_electron_fast.cpp) -----------------
Vec cint_multipole_matrix(const Basis& b, const P3& o, int order) {
  ref::CintEnv e({&b});
  Cint c(e);
  for (int d = 0; d < 3; ++d) c.env[PTR_COMMON_ORIG + d] = o[static_cast<std::size_t>(d)];
  const std::size_t n = b.nbf();
  const int nc = (order + 1) * (order + 2) / 2;
  Vec m(static_cast<std::size_t>(nc) * n * n), raw;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView si = b.shell(i), sj = b.shell(j);
      const std::size_t da = static_cast<std::size_t>(si.nfunc), db = static_cast<std::size_t>(sj.nfunc);
      raw.assign((order == 3 ? 27u : 81u) * da * db, 0.0);
      int shls[2] = {static_cast<int>(i), static_cast<int>(j)};
      CINTIntegralFunction* f = order == 3 ? (c.sph() ? int1e_rrr_sph : int1e_rrr_cart)
                                           : (c.sph() ? int1e_rrrr_sph : int1e_rrrr_cart);
      f(raw.data(), nullptr, shls, c.atmv.data(), static_cast<int>(c.atmv.size() / 6), c.basv.data(),
        static_cast<int>(c.basv.size() / 8), c.env.data(), nullptr, nullptr);
      for (int k = 0; k < nc; ++k) {
        int p[3];
        cart_powers(order, k, p[0], p[1], p[2]);
        int comp = 0;  // sorted axis list x^ex y^ey z^ez -> libcint component 3^(order-1) i + ...
        for (int d = 0; d < 3; ++d)
          for (int q = 0; q < p[d]; ++q) comp = comp * 3 + d;
        for (std::size_t x = 0; x < da; ++x)
          for (std::size_t y = 0; y < db; ++y)
            m[(static_cast<std::size_t>(k) * n + si.offset + x) * n + sj.offset + y] =
                raw[static_cast<std::size_t>(comp) * da * db + x + da * y];
      }
    }
  return m;
}

}  // namespace

TEST_CASE("multipole driver orders 3, 4 vs libcint int1e_rrr / int1e_rrrr: water cc-pVTZ (d, f), origin != 0") {
  const BasisSet tz = load("cc-pvtz");
  const P3 o = {0.27, -0.61, 0.95};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(water(), tz, ang);
    for (int order : {3, 4}) {
      const Vec ref = cint_multipole_matrix(b, o, order);
      for (int nt : {1, 4}) {
        ExecOptions opt;
        opt.nthreads = nt;
        const Vec ours = multipole(b, o, order, opt);
        const CompareResult r = compare(ours, ref);
        INFO("order " << order << (ang == Angular::Spherical ? " sph" : " cart") << " nt=" << nt << ": "
                      << describe(r, ours, ref));
        CHECK(r.ok);
        std::printf("[ref point_potential] multipole order %d %s nt=%d max|d|=%.2e\n", order,
                    ang == Angular::Spherical ? "sph" : "cart", nt, r.max_abs);
      }
    }
  }
}
