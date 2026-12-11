// overlap_hessian / kinetic_hessian against libcint, nothing from BITE on the reference side but the basis:
//  (1) a 5-point central difference (h = 1e-3 bohr) of the gradient contracted in a plain loop from libcint's FIRST
//      derivatives int1e_ipovlp / int1e_ipkin (reference/libcint_adapter_deriv.hpp), tolerance 1e-9 max|H| (the FD
//      criterion of tests/properties/test_hessian_1e.cpp); molecular bases only: for the synthetic l <= 8 shells the
//      difference quotient amplifies the digit loss of libcint's gradient integrals at l = 8, 9 by 1/h (4.9e-7 of
//      max|H| measured), there the FD reference is BITE's own gradient (properties test, 4.8e-11);
//  (2) Hessians contracted in plain loops from libcint's SECOND-derivative integrals, every block directly (no
//      translational invariance, pairs on one atom included):
//        int1e_ipipovlp <nabla nabla a|b>      int1e_ipovlpip <nabla a|nabla b>
//        int1e_ipipkin  <nabla nabla a|T|b>    int1e_ipkinip  <nabla a|T|nabla b>      (T = 1/2 p.p)
//      Two electron-coordinate gradients give the centre derivatives with sign (+1). For each ordered shell pair
//      (I, J) and weight W_mn: H[aI aI] += W ipip(I, J), H[aJ aJ] += W ipip(J, I)^T, H[aI aJ] += W ipXip(I, J) and
//      its transpose to H[aJ aI]. Tolerance 1e-10 max|H| for the overlap of the molecules; 1e-8 max|H| for the
//      kinetic energy and for the synthetic l <= 8 shells, where libcint's second-derivative integrals lose digits:
//      measured 5e-10 to 4e-9 against BITE, while (1) puts BITE within 1e-11 of the derivative of libcint's own
//      gradient (docs/verification.md; libcint's digit loss at high L: docs/libcint_accuracy_notes.md);
//  (3) in (2), the pairs on one atom (which overlap_hessian skips) sum to zero within 1e-13 of the sum of the
//      magnitudes of their terms.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "common/compare.hpp"
#include "common/hess_fd_1e.hpp"
#include "common/molecules.hpp"
#include "libcint_adapter.hpp"
#include "libcint_adapter_deriv.hpp"
#include "ref/libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec random_matrix(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

// libcint 9-component block of shells (I, J): r[c][j][i] (first index fastest), c = 3 u + v
Vec lc_block(const ref::CintEnv& env, CINTIntegralFunction* f, std::size_t I, std::size_t J) {
  const Basis& b = env.basis(0);
  int shls[4] = {env.shell_index(0, I), env.shell_index(0, J), 0, 0};
  Vec r(9 * static_cast<std::size_t>(b.shell(I).nfunc) * static_cast<std::size_t>(b.shell(J).nfunc), 0.0);
  f(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(), const_cast<int*>((env.bas)().data()),
    env.nbas(), const_cast<double*>((env.env)().data()), nullptr, nullptr);
  return r;
}

// H: pairs on two different atoms; same: pairs on one atom (cancel to zero in exact arithmetic), mag: sum of the
// magnitudes of the same-atom terms per element (the scale of their rounding)
struct RefH {
  Vec H, same, mag;
};

RefH ref_hessian(const Basis& b, const Vec& W, int natom, CINTIntegralFunction* ipip, CINTIntegralFunction* ipXip) {
  const ref::CintEnv env({&b});
  const std::size_t n = b.nbf(), n3 = 3 * static_cast<std::size_t>(natom);
  RefH r{Vec(n3 * n3, 0.0), Vec(n3 * n3, 0.0), Vec(n3 * n3, 0.0)};
  for (std::size_t I = 0; I < b.nshell(); ++I)
    for (std::size_t J = 0; J < b.nshell(); ++J) {
      const ShellView si = b.shell(I), sj = b.shell(J);
      const std::size_t di = static_cast<std::size_t>(si.nfunc), dj = static_cast<std::size_t>(sj.nfunc), blk = di * dj;
      const std::size_t ai = 3 * static_cast<std::size_t>(si.atom), aj = 3 * static_cast<std::size_t>(sj.atom);
      const bool one = si.atom == sj.atom;
      Vec& H = one ? r.same : r.H;
      const Vec AA = lc_block(env, ipip, I, J), BB = lc_block(env, ipip, J, I), AB = lc_block(env, ipXip, I, J);
      for (std::size_t x = 0; x < di; ++x)
        for (std::size_t y = 0; y < dj; ++y) {
          const double w = W[(si.offset + x) * n + sj.offset + y];
          for (std::size_t u = 0; u < 3; ++u)
            for (std::size_t v = 0; v < 3; ++v) {
              const std::size_t c = 3 * u + v;
              const double aa = w * AA[c * blk + y * di + x], bb = w * BB[c * blk + x * dj + y];
              const double ab = w * AB[c * blk + y * di + x];
              H[(ai + u) * n3 + ai + v] += aa;
              H[(aj + u) * n3 + aj + v] += bb;
              H[(ai + u) * n3 + aj + v] += ab;
              H[(aj + v) * n3 + ai + u] += ab;
              if (one) r.mag[(ai + u) * n3 + ai + v] += std::abs(aa) + std::abs(bb) + 2 * std::abs(ab);
            }
        }
    }
  return r;
}

// gradient [natom][3] = sum W_mn dX_mn/dR from libcint's ip1 tensor T[x][m][n] (= d/d centre of m, symmetric X):
// the centre of n uses T[x][n][m]
Vec lc_gradient(const Basis& b, const Vec& T, const Vec& W, int natom) {
  const std::size_t n = b.nbf();
  std::vector<std::size_t> at(n);
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) at[v.offset + static_cast<std::size_t>(f)] = static_cast<std::size_t>(v.atom);
  }
  Vec g(3 * static_cast<std::size_t>(natom), 0.0);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t m = 0; m < n; ++m)
      for (std::size_t v = 0; v < n; ++v) {
        g[3 * at[m] + x] += W[m * n + v] * T[(x * n + m) * n + v];
        g[3 * at[v] + x] += W[m * n + v] * T[(x * n + v) * n + m];
      }
  return g;
}

// four different heavy atoms (C, O, N, F) + 2 H
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

// three atoms, several generally contracted shells each, l = 0..8
Basis synthetic(Angular ang) {
  struct Spec {
    int atom, l, nprim, ncontr;
  };
  const Spec specs[] = {{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {0, 8, 1, 1}, {1, 2, 2, 2}, {1, 3, 1, 1},
                        {1, 6, 2, 1}, {2, 5, 2, 1}, {2, 7, 1, 1}, {2, 1, 3, 2}};
  const double pos[3][3] = {{0.0, 0.0, 0.0}, {1.4, 0.3, -0.2}, {-0.5, 1.6, 0.9}};
  std::mt19937_64 rng(815);
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.1), std::log(30.0));
  bite::testing::uniform_real_distribution<double> uc(0.2, 1.0);
  std::vector<Shell> s;
  for (const Spec& sp : specs) {
    Shell sh;
    sh.l = sp.l;
    sh.atom = sp.atom;
    sh.ncontr = sp.ncontr;
    sh.center = {pos[sp.atom][0], pos[sp.atom][1], pos[sp.atom][2]};
    for (int p = 0; p < sp.nprim; ++p) {
      const double e = std::exp(ulog(rng));
      sh.exponents.push_back(e);
    }
    for (int k = 0; k < sp.nprim * sp.ncontr; ++k) {
      const double c = uc(rng);
      sh.coefficients.push_back(c);
    }
    s.push_back(sh);
  }
  return Basis(s, ang);
}

}  // namespace

TEST_CASE("ref hessians: overlap_hessian / kinetic_hessian vs libcint (water, COFNH2, synthetic l<=8)") {
  struct C {
    std::string name;
    Basis b;
    int natom;
    bool synthetic;
  };
  std::vector<C> cs;
  const BasisSet qz = load("cc-pvqz"), tz = load("cc-pvtz");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string t = ang == Angular::Spherical ? " sph" : " cart";
    cs.push_back({"water/cc-pVQZ" + t, make_basis(water(), qz, ang), 3, false});
    cs.push_back({"COFNH2/cc-pVTZ" + t, make_basis(cofn(), tz, ang), 6, false});
    cs.push_back({"synthetic l<=8" + t, synthetic(ang), 3, true});
  }
  unsigned seed = 900;
  for (const C& c : cs) {
    const bool sph = c.b.angular() == Angular::Spherical;
    const Vec W = random_matrix(c.b.nbf(), ++seed);  // not symmetric
    const std::vector<Shell> shells(c.b.input_shells().begin(), c.b.input_shells().end());
    for (int kind = 0; kind < 2; ++kind) {
      const char* what = kind == 0 ? "overlap_hessian" : "kinetic_hessian";
      const std::string label = c.name + " N=" + std::to_string(c.b.nbf()) + " " + what;
      const Vec H = kind == 0 ? overlap_hessian(c.b, W) : kinetic_hessian(c.b, W);
      double scale = 0.0;
      for (double x : H) scale = std::max(scale, std::abs(x));
      REQUIRE(scale > 0.0);

      // (1) FD of libcint's gradient (molecular bases)
      const Vec F = c.synthetic ? H : fd_hessian_of_gradient(shells, c.natom, 1e-3, [&](const std::vector<Shell>& s) {
        const Basis m(s, c.b.angular());
        return lc_gradient(m, kind == 0 ? ref::overlap_deriv(m) : ref::kinetic_deriv(m), W, c.natom);
      });
      const CompareResult rf = compare(H, F, 1e-9 * scale, 0.0);

      // (2), (3) libcint second-derivative integrals
      CINTIntegralFunction* ipip = kind == 0 ? (sph ? int1e_ipipovlp_sph : int1e_ipipovlp_cart)
                                             : (sph ? int1e_ipipkin_sph : int1e_ipipkin_cart);
      CINTIntegralFunction* ipXip = kind == 0 ? (sph ? int1e_ipovlpip_sph : int1e_ipovlpip_cart)
                                              : (sph ? int1e_ipkinip_sph : int1e_ipkinip_cart);
      const RefH ref = ref_hessian(c.b, W, c.natom, ipip, ipXip);
      Vec R = ref.H;
      double same = 0.0, mag = 0.0;
      for (std::size_t e = 0; e < R.size(); ++e) {
        R[e] += ref.same[e];
        same = std::max(same, std::abs(ref.same[e]));
        mag = std::max(mag, ref.mag[e]);
      }
      const double tol2 = (kind == 0 && !c.synthetic) ? 1e-10 : 1e-8;
      const CompareResult r2 = compare(H, R, tol2 * scale, 0.0);
      std::printf("[ref_hessian_1e] %-44s FD(libcint grad) %.2e, libcint ipip/ipXip %.2e max|H| (max|H| %.3e); "
                  "same-atom sum %.1e of its terms\n",
                  label.c_str(), rf.max_abs / scale, r2.max_abs / scale, scale, same / mag);
      INFO(label << " vs FD of the libcint gradient: " << describe(rf, H, F));
      CHECK(rf.ok);
      INFO(label << " vs libcint second-derivative integrals: " << describe(r2, H, R));
      CHECK(r2.ok);
      INFO(label << ": same-atom pairs " << same << " of " << mag);
      CHECK(same <= 1e-13 * mag);
    }
  }
}
