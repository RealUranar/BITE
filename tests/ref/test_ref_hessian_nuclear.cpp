// nuclear_hessian against libcint's second-derivative integrals, contracted in plain loops (nothing from BITE on the
// reference side but the basis):
//   function-function blocks, all charges at once (libcint atoms with integer charges appended to the environment;
//   libcint takes -|Z| for every atom, hence positive charges only):
//       int1e_ipipnuc <nabla nabla a|V|b>      int1e_ipnucip <nabla a|V|nabla b>
//   per charge k (rinv origin C_k, times -q_k):
//       int1e_ipiprinv <nabla nabla a|1/|r-C_k||b>      int1e_iprinvip <nabla a|1/|r-C_k||nabla b>
//   from which the blocks of the charge follow by translational invariance of each term:
//       AC_k = -(AA_k + AB_k),  BC_k = -(BA_k + BB_k),  CC_k = AA_k + AB_k + BA_k + BB_k.
// Two electron-coordinate gradients give the centre derivatives with sign (+1). For each ordered shell pair (I, J) and
// weight D_mn: H[aI aI] += D AA(I, J), H[aJ aJ] += D AA(J, I)^T, H[aI aJ] += D AB(I, J) (and its transpose), every pair
// included (pairs on one atom too). Systems: water/cc-pVQZ (s-g) and COFNH2/cc-pVTZ with the nuclei as charges plus
// a charge on a shell-less atom, synthetic l <= 8 shells; spherical and cartesian. Tolerance 1e-10 max|H| for the
// molecules, 1e-8 max|H| for the synthetic shells (libcint's digit loss at high l, as for ipipkin in
// test_ref_hessian_1e.cpp). The per-charge sums of ipiprinv / iprinvip also reproduce ipipnuc / ipnucip (checked).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "libcint_adapter.hpp"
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

// libcint environment of the basis with the charges appended as atoms (integer charges for the "nuc" integrals)
struct Env {
  std::vector<int> atm, bas;
  std::vector<double> env;
  const ref::CintEnv* ce;
};

Env make_env(const ref::CintEnv& ce, const std::vector<PointCharge>& q) {
  Env e{(ce.atm)(), (ce.bas)(), (ce.env)(), &ce};  // parenthesised: libcint defines function-like macros of these names
  for (const PointCharge& c : q) {
    REQUIRE(c.charge == std::round(c.charge));
    REQUIRE(c.charge > 0.0);  // libcint uses -|Z| (g1e.c)
    const std::size_t ia = e.atm.size() / ATM_SLOTS;
    e.atm.resize(e.atm.size() + ATM_SLOTS, 0);
    e.atm[ia * ATM_SLOTS + CHARGE_OF] = static_cast<int>(c.charge);
    e.atm[ia * ATM_SLOTS + PTR_COORD] = static_cast<int>(e.env.size());
    e.env.insert(e.env.end(), c.position.begin(), c.position.end());
  }
  return e;
}

// 9-component block of shells (I, J): r[c][j][i] (first index fastest), c = 3 u + v
Vec lc_block(Env& e, CINTIntegralFunction* f, std::size_t I, std::size_t J) {
  const Basis& b = e.ce->basis(0);
  int shls[4] = {e.ce->shell_index(0, I), e.ce->shell_index(0, J), 0, 0};
  Vec r(9 * static_cast<std::size_t>(b.shell(I).nfunc) * static_cast<std::size_t>(b.shell(J).nfunc), 0.0);
  f(r.data(), nullptr, shls, e.atm.data(), static_cast<int>(e.atm.size() / ATM_SLOTS), e.bas.data(),
    static_cast<int>(e.bas.size() / BAS_SLOTS), e.env.data(), nullptr, nullptr);
  return r;
}

struct Ref {
  Vec H;          // full reference
  double nucdev;  // max deviation of sum_k (-q_k) rinv blocks from the nuc blocks (contracted), relative
};

Ref reference(const Basis& b, const Vec& D, const std::vector<PointCharge>& q, const std::vector<int>& qa, int natom) {
  const bool sph = b.angular() == Angular::Spherical;
  const ref::CintEnv ce({&b});
  Env e = make_env(ce, q);
  CINTIntegralFunction* ipipnuc = sph ? int1e_ipipnuc_sph : int1e_ipipnuc_cart;
  CINTIntegralFunction* ipnucip = sph ? int1e_ipnucip_sph : int1e_ipnucip_cart;
  CINTIntegralFunction* ipiprinv = sph ? int1e_ipiprinv_sph : int1e_ipiprinv_cart;
  CINTIntegralFunction* iprinvip = sph ? int1e_iprinvip_sph : int1e_iprinvip_cart;
  const std::size_t n = b.nbf(), n3 = 3 * static_cast<std::size_t>(natom);
  Vec H(n3 * n3, 0.0), Hr(n3 * n3, 0.0);  // Hr: function-function part from the rinv blocks (consistency)
  for (std::size_t I = 0; I < b.nshell(); ++I)
    for (std::size_t J = 0; J < b.nshell(); ++J) {
      const ShellView si = b.shell(I), sj = b.shell(J);
      const std::size_t di = static_cast<std::size_t>(si.nfunc), dj = static_cast<std::size_t>(sj.nfunc), blk = di * dj;
      const std::size_t ai = 3 * static_cast<std::size_t>(si.atom), aj = 3 * static_cast<std::size_t>(sj.atom);
      // AA(I, J)[c][j][i], BB = AA(J, I)[c][i][j], AB(I, J)[c][j][i]
      auto place = [&](Vec& T, const Vec& AA, const Vec& BB, const Vec& AB, double s) {
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) {
            const double w = s * D[(si.offset + x) * n + sj.offset + y];
            for (std::size_t u = 0; u < 3; ++u)
              for (std::size_t v = 0; v < 3; ++v) {
                const std::size_t c = 3 * u + v;
                T[(ai + u) * n3 + ai + v] += w * AA[c * blk + y * di + x];
                T[(aj + u) * n3 + aj + v] += w * BB[c * blk + x * dj + y];
                T[(ai + u) * n3 + aj + v] += w * AB[c * blk + y * di + x];
                T[(aj + v) * n3 + ai + u] += w * AB[c * blk + y * di + x];
              }
          }
      };
      place(H, lc_block(e, ipipnuc, I, J), lc_block(e, ipipnuc, J, I), lc_block(e, ipnucip, I, J), 1.0);
      for (std::size_t k = 0; k < q.size(); ++k) {
        for (std::size_t d = 0; d < 3; ++d) e.env[PTR_RINV_ORIG + d] = q[k].position[d];
        const Vec AA = lc_block(e, ipiprinv, I, J), BB = lc_block(e, ipiprinv, J, I), AB = lc_block(e, iprinvip, I, J);
        const double mq = -q[k].charge;
        place(Hr, AA, BB, AB, mq);
        if (qa[k] < 0) continue;
        const std::size_t ac = 3 * static_cast<std::size_t>(qa[k]);
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) {
            const double w = mq * D[(si.offset + x) * n + sj.offset + y];
            for (std::size_t u = 0; u < 3; ++u)
              for (std::size_t v = 0; v < 3; ++v) {
                const std::size_t c = 3 * u + v, ct = 3 * v + u;
                const double aa = AA[c * blk + y * di + x], bb = BB[c * blk + x * dj + y];
                const double ab = AB[c * blk + y * di + x], ba = AB[ct * blk + y * di + x];  // d2/dB_u dA_v
                const double acv = -(aa + ab), bcv = -(ba + bb), cc = aa + ab + ba + bb;
                H[(ai + u) * n3 + ac + v] += w * acv;
                H[(ac + v) * n3 + ai + u] += w * acv;
                H[(aj + u) * n3 + ac + v] += w * bcv;
                H[(ac + v) * n3 + aj + u] += w * bcv;
                H[(ac + u) * n3 + ac + v] += w * cc;
              }
          }
      }
    }
  // consistency of the two libcint families: function-function part of nuc vs sum_k of rinv
  double dev = 0.0, sc = 0.0;
  {
    Vec Hn(n3 * n3, 0.0);
    for (std::size_t I = 0; I < b.nshell(); ++I)
      for (std::size_t J = 0; J < b.nshell(); ++J) {
        const ShellView si = b.shell(I), sj = b.shell(J);
        const std::size_t di = static_cast<std::size_t>(si.nfunc), dj = static_cast<std::size_t>(sj.nfunc), blk = di * dj;
        const std::size_t ai = 3 * static_cast<std::size_t>(si.atom), aj = 3 * static_cast<std::size_t>(sj.atom);
        const Vec AA = lc_block(e, ipipnuc, I, J), BB = lc_block(e, ipipnuc, J, I), AB = lc_block(e, ipnucip, I, J);
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) {
            const double w = D[(si.offset + x) * n + sj.offset + y];
            for (std::size_t u = 0; u < 3; ++u)
              for (std::size_t v = 0; v < 3; ++v) {
                const std::size_t c = 3 * u + v;
                Hn[(ai + u) * n3 + ai + v] += w * AA[c * blk + y * di + x];
                Hn[(aj + u) * n3 + aj + v] += w * BB[c * blk + x * dj + y];
                Hn[(ai + u) * n3 + aj + v] += w * AB[c * blk + y * di + x];
                Hn[(aj + v) * n3 + ai + u] += w * AB[c * blk + y * di + x];
              }
          }
      }
    for (std::size_t i = 0; i < n3 * n3; ++i) {
      dev = std::max(dev, std::abs(Hn[i] - Hr[i]));
      sc = std::max(sc, std::abs(Hn[i]));
    }
  }
  return {H, sc > 0.0 ? dev / sc : 0.0};
}

std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

// three atoms, general contractions, l = 0..8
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

TEST_CASE("ref hessians: nuclear_hessian vs libcint ipipnuc / ipnucip / ipiprinv / iprinvip") {
  struct C {
    std::string name;
    Basis b;
    std::vector<PointCharge> q;
    std::vector<int> qa;
    int natom;
    bool synthetic;
  };
  std::vector<C> cs;
  const BasisSet qz = load("cc-pvqz"), tz = load("cc-pvtz");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string t = ang == Angular::Spherical ? " sph" : " cart";
    std::vector<PointCharge> qw;
    for (const Atom& a : water()) qw.push_back({static_cast<double>(a.Z), a.position});
    cs.push_back({"water/cc-pVQZ" + t, make_basis(water(), qz, ang), qw, {0, 1, 2}, 3, false});
    std::vector<PointCharge> qc;
    for (const Atom& a : cofn()) qc.push_back({static_cast<double>(a.Z), a.position});
    qc.push_back({2.0, {0.7, 2.2, -1.3}});  // on shell-less atom 6
    qc.push_back({1.0, {-2.0, 0.4, 1.1}});  // fixed (-1)
    cs.push_back({"COFNH2/cc-pVTZ + 2" + t, make_basis(cofn(), tz, ang), qc, {0, 1, 2, 3, 4, 5, 6, -1}, 7, false});
    const std::vector<PointCharge> qs = {{3.0, {0.0, 0.0, 0.0}}, {2.0, {1.4, 0.3, -0.2}}, {1.0, {0.6, 0.9, 0.2}}};
    cs.push_back({"synthetic l<=8" + t, synthetic(ang), qs, {0, 1, 2}, 3, true});
  }
  unsigned seed = 1200;
  for (const C& c : cs) {
    const Vec D = random_matrix(c.b.nbf(), ++seed);  // not symmetric
    Vec H(9 * static_cast<std::size_t>(c.natom) * static_cast<std::size_t>(c.natom));
    nuclear_hessian(c.b, c.q, D.data(), c.qa, c.natom, H.data());
    double scale = 0.0;
    for (double x : H) scale = std::max(scale, std::abs(x));
    REQUIRE(scale > 0.0);
    const Ref r = reference(c.b, D, c.q, c.qa, c.natom);
    const double tol = c.synthetic ? 1e-8 : 1e-10;
    const CompareResult cr = compare(H, r.H, tol * scale, 0.0);
    const std::string label = c.name + " N=" + std::to_string(c.b.nbf());
    std::printf("[ref_hessian_nuclear] %-34s libcint %.2e max|H| (max|H| %.3e); sum_k rinv vs nuc %.1e\n", label.c_str(),
                cr.max_abs / scale, scale, r.nucdev);
    INFO(label << ": " << describe(cr, H, r.H));
    CHECK(cr.ok);
    CHECK(r.nucdev <= tol);
  }
}
