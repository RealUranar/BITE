// Invariance and symmetry properties of the derivative blocks (no libcint):
//  * translational invariance: the derivatives with respect to all centres, each computed DIRECTLY (single-
//    centre masks, no invariance shortcut), sum to zero (to 1e-11 of the block scale);
//  * two-centre classes: d/dA of (a,b) computed directly equals minus the transposed d/dA of (b,a) computed
//    directly (equal l, where the kernel's invariance shortcut picks different centres);
//  * coincident centres: all functions on one centre (an atom), same checks;
//  * (P|Q) ip1 tensor is antisymmetric: out[x][Q][P] = -out[x][P][Q].
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "bite/derivatives.hpp"
#include "integrals/deriv_kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}
std::size_t dim(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }
const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

// sum over centres of [ncen][3][blk] blocks given as separate direct computations
void check_sum_zero(const std::string& label, const std::vector<Vec>& per_centre) {
  const std::size_t n = per_centre[0].size();
  Vec sum(n, 0.0);
  double S = 0.0;
  for (const Vec& v : per_centre) {
    REQUIRE(v.size() == n);
    S = std::max(S, maxabs(v));
    for (std::size_t i = 0; i < n; ++i) sum[i] += v[i];
  }
  INFO(label << ": max|sum over centres| = " << maxabs(sum) << ", scale " << S);
  CHECK(maxabs(sum) <= 1e-11 * S + 1e-13);  // floor: blocks that vanish analytically (parity)
}

}  // namespace

TEST_CASE("deriv invariance: three- and four-centre classes, direct single-centre blocks sum to zero") {
  std::mt19937_64 rng(501);
  bite::testing::uniform_int_distribution<int> ul(0, 4), unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  const double omegas[] = {0.0, 0.3, -0.3};
  for (int t = 0; t < 24; ++t) {
    const Angular ang = t % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
    const double omega = omegas[t % 3];
    std::vector<Shell> sh;
    for (int i = 0; i < 4; ++i) sh.push_back(random_shell(rng, {i == 2 ? ul(rng) + 2 : ul(rng) % 3, unp(rng), unc(rng)}));
    const bool one_centre = t % 6 == 5;  // all functions on one atom
    if (one_centre)
      for (auto& s : sh) s.center = sh[0].center;
    const Basis b(sh, ang);
    const ShellView s0 = b.shell(0), s1 = b.shell(1), s2 = b.shell(2), s3 = b.shell(3);
    const std::string l = "(" + std::to_string(s0.l) + std::to_string(s1.l) + std::to_string(s2.l) + std::to_string(s3.l) +
                          ") " + an(ang) + " omega " + std::to_string(omega) + (one_centre ? " one centre" : "");
    const std::size_t n3 = 3 * dim(s0, ang) * dim(s1, ang) * dim(s2, ang), n4 = n3 * dim(s3, ang);
    std::vector<Vec> c3(3, Vec(n3)), o3(3, Vec(n3)), c4(4, Vec(n4));
    for (unsigned c = 0; c < 3; ++c) {
      kernel::coulomb_3c_deriv(s0, s1, s2, omega, ang, 1u << c, ws, c3[c].data());
      kernel::overlap_3c_deriv(s0, s1, s2, ang, 1u << c, ws, o3[c].data());
    }
    for (unsigned c = 0; c < 4; ++c) kernel::coulomb_4c_deriv(s0, s1, s2, s3, omega, ang, 1u << c, ws, c4[c].data());
    check_sum_zero("(ab|c) " + l, c3);
    check_sum_zero("<abc> " + l, o3);
    check_sum_zero("(ab|cd) " + l, c4);
  }
}

TEST_CASE("deriv invariance: two-centre classes, d/dA(a,b) = -[d/dA(b,a)]^T with both computed directly") {
  std::mt19937_64 rng(502);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  int t = 0;
  for (int l = 0; l <= 5; ++l)
    for (int rep = 0; rep < 2; ++rep, ++t) {
      const Angular ang = t % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
      std::vector<Shell> sh = {random_shell(rng, {l, unp(rng), unc(rng)}), random_shell(rng, {l, unp(rng), unc(rng)})};
      if (rep == 1) sh[1].center = sh[0].center;
      const Basis b(sh, ang);
      const ShellView a = b.shell(0), c = b.shell(1);
      const std::size_t da = dim(a, ang), dc = dim(c, ang), n = da * dc;
      Vec ab(6 * n), ba(6 * n);
      auto run = [&](const char* what, auto&& fn) {
        fn(a, c, ab.data());  // equal l: centre A direct, B by invariance
        fn(c, a, ba.data());  // equal l: centre A (= shell c) direct
        Vec x(3 * n), y(3 * n);
        for (std::size_t k = 0; k < 3; ++k)
          for (std::size_t i = 0; i < da; ++i)
            for (std::size_t j = 0; j < dc; ++j) {
              x[(k * da + i) * dc + j] = ab[(k * da + i) * dc + j];
              y[(k * da + i) * dc + j] = ba[(k * dc + j) * da + i];  // d/dA_c of (c,a), transposed
            }
        check_sum_zero(std::string(what) + " l=" + std::to_string(l) + " " + an(ang) + (rep ? " same centre" : ""), {x, y});
        // B block of (a,b) is exactly -A block (invariance shortcut, exact negation)
        bool exact = true;
        for (std::size_t e = 0; e < 3 * n; ++e) exact = exact && ab[3 * n + e] == -ab[e];
        CHECK(exact);
      };
      run("overlap", [&](const ShellView& p, const ShellView& q, double* o) { kernel::overlap_deriv(p, q, ang, ws, o); });
      run("kinetic", [&](const ShellView& p, const ShellView& q, double* o) { kernel::kinetic_deriv(p, q, ang, ws, o); });
      for (double omega : {0.0, 0.3, -0.3})
        run(("(a|b) omega " + std::to_string(omega)).c_str(),
            [&](const ShellView& p, const ShellView& q, double* o) { kernel::coulomb_2c_deriv(p, q, omega, ang, ws, o); });
      // nuclear: A + B + charges = 0 with the charges' derivatives from the per-charge invariance; the A and B
      // parts are computed directly (operator not translation invariant), so this checks A and B jointly
      const std::vector<PointCharge> q = {{1.1, {0.5, -0.2, 0.3}}, {0.4, sh[0].center}};
      Vec nv((2 + q.size()) * 3 * n);
      kernel::nuclear_deriv_all(a, c, q, ang, ws, nv.data());
      std::vector<Vec> parts;
      for (std::size_t k = 0; k < 2 + q.size(); ++k)
        parts.emplace_back(nv.begin() + static_cast<long>(k * 3 * n), nv.begin() + static_cast<long>((k + 1) * 3 * n));
      check_sum_zero("nuclear A + B + charges l=" + std::to_string(l), parts);
    }
}

TEST_CASE("deriv symmetry: (P|Q) ip1 tensor is antisymmetric, overlap ip1 on one atom antisymmetric") {
  std::mt19937_64 rng(503);
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::vector<Shell> sh;
    for (int l : {0, 1, 2, 3, 2, 4}) sh.push_back(random_shell(rng, l, 2, l % 2 + 1));
    const Basis aux(sh, ang);
    const std::size_t m = aux.nbf();
    const Vec J = coulomb_2c_deriv(aux);
    double asym = 0.0;
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t p = 0; p < m; ++p)
        for (std::size_t q = 0; q < m; ++q) asym = std::max(asym, std::abs(J[(x * m + p) * m + q] + J[(x * m + q) * m + p]));
    INFO("(P|Q) antisymmetry " << an(ang) << ": " << asym << " scale " << maxabs(J));
    CHECK(asym <= 1e-14 * maxabs(J));
    // all shells on one atom: dS/dA_mu (mu, nu) = -dS/dA_nu (nu, mu)
    for (auto& s : sh) s.center = sh[0].center;
    const Basis atom(sh, ang);
    const Vec S = overlap_deriv(atom);
    double as = 0.0;
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t p = 0; p < m; ++p)
        for (std::size_t q = 0; q < m; ++q) as = std::max(as, std::abs(S[(x * m + p) * m + q] + S[(x * m + q) * m + p]));
    INFO("one-atom overlap antisymmetry " << an(ang) << ": " << as << " scale " << maxabs(S));
    CHECK(as <= 1e-13 * maxabs(S) + 1e-16);
  }
}
