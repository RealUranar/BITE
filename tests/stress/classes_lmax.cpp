// gtoint_stress: maximum angular momentum (class "lmax"): one l = 10 block of every class against the oracle.
//
// Case k selects the class (k % 9): overlap, kinetic, nuclear, (10|10), (10 10|10), (10 10|10 0) with 1/r,
// erf (omega 0.3) and erfc (omega -0.3), int abc (10,10,10). Single primitives, random exponents 0.3..3 and
// centres within 1.5 bohr, spherical or cartesian. (10,10|10,10) is beyond the oracle's reach (prototype MD
// cost ~6e13 flops); it is checked against the Schwarz bound / symmetry in unit.test_stress_regressions.
#include <cmath>
#include <vector>

#include "gtoint/engine.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "oracle/kernels.hpp"
#include "oracle/ovl3_ref.hpp"
#include "oracle_util.hpp"
#include "stress_common.hpp"

namespace stress {
namespace {

namespace K = gtoint::kernel;
namespace O = gtoint::oracle;

Shell one(Rng& r, int l) {
  Shell s;
  s.l = l;
  s.center = {r.u(-1.5, 1.5), r.u(-1.5, 1.5), r.u(-1.5, 1.5)};
  s.exponents = {r.logu(0.3, 3.0)};
  s.coefficients = {1.0};
  return s;
}

void case_lmax(Ctx& cx, Rng& r) {
  const int kind = static_cast<int>(cx.k % 9);
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  static const char* names[9] = {"overlap", "kinetic", "nuclear", "2c", "3c", "4c-1r", "4c-erf", "4c-erfc", "ovl3c"};
  std::vector<Shell> sh;
  const int ns = kind <= 3 ? 2 : kind == 8 || kind == 4 ? 3 : 4;
  for (int i = 0; i < ns; ++i) sh.push_back(one(r, (kind >= 5 && kind <= 7 && i == 3) ? 0 : 10));
  const double w = kind == 6 ? 0.3 : kind == 7 ? -0.3 : 0.0;
  {
    std::ostringstream os;
    os << names[kind] << (ang == Angular::Spherical ? " sph" : " cart");
    for (std::size_t i = 0; i < sh.size(); ++i) os << " " << static_cast<char>('a' + i) << "=" << shell_desc(sh[i]);
    cx.desc = os.str();
  }
  cx.cond_tol = conditioning_tol(sh);
  const Basis bs = make_basis(sh, ang, Normalization::Unit);
  std::vector<ShellView> v;
  for (int i = 0; i < ns; ++i) v.push_back(bs.shell(static_cast<std::size_t>(i)));
  std::size_t n = 1;
  int L = 0;
  for (const auto& s : v) {
    n *= static_cast<std::size_t>(ndim(s, ang));
    L += s.l;
  }
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> got(n), ref(n);
  double floor = 0.0, scale = 0.0;
  const std::vector<PointCharge> q = {{1.0, {0.2, -0.1, 0.4}}, {-0.5, {1.0, 1.0, -1.0}}};
  switch (kind) {
    case 0:
      K::overlap(v[0], v[1], ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::overlap(v[0], v[1], g, ows, o); }, {v[0], v[1]}, 1, ang, ref.data());
      scale = std::sqrt(self_overlap_max(v[0], ang) * self_overlap_max(v[1], ang));
      break;
    case 1:
      K::kinetic(v[0], v[1], ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::kinetic(v[0], v[1], g, ows, o); }, {v[0], v[1]}, 1, ang, ref.data());
      break;
    case 2:
      K::nuclear(v[0], v[1], q, ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::nuclear(v[0], v[1], q, g, ows, o); }, {v[0], v[1]}, 1, ang,
                           ref.data());
      break;
    case 3:
      K::coulomb_2c(v[0], v[1], w, ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::coulomb_2c(v[0], v[1], w, g, ows, o); }, {v[0], v[1]}, 1, ang,
                           ref.data());
      break;
    case 4:
      K::coulomb_3c(v[0], v[1], v[2], w, ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::coulomb_3c(v[0], v[1], v[2], w, g, ows, o); },
                           {v[0], v[1], v[2]}, 1, ang, ref.data());
      break;
    case 8:
      K::overlap_3c(v[0], v[1], v[2], ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::ovl3_ref(v[0], v[1], v[2], o); (void)g; }, {v[0], v[1], v[2]},
                           1, ang, ref.data());
      scale = ovl3_scale(v[0], v[1], v[2], ang);
      break;
    default: {
      K::coulomb_4c(v[0], v[1], v[2], v[3], w, ang, ws, got.data());
      floor = oracle_block([&](Angular g, double* o) { O::coulomb_4c(v[0], v[1], v[2], v[3], w, g, ows, o); },
                           {v[0], v[1], v[2], v[3]}, 1, ang, ref.data());
      break;
    }
  }
  scale = std::max({scale, max_abs(ref.data(), n), floor});
  cx.check("sv-oracle", L, got.data(), ref.data(), n, scale);
}

}  // namespace

const Register r_lmax("lmax", case_lmax, 50.0);

}  // namespace stress
