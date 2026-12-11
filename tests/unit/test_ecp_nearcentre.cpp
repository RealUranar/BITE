// ECP kernel blocks of functions NEAR (and on) the ECP centre against a quad-precision series reference
// (tests/unit/data/ecp_nearcentre_ref.txt, written by tools/ecp_nearcentre_ref.cpp; method there).
// Distances 0 and 1e-16 ... 1e-3 bohr, exponents 1e3 ... 1e5, l up to 3 (gradient shells up to 4), partners on the
// same point, on the ECP centre (tight and diffuse) and on another atom; the def2 iodine ECP (local part through the
// three-centre overlap) and a synthetic potential with powers 0 / 1 (numerical local part). Energy blocks through
// ecpk::cart_block, gradient blocks through ecpk::cart_block_deriv (fused path off the centre, shifted-shell path on it).
//
// Criterion: |library - reference| <= 2e-14 x sqrt(max_i |<x|U|x>_ii| max_j |<y|U|y>_jj|) for every element of a
// block <x|U|y> (the scale of the block's two shells, computed with the library; measured <= 3e-15). Blocks that vanish
// by symmetry when the function sits on the centre are only O(sqrt(alpha) d) of that scale, so their error RELATIVE
// to their own size is ~1e-15 / (sqrt(alpha) d) (bite/ecp.hpp, ACCURACY); that is rounding, not a defect.
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "bite/ecp.hpp"
#include "integrals/ecp_kernel.hpp"

using namespace bite;

namespace {

EcpPotential pot_iodine() {  // def2 ECP of I (tests/unit/data/def2_svp_ecp_I_Rb.gbs)
  EcpPotential p;
  p.ncore = 28;
  p.lmax = 3;
  const std::vector<EcpTerm> tail = {{2, 19.45860900, 21.84204000}, {2, 19.34926000, 28.46819100},
                                     {2, 4.82376700, 0.24371300}, {2, 4.88431500, 0.32080400}};
  for (const EcpTerm& t : tail) p.local.push_back({2, t.exponent, -t.coefficient});
  p.semilocal = {{{2, 40.01583500, 49.99429300}, {2, 17.42974700, 281.02531700}, {2, 9.00548400, 61.57332600}},
                 {{2, 15.35546600, 67.44284100}, {2, 14.97183300, 134.88113700}, {2, 8.96016400, 14.67505100},
                  {2, 8.25909600, 29.37566600}},
                 {{2, 15.06890800, 35.43952900}, {2, 14.55532200, 53.17605700}, {2, 6.71864700, 9.06719500},
                  {2, 6.45639300, 13.20693700}, {2, 1.19177900, 0.08933500}, {2, 1.29115700, 0.05238000}}};
  for (auto& s : p.semilocal) s.insert(s.end(), tail.begin(), tail.end());
  return p;
}

EcpPotential pot_synthetic() {  // powers 0, 1, 2; the local part goes through the numerical branch
  EcpPotential p;
  p.lmax = 4;
  p.local = {{1, 3.0, -5.0}, {0, 0.8, 1.5}, {2, 12.0, -20.0}};
  p.semilocal = {{{2, 25.0, 60.0}, {0, 4.0, 3.0}}, {{1, 15.0, 40.0}, {2, 6.0, -7.0}}, {{2, 9.0, 20.0}},
                 {{0, 2.0, 1.2}, {2, 30.0, 15.0}}};
  return p;
}

struct RefCase {
  std::string id;
  char type = 'E';
  int pot = 0, la = 0, lb = 0;
  double alpha = 0, beta = 0, ca = 0, cb = 0, A[3] = {}, B[3] = {};
  std::vector<std::vector<double>> blocks = std::vector<std::vector<double>>(4);
};

std::vector<RefCase> read_reference() {
  std::ifstream in(std::string(BITE_SOURCE_DIR) + "/tests/unit/data/ecp_nearcentre_ref.txt");
  REQUIRE(in.good());
  std::vector<RefCase> cases;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    if (line.rfind("case", 0) == 0) {
      RefCase c;
      std::string tag;
      is >> tag >> c.id >> c.type >> c.pot >> c.la >> c.alpha >> c.A[0] >> c.A[1] >> c.A[2] >> c.ca >> c.lb >> c.beta >>
          c.B[0] >> c.B[1] >> c.B[2] >> c.cb;
      REQUIRE(!is.fail());
      cases.push_back(c);
    } else {
      int blk = 0;
      std::size_t idx = 0;
      double v = 0;
      is >> blk >> idx >> v;
      REQUIRE(!is.fail());
      REQUIRE(!cases.empty());
      REQUIRE(blk >= 0);
      REQUIRE(blk < 4);
      auto& b = cases.back().blocks[static_cast<std::size_t>(blk)];
      REQUIRE(idx == b.size());
      b.push_back(v);
    }
  }
  return cases;
}

struct Prim {  // one primitive cartesian shell
  int l;
  double alpha, coef, centre[3];
  ShellView view() const { return ShellView{l, 1, 1, 0, centre, &alpha, &coef, 0, ncart(l), ncart(l)}; }
};

double self_scale(const Prim& x, const EcpPotential& pot, ecpk::Scratch& s) {  // max_i |<x|U|x>_ii|
  const int n = ncart(x.l);
  std::vector<double> blk(static_cast<std::size_t>(n * n), 0.0);
  const double C[3] = {0.0, 0.0, 0.0};
  const ShellView v = x.view();
  ecpk::cart_block(v, v, pot, C, blk.data(), s);
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(blk[static_cast<std::size_t>(i * n + i)]));
  return m;
}

}  // namespace

TEST_CASE("ecp: functions near (not at) the ECP centre against a quad-precision reference") {
  const std::vector<RefCase> cases = read_reference();
  REQUIRE(cases.size() == 40);  // 8 distances x 5 shell / partner / potential kinds
  const EcpPotential pots[2] = {pot_iodine(), pot_synthetic()};
  const double C[3] = {0.0, 0.0, 0.0};
  ecpk::Scratch s;
  double worst = 0.0;
  std::string worst_id;
  for (const RefCase& c : cases) {
    const EcpPotential& pot = pots[c.pot];
    Prim a{c.la, c.alpha, c.ca, {c.A[0], c.A[1], c.A[2]}}, b{c.lb, c.beta, c.cb, {c.B[0], c.B[1], c.B[2]}};
    // the shells of each block (x, y) and the library's values
    std::vector<std::pair<Prim, Prim>> shells(4, {a, b});
    std::vector<std::vector<double>> lib(4);
    if (c.type == 'E') {
      lib[0].assign(static_cast<std::size_t>(ncart(c.la) * ncart(c.lb)), 0.0);
      const ShellView va = a.view(), vb = b.view();
      ecpk::cart_block(va, vb, pot, C, lib[0].data(), s);
    } else {
      Prim ap = a, am = a, bp = b, bm = b;
      ap.l = c.la + 1;
      ap.coef = 2.0 * c.alpha * c.ca;
      am.l = std::max(c.la - 1, 0);
      bp.l = c.lb + 1;
      bp.coef = 2.0 * c.beta * c.cb;
      bm.l = std::max(c.lb - 1, 0);
      shells = {{ap, b}, {am, b}, {a, bp}, {a, bm}};
      for (int k = 0; k < 4; ++k)
        lib[static_cast<std::size_t>(k)].assign(
            static_cast<std::size_t>(ncart(shells[static_cast<std::size_t>(k)].first.l) *
                                     ncart(shells[static_cast<std::size_t>(k)].second.l)),
            0.0);
      const ShellView va = a.view(), vb = b.view(), vap = ap.view(), vam = am.view(), vbp = bp.view(), vbm = bm.view();
      double* const out[4] = {lib[0].data(), lib[1].data(), lib[2].data(), lib[3].data()};
      ecpk::cart_block_deriv(va, vb, vap, vam, vbp, vbm, pot, C, out, s);
    }
    int nblocks = 0;
    for (std::size_t k = 0; k < 4; ++k) {
      const std::vector<double>& ref = c.blocks[k];
      if (ref.empty()) continue;
      ++nblocks;
      REQUIRE(ref.size() == lib[k].size());
      const double scale =
          std::sqrt(self_scale(shells[k].first, pot, s) * self_scale(shells[k].second, pot, s));
      REQUIRE(scale > 0.0);
      double err = 0.0;
      for (std::size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::abs(lib[k][i] - ref[i]));
      err /= scale;
      CHECK_MESSAGE(err <= 2e-14, c.id << " block " << k << ": error " << err << " of the scale " << scale);
      if (err > worst) {
        worst = err;
        worst_id = c.id + " block " + std::to_string(k);
      }
    }
    CHECK(nblocks == (c.type == 'E' ? 1 : 2 + (c.la > 0) + (c.lb > 0)));
  }
  MESSAGE("near-centre ECP blocks: largest error " << worst << " of the shells' scale (" << worst_id << ")");
}
