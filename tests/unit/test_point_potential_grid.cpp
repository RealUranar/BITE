// PointPotentialGrid (W52 Q42): the cached potentials of a fixed point set must give the bits of the plan call for
// every factor matrix, screening, hint, budget, thread count, number of densities and omega (memcmp), including NaN
// propagation and partly kept blocks whose columns come from entries evaluated for the whole block.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "bite/point_potential.hpp"
#include "bite/drivers.hpp"
#include "common/contracted.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

constexpr std::size_t kAll = std::numeric_limits<std::size_t>::max();  // no budget cap

Basis c6h5f() {
  std::vector<Atom> mol;
  const double ang = 1.0 / 0.52917721092;
  for (int k = 0; k < 6; ++k) {
    const double t = k * 3.14159265358979323846 / 3.0 + 0.01 * k;
    mol.push_back(Atom{6, {1.397 * std::cos(t) * ang, 1.397 * std::sin(t) * ang, 0.02 * k * ang}});
    mol.push_back(Atom{k == 2 ? 9 : 1, {2.481 * std::cos(t) * ang, 2.481 * std::sin(t) * ang, 0.0}});
  }
  return load_basis(mol, "def2-svp");
}

// npt points on a spiral around the molecule, consecutive points close together (as a sorted grid)
Vec spiral(std::size_t npt) {
  Vec pts;
  for (std::size_t i = 0; i < npt; ++i) {
    const double t = 0.37 * double(i), r = 0.3 + 6.0 * double(i) / double(npt);
    pts.insert(pts.end(), {r * std::cos(t), r * std::sin(t), 0.5 * std::sin(1.3 * t)});
  }
  return pts;
}

// factors decaying with the point index and the function, varying sign; scale s
Vec factors(std::size_t npt, std::size_t n, double s, double phase = 0.0) {
  Vec F(npt * n);
  for (std::size_t i = 0; i < F.size(); ++i)
    F[i] = s * std::sin(0.013 * double(i) + phase) * std::exp(-2e-3 * double(i / n)) * std::exp(-0.02 * double(i % n));
  return F;
}

bool same_bits(const double* a, const double* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(double)) == 0; }

ExecOptions opts(int nt, double tau) {
  ExecOptions o;
  o.nthreads = nt;
  if (tau > 0.0)
    o.screening.threshold = tau;
  else
    o.screening = Screening::off();
  return o;
}

}  // namespace

TEST_CASE("PointPotentialGrid: bit-identical to the plan call (hints, budgets, screening, threads)") {
  const Basis bs = c6h5f();
  const PointPotentialPlan plan(bs);
  const std::size_t n = bs.nbf();
  for (std::size_t npt : {std::size_t{1}, std::size_t{77}, std::size_t{128}, std::size_t{1000}, std::size_t{3000}}) {
    CAPTURE(npt);
    const Vec pts = spiral(npt), F = factors(npt, n, 0.1), F2 = factors(npt, n, 0.3, 0.7);
    for (double tau : {1e-14, 1e-10, 0.0}) {
      CAPTURE(tau);
      const ExecOptions o = opts(4, tau);
      Vec Gp(npt * n), Gp2(npt * n);
      contract_point_potential(plan, npt, pts.data(), F.data(), Gp.data(), o);
      contract_point_potential(plan, npt, pts.data(), F2.data(), Gp2.data(), o);
      const Vec small = factors(npt, n, 1e-4);  // keeps fewer (pair, block)s than F: the rest per call
      struct Case {
        const char* name;
        const double* hint;
        std::size_t budget;
      };
      const PointPotentialGrid full(plan, npt, pts.data(), kAll, F.data(), o);
      const std::size_t half = full.memory_bytes() / 2;
      for (const Case& c : {Case{"hint F", F.data(), std::numeric_limits<std::size_t>::max()},
                            Case{"no hint", nullptr, std::numeric_limits<std::size_t>::max()},
                            Case{"small hint", small.data(), std::numeric_limits<std::size_t>::max()},
                            Case{"budget 0", F.data(), 0}, Case{"half budget", F.data(), half}}) {
        CAPTURE(c.name);
        const PointPotentialGrid g(plan, npt, pts.data(), c.budget, c.hint, o);
        CHECK(g.npts() == npt);
        CHECK(g.nbf() == n);
        CHECK(g.num_entries() <= g.requested_entries());
        if (c.budget == 0) CHECK(g.num_entries() == 0);
        if (c.budget == half) CHECK(g.memory_bytes() <= half + sizeof(double) * 3 * npt + 64 * sizeof(std::size_t));
        for (int nt : {1, 3, 8}) {
          CAPTURE(nt);
          ExecOptions on = o;
          on.nthreads = nt;
          Vec G(npt * n, -1.0), G2(npt * n, -1.0);
          contract_point_potential(g, F.data(), G.data(), on);
          contract_point_potential(g, F2.data(), G2.data(), on);  // another density with the same grid
          CHECK(same_bits(G.data(), Gp.data(), G.size()));
          CHECK(same_bits(G2.data(), Gp2.data(), G2.size()));
        }
      }
      // the selection and the memory do not depend on the threads of the construction
      ExecOptions o1 = o;
      o1.nthreads = 1;
      const PointPotentialGrid g1(plan, npt, pts.data(), kAll, F.data(), o1);
      CHECK(g1.memory_bytes() == full.memory_bytes());
      CHECK(g1.num_entries() == full.num_entries());
    }
  }
}

TEST_CASE("PointPotentialGrid: several densities (issue #46) and ndens 12 vs 1") {
  const Basis bs = c6h5f();
  const PointPotentialPlan plan(bs);
  const std::size_t n = bs.nbf(), npt = 47 * 128, K = 12;
  const Vec pts = spiral(npt), F1 = factors(npt, n, 0.1);
  Vec F3;
  for (int s = 0; s < 3; ++s) {
    const Vec f = factors(npt, n, 0.1 * (s + 1), 0.4 * s);
    F3.insert(F3.end(), f.begin(), f.end());
  }
  Vec FK(K * F1.size());
  for (std::size_t s = 0; s < K; ++s) std::copy(F1.begin(), F1.end(), FK.begin() + static_cast<std::ptrdiff_t>(s * F1.size()));
  for (double tau : {1e-12, 0.0}) {
    CAPTURE(tau);
    const ExecOptions o = opts(4, tau);
    const PointPotentialGrid g(plan, npt, pts.data(), kAll, F1.data(), o);
    Vec Gp(F3.size()), G(F3.size());
    contract_point_potential(plan, npt, pts.data(), 3, F3.data(), Gp.data(), o);
    for (int nt : {1, 16}) {
      ExecOptions on = o;
      on.nthreads = nt;
      contract_point_potential(g, 3, F3.data(), G.data(), on);
      CHECK(same_bits(G.data(), Gp.data(), G.size()));
    }
    Vec G1(F1.size()), GK(FK.size()), G1p(F1.size());
    contract_point_potential(plan, npt, pts.data(), F1.data(), G1p.data(), o);
    contract_point_potential(g, F1.data(), G1.data(), o);
    contract_point_potential(g, K, FK.data(), GK.data(), o);
    CHECK(same_bits(G1.data(), G1p.data(), G1.size()));
    for (std::size_t s = 0; s < K; ++s) {
      CAPTURE(s);
      CHECK(same_bits(GK.data() + s * F1.size(), G1.data(), F1.size()));
    }
    // ndens = 1 through the multi-density overload: the single-density bits
    Vec Gm(F1.size());
    contract_point_potential(g, 1, F1.data(), Gm.data(), o);
    CHECK(same_bits(Gm.data(), G1.data(), G1.size()));
  }
}

TEST_CASE("PointPotentialGrid: NaN factors and coordinates, omega, budgeted plan") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf(), npt = 600;
  Vec pts = spiral(npt);
  const Vec F = factors(npt, n, 0.1);
  const ExecOptions o = opts(3, 1e-12);
  {
    const PointPotentialPlan plan(bs);
    const PointPotentialGrid g(plan, npt, pts.data(), kAll, F.data(), o);
    Vec Fn = F;
    Fn[200 * n + 5] = std::numeric_limits<double>::quiet_NaN();  // the call runs unscreened, NaN reaches G
    Vec Gp(npt * n), G(npt * n);
    contract_point_potential(plan, npt, pts.data(), Fn.data(), Gp.data(), o);
    contract_point_potential(g, Fn.data(), G.data(), o);
    CHECK(same_bits(G.data(), Gp.data(), G.size()));
    CHECK(std::isnan(G[200 * n + 5]));
    // NaN in the hint: the selection runs unscreened (every small-product pair of every block)
    const PointPotentialGrid gn(plan, npt, pts.data(), kAll, Fn.data(), o);
    CHECK(gn.num_entries() >= g.num_entries());
    contract_point_potential(gn, F.data(), G.data(), o);
    contract_point_potential(plan, npt, pts.data(), F.data(), Gp.data(), o);
    CHECK(same_bits(G.data(), Gp.data(), G.size()));
  }
  {
    Vec pn = pts;
    pn[3 * 300 + 1] = std::numeric_limits<double>::quiet_NaN();  // a NaN point: its block takes the per-point rule
    const PointPotentialPlan plan(bs);
    const PointPotentialGrid g(plan, npt, pn.data(), kAll, nullptr, o);
    Vec Gp(npt * n), G(npt * n);
    contract_point_potential(plan, npt, pn.data(), F.data(), Gp.data(), o);
    contract_point_potential(g, F.data(), G.data(), o);
    CHECK(same_bits(G.data(), Gp.data(), G.size()));
  }
  for (double omega : {0.4, -0.3}) {
    CAPTURE(omega);
    const PointPotentialPlan plan(bs);
    ExecOptions ow = o;
    ow.omega = omega;
    const PointPotentialGrid g(plan, npt, pts.data(), kAll, F.data(), ow);
    Vec Gp(npt * n), G(npt * n);
    contract_point_potential(plan, npt, pts.data(), F.data(), Gp.data(), ow);
    contract_point_potential(g, F.data(), G.data(), ow);
    CHECK(same_bits(G.data(), Gp.data(), G.size()));
    CHECK_THROWS_AS(contract_point_potential(g, F.data(), G.data(), o), std::invalid_argument);
  }
  {
    // a plan holding only part of the pair data: the grid builds the others itself, the calls on the fly
    const PointPotentialPlan full(bs), none(bs, false, {}, 0);
    const PointPotentialPlan part(bs, false, {}, (full.memory_bytes() - none.memory_bytes()) / 3);
    REQUIRE(part.cached_pairs() < part.num_pairs());
    const PointPotentialGrid g(part, npt, pts.data(), kAll, F.data(), o);
    Vec Gp(npt * n), G(npt * n);
    contract_point_potential(full, npt, pts.data(), F.data(), Gp.data(), o);
    contract_point_potential(g, F.data(), G.data(), o);
    CHECK(same_bits(G.data(), Gp.data(), G.size()));
  }
}

TEST_CASE("PointPotentialGrid: workspace cap, moved-from grid, empty inputs") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf(), npt = 500;
  const Vec pts = spiral(npt), F = factors(npt, n, 0.1);
  const PointPotentialPlan plan(bs);
  ExecOptions o = opts(2, 1e-12);
  o.workspace_bytes_max = workspace_bytes(Workload::PointPotential, bs, o);
  PointPotentialGrid g(plan, npt, pts.data(), kAll, F.data(), o);  // construction within the estimate
  Vec Gp(npt * n), G(npt * n);
  contract_point_potential(g, F.data(), G.data(), o);  // and the call
  contract_point_potential(plan, npt, pts.data(), F.data(), Gp.data(), o);
  CHECK(same_bits(G.data(), Gp.data(), G.size()));
  PointPotentialGrid h(std::move(g));
  CHECK_FALSE(g.valid());
  CHECK(g.npts() == 0);
  CHECK(g.memory_bytes() == 0);
  CHECK(g.points().empty());
  CHECK_THROWS_AS(contract_point_potential(g, F.data(), G.data(), o), std::invalid_argument);
  CHECK(h.valid());
  CHECK(h.points().size() == 3 * npt);
  CHECK_THROWS_AS(contract_point_potential(h, nullptr, G.data(), o), std::invalid_argument);
  const PointPotentialGrid e(plan, 0, nullptr, kAll, nullptr, o);
  CHECK(e.npts() == 0);
  CHECK(e.num_entries() == 0);
  contract_point_potential(e, nullptr, nullptr, o);  // nothing to do
  CHECK_THROWS_AS(PointPotentialGrid(plan, 4, nullptr, kAll, nullptr, o), std::invalid_argument);
}

TEST_CASE("PointPotentialGrid: construction fits the estimate for one contracted s shell and a budgeted plan") {
  // the pair data the plan does not hold are built in the thread's workspace beside the Hermite rows
  for (int nprim = 1; nprim <= 30; ++nprim) for (const bool screen : {true, false}) {
    Shell s;
    s.l = 0;
    for (int k = 0; k < nprim; ++k) {
      s.exponents.push_back(0.1 * std::pow(1.9, k));
      s.coefficients.push_back(0.5);
    }
    const Basis bs(std::vector<Shell>{s}, Angular::Spherical);
    const std::size_t npt = 128;
    const Vec pts = spiral(npt);
    const PointPotentialPlan plan(bs, false, {}, 0);  // pair data built in the thread workspace
    ExecOptions o = opts(1, 1e-14);
    if (!screen) o.screening = Screening::off();  // was short by 1664 bytes at 16 primitives
    release_memory();
    o.workspace_bytes_max = workspace_bytes(Workload::PointPotential, bs, o);
    CHECK_NOTHROW(PointPotentialGrid(plan, npt, pts.data(), kAll, nullptr, o));
  }
}

TEST_CASE("PointPotentialGrid: shares the plan's state (plan destroyed or moved first; ASan / release)") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf(), npt = 300;
  const Vec pts = spiral(npt), F = factors(npt, n, 0.1);
  const ExecOptions o = opts(2, 1e-12);
  Vec Gp(npt * n), G(npt * n), Gb(npt * n);
  std::optional<PointPotentialPlan> plan(std::in_place, bs);
  contract_point_potential(*plan, npt, pts.data(), F.data(), Gp.data(), o);
  // a small budget: part of the (pair, block)s evaluated per call with the plan's pair data
  const PointPotentialGrid g(*plan, npt, pts.data(), kAll, F.data(), o);
  const PointPotentialGrid gb(*plan, npt, pts.data(), g.memory_bytes() / 4, F.data(), o);
  REQUIRE(gb.num_entries() < gb.requested_entries());
  PointPotentialPlan moved(std::move(*plan));  // the plan's state moves on, the grids keep theirs
  CHECK_THROWS_AS(PointPotentialGrid(*plan, npt, pts.data(), kAll, F.data(), o), std::invalid_argument);
  plan.reset();
  { PointPotentialPlan gone(std::move(moved)); }  // the last plan object is destroyed before the grids
  contract_point_potential(g, F.data(), G.data(), o);
  contract_point_potential(gb, F.data(), Gb.data(), o);
  CHECK(same_bits(G.data(), Gp.data(), G.size()));
  CHECK(same_bits(Gb.data(), Gp.data(), Gb.size()));
  CHECK(g.nbf() == n);
}

TEST_CASE("PointPotentialGrid: refuses full_part and omega_part, which its entries do not have") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf(), npt = 20;
  const Vec pts = spiral(npt), F = factors(npt, n, 0.1);
  ExecOptions o = opts(2, 1e-12);
  o.omega = -0.3;
  const PointPotentialGrid g(PointPotentialPlan(bs), npt, pts.data(), kAll, F.data(), o);
  Vec G(npt * n);
  contract_point_potential(g, F.data(), G.data(), o);
  o.full_part = 0.2;
  CHECK_THROWS_AS(contract_point_potential(g, F.data(), G.data(), o), std::invalid_argument);
  o.full_part = 0.0, o.omega_part = 0.8;
  CHECK_THROWS_AS(contract_point_potential(g, 1, F.data(), G.data(), o), std::invalid_argument);
}
