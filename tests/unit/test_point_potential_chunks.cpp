// Point-potential drivers with many pair-data chunks (test hook drv::set_point_potential_chunk_doubles):
// every chunk must ADD its pairs. Until b114e70 contract_point_potential wrote each chunk's G over the previous
// one (only the last chunk's pairs survived) for bases whose pair data exceed 256 MiB. Compared here against the
// single-chunk default on a small basis: contract (to rounding, the chunk sums are added in another order),
// point_potential (bit-identical: every element belongs to one pair), the COSX gradient and the contracted Hessian.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "bite/point_potential.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "drivers/parallel.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

double max_rel(const Vec& a, const Vec& ref) {
  double d = 0.0, m = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    d = std::max(d, std::fabs(a[k] - ref[k]));
    m = std::max(m, std::fabs(ref[k]));
  }
  return m > 0.0 ? d / m : d;
}

struct ChunkOverride {
  explicit ChunkOverride(std::size_t doubles) { drv::set_point_potential_chunk_doubles(doubles); }
  ~ChunkOverride() { drv::set_point_potential_chunk_doubles(0); }
};

}  // namespace

TEST_CASE("point potentials with many pair-data chunks equal the single-chunk result") {
  const std::vector<Atom> atoms = ammonia();
  const Basis b = load_basis(atoms, "def2-svp");
  const std::size_t n = b.nbf();
  Vec pts;
  std::mt19937_64 rng(101);
  bite::testing::uniform_real_distribution<double> u(-3.0, 3.0);
  for (int i = 0; i < 3 * 200; ++i) pts.push_back(u(rng));
  const std::size_t np = pts.size() / 3;
  Vec F(np * n), D(n * n);
  for (double& x : F) x = u(rng);
  for (double& x : D) x = u(rng);
  const std::span<const double> few(pts.data(), 3 * 20);
  for (double omega : {0.0, -0.4}) {
    ExecOptions o;
    o.omega = omega;
    o.nthreads = 3;
    CAPTURE(omega);
    const Vec G1 = contract_point_potential(b, pts, F, o), A1 = point_potential(b, few, o);
    const Vec H1 = contract_point_potential_hessian(b, pts, D, o);
    Vec ga1(3 * atoms.size()), gp1(3 * np), ga2(3 * atoms.size()), gp2(3 * np);
    contract_point_potential_gradient(b, pts, F, F, ga1, gp1, o);
    for (std::size_t cap : {std::size_t{1}, std::size_t{3000}}) {  // one pair per chunk; a few pairs per chunk
      CAPTURE(cap);
      const ChunkOverride guard(cap);
      CHECK(max_rel(contract_point_potential(b, pts, F, o), G1) < 1e-13);
      CHECK(bit_equal(point_potential(b, few, o), A1));
      CHECK(max_rel(contract_point_potential_hessian(b, pts, D, o), H1) < 1e-13);
      contract_point_potential_gradient(b, pts, F, F, ga2, gp2, o);
      CHECK(max_rel(ga2, ga1) < 1e-13);
      CHECK(max_rel(gp2, gp1) < 1e-13);
    }
  }
}

TEST_CASE("PointPotentialPlan with many pair-data chunks stays bit-identical to the calls without a plan") {
  const std::vector<Atom> atoms = ammonia();
  const Basis b = load_basis(atoms, "def2-svp");
  const std::size_t n = b.nbf();
  const PointPotentialPlan plan(b, /*with_gradient=*/true);
  Vec pts;
  std::mt19937_64 rng(102);
  bite::testing::uniform_real_distribution<double> u(-3.0, 3.0);
  for (int i = 0; i < 3 * 150; ++i) pts.push_back(u(rng));
  const std::size_t np = pts.size() / 3;
  Vec F(np * n);
  for (double& x : F) x = u(rng);
  const ChunkOverride guard(3000);
  for (double omega : {0.0, 0.4}) {
    ExecOptions o;
    o.omega = omega;
    o.nthreads = 2;
    CAPTURE(omega);
    CHECK(bit_equal(contract_point_potential(b, pts, F, o), contract_point_potential(plan, pts, F, o)));
    Vec ga1(3 * atoms.size()), gp1(3 * np), ga2(3 * atoms.size()), gp2(3 * np);
    contract_point_potential_gradient(b, pts, F, F, ga1, gp1, o);
    contract_point_potential_gradient(plan, pts, F, F, ga2, gp2, o);
    CHECK(bit_equal(ga1, ga2));
    CHECK(bit_equal(gp1, gp2));
  }
}
