// Point-potential drivers with many pair-data chunks (test hook drv::set_point_potential_chunk_doubles):
// every chunk must ADD its pairs. Until b114e70 contract_point_potential wrote each chunk's G over the previous
// one (only the last chunk's pairs survived) for bases whose pair data exceed 256 MiB. Compared here against the
// single-chunk default on a small basis: contract (to rounding, the chunk sums are added in another order),
// point_potential (bit-identical: every element belongs to one pair), the COSX gradient and the contracted Hessian;
// several densities per call (issue #46) give each density the single call's bits under the same chunks.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "bite/point_potential.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "drivers/parallel.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_point_batch.hpp"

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
      const Vec Gc = contract_point_potential(b, pts, F, o);
      CHECK(max_rel(Gc, G1) < 1e-13);
      // several densities (issue #46) with the same |F|: every chunk adds its pairs to each density's G
      Vec F3 = F, G3(3 * np * n);
      for (double x : F) F3.push_back(-x);
      F3.insert(F3.end(), F.begin(), F.end());
      contract_point_potential(b, np, pts.data(), 3, F3.data(), G3.data(), o);
      bool same = true;
      for (std::size_t k = 0; k < np * n; ++k)
        same = same && G3[k] == Gc[k] && G3[np * n + k] == -Gc[k] && G3[2 * np * n + k] == Gc[k];
      CHECK(same);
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

TEST_CASE("point potential: Hermite integrals of far points equal those from the Boys function") {
  constexpr int n = 8;
  std::mt19937 rng(3);
  std::normal_distribution<double> nd;
  const double P[3] = {0.3, -0.2, 0.7};
  for (int L = 0; L <= 8; ++L)
    for (double alpha : {0.05, 1.3, 400.0})
      for (double T : {md::kHermiteFarT, 60.0, 3e3}) {
        double r[3][n];
        for (int i = 0; i < n; ++i) {
          double u[3] = {nd(rng), nd(rng), nd(rng)};
          const double f = std::sqrt(T / alpha / (u[0] * u[0] + u[1] * u[1] + u[2] * u[2])) * (1 + 1e-14);
          for (int k = 0; k < 3; ++k) r[k][i] = P[k] + f * u[k];
        }
        const std::size_t nh = static_cast<std::size_t>(md::nherm(L));
        std::vector<double> a(nh * n), b(nh * n), scr(md::hermite_r_point_box_scratch(L, n));
        md::hermite_r_point_box(L, n, alpha, 2.0, 0.0, P, r[0], r[1], r[2], a.data(), n, scr.data());
        md::hermite_r_point_box_far(L, n, alpha, 2.0, P, r[0], r[1], r[2], b.data(), n, scr.data());
        double dev = 0;
        for (int t = 0; t <= L; ++t)
          for (int u = 0; u <= L - t; ++u)
            for (int v = 0; v <= L - t - u; ++v) {
              const std::size_t h = static_cast<std::size_t>(md::box_index(L, t, u, v)) * n;
              double mx = 0, d = 0;
              for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(a[h + i])), d = std::max(d, std::fabs(a[h + i] - b[h + i]));
              dev = std::max(dev, d / mx);
            }
        CHECK(dev <= 1e-9);
      }
}

TEST_CASE("point potential: contraction with pairs in single precision, against double") {
  const Basis b = load_basis(water(), "def2-tzvp");
  const std::size_t n = b.nbf(), np = 1000;
  std::mt19937 rng(8);
  std::uniform_real_distribution<double> u(-6.0, 6.0);
  std::vector<double> r(3 * np), F(np * n), G(np * n), Gs(np * n);
  for (double& v : r) v = u(rng);
  for (double& v : F) v = u(rng);
  ExecOptions o;
  o.screening.threshold = 1e-11;
  contract_point_potential(b, np, r.data(), F.data(), G.data(), o);
  o.single_below = std::numeric_limits<double>::infinity();
  contract_point_potential(b, np, r.data(), F.data(), Gs.data(), o);
  const double d = max_rel(Gs, G);
  CHECK(d < 2e-6);
  CHECK(d > 0.0);
  o.single_below = 1e-300;  // the same path, every pair in double precision
  std::vector<double> Gd(np * n), Gt(np * n);
  contract_point_potential(b, np, r.data(), F.data(), Gd.data(), o);
  CHECK(max_rel(Gd, G) < 1e-9);
  o.nthreads = 3;
  contract_point_potential(PointPotentialPlan(b), np, r.data(), F.data(), Gt.data(), o);
  CHECK(bit_equal(Gd, Gt));
  F[17] = std::numeric_limits<double>::quiet_NaN();  // reaches the output as without the option
  contract_point_potential(b, np, r.data(), F.data(), Gt.data(), o);
  o.single_below = 0.0;
  contract_point_potential(b, np, r.data(), F.data(), G.data(), o);
  CHECK(bit_equal(Gt, G));
}

TEST_CASE("point potential: full_part / r + omega_part erf or erfc in one pass, against the separate calls") {
  const Basis b = load_basis(water(), "def2-tzvp");
  const std::size_t n = b.nbf(), np = 600;
  std::mt19937 rng(10);
  std::uniform_real_distribution<double> u(-6.0, 6.0);
  std::vector<double> r(3 * np), F(2 * np * n), C(np * n), W(np * n), G(np * n), G2(2 * np * n);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] = u(rng) * (i < r.size() / 2 ? 1.0 : 8.0);  // near and far
  for (double& v : F) v = u(rng);
  const PointPotentialPlan plan(b);
  ExecOptions o;
  o.screening.threshold = 1e-12;
  contract_point_potential(plan, np, r.data(), F.data(), C.data(), o);
  for (double omega : {-0.3, 0.3, -4.0})
    for (const auto& [full, part] : {std::pair{0.0, 1.0}, std::pair{1.0, -0.85}, std::pair{-1.0, 1.0}, std::pair{0.2, 0.5}}) {
      CAPTURE(omega);
      CAPTURE(full);
      ExecOptions p = o;
      p.omega = omega;
      contract_point_potential(plan, np, r.data(), F.data(), W.data(), p);
      for (std::size_t i = 0; i < W.size(); ++i) W[i] = full * C[i] + part * W[i];
      p.full_part = full, p.omega_part = part;
      contract_point_potential(plan, np, r.data(), F.data(), G.data(), p);  // the general path
      CHECK(max_rel(G, W) < 1e-12);
      contract_point_potential(plan, np, r.data(), 2, F.data(), G2.data(), p);
      std::copy_n(G2.begin(), G.size(), G.begin());
      CHECK(max_rel(G, W) < 1e-12);
      p.single_below = 1e-300;  // every pair in double precision
      contract_point_potential(plan, np, r.data(), F.data(), G.data(), p);
      CHECK(max_rel(G, W) < 1e-9);
      p.single_below = std::numeric_limits<double>::infinity();
      contract_point_potential(plan, np, r.data(), F.data(), G.data(), p);
      CHECK(max_rel(G, W) < (omega == -4.0 ? 1e-4 : 3e-6));
      MESSAGE("omega " << omega << ", " << full << " / r + " << part << " erf(c): single precision " << max_rel(G, W));
    }
  o.omega = 0.3, o.full_part = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(contract_point_potential(plan, np, r.data(), F.data(), G.data(), o), std::invalid_argument);
}

TEST_CASE("point potential: pp_left, the energy sum L.G alone") {
  const Basis b = load_basis(water(), "def2-tzvp");
  const std::size_t n = b.nbf(), np = 700;
  std::mt19937 rng(12);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> r(3 * np), F(np * n), L(np * n), G(np * n);
  for (double& v : r) v = 5.0 * u(rng);
  for (std::size_t g = 0; g < np; ++g)
    for (std::size_t m = 0; m < n; ++m) F[g * n + m] = u(rng) * std::exp(-0.02 * g), L[g * n + m] = u(rng) * std::exp(0.01 * g - 0.1 * m);
  ExecOptions o;
  const auto energy = [&] { contract_point_potential(b, np, r.data(), F.data(), G.data(), o); return std::inner_product(G.begin(), G.end(), L.begin(), 0.0); };
  for (double omega : {0.0, -0.3}) {
    o = {};
    o.omega = omega, o.full_part = 0.2, o.screening = Screening::off();
    const double e = energy();
    o = {};
    o.omega = omega, o.full_part = 0.2, o.pp_left = L.data(), o.single_below = 1e-8;
    for (double thr : {1e-12, 1e-8}) {
      o.screening.threshold = thr;
      const double d = energy() - e;
      MESSAGE("omega " << omega << ", threshold " << thr << ": " << d << " of " << e);
      CHECK(std::fabs(d) < 1e3 * thr + 1e-13 * std::fabs(e));
    }
  }
}

TEST_CASE("point potential: potentials kept between calls") {
  const Basis b = load_basis(water(), "def2-tzvp");
  const std::size_t n = b.nbf(), np = 700;  // the last block and its last group are not full
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> u(-6.0, 6.0);
  std::vector<double> r(3 * np), F(np * n), F2(np * n), G(np * n), Gs(np * n);
  for (double& v : r) v = u(rng);
  for (double& v : F) v = u(rng);
  for (std::size_t i = 0; i < F.size(); ++i) F2[i] = 1e-3 * F[(i * 7) % F.size()];
  const PointPotentialPlan plan(b);
  ExecOptions o;
  o.screening.threshold = 1e-11;
  o.single_below = std::numeric_limits<double>::infinity();
  const auto plain = [&](const std::vector<double>& f) {
    ExecOptions p = o;
    p.pp_store = nullptr;
    contract_point_potential(plan, np, r.data(), f.data(), G.data(), p);
  };
  std::size_t full = 0;
  for (double part : {1e9, 0.4, 0.1, 0.0}) {  // everything, some pairs, too little to be worth it
    const std::size_t budget = part > 1 ? std::size_t{1} << 30 : static_cast<std::size_t>(part * static_cast<double>(full));
    PointPotentialStore store(budget);
    o.pp_store = &store;
    contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
    plain(F);
    CHECK(bit_equal(Gs, G));  // before begin() nothing changes
    CHECK(store.memory_bytes() == 0);
    store.begin();
    for (int call = 0; call < 3; ++call) {  // stores, reads, reads
      const std::vector<double>& f = call == 1 ? F2 : F;
      contract_point_potential(plan, np, r.data(), f.data(), Gs.data(), o);
      plain(f);
      CHECK(max_rel(Gs, G) < 3e-5);
    }
    if (part > 1) full = store.memory_bytes();
    CHECK(store.memory_bytes() <= budget);
    CHECK((store.memory_bytes() > 0) == (part > 0.25));
    for (double& v : F2) v *= 1e5;  // far beyond what the pairs were kept for: stored again
    contract_point_potential(plan, np, r.data(), F2.data(), Gs.data(), o);
    plain(F2);
    CHECK(max_rel(Gs, G) < 3e-5);
    for (double& v : F2) v *= 1e-5;
    o.nthreads = 3;  // the same bits with any number of threads
    std::vector<double> Gt(np * n);
    contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
    o.nthreads = 1;
    contract_point_potential(plan, np, r.data(), F.data(), Gt.data(), o);
    CHECK(bit_equal(Gs, Gt));
    o.nthreads = 0;
    for (std::size_t i = 16 * n; i < 24 * n; ++i) F2[i] = 1e-310;  // a group of points with subnormal F only
    contract_point_potential(plan, np, r.data(), F2.data(), Gs.data(), o);
    CHECK(std::all_of(Gs.begin(), Gs.end(), [](double v) { return std::isfinite(v); }));
    for (std::size_t i = 16 * n; i < 24 * n; ++i) F2[i] = 1e39;  // beyond the largest float: in double precision
    contract_point_potential(plan, np, r.data(), F2.data(), Gs.data(), o);
    CHECK(std::all_of(Gs.begin(), Gs.end(), [](double v) { return std::isfinite(v); }));
  }
  // a store made for other points is refused where it is used
  PointPotentialStore store(std::size_t{1} << 30);
  o.pp_store = &store;
  store.begin();
  contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
  if (store.memory_bytes() > 0) {
    CHECK_THROWS_AS(contract_point_potential(plan, 100, r.data(), F.data(), Gs.data(), o), std::invalid_argument);
    std::vector<double> r2(r);  // as many points, one moved
    r2[3 * 650] += 0.5;
    CHECK_THROWS_AS(contract_point_potential(plan, np, r2.data(), F.data(), Gs.data(), o), std::invalid_argument);
    auto moved = water();
    moved[1].position[0] += 0.1;
    const PointPotentialPlan plan2(load_basis(moved, "def2-tzvp"));  // as many functions
    CHECK_THROWS_AS(contract_point_potential(plan2, np, r.data(), F.data(), Gs.data(), o), std::invalid_argument);
    for (bool coef : {false, true}) {  // the same shells and first exponents
      const Basis b0 = load_basis(water(), "def2-tzvp");
      std::vector<Shell> sh(b0.input_shells().begin(), b0.input_shells().end());
      (coef ? sh[0].coefficients : sh[0].exponents).back() *= 1.5;
      const PointPotentialPlan plan3(Basis(sh, b0.angular()));
      CHECK_THROWS_AS(contract_point_potential(plan3, np, r.data(), F.data(), Gs.data(), o), std::invalid_argument);
    }
    contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);  // still of use for its own points
    plain(F);
    CHECK(max_rel(Gs, G) < 3e-5);
  }
  // filled at a loose threshold, read at a tight one: stored again
  PointPotentialStore loose(std::size_t{1} << 30);
  o.pp_store = &loose;
  loose.begin();
  o.screening.threshold = 1e-1;
  contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
  contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
  o.screening.threshold = 1e-11;
  plain(F);
  CHECK(max_rel(Gs, G) > 3e-5);  // the loose result is not good enough for this check
  contract_point_potential(plan, np, r.data(), F.data(), Gs.data(), o);
  CHECK(max_rel(Gs, G) < 3e-5);
}

#if BITE_HERMITE_FLOAT
TEST_CASE("point potential: Hermite integrals in single precision against double, near and far") {
  constexpr int n = 8;
  std::mt19937 rng(4);
  std::normal_distribution<double> nd;
  std::uniform_real_distribution<double> u(0.0, 60.0);
  for (int L = 0; L <= 8; ++L)
    for (double alpha : {0.1, 1.3, 90.0})
      for (int rep = 0; rep < 40; ++rep) {
        const double P[3] = {0, 0, 0};
        const float Pf[3] = {0, 0, 0};
        double r[3][n];
        float rf[3][n];
        for (int i = 0; i < n; ++i) {
          double e[3] = {nd(rng), nd(rng), nd(rng)};
          const double f = std::sqrt(u(rng) / alpha / (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]));
          for (int k = 0; k < 3; ++k) rf[k][i] = static_cast<float>(f * e[k]), r[k][i] = rf[k][i];
        }
        const std::size_t nh = static_cast<std::size_t>(md::nherm(L));
        std::vector<double> a(nh * n), scr(md::hermite_r_point_box_scratch(L, n));
        std::vector<float> b(nh * n);
        md::hermite_r_point_box(L, n, alpha, 2.0, 0.0, P, r[0], r[1], r[2], a.data(), n, scr.data());
        md::hermite_r_point_box(L, n, alpha, 2.0, Pf, rf[0], rf[1], rf[2], b.data(), n);
        // each order against its size at this distance or the largest value of the point-charge formula's order there
        double dev = 0;
        for (int i = 0; i < n; ++i) {
          const double d = std::sqrt(r[0][i] * r[0][i] + r[1][i] * r[1][i] + r[2][i] * r[2][i]);
          for (int t = 0; t <= L; ++t)
            for (int v = 0; v <= L - t; ++v)
              for (int w = 0; w <= L - t - v; ++w) {
                const std::size_t h = static_cast<std::size_t>(md::box_index(L, t, v, w)) * n + i;
                double s = 2.0;  // the bound of prim_bound: scale (2 alpha)^(m/2) near, scale / 2 sqrt(pi / alpha) m! / d^(m + 1) far
                const int m = t + v + w;
                double far = 1.0 / d * std::sqrt(3.14159265 / alpha);
                for (int k = 1; k <= m; ++k) s *= std::sqrt(2.0 * alpha) * std::max(1.0, k / 4.0), far *= k / d;
                dev = std::max(dev, std::fabs(a[h] - static_cast<double>(b[h])) / std::min(s, far));
              }
        }
        CAPTURE(L);
        CHECK(dev <= 3e-5);  // L <= 6 stay below 1e-5; the rest is rounding of the recursion
      }
}
#endif
