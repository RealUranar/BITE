// Batched nuclear attraction (kernel::nuclear -> nuclear_batch.cpp, SIMD across point charges)
// against libcint and against the previous scalar implementation (kept below as a test-only
// reference). Charge counts 1, 3, 4, 5, 17, 1000 exercise full blocks and every remainder;
// charges on basis centres, far away (1e3 bohr) and with q = 0; l up to 8; both angular types.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/random_shells.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"
#include "oracle/kernels.hpp"
#include "oracle_arbiter.hpp"
#include "md/hermite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
inline std::size_t sz(int n) { return static_cast<std::size_t>(n); }

// The scalar nuclear-attraction kernel as it was before batching (one hermite_r per charge).
void nuclear_scalar_ref(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                        kernel::Workspace& ws, double* out) {
  kernel::Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t contr_size = sz(kernel::cart_block_dim(a)) * sz(kernel::cart_block_dim(b));
  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));
  if (!q.empty()) {
    const int nh = md::nherm(L);
    double* prim = ws.alloc(sz(nca) * sz(ncb));
    const std::size_t esz = md::e_size(la, lb);
    double* E = ws.alloc(3 * esz);
    double* R = ws.alloc(sz(nh));
    double* Rsum = ws.alloc(sz(nh));
    double* scratch = ws.alloc(sz(nh));
    for (int ia = 0; ia < a.nprim; ++ia)
      for (int ib = 0; ib < b.nprim; ++ib) {
        const double ea = a.exps[ia], eb = b.exps[ib];
        const double p = ea + eb;
        md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, E);
        if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;
        double P[3];
        // P from the centre difference, as the library since the D1 fix (docs/verification.md): the former
        // absolute form (a A + b B)/p left ulp offsets for coincident centres (noise in parity-zero elements)
        for (int d = 0; d < 3; ++d) {
          const double XAB = a.center[d] - b.center[d];
          P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
        }
        std::memset(Rsum, 0, sz(nh) * sizeof(double));
        for (const PointCharge& c : q) {
          if (c.charge == 0.0) continue;
          const double PC[3] = {P[0] - c.position[0], P[1] - c.position[1], P[2] - c.position[2]};
          md::hermite_r(L, p, PC, 0.0, R, scratch);
          const double w = -c.charge;
          for (int h = 0; h < nh; ++h) Rsum[h] += w * R[h];
        }
        md::hermite_contract_e3_r(la, lb, E, Rsum, prim);
        const kernel::ContractionIndex idx[2] = {kernel::contraction_index(a, ia), kernel::contraction_index(b, ib)};
        kernel::accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
      }
  }
  const ShellView* sh[2] = {&a, &b};
  kernel::finish_block(1, sh, ang, contr, out, ws);
}

std::vector<PointCharge> make_charges(std::mt19937_64& rng, std::size_t n, const Shell& A, const Shell& B) {
  bite::testing::uniform_real_distribution<double> ux(-3.0, 3.0), uq(-2.0, 6.0);
  std::vector<PointCharge> q;
  for (std::size_t i = 0; i < n; ++i) q.push_back({uq(rng), {ux(rng), ux(rng), ux(rng)}});
  // special charges (kept within the requested count)
  if (n >= 1) q[0].position = A.center;                  // on basis centre A
  if (n >= 3) q[1].position = B.center;                  // on basis centre B
  if (n >= 3) q[2].position = {1.0e3, -2.0e2, 5.0e2};   // far away
  if (n >= 5) q[3].charge = 0.0;                         // skipped
  if (n >= 17) q[16] = {1.0, {0.5 * (A.center[0] + B.center[0]), A.center[1], B.center[2]}};
  return q;
}

struct Stats {
  double vs_scalar = 0.0;  // max |d| / max|V(|q|)| against the previous scalar kernel
  double vs_cint = 0.0;    // max |d| / tol against libcint
};
Stats g_stats;

constexpr int kStrictL = 8;          // as test_one_electron.cpp: libcint itself loses digits above
constexpr double kLibcintHighL = 1e-6;
constexpr double kLibcintStrict = 1e-10;  // allowance (x scale) for libcint round-off amplified by cancellation

void check_pair(std::mt19937_64& rng, int la, int lb, std::size_t ncharges, Angular ang, bool coincident) {
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
  if (coincident) shells[1].center = shells[0].center;
  const auto q = make_charges(rng, ncharges, shells[0], shells[1]);
  const Basis basis(shells, ang);
  const ShellView a = basis.shell(0), b = basis.shell(1);
  const std::size_t n = sz(kernel::block_dim(a, ang)) * sz(kernel::block_dim(b, ang));
  kernel::Workspace ws;
  Vec ours(n, std::nan("")), old(n, std::nan(""));
  kernel::nuclear(a, b, q, ang, ws, ours.data());
  nuclear_scalar_ref(a, b, q, ang, ws, old.data());
  // Cancellation-free magnitude scale: the cartesian block with |q_C| and |contraction
  // coefficients| (random charges of both signs and normalised contractions with mixed signs
  // can make an element far smaller than the primitive / per-charge contributions it sums).
  std::vector<PointCharge> qabs = q;
  for (PointCharge& c : qabs) c.charge = std::abs(c.charge);
  Vec ca(a.coefs, a.coefs + sz(a.nprim * a.ncontr)), cb(b.coefs, b.coefs + sz(b.nprim * b.ncontr));
  for (double& c : ca) c = std::abs(c);
  for (double& c : cb) c = std::abs(c);
  ShellView a_abs = a, b_abs = b;
  a_abs.coefs = ca.data();
  b_abs.coefs = cb.data();
  Vec vabs(sz(kernel::cart_block_dim(a)) * sz(kernel::cart_block_dim(b)));
  nuclear_scalar_ref(a_abs, b_abs, qabs, Angular::Cartesian, ws, vabs.data());
  double scale = 0.0;
  for (double v : vabs) scale = std::max(scale, std::abs(v));
  const double mx = scale;
  double d_old = 0.0;
  for (std::size_t i = 0; i < n; ++i) d_old = std::max(d_old, std::abs(ours[i] - old[i]));
  const std::string what = "la=" + std::to_string(la) + " lb=" + std::to_string(lb) + " nq=" +
                           std::to_string(ncharges) + (ang == Angular::Spherical ? " sph" : " cart") +
                           (coincident ? " coincident" : "");
  INFO(what << ": vs previous scalar kernel max|d| = " << d_old << ", scale = " << mx);
  CHECK(std::isfinite(d_old));
  CHECK(d_old <= 1e-13 * mx);  // summation order only (l = 8 spherical transform amplifies)
  g_stats.vs_scalar = std::max(g_stats.vs_scalar, d_old / std::max(mx, 1e-300));

  ref::CintEnv env({&basis});
  const Vec r = env.nuclear_block({0, 0}, {0, 1}, q);
  REQUIRE(r.size() == n);
  const bool high = la + lb > kStrictL;
  double worst = 0.0;
  std::size_t wi = 0;
  for (std::size_t i = 0; i < n; ++i) {
    // test_one_electron.cpp tolerances, the max|ref| terms taken w.r.t. the |q| scale
    const double tol = 1e-12 + 1e-10 * std::abs(r[i]) + (high ? kLibcintHighL : kLibcintStrict) * mx;
    const double ratio = std::abs(ours[i] - r[i]) / tol;
    if (!(ratio <= worst)) {
      worst = ratio;
      wi = i;
    }
  }
  std::string why;
  bool cint_off = false;
  if (!(worst <= 1.0)) {  // the frozen prototype kernel decides whose deviation it is (oracle_arbiter.hpp)
    oracle::Workspace ows;
    Vec orc(n);
    oracle::nuclear(a, b, q, ang, ows, orc.data());
    cint_off = libcint_is_off({ours.data(), n}, r, orc, why);
    if (cint_off) MESSAGE(what << ": libcint deviates beyond its tolerance; " << why);
  }
  INFO(what << ": vs libcint worst |d|/tol = " << worst << " at " << wi << " ours=" << ours[wi] << " ref=" << r[wi]
            << "; " << why);
  CHECK((worst <= 1.0 || cint_off));
  g_stats.vs_cint = std::max(g_stats.vs_cint, worst);
}

}  // namespace

TEST_CASE("nuclear batch: 1, 3, 4, 5, 17 charges, la, lb <= 8, both angular types") {
  std::mt19937_64 rng(1234);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (std::size_t nq : {1, 3, 4, 5, 17})
      for (int la = 0; la <= 8; ++la)
        for (int lb = 0; lb <= 8; lb += (la >= 5 ? 2 : 1)) check_pair(rng, la, lb, nq, ang, (la + lb) % 4 == 1);
}

TEST_CASE("nuclear batch: 1000 point charges (QM/MM-like), selected classes") {
  std::mt19937_64 rng(4321);
  const int cls[][2] = {{0, 0}, {1, 0}, {1, 1}, {2, 1}, {2, 2}, {3, 2}, {4, 4}, {6, 3}, {8, 8}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& c : cls) check_pair(rng, c[0], c[1], 1000, ang, c[0] == 2 && c[1] == 2);
}

TEST_CASE("nuclear batch: empty and all-zero charge sets give zero blocks") {
  std::mt19937_64 rng(5);
  const Basis basis({random_shell(rng, 2, 2, 1), random_shell(rng, 1, 3, 2)}, Angular::Spherical);
  const ShellView a = basis.shell(0), b = basis.shell(1);
  kernel::Workspace ws;
  const std::size_t n = sz(kernel::block_dim(a, Angular::Spherical)) * sz(kernel::block_dim(b, Angular::Spherical));
  Vec out(n, 1.0);
  kernel::nuclear(a, b, {}, Angular::Spherical, ws, out.data());
  for (double v : out) CHECK(v == 0.0);
  const std::vector<PointCharge> zeros = {{0.0, {0.1, 0.2, 0.3}}, {0.0, {1.0, 0.0, 0.0}}};
  std::fill(out.begin(), out.end(), 1.0);
  kernel::nuclear(a, b, zeros, Angular::Spherical, ws, out.data());
  for (double v : out) CHECK(v == 0.0);
}

TEST_CASE("nuclear batch: report") {
  std::printf("[nuclear batch] max |d|/max|V(|q|)| vs previous scalar kernel = %.3e; worst |d|/tol vs libcint = %.3e\n",
              g_stats.vs_scalar, g_stats.vs_cint);
  std::fflush(stdout);
  CHECK(true);
}
