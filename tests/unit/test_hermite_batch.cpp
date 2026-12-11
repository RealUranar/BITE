// Batched Hermite Coulomb integrals (md/hermite_batch.hpp) against the scalar md::hermite_r.
// Also run in the width-1 / width-2 builds (BITE_SIMD_WIDTH).
#include <doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include "common/portable_random.hpp"
#include <sstream>
#include <string>
#include <vector>

#include "math/boys_simd.hpp"
#include "math/boys.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_scaled_batch.hpp"

using namespace bite;

namespace {

using Vec = std::vector<double>;
constexpr double kEps = std::numeric_limits<double>::epsilon();

struct Pairs {
  Vec alpha, x, y, z;
};

Pairs random_pairs(std::mt19937_64& rng, std::size_t n) {
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  Pairs p;
  for (std::size_t i = 0; i < n; ++i) {
    p.alpha.push_back(std::pow(10.0, -2.0 + 6.0 * u(rng)));
    const double r = u(rng);
    double s = 3.0;
    if (r < 0.1) s = 0.0;                    // coincident centres (T = 0)
    else if (r < 0.2) s = 1e-4;              // tiny T
    else if (r < 0.3) s = 300.0;             // far (large-T Boys branch)
    p.x.push_back(s * (2.0 * u(rng) - 1.0));
    p.y.push_back(s * (2.0 * u(rng) - 1.0));
    p.z.push_back(s * (2.0 * u(rng) - 1.0));
  }
  return p;
}

// Deviation statistics of a batch result against the scalar routine.
struct Dev {
  std::size_t n = 0, identical = 0;
  double max_ulp = 0.0;     // max |d| / (eps |R_ref|) over nonzero reference values
  double max_scaled = 0.0;  // max |d| / (eps max_h' |R_ref| over the same level N)
  std::string where;
  void merge(const Dev& o) {
    n += o.n;
    identical += o.identical;
    max_ulp = std::max(max_ulp, o.max_ulp);
    max_scaled = std::max(max_scaled, o.max_scaled);
  }
};

Dev compare_to_scalar(int L, const Pairs& p, double omega, const double* R, std::size_t ldr) {
  Dev d;
  const std::size_t n = p.x.size();
  const int nh = md::nherm(L);
  Vec Rs(static_cast<std::size_t>(nh)), sc(Rs.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double PC[3] = {p.x[i], p.y[i], p.z[i]};
    md::hermite_r(L, p.alpha[i], PC, omega, Rs.data(), sc.data());
    for (int N = 0; N <= L; ++N) {
      const int h0 = md::nherm(N - 1), h1 = md::nherm(N);
      double lvl = 0.0;
      for (int h = h0; h < h1; ++h) lvl = std::max(lvl, std::abs(Rs[static_cast<std::size_t>(h)]));
      for (int h = h0; h < h1; ++h) {
        const double ref = Rs[static_cast<std::size_t>(h)];
        const double v = R[static_cast<std::size_t>(h) * ldr + i];
        ++d.n;
        if (std::memcmp(&ref, &v, 8) == 0) {
          ++d.identical;
          continue;
        }
        const double diff = std::abs(v - ref);
        if (!std::isfinite(v)) d.max_ulp = d.max_scaled = 1e300;
        if (ref != 0.0) d.max_ulp = std::max(d.max_ulp, diff / (kEps * std::abs(ref)));
        const double sc_ = lvl > 0.0 ? diff / (kEps * lvl) : 1e300;
        if (sc_ > d.max_scaled) {
          d.max_scaled = sc_;
          std::ostringstream o;
          o.precision(17);
          o << "L=" << L << " h=" << h << " alpha=" << p.alpha[i] << " PC=(" << p.x[i] << "," << p.y[i] << "," << p.z[i]
            << ") ref=" << ref << " got=" << v << " level max=" << lvl;
          d.where = o.str();
        }
      }
    }
  }
  return d;
}

}  // namespace

TEST_CASE("hermite_batch: per-pair and common-alpha batches reproduce scalar hermite_r (L <= 24, omega)") {
  std::mt19937_64 rng(2025);
  Dev total;
  for (double omega : {0.0, 0.37, -0.37}) {
    for (int L : {0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 16, 20, 24}) {
      for (std::size_t n : {1, 3, 4, 5, 8, 9, 16, 17, 30}) {
        const Pairs p = random_pairs(rng, n);
        const int nh = md::nherm(L);
        const std::size_t ldr = n + 3;
        const double sentinel = -777.0;
        Vec R(static_cast<std::size_t>(nh) * ldr, sentinel);
        Vec scratch(md::hermite_r_batch_scratch_size(L));
        md::hermite_r_batch(L, n, p.alpha.data(), p.x.data(), p.y.data(), p.z.data(), omega, R.data(), ldr,
                            scratch.data());
        const Dev d = compare_to_scalar(L, p, omega, R.data(), ldr);
        bool pad_ok = true;
        for (int h = 0; h < nh; ++h)
          for (std::size_t i = n; i < ldr; ++i) pad_ok = pad_ok && R[static_cast<std::size_t>(h) * ldr + i] == sentinel;
        CAPTURE(L);
        CAPTURE(n);
        CAPTURE(omega);
        CHECK(pad_ok);
        CAPTURE(d.where);
        CHECK(d.max_scaled <= 4.0);
        CHECK(d.max_ulp <= 4.0);
        total.merge(d);

        // common alpha: same pairs with alpha = alpha[0]
        Pairs q = p;
        std::fill(q.alpha.begin(), q.alpha.end(), p.alpha[0]);
        Vec R2(static_cast<std::size_t>(nh) * n);
        md::hermite_r_batch_common_alpha(L, n, q.alpha[0], q.x.data(), q.y.data(), q.z.data(), omega, R2.data(), n,
                                         scratch.data());
        const Dev d2 = compare_to_scalar(L, q, omega, R2.data(), n);
        CAPTURE(d2.where);
        CHECK(d2.max_scaled <= 4.0);
        CHECK(d2.max_ulp <= 4.0);
        total.merge(d2);
      }
    }
  }
  MESSAGE("hermite_batch vs scalar (width " << math::boys_simd_width() << "): " << total.n << " values, "
                                            << double(total.identical) / double(total.n)
                                            << " bit-identical; max |d|/(eps |R|) = " << total.max_ulp
                                            << ", max |d|/(eps max_level |R|) = " << total.max_scaled);
}

TEST_CASE("hermite_batch: scaled batch with branch-sorted Boys lanes is bit-identical to the plain one") {
  // random_pairs mixes T = 0, tiny, moderate and large (> T_sw) lanes, so nearly every Boys group mixes branches
  std::mt19937_64 rng(4242);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int L : {0, 1, 2, 3, 4, 5, 6, 8, 9, 12}) {
    for (std::size_t n : {1, 5, 16, 17, 40, 100, 333}) {
      const Pairs p = random_pairs(rng, n);
      const std::size_t np = md::hermite_lanes_padded(n);
      Vec alpha(np, 1.0), x(np, 0.0), y(np, 0.0), z(np, 0.0), scale(np, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        alpha[i] = p.alpha[i];
        x[i] = p.x[i];
        y[i] = p.y[i];
        z[i] = p.z[i];
        scale[i] = u(rng);
      }
      const int nh = md::nherm(L);
      const std::size_t ldr = np + 8;
      Vec R0(static_cast<std::size_t>(nh) * ldr, -777.0), R1 = R0;
      Vec scratch(md::hermite_r_batch_scaled_sorted_scratch(L, n), std::nan(""));
      md::hermite_r_batch_scaled(L, n, alpha.data(), x.data(), y.data(), z.data(), scale.data(), R0.data(), ldr,
                                 scratch.data());
      md::hermite_r_batch_scaled_sorted(L, n, alpha.data(), x.data(), y.data(), z.data(), scale.data(), R1.data(), ldr,
                                        scratch.data());
      CAPTURE(L);
      CAPTURE(n);
      CHECK(std::memcmp(R0.data(), R1.data(), R0.size() * sizeof(double)) == 0);
    }
  }
}

TEST_CASE("hermite_batch: Boys order range equals the rows of the full batch; stage-m0 tables (I45)") {
  std::mt19937_64 rng(4545);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  // Boys range: bit-identical to the rows mmin..mmax of boys_batch_simd(mmax)
  for (std::size_t n : {1, 7, 16, 37, 200}) {
    Vec T(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double r = u(rng);
      T[i] = r < 0.1 ? 0.0 : r < 0.5 ? 40.0 * u(rng) : std::pow(10.0, 6.0 * u(rng) - 2.0);
    }
    for (int mmax : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17, 24}) {
      const std::size_t ldf = n + 3;
      Vec F(static_cast<std::size_t>(mmax + 1) * ldf, -1.0);
      math::boys_batch_simd(mmax, T.data(), n, F.data(), ldf);
      for (int mmin = 0; mmin <= mmax; ++mmin) {
        Vec G(static_cast<std::size_t>(mmax - mmin + 1) * ldf, -1.0);
        math::boys_batch_simd_range(mmin, mmax, T.data(), n, G.data(), ldf);
        CAPTURE(n);
        CAPTURE(mmax);
        CAPTURE(mmin);
        CHECK(std::memcmp(G.data(), F.data() + static_cast<std::size_t>(mmin) * ldf, G.size() * sizeof(double)) == 0);
      }
    }
  }
  // stage m0 against hermite_r_from_seeds with the seeds scale (-2 alpha)^(m0+n) F_(m0+n) (scalar Boys)
  for (int L : {0, 1, 2, 3, 4, 6}) {
    for (int m0 : {1, 2, 3, 5}) {
      const std::size_t n = 61;
      const Pairs p = random_pairs(rng, n);
      const std::size_t np = md::hermite_lanes_padded(n), ldr = np + 8;
      Vec alpha(np, 1.0), x(np, 0.0), y(np, 0.0), z(np, 0.0), scale(np, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        alpha[i] = p.alpha[i], x[i] = p.x[i], y[i] = p.y[i], z[i] = p.z[i];
        scale[i] = 2.0 * u(rng) - 1.0;
      }
      const int nh = md::nherm(L);
      Vec R(static_cast<std::size_t>(nh) * ldr, -777.0);
      Vec scratch(md::hermite_r_batch_scaled_sorted_scratch(L + m0, n), std::nan(""));
      md::hermite_r_batch_scaled_sorted_m0(L, m0, n, alpha.data(), x.data(), y.data(), z.data(), scale.data(), R.data(),
                                           ldr, scratch.data());
      double worst = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double pc[3] = {x[i], y[i], z[i]};
        double Fm[64], seeds[64];
        math::boys(m0 + L, alpha[i] * (x[i] * x[i] + y[i] * y[i] + z[i] * z[i]), Fm);
        double f = scale[i];
        for (int m = 0; m < m0; ++m) f *= -2.0 * alpha[i];
        for (int m = 0; m <= L; ++m, f *= -2.0 * alpha[i]) seeds[m] = f * Fm[m0 + m];
        Vec ref(static_cast<std::size_t>(nh)), scr(static_cast<std::size_t>(nh));
        md::hermite_r_from_seeds(L, seeds, pc, ref.data(), scr.data());
        for (int N = 0; N <= L; ++N) {  // per level, relative to the largest value of the level
          const int h0 = N == 0 ? 0 : md::nherm(N - 1);
          double big = 0.0, d = 0.0;
          for (int h = h0; h < md::nherm(N); ++h) {
            big = std::max(big, std::fabs(ref[static_cast<std::size_t>(h)]));
            d = std::max(d, std::fabs(R[static_cast<std::size_t>(h) * ldr + i] - ref[static_cast<std::size_t>(h)]));
          }
          worst = std::max(worst, big > 0.0 ? d / big : d);
        }
      }
      CAPTURE(L);
      CAPTURE(m0);
      CHECK(worst <= 1e-13);
    }
  }
}

TEST_CASE("hermite_batch: weighted sum over points equals the scalar sum") {
  std::mt19937_64 rng(77);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  double worst = 0.0;
  for (double omega : {0.0, 0.5, -0.5}) {
    for (int L : {0, 1, 2, 4, 7, 12, 16}) {
      for (std::size_t n : {0, 1, 3, 4, 5, 8, 17, 100}) {
        const double alpha = std::pow(10.0, 2.0 * u(rng) + 1.0);
        const double P[3] = {u(rng), u(rng), u(rng)};
        Vec cx(n), cy(n), cz(n), w(n);
        for (std::size_t i = 0; i < n; ++i) {
          const double s = (i % 7 == 3) ? 200.0 : 2.0;
          cx[i] = s * u(rng);
          cy[i] = s * u(rng);
          cz[i] = s * u(rng);
          w[i] = (i % 5 == 2) ? 0.0 : 3.0 * u(rng);
        }
        if (n > 0) {  // one point exactly at P
          cx[0] = P[0];
          cy[0] = P[1];
          cz[0] = P[2];
        }
        const int nh = md::nherm(L);
        Vec Rsum(static_cast<std::size_t>(nh), 1e300), ref(static_cast<std::size_t>(nh), 0.0),
            mag(static_cast<std::size_t>(nh), 0.0);
        Vec scratch(md::hermite_r_batch_scratch_size(L));
        md::hermite_r_batch_sum(L, alpha, P, n, cx.data(), cy.data(), cz.data(), w.data(), omega, Rsum.data(),
                                scratch.data());
        Vec R(static_cast<std::size_t>(nh)), sc(R.size());
        for (std::size_t i = 0; i < n; ++i) {
          const double PC[3] = {P[0] - cx[i], P[1] - cy[i], P[2] - cz[i]};
          md::hermite_r(L, alpha, PC, omega, R.data(), sc.data());
          for (int h = 0; h < nh; ++h) {
            ref[static_cast<std::size_t>(h)] += w[i] * R[static_cast<std::size_t>(h)];
            mag[static_cast<std::size_t>(h)] += std::abs(w[i] * R[static_cast<std::size_t>(h)]);
          }
        }
        for (int h = 0; h < nh; ++h) {
          const std::size_t k = static_cast<std::size_t>(h);
          const double e = std::abs(Rsum[k] - ref[k]);
          if (mag[k] == 0.0) {
            CHECK(Rsum[k] == 0.0);
          } else {
            worst = std::max(worst, e / mag[k]);
          }
        }
      }
    }
  }
  MESSAGE("hermite_r_batch_sum vs scalar sum: max |d| / sum|w R| = " << worst);
  CHECK(worst <= 1e-14);
}

TEST_CASE("hermite_batch: timing (ns per pair, batch vs scalar loop)") {
  std::mt19937_64 rng(5);
  std::ostringstream os;
  volatile double sink = 0.0;
  for (int L : {0, 4, 8, 12, 20}) {
    const std::size_t n = 256;
    Pairs p = random_pairs(rng, n);
    const int nh = md::nherm(L);
    Vec R(static_cast<std::size_t>(nh) * n), Rs(static_cast<std::size_t>(nh)), sc(Rs.size());
    Vec scratch(md::hermite_r_batch_scratch_size(L));
    double best[2] = {1e30, 1e30};
    for (int rep = 0; rep < 5; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      for (std::size_t i = 0; i < n; ++i) {
        const double PC[3] = {p.x[i], p.y[i], p.z[i]};
        md::hermite_r(L, p.alpha[i], PC, 0.0, Rs.data(), sc.data());
        sink = sink + Rs[static_cast<std::size_t>(nh - 1)];
      }
      auto t1 = std::chrono::steady_clock::now();
      md::hermite_r_batch(L, n, p.alpha.data(), p.x.data(), p.y.data(), p.z.data(), 0.0, R.data(), n, scratch.data());
      auto t2 = std::chrono::steady_clock::now();
      sink = sink + R[0];
      best[0] = std::min(best[0], std::chrono::duration<double, std::nano>(t1 - t0).count() / double(n));
      best[1] = std::min(best[1], std::chrono::duration<double, std::nano>(t2 - t1).count() / double(n));
    }
    os << "\n  L=" << L << ": scalar " << best[0] << " ns, batch " << best[1] << " ns (x" << best[0] / best[1] << ")";
  }
  MESSAGE("hermite_batch timing (width " << math::boys_simd_width() << "):" << os.str());
  (void)sink;
}
