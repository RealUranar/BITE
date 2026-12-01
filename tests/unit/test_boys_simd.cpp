// SIMD Boys function (math/boys_simd.hpp) against the 30-digit reference data and against the
// scalar boys(). Also run in the width-1 / width-2 builds (BITE_SIMD_WIDTH).
#include "doctest.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include "common/portable_random.hpp"
#include <sstream>
#include <string>
#include <vector>

#include "math/boys.hpp"
#include "math/boys_simd.hpp"

using namespace bite::math;

namespace {

constexpr int kM = boys_max_m;

double rel_err(double x, double ref) { return std::fabs(x - ref) / std::fabs(ref); }

struct RefRow {
  double T;
  double F[kM + 1];
};

std::vector<RefRow> load_reference() {
  const std::string path = std::string(BITE_SOURCE_DIR) + "/tests/unit/data/boys_ref.txt";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "cannot open " << path);
  std::vector<RefRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    RefRow r{};
    const char* p = line.data();
    const char* end = p + line.size();
    double vals[kM + 2];
    int n = 0;
    while (p < end && n < kM + 2) {
      while (p < end && *p == ' ') ++p;
      if (p >= end) break;
      auto res = std::from_chars(p, end, vals[n]);
      if (res.ec == std::errc::result_out_of_range) {
        // libstdc++ 11 calls the table's subnormal entries out of range; strtod reads them (line ends in NUL)
        char* e = nullptr;
        vals[n] = std::strtod(p, &e);
        REQUIRE(std::abs(vals[n]) < 1e-300);
        res = {e, e == p ? std::errc::invalid_argument : std::errc()};
      }
      REQUIRE(res.ec == std::errc());
      p = res.ptr;
      ++n;
    }
    REQUIRE(n == kM + 2);
    r.T = vals[0];
    std::memcpy(r.F, vals + 1, sizeof(r.F));
    rows.push_back(r);
  }
  return rows;
}

using BatchFn = void (*)(int, const double*, std::size_t, double*, std::size_t);
void fast_fn(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) {
  boys_batch_simd(mmax, T, n, F, ldf);
}
void exact_fn(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) {
  boys_batch_simd_exact(mmax, T, n, F, ldf);
}

}  // namespace

TEST_CASE("boys_simd: accuracy against 30-digit reference, every mmax, mixed batch") {
  auto rows = load_reference();
  rows.erase(std::remove_if(rows.begin(), rows.end(), [](const RefRow& r) { return r.T > 1e4; }), rows.end());
  REQUIRE(rows.size() > 1000);
  // shuffle so that small, switch-region and large T share vectors
  std::mt19937_64 rng(31337);
  bite::testing::shuffle(rows.begin(), rows.end(), rng);
  const std::size_t n = rows.size();
  std::vector<double> T(n);
  for (std::size_t i = 0; i < n; ++i) T[i] = rows[i].T;
  const std::size_t ld = boys_simd_padded(n);
  std::vector<double> F((kM + 1) * ld);
  for (int mode = 0; mode < 2; ++mode) {
    const BatchFn fn = mode == 0 ? fast_fn : exact_fn;
    double worst = 0.0, wT = 0.0;
    int wm = -1, wmmax = -1;
    std::size_t nvals = 0, nok = 0;
    for (int mmax = 0; mmax <= kM; ++mmax) {
      fn(mmax, T.data(), n, F.data(), ld);
      for (std::size_t i = 0; i < n; ++i)
        for (int m = 0; m <= mmax; ++m) {
          const double e = rel_err(F[m * ld + i], rows[i].F[m]);
          ++nvals;
          if (e <= 4e-15) ++nok;
          if (!(e <= worst)) {
            worst = e;
            wT = rows[i].T;
            wm = m;
            wmmax = mmax;
          }
        }
    }
    MESSAGE("boys_simd (" << std::string(mode == 0 ? "fast" : "exact") << ", width " << boys_simd_width() << "): " << nvals
                          << " values, max rel err " << worst << " at m=" << wm << " (mmax=" << wmmax
                          << ") T=" << wT << "; fraction <= 4e-15: " << double(nok) / double(nvals));
    CHECK(worst <= 1e-14);
    CHECK(double(nok) / double(nvals) >= 0.99);
  }
}

TEST_CASE("boys_simd: T = 0 and denormal T give exactly 1/(2m+1)") {
  for (int mmax : {0, 1, 3, 4, 8, 9, 17, 40}) {
    const double T[5] = {0.0, 5e-324, 1e-300, 0.0, 0.0};
    std::vector<double> F((mmax + 1) * 8, -1.0);
    for (int mode = 0; mode < 2; ++mode) {
      (mode == 0 ? fast_fn : exact_fn)(mmax, T, 5, F.data(), 8);
      for (int m = 0; m <= mmax; ++m)
        for (int i = 0; i < 5; ++i) CHECK(F[m * 8 + i] == 1.0 / (2 * m + 1));
    }
  }
}

TEST_CASE("boys_simd: exact mode is bit-identical to scalar boys()") {
  std::mt19937_64 rng(4711);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  for (int mmax : {0, 1, 2, 5, 12, 24, 33, 40}) {
    const std::size_t n = 1003;
    std::vector<double> T(n);
    for (auto& t : T) {
      const double r = u(rng);
      t = r < 0.5   ? 60.0 * u(rng)
          : r < 0.7 ? std::pow(10.0, -12.0 + 16.0 * u(rng))
          : r < 0.8 ? 650.0 + 150.0 * u(rng)  // subnormal e^-T range
                    : boys_switch_T(mmax) + u(rng) - 0.5;
    }
    std::vector<double> F((mmax + 1) * n);
    boys_batch_simd_exact(mmax, T.data(), n, F.data(), n);
    double G[kM + 1];
    std::size_t ndiff_grid = 0, ndiff_large = 0;
    double worst_large = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      boys(mmax, T[i], G);
      for (int m = 0; m <= mmax; ++m) {
        const double v = F[m * n + i];
        if (T[i] < boys_switch_T(mmax)) {
          if (std::memcmp(&v, &G[m], 8) != 0) ++ndiff_grid;
        } else {
          worst_large = std::max(worst_large, rel_err(v, G[m]));
          if (std::memcmp(&v, &G[m], 8) != 0) ++ndiff_large;
        }
      }
    }
    CAPTURE(mmax);
    CHECK(ndiff_grid == 0);
    CHECK(worst_large <= 4.5e-16);  // <= 2 ulp (exp may differ from std::exp by an ulp)
    if (ndiff_large) MESSAGE("mmax=" << mmax << ": " << ndiff_large << " large-T values differ from scalar");
  }
}

TEST_CASE("boys_simd: fast mode vs scalar, huge T, tails and strides") {
  std::mt19937_64 rng(99);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  double worst = 0.0;
  for (int mmax : {0, 1, 3, 4, 7, 8, 9, 15, 16, 24, 31, 40}) {
    for (std::size_t n : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 64, 333}) {
      std::vector<double> T(n);
      for (auto& t : T) {
        const double r = u(rng);
        t = r < 0.4 ? 60.0 * u(rng) : r < 0.9 ? std::pow(10.0, -10.0 + 14.0 * u(rng)) : std::pow(10.0, 300.0 * u(rng));
      }
      for (std::size_t ldf : {n, boys_simd_padded(n), n + 5}) {
        const double sentinel = -12345.0;
        std::vector<double> F((mmax + 1) * ldf + 3, sentinel);
        if (ldf == boys_simd_padded(n))
          boys_batch_simd(mmax, T.data(), n, F.data());
        else
          boys_batch_simd(mmax, T.data(), n, F.data(), ldf);
        double G[kM + 1];
        bool pad_ok = true;
        for (std::size_t i = 0; i < n; ++i) {
          boys(mmax, T[i], G);
          for (int m = 0; m <= mmax; ++m) {
            const double v = F[m * ldf + i];
            if (G[m] == 0.0) {
              CHECK(v == 0.0);
            } else {
              worst = std::max(worst, rel_err(v, G[m]));
            }
          }
        }
        for (int m = 0; m <= mmax; ++m)
          for (std::size_t i = n; i < ldf; ++i) pad_ok = pad_ok && F[m * ldf + i] == sentinel;
        for (std::size_t i = (mmax + 1) * ldf; i < F.size(); ++i) pad_ok = pad_ok && F[i] == sentinel;
        CAPTURE(mmax);
        CAPTURE(n);
        CAPTURE(ldf);
        CHECK(pad_ok);
      }
    }
  }
  MESSAGE("boys_simd fast vs scalar (incl. T up to 1e300): max rel diff " << worst);
  CHECK(worst <= 1e-14);
}

TEST_CASE("boys_simd: timing (ns per T value)") {
  constexpr std::size_t kN = 1 << 12;
  std::mt19937_64 rng(4242);
  bite::testing::uniform_real_distribution<double> u(0.0, 50.0);
  std::vector<double> T(kN), F((kM + 1) * kN);
  for (auto& t : T) t = u(rng);
  std::ostringstream os;
  volatile double sink = 0.0;
  const char* label[4] = {"\n random T in [0,50]:", "\n sorted T in [0,50]:", "\n random T in [0,30] (grid branch):",
                          "\n random T in [70,1000] (large-T branch):"};
  for (int dist = 0; dist < 4; ++dist) {
    if (dist == 1) std::sort(T.begin(), T.end());
    if (dist == 2)
      for (auto& t : T) t = 0.6 * u(rng);  // [0, 30]: grid branch only (T_sw >= 36)
    if (dist == 3)
      for (auto& t : T) t = 70.0 + 18.6 * u(rng);  // large-T branch only (T_sw <= 54)
    os << label[dist];
    for (int mmax : {0, 4, 8, 16, 24}) {
      double best[3] = {1e30, 1e30, 1e30};
      for (int rep = 0; rep < 7; ++rep)
        for (int k = 0; k < 3; ++k) {
          const auto t0 = std::chrono::steady_clock::now();
          if (k == 0) boys_batch(mmax, T.data(), kN, F.data());
          if (k == 1) boys_batch_simd(mmax, T.data(), kN, F.data(), kN);
          if (k == 2) boys_batch_simd_exact(mmax, T.data(), kN, F.data(), kN);
          const auto t1 = std::chrono::steady_clock::now();
          sink = sink + F[kN - 1];
          best[k] = std::min(best[k], std::chrono::duration<double, std::nano>(t1 - t0).count() / kN);
        }
      os << "\n  mmax=" << mmax << ": scalar " << best[0] << " ns, simd " << best[1] << " ns (x" << best[0] / best[1]
         << "), simd-exact " << best[2] << " ns (x" << best[0] / best[2] << ")";
    }
  }
  MESSAGE("boys_simd timing (width " << boys_simd_width() << "):" << os.str());
  (void)sink;
}
