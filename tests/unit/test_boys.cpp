#include "doctest.h"
#include "math/boys.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include "common/portable_random.hpp"
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using bite::math::boys;
using bite::math::boys_batch;
using bite::math::boys_max_m;
using bite::math::boys_switch_T;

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

}  // namespace

// Must be the first test case touching boys(): the table is initialised concurrently here.
TEST_CASE("boys: thread-safe first use") {
  constexpr int kThreads = 8;
  constexpr int kPer = 2000;
  std::vector<std::vector<double>> out(kThreads, std::vector<double>(kPer * (kM + 1)));
  std::atomic<int> ready{0};
  std::vector<std::thread> th;
  for (int t = 0; t < kThreads; ++t) {
    th.emplace_back([&, t] {
      ready.fetch_add(1);
      while (ready.load() < kThreads) {
      }
      for (int j = 0; j < kPer; ++j) boys(kM, 0.03 * j, &out[t][j * (kM + 1)]);
    });
  }
  for (auto& x : th) x.join();
  std::vector<double> ref(kM + 1);
  for (int j = 0; j < kPer; ++j) {
    boys(kM, 0.03 * j, ref.data());
    for (int t = 0; t < kThreads; ++t)
      REQUIRE(std::memcmp(ref.data(), &out[t][j * (kM + 1)], sizeof(double) * (kM + 1)) == 0);
  }
}

TEST_CASE("boys: T = 0 gives exactly 1/(2m+1)") {
  double F[kM + 1];
  for (int mmax = 0; mmax <= kM; ++mmax) {
    boys(mmax, 0.0, F);
    for (int m = 0; m <= mmax; ++m) CHECK(F[m] == 1.0 / (2 * m + 1));
  }
  boys(kM, 5e-324, F);  // denormal T: F_m = 1/(2m+1) - T/(2m+3) rounds to 1/(2m+1)
  for (int m = 0; m <= kM; ++m) CHECK(F[m] == 1.0 / (2 * m + 1));
  boys(kM, 1e-300, F);
  for (int m = 0; m <= kM; ++m) CHECK(F[m] == 1.0 / (2 * m + 1));
}

TEST_CASE("boys: accuracy against 60-digit reference, every mmax") {
  const auto rows = load_reference();
  REQUIRE(rows.size() > 1000);
  double worst = 0.0, worstT = 0.0;
  int worstM = -1, worstMmax = -1;
  std::vector<double> errs;
  errs.reserve(rows.size() * (kM + 1) * (kM + 2) / 2);
  double F[kM + 1];
  for (const RefRow& r : rows) {
    if (r.T > 1e4) continue;
    for (int mmax = 0; mmax <= kM; ++mmax) {
      boys(mmax, r.T, F);
      for (int m = 0; m <= mmax; ++m) {
        const double e = rel_err(F[m], r.F[m]);
        errs.push_back(e);
        if (!(e <= worst)) {
          worst = e;
          worstT = r.T;
          worstM = m;
          worstMmax = mmax;
        }
      }
    }
  }
  std::sort(errs.begin(), errs.end());
  const std::size_t n = errs.size();
  const double p50 = errs[n / 2], p99 = errs[n * 99 / 100], p999 = errs[n * 999 / 1000];
  const double frac_ok =
      double(std::upper_bound(errs.begin(), errs.end(), 4e-15) - errs.begin()) / double(n);
  MESSAGE("boys accuracy: " << n << " values; max rel err " << worst << " at m=" << worstM
                            << " (mmax=" << worstMmax << ") T=" << worstT << "; median " << p50
                            << ", p99 " << p99 << ", p99.9 " << p999
                            << "; fraction <= 4e-15: " << frac_ok);
  CHECK_MESSAGE(worst <= 1e-14, "worst m=" << worstM << " mmax=" << worstMmax << " T=" << worstT
                                           << " rel err " << worst);
  CHECK(frac_ok >= 0.99);
}

TEST_CASE("boys: recursion identities and mmax consistency on 1e5 random T") {
  std::mt19937_64 rng(12345);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  bite::testing::uniform_int_distribution<int> um(1, kM);
  double F[kM + 1], G[kM + 1];
  double worst_down = 0.0, worst_up = 0.0, worst_cons = 0.0, wT = 0.0;
  for (int it = 0; it < 100000; ++it) {
    double T;
    switch (it % 3) {
      case 0: T = 60.0 * u(rng); break;                       // grid / switch region
      case 1: T = std::pow(10.0, -12.0 + 16.0 * u(rng)); break;  // 1e-12 .. 1e4
      default: {  // around branch switches; two statements: the order of the draws must not be the compiler's
        const double Ts = boys_switch_T(um(rng));
        T = Ts + (u(rng) - 0.5);
        break;
      }
    }
    const int mmax = um(rng);
    boys(mmax, T, F);
    boys(kM, T, G);
    const double e = std::exp(-T);
    for (int m = 0; m < mmax; ++m) {
      // downward form (positive terms): F_m = (2T F_{m+1} + e^-T) / (2m+1)
      const double down = (2.0 * T * F[m + 1] + e) / (2 * m + 1);
      const double ed = rel_err(down, F[m]);
      if (ed > worst_down) { worst_down = ed; wT = T; }
      // upward form, judged relative to the size of the terms that cancel
      const double up = (2 * m + 1) * F[m] - e;
      worst_up = std::max(worst_up, std::fabs(up - 2.0 * T * F[m + 1]) / ((2 * m + 1) * F[m]));
      REQUIRE(F[m + 1] <= F[m]);  // monotone in m
    }
    for (int m = 0; m <= mmax; ++m) worst_cons = std::max(worst_cons, rel_err(F[m], G[m]));
  }
  MESSAGE("recursion: downward identity " << worst_down << " (T=" << wT << "), upward "
                                          << worst_up << ", mmax consistency " << worst_cons);
  CHECK(worst_down <= 1e-14);
  CHECK(worst_up <= 1e-14);
  CHECK(worst_cons <= 1e-14);
}

TEST_CASE("boys: large-T asymptotic form") {
  // F_m(T) = Gamma(m+1/2) / (2 T^(m+1/2)) once erfc(sqrt T) ~ 0; check smoothness up to huge T.
  double F[kM + 1];
  for (double T : {1e4, 1e5, 1e6, 1e8, 1e12}) {
    boys(kM, T, F);
    double worst = 0.0;
    for (int m = 0; m <= kM; ++m) {
      const double ref = 0.5 * std::exp(std::lgamma(m + 0.5) - (m + 0.5) * std::log(T));
      worst = std::max(worst, rel_err(F[m], ref));
    }
    CHECK_MESSAGE(worst < 1e-11, "T=" << T << " worst " << worst);  // ref itself ~1e-13
  }
  boys(kM, 1e300, F);
  CHECK(F[0] == std::sqrt(0.78539816339744830962 / 1e300));
  for (int m = 1; m <= kM; ++m) CHECK((F[m] >= 0.0 && F[m] <= F[m - 1]));
}

TEST_CASE("boys: batch is bit-for-bit identical to scalar") {
  std::mt19937_64 rng(777);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  for (int mmax : {0, 1, 3, 12, 24, 40}) {
    for (std::size_t n : {std::size_t(1), std::size_t(7), std::size_t(64), std::size_t(1001)}) {
      std::vector<double> T(n);
      for (auto& t : T) t = (u(rng) < 0.5) ? 70.0 * u(rng) : std::pow(10.0, -10.0 + 14.0 * u(rng));
      std::vector<double> Fb((mmax + 1) * n);
      boys_batch(mmax, T.data(), n, Fb.data());
      double F[kM + 1];
      bool same = true;
      for (std::size_t i = 0; i < n; ++i) {
        boys(mmax, T[i], F);
        for (int m = 0; m <= mmax; ++m) same = same && (std::memcmp(&F[m], &Fb[m * n + i], 8) == 0);
      }
      CHECK_MESSAGE(same, "mmax=" << mmax << " n=" << n);
    }
  }
}

TEST_CASE("boys: timing (ns per call, random T in [0,50])") {
  constexpr std::size_t kN = 1 << 14;
  std::mt19937_64 rng(4242);
  bite::testing::uniform_real_distribution<double> u(0.0, 50.0);
  std::vector<double> T(kN);
  for (auto& t : T) t = u(rng);
  double F[kM + 1];
  volatile double sink = 0.0;
  std::ostringstream os;
  for (int mmax : {0, 4, 12, 24}) {
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      double acc = 0.0;
      const auto t0 = std::chrono::steady_clock::now();
      for (std::size_t i = 0; i < kN; ++i) {
        boys(mmax, T[i], F);
        acc += F[mmax];
      }
      const auto t1 = std::chrono::steady_clock::now();
      sink = sink + acc;
      best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / kN);
    }
    os << " mmax=" << mmax << ": " << best << " ns;";
  }
  MESSAGE("boys timing:" << os.str());
  (void)sink;
}
