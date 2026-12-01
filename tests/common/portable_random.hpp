// Random distributions for the tests that draw the same numbers with every standard library (header-only).
//
// std::uniform_int_distribution, std::uniform_real_distribution and std::normal_distribution are
// implementation-defined. libstdc++ and the MSVC library happen to agree for a 64-bit engine, libc++ (macOS)
// does not: there the "random" test cases were other cases (found 2026-11-30, unit.test_random_order). The
// classes below reproduce libstdc++'s algorithms for std::mt19937_64, so the cases on Linux are bit for bit what
// they were. Reals can still differ in the last digit between platforms where std::log is involved (normal).
// The shuffle below fixes the permutation as well as the draw order.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <type_traits>

namespace bite::testing {
namespace rnd_detail {

template <class G>
constexpr void require_64bit_engine() {
  static_assert(G::min() == 0 && G::max() == std::numeric_limits<std::uint64_t>::max(),
                "portable_random: a 64-bit engine (std::mt19937_64) is required");
}

/// high and low half of the 128-bit product a * b
inline void mul64(std::uint64_t a, std::uint64_t b, std::uint64_t& hi, std::uint64_t& lo) {
  const std::uint64_t m = 0xffffffffu;
  const std::uint64_t a0 = a & m, a1 = a >> 32, b0 = b & m, b1 = b >> 32;
  const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const std::uint64_t mid = (p00 >> 32) + (p01 & m) + (p10 & m);
  lo = (mid << 32) | (p00 & m);
  hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

/// uniform in [0, 1): one 64-bit draw scaled by 2^-64 (libstdc++'s generate_canonical<double, 53>)
template <class G>
double canonical(G& g) {
  require_64bit_engine<G>();
  const double r = static_cast<double>(static_cast<std::uint64_t>(g())) * 0x1p-64;
  return r >= 1.0 ? std::nextafter(1.0, 0.0) : r;
}

}  // namespace rnd_detail

/// integers uniform in [a, b] (Lemire's nearly divisionless method on the 128-bit product, as libstdc++)
template <class T = int>
class uniform_int_distribution {
  static_assert(std::is_integral_v<T> && sizeof(T) <= 8, "portable_random: integer type of at most 64 bits");

 public:
  using result_type = T;
  explicit uniform_int_distribution(T a = 0, T b = std::numeric_limits<T>::max()) : a_(a), b_(b) {}
  T a() const { return a_; }
  T b() const { return b_; }

  template <class G>
  T operator()(G& g) const {
    rnd_detail::require_64bit_engine<G>();
    using U = std::uint64_t;
    const U ua = static_cast<U>(a_), urange = static_cast<U>(b_) - ua;
    if (urange == std::numeric_limits<U>::max()) return static_cast<T>(static_cast<U>(g()) + ua);
    const U range = urange + 1;
    U hi, lo;
    rnd_detail::mul64(static_cast<U>(g()), range, hi, lo);
    if (lo < range) {
      const U threshold = (U{0} - range) % range;
      while (lo < threshold) rnd_detail::mul64(static_cast<U>(g()), range, hi, lo);
    }
    return static_cast<T>(hi + ua);
  }

 private:
  T a_, b_;
};

/// Fisher-Yates shuffle using the portable integer draws, from the end of the range to the front.
template <class It, class G>
void shuffle(It first, It last, G& g) {
  using Diff = std::iter_difference_t<It>;
  for (Diff n = last - first; n > 1; --n)
    std::iter_swap(first + (n - 1), first + uniform_int_distribution<Diff>(0, n - 1)(g));
}

/// doubles uniform in [a, b)
template <class T = double>
class uniform_real_distribution {
  static_assert(std::is_same_v<T, double>, "portable_random: double only");

 public:
  using result_type = double;
  explicit uniform_real_distribution(double a = 0.0, double b = 1.0) : a_(a), b_(b) {}
  double a() const { return a_; }
  double b() const { return b_; }

  template <class G>
  double operator()(G& g) const {
    return rnd_detail::canonical(g) * (b_ - a_) + a_;
  }

 private:
  double a_, b_;
};

/// normal deviates by the polar method with one saved value, as libstdc++
template <class T = double>
class normal_distribution {
  static_assert(std::is_same_v<T, double>, "portable_random: double only");

 public:
  using result_type = double;
  explicit normal_distribution(double mean = 0.0, double stddev = 1.0) : mean_(mean), stddev_(stddev) {}

  template <class G>
  double operator()(G& g) {
    double ret;
    if (saved_available_) {
      saved_available_ = false;
      ret = saved_;
    } else {
      double x, y, r2;
      do {
        x = 2.0 * rnd_detail::canonical(g) - 1.0;
        y = 2.0 * rnd_detail::canonical(g) - 1.0;
        r2 = x * x + y * y;
      } while (r2 > 1.0 || r2 == 0.0);
      const double mult = std::sqrt(-2 * std::log(r2) / r2);
      saved_ = x * mult;
      saved_available_ = true;
      ret = y * mult;
    }
    return ret * stddev_ + mean_;
  }

 private:
  double mean_, stddev_, saved_ = 0.0;
  bool saved_available_ = false;
};

}  // namespace bite::testing
