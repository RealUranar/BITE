// The random cases of the test suite must be the same on every compiler and standard library:
//  - the order of the draws must be fixed by the code (braced lists, separate statements), never left to the
//    compiler as with call arguments (GCC and clang differ; tools/check_rng_order.py scans the tests for it);
//  - the engine and the distributions must give the same numbers everywhere. The std:: distributions do not
//    (libc++ draws other numbers than libstdc++ and the MSVC library), so the tests use the ones of
//    common/portable_random.hpp, which reproduce libstdc++'s draws for std::mt19937_64.
#include <doctest.h>

#include <array>
#include <cmath>
#include <random>
#include "common/portable_random.hpp"

#include "common/random_shells.hpp"
#include "core/portability.hpp"

using namespace bite;
using namespace bite::testing;

TEST_CASE("random_shell with a braced spec draws l, nprim, ncontr from left to right") {
  bite::testing::uniform_int_distribution<int> ul(0, 6), unp(1, 4), unc(1, 3);
  for (unsigned seed = 1; seed <= 20; ++seed) {
    std::mt19937_64 a(seed), b(seed);
    const int l = ul(a);
    const int np = unp(a);
    const int nc = unc(a);
    const Shell s1 = random_shell(a, l, np, nc);
    const Shell s2 = random_shell(b, {ul(b), unp(b), unc(b)});
    CHECK(s1.l == s2.l);
    CHECK(s1.ncontr == s2.ncontr);
    CHECK(s1.exponents == s2.exponents);
    CHECK(s1.coefficients == s2.coefficients);
    CHECK(s1.center == s2.center);
    CHECK(a() == b());   // both engines consumed the same number of draws
  }
}

TEST_CASE("engine and distributions give the same draws on every platform") {
  // reference: libstdc++ 11 (GCC 11.5) and the MSVC library of Visual Studio 18, 2026-11-28
  std::mt19937_64 g(2026);
  bite::testing::uniform_int_distribution<int> ui(0, 8);
  bite::testing::uniform_int_distribution<std::size_t> uz(3, 1000);
  bite::testing::uniform_real_distribution<double> ur(-2.0, 60.0);
  const int i1 = ui(g);
  const int i2 = ui(g);
  const std::size_t z = uz(g);
  const double x = ur(g);
  const double y = ur(g);
  CHECK(i1 == 2);
  CHECK(i2 == 5);
  CHECK(z == 486u);
  CHECK(std::abs(x - 45.070281123144326) <= 1e-12);
  CHECK(std::abs(y - 13.847800392224096) <= 1e-12);
}

TEST_CASE("physical_memory_bytes reports a plausible size") {
  const std::size_t m = detail::physical_memory_bytes();
  CHECK(m >= (std::size_t{1} << 28));   // 256 MiB at least, or SIZE_MAX when unknown
}

TEST_CASE("portable shuffle draws the same permutation on every platform") {
  std::mt19937_64 g(2026);
  std::array<int, 10> values{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::array<int, 10> expected{0, 4, 2, 6, 7, 1, 8, 9, 5, 3};
  bite::testing::shuffle(values.begin(), values.end(), g);
  CHECK(values == expected);
}
