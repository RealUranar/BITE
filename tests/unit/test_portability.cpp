// core/portability.hpp: aligned allocation and macros compile and behave on every platform.
#include <doctest.h>

#include <cstdint>
#include <initializer_list>

#include "core/portability.hpp"

namespace {
double sum_restrict(const double* GTOINT_RESTRICT a, const double* GTOINT_RESTRICT b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
}  // namespace

TEST_CASE("aligned_malloc returns aligned, writable memory") {
  for (std::size_t align : {std::size_t{16}, std::size_t{32}, std::size_t{64}, std::size_t{128}}) {
    void* p = gtoint::detail::aligned_malloc(1000, align);
    REQUIRE(p != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(p) % align == 0);
    static_cast<char*>(p)[999] = 1;
    gtoint::detail::aligned_free(p);
  }
  void* z = gtoint::detail::aligned_malloc(0, 64);  // zero bytes: still a valid, freeable pointer
  CHECK(z != nullptr);
  gtoint::detail::aligned_free(z);
}

TEST_CASE("portability macros") {
  const double a[3] = {1, 2, 3}, b[3] = {4, 5, 6};
  CHECK(sum_restrict(a, b, 3) == 32.0);
  CHECK(GTOINT_LIKELY(true));
  CHECK_FALSE(GTOINT_UNLIKELY(false));
}
