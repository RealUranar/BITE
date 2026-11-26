// Packed-index helpers and size products with values far beyond 2^31 (no large allocations):
// nbf ~ 5000..200000, naux ~ 20000 must never be computed in 32-bit arithmetic.
#include <doctest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "gtoint/basis.hpp"
#include "gtoint/drivers.hpp"

namespace {
using gtoint::packed_pair_index;
constexpr std::size_t big_n = 200000;

// compile-time checks (constexpr helper, 64-bit results)
static_assert(std::is_same_v<decltype(packed_pair_index(1, 0)), std::size_t>);
static_assert(sizeof(std::size_t) >= 8 || big_n < 60000, "32-bit size_t cannot hold these indices");
}  // namespace

TEST_CASE("packed_pair_index: small values are a bijection onto 0..npair-1") {
  constexpr std::size_t n = 40;
  std::size_t expect = 0;
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu <= mu; ++nu) CHECK(packed_pair_index(mu, nu) == expect++);
  CHECK(expect == n * (n + 1) / 2);
}

TEST_CASE("packed_pair_index: no 32-bit wrap for large basis sets") {
  if constexpr (sizeof(std::size_t) >= 8) {
    // nbf = 200000: last pair index is nbf (nbf+1)/2 - 1 = 20000100000 - 1 > 2^32
    const std::size_t last = packed_pair_index(big_n - 1, big_n - 1);
    CHECK(last == big_n * (big_n + 1) / 2 - 1);
    CHECK(last > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()));
    // first index of a row that crosses 2^31 / 2^32
    CHECK(packed_pair_index(65536, 0) == 65536ull * 65537ull / 2ull);
    CHECK(packed_pair_index(65536, 0) > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()));
    CHECK(packed_pair_index(92682, 0) == 92682ull * 92683ull / 2ull);
    // consecutive rows differ by the row length
    CHECK(packed_pair_index(150001, 0) - packed_pair_index(150000, 150000) == 1);
    // packed 3c size nbf(nbf+1)/2 * naux for nbf = 5000, naux = 20000 (> 2^31 doubles, < 2^63)
    const std::size_t nbf = 5000, naux = 20000;
    const std::size_t packed = nbf * (nbf + 1) / 2 * naux;
    CHECK(packed == 250050000000ull);
    CHECK(packed > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()));
    // dense nbf^2 * naux
    CHECK(nbf * nbf * naux == 500000000000ull);
  }
}

TEST_CASE("Basis::nbf and nshell are 64-bit counts") {
  static_assert(std::is_same_v<decltype(std::declval<const gtoint::Basis&>().nbf()), std::size_t>);
  static_assert(std::is_same_v<decltype(std::declval<const gtoint::Basis&>().nshell()), std::size_t>);
  CHECK(true);
}
