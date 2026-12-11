// drv::HessianAccumulator (src/drivers/hessian_accum.hpp), the fixed-chunk Hessian accumulator of the S6 drivers:
//  * chunks are contiguous, non-empty, cover every item and do not depend on anything but the costs and natom;
//  * add_self / add_pair against a dense reference; finish() is exactly symmetric and bit-identical for any
//    thread count.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "common/portable_random.hpp"
#include "drivers/hessian_accum.hpp"

using bite::drv::HessianAccumulator;

namespace {

void check_chunks(const HessianAccumulator& acc, std::size_t nitem) {
  REQUIRE(acc.nchunk() >= 1);
  CHECK(acc.nchunk() <= HessianAccumulator::kMaxChunks);
  CHECK(acc.begin(0) == 0);
  CHECK(acc.end(acc.nchunk() - 1) == nitem);
  for (std::size_t k = 0; k < acc.nchunk(); ++k) {
    CHECK(acc.begin(k) < acc.end(k));
    if (k > 0) CHECK(acc.begin(k) == acc.end(k - 1));
  }
}

}  // namespace

TEST_CASE("HessianAccumulator: chunk bounds") {
  CHECK(HessianAccumulator(3, std::vector<double>{}).nchunk() == 0);
  CHECK(HessianAccumulator(0, std::vector<double>(10, 1.0)).nchunk() == 0);
  for (const std::size_t nitem : {1u, 5u, 63u, 64u, 65u, 1000u}) {
    check_chunks(HessianAccumulator(4, std::vector<double>(nitem, 1.0)), nitem);
    check_chunks(HessianAccumulator(4, std::vector<double>(nitem, 0.0)), nitem);
    std::vector<double> skew(nitem, 1.0);
    skew[0] = 1e6;  // one dominant item: the remaining items still fill the remaining chunks
    check_chunks(HessianAccumulator(4, skew), nitem);
    std::vector<double> tail(nitem, 1.0);
    tail.back() = 1e6;
    check_chunks(HessianAccumulator(4, tail), nitem);
  }
  // large natom: fewer chunks so that the buffers stay within the budget
  const HessianAccumulator big(1000, std::vector<double>(500, 1.0));
  CHECK(big.nchunk() * 3000 * 3001 / 2 <= HessianAccumulator::kBudgetDoubles);
}

TEST_CASE("HessianAccumulator: add_self / add_pair vs dense reference; finish symmetric and thread-independent") {
  const int natom = 5;
  const std::size_t n = 15, nitem = 300;
  std::mt19937_64 rng(5);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<int> A(nitem), B(nitem);
  std::vector<double> blk(9 * nitem), cost(nitem);
  for (std::size_t i = 0; i < nitem; ++i) {
    A[i] = static_cast<int>((i * 7) % natom);
    B[i] = static_cast<int>((i * 3 + i / 5) % natom);  // includes A == B
    for (int e = 0; e < 9; ++e) blk[9 * i + static_cast<std::size_t>(e)] = u(rng);
    cost[i] = 1.0 + static_cast<double>(i % 7);
  }
  // dense reference: self term with the symmetrised block, pair term and its transpose
  std::vector<double> ref(n * n, 0.0);
  for (std::size_t i = 0; i < nitem; ++i) {
    const double* b = &blk[9 * i];
    const std::size_t a = 3 * static_cast<std::size_t>(A[i]), c = 3 * static_cast<std::size_t>(B[i]);
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t y = 0; y < 3; ++y) {
        const double s = x <= y ? b[3 * x + y] : b[3 * y + x];
        ref[(a + x) * n + a + y] += s;
        ref[(a + x) * n + c + y] += b[3 * x + y];
        ref[(c + y) * n + a + x] += b[3 * x + y];
      }
  }
  auto run = [&](int nthreads) {
    HessianAccumulator acc(natom, cost);
    bite::drv::parallel_tasks(acc.nchunk(), nthreads, [&](std::size_t k, bite::drv::ThreadState&) {
      double* s = acc.slot(k);
      for (std::size_t i = acc.begin(k); i < acc.end(k); ++i) {
        acc.add_self(s, A[i], &blk[9 * i]);
        acc.add_pair(s, A[i], B[i], &blk[9 * i]);
      }
    });
    std::vector<double> out(n * n, 42.0);
    acc.finish(out.data(), nthreads);
    return out;
  };
  const std::vector<double> h1 = run(1), h3 = run(3), h8 = run(8);
  CHECK(std::memcmp(h1.data(), h3.data(), h1.size() * sizeof(double)) == 0);
  CHECK(std::memcmp(h1.data(), h8.data(), h1.size() * sizeof(double)) == 0);
  double d = 0.0;
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t c = 0; c < n; ++c) {
      CHECK(h1[r * n + c] == h1[c * n + r]);
      d = std::max(d, std::abs(h1[r * n + c] - ref[r * n + c]));
    }
  CHECK(d <= 1e-12);
}
