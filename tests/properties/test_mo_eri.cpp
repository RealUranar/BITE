#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "bite/drivers.hpp"
#include "drivers/mo_eri_plan.hpp"

using namespace bite;

TEST_CASE("mo_eri: rectangular transforms agree with a dense AO reference") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {0.0, 0.1, 0.0}, {0.7, 0.3}, {0.5, 0.4, -0.5, 0.1}, 2, 0},
                       {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}, 1, 1},
                       {0, {8.0, 0.0, 0.0}, {0.9}, {1.0}, 1, 2}}, angular);
    const std::size_t n = basis.nbf();
    constexpr std::size_t m1 = 9, m2 = 2, m3 = 3, m4 = 4;
    std::vector<double> a(n * m1), b(n * m2), c(n * m3), d(n * m4);
    double phase = 0.2;
    for (auto* coeff : {&a, &b, &c, &d})
      for (double& value : *coeff) {
        value = 0.5 * std::sin(phase);
        phase += 0.6;
      }

    for (double omega : {0.0, 0.4, -0.4}) {
      ExecOptions one;
      one.omega = omega;
      one.nthreads = 1;
      one.screening = omega == 0.0 ? Screening::off() : Screening{};
      one.screening.threshold = 1e-5;
      const auto eri = coulomb_4c(basis, one);
      std::vector<double> out(m1 * m2 * m3 * m4), other(out.size());
      mo_eri(basis, {m1, a}, {m2, b}, {m3, c}, {m4, d}, out, one);
      ExecOptions many = one;
      many.nthreads = 4;
      mo_eri(basis, {m1, a}, {m2, b}, {m3, c}, {m4, d}, other, many);
      CHECK(std::memcmp(out.data(), other.data(), sizeof(double) * out.size()) == 0);

      for (std::size_t p = 0; p < m1; ++p)
        for (std::size_t q = 0; q < m2; ++q)
          for (std::size_t r = 0; r < m3; ++r)
            for (std::size_t s = 0; s < m4; ++s) {
              double expected = 0.0;
              for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                  for (std::size_t k = 0; k < n; ++k)
                    for (std::size_t l = 0; l < n; ++l)
                      expected += eri[((i * n + j) * n + k) * n + l] *
                                  a[i * m1 + p] * b[j * m2 + q] * c[k * m3 + r] * d[l * m4 + s];
              CHECK(std::abs(out[((p * m2 + q) * m3 + r) * m4 + s] - expected) < 2e-13);
            }
    }
  }
}

TEST_CASE("mo_eri: path choice bounds the symmetric pass's high buffer and its BLAS leading dimension") {
  constexpr std::size_t big = std::size_t{1} << 22;
  // The high buffer (batch_rows * n134) stays within max(maxdim * n234, max(out / 2, 2^22)) and n134 fits an int.
  for (std::size_t d : {1, 6, 15, 28})
    for (std::size_t n1 : {1, 10, 300, 5000})
      for (std::size_t n2 : {1, 3, 300})
        for (std::size_t n34 : {1, 49, 900}) {
          const std::size_t n234 = n2 * n34, n134 = n1 * n34, out = n1 * n234;
          const drv::MoEriPlan plan = drv::mo_eri_plan(d, n234, n134, out);
          CHECK(plan.batch_rows >= d);
          if (plan.symmetric) CHECK(plan.batch_rows * n134 <= std::max(d * n234, std::max(out / 2, big)));
          if (n1 <= n2) CHECK(plan.symmetric);
        }
  // (a) nmo2 = 1, cartesian g shells: the symmetric pass would hold 15 times the output
  CHECK_FALSE(drv::mo_eri_plan(15, 256, 1200 * 256, 1200 * 256).symmetric);
  CHECK(drv::mo_eri_plan(15, 256, 1000 * 256, 1000 * 256).symmetric);  // 15 * 256000 doubles <= 2^22
  // (b) nmo1 * nmo3 * nmo4 beyond INT_MAX with nmo2 = 4: within the memory budget, but not a BLAS int
  const std::size_t over = std::size_t{1} << 31;
  CHECK_FALSE(drv::mo_eri_plan(1, 4, over, 4 * over).symmetric);
  CHECK(drv::mo_eri_plan(1, 4, over - 1, 4 * (over - 1)).symmetric);
}

TEST_CASE("mo_eri: the fourth-index slab stays within its bound for any shell sizes") {
  // transform_fourth groups c shells greedily (a group takes the next shell while the function count stays within
  // the cap; the first shell always) and holds bra_size * group * nd doubles; bra_size <= maxdim^2.
  for (std::size_t d : {1, 3, 5, 7, 10, 15, 21})
    for (std::size_t nbf : {1, 7, 58, 114, 600})
      for (std::size_t nmo4 : {1, 2, 9, 93, 600})
        for (std::size_t nd = 1; nd <= d; ++nd) {
          const std::size_t cap = drv::mo_eri_slab_functions(d, nbf, nmo4, nd);
          CHECK(cap >= d);
          std::size_t worst = 0;
          for (std::size_t seed = 0; seed < 4; ++seed) {  // shell sizes 1..d in several patterns
            std::size_t nf = 0;
            for (std::size_t i = 0; i < 64; ++i) {
              const std::size_t dim = 1 + (i * (seed + 1) + seed) % d;
              if (nf > 0 && nf + dim > cap) nf = 0;
              nf += dim;
              worst = std::max(worst, nf);
            }
          }
          CHECK(d * d * worst * nd <= drv::mo_eri_slab_bound(d, nbf, nmo4));
          CHECK(drv::mo_eri_slab_bound(d, nbf, nmo4) <= std::max(d * d * d * d, d * d * nbf * nmo4 / 8));
        }
}

TEST_CASE("mo_eri: nmo2 = 1 with many first-index columns (fallback path) agrees with the symmetric path") {
  // Cartesian g shell (15 functions) plus an s shell; nmo1 = 1200, nmo2 = 1, nmo3 = nmo4 = 16 takes the
  // shell-ordered path (checked above for these extents); the first 8 columns alone take the symmetric pass.
  const Basis basis({{4, {0.0, 0.1, 0.0}, {0.9}, {1.0}, 1, 0}, {0, {0.4, -0.3, 0.2}, {0.7, 0.3}, {0.5, 0.4}, 1, 1}},
                    Angular::Cartesian);
  const std::size_t n = basis.nbf();
  REQUIRE(n == 16);
  constexpr std::size_t m1 = 1200, m2 = 1, m3 = 16, m4 = 16, part = 8;
  CHECK_FALSE(drv::mo_eri_plan(15, m2 * m3 * m4, m1 * m3 * m4, m1 * m2 * m3 * m4).symmetric);
  CHECK(drv::mo_eri_plan(15, m2 * m3 * m4, part * m3 * m4, part * m2 * m3 * m4).symmetric);
  std::vector<double> a(n * m1), b(n * m2), c(n * m3), d(n * m4), a_part(n * part);
  double phase = 0.1;
  for (auto* coeff : {&a, &b, &c, &d})
    for (double& value : *coeff) {
      value = 0.5 * std::sin(phase);
      phase += 0.6;
    }
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t p = 0; p < part; ++p) a_part[mu * part + p] = a[mu * m1 + p];
  ExecOptions opt;
  opt.screening.threshold = 1e-5;
  const std::size_t n234 = m2 * m3 * m4;
  std::vector<double> out(m1 * n234), head(part * n234);
  mo_eri(basis, {m1, a}, {m2, b}, {m3, c}, {m4, d}, out, opt);
  mo_eri(basis, {part, a_part}, {m2, b}, {m3, c}, {m4, d}, head, opt);
  double scale = 0.0;
  for (double v : head) scale = std::max(scale, std::abs(v));
  REQUIRE(scale > 0.0);
  for (std::size_t i = 0; i < head.size(); ++i) CHECK(std::abs(out[i] - head[i]) < 1e-13 * scale);
}

TEST_CASE("mo_eri: validates extents and handles empty axes and basis") {
  const Basis basis({{0, {}, {1.0}, {1.0}}}, Angular::Spherical);
  const double values[] = {1.0};
  const MOCoefficients c{1, values}, no_mo{0, {}};
  double out[] = {42.0};
  CHECK_THROWS_AS(mo_eri(basis, {2, values}, c, c, c, out), std::invalid_argument);
  CHECK_THROWS_AS(mo_eri(basis, c, c, c, c, {}), std::invalid_argument);
  CHECK(out[0] == 42.0);
  CHECK_NOTHROW(mo_eri(basis, c, c, no_mo, c, {}));
  const Basis no_ao({}, Angular::Spherical);
  const MOCoefficients zero_rows{1, {}};
  mo_eri(no_ao, zero_rows, zero_rows, zero_rows, zero_rows, out);
  CHECK(out[0] == 0.0);
}

namespace {

struct HalfBlocks {
  std::vector<double> rows;  // concatenated blocks, [mu][q][r][s]
  std::vector<std::size_t> offsets, sizes;
};

HalfBlocks collect_half(const Basis& basis, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
                        const ExecOptions& opt) {
  HalfBlocks h;
  mo_eri_half(basis, c2, c3, c4, [&](std::size_t a0, std::size_t na, std::span<const double> block) {
    h.offsets.push_back(a0);
    h.sizes.push_back(na);
    h.rows.insert(h.rows.end(), block.begin(), block.end());
  }, opt);
  return h;
}

}  // namespace

TEST_CASE("mo_eri_half: C1^T times the streamed blocks reproduces mo_eri") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {0.0, 0.1, 0.0}, {0.7, 0.3}, {0.5, 0.4, -0.5, 0.1}, 2, 0},
                       {1, {-0.4, 0.2, 0.3}, {0.8}, {1.0}, 1, 0},
                       {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}, 1, 1},
                       {0, {8.0, 0.0, 0.0}, {0.9}, {1.0}, 1, 2}}, angular);
    const std::size_t n = basis.nbf();
    // one square coefficient matrix, split into occupied and virtual columns
    constexpr std::size_t nocc = 3;
    const std::size_t nvir = n - nocc;
    std::vector<double> occ(n * nocc), vir(n * nvir);
    double phase = 0.3;
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t p = 0; p < n; ++p) {
        const double value = 0.5 * std::sin(phase);
        phase += 0.7;
        if (p < nocc) occ[mu * nocc + p] = value;
        else vir[mu * nvir + p - nocc] = value;
      }
    const MOCoefficients o{nocc, occ}, v{nvir, vir};

    ExecOptions opt;
    opt.nthreads = 1;
    opt.screening.threshold = 1e-5;
    // (ia|jb) and (ij|ab) shapes
    for (const auto& [c1, c2, c3, c4] : {std::array{o, v, o, v}, std::array{o, o, v, v}}) {
      const HalfBlocks h = collect_half(basis, c2, c3, c4, opt);
      const std::size_t n234 = c2.nmo * c3.nmo * c4.nmo;
      REQUIRE(h.offsets.size() == basis.nshell());
      std::size_t next = 0;
      for (std::size_t a = 0; a < h.offsets.size(); ++a) {
        CHECK(h.offsets[a] == next);
        next += h.sizes[a];
      }
      CHECK(next == n);
      REQUIRE(h.rows.size() == n * n234);

      ExecOptions many = opt;
      many.nthreads = 4;
      const HalfBlocks threaded = collect_half(basis, c2, c3, c4, many);
      CHECK(std::memcmp(h.rows.data(), threaded.rows.data(), sizeof(double) * h.rows.size()) == 0);

      std::vector<double> expected(c1.nmo * n234, 0.0), out(expected.size());
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t p = 0; p < c1.nmo; ++p)
          for (std::size_t x = 0; x < n234; ++x)
            expected[p * n234 + x] += c1.values[mu * c1.nmo + p] * h.rows[mu * n234 + x];
      mo_eri(basis, c1, c2, c3, c4, out, opt);
      // Same products, but the BLAS chooses the summation order inside each shell: equal to round-off.
      for (std::size_t i = 0; i < out.size(); ++i) CHECK(std::abs(out[i] - expected[i]) < 1e-13 * (1.0 + std::abs(expected[i])));
    }
  }
}

TEST_CASE("mo_eri_half: validates extents and handles empty axes and basis") {
  const Basis basis({{0, {}, {1.0}, {1.0}}, {1, {0.0, 0.0, 1.0}, {0.8}, {1.0}}}, Angular::Spherical);
  const std::vector<double> values(basis.nbf(), 0.5);
  const MOCoefficients c{1, values}, no_mo{0, {}};
  int calls = 0;
  const auto count = [&](std::size_t, std::size_t, std::span<const double> block) {
    ++calls;
    CHECK(block.empty());
  };
  CHECK_THROWS_AS(mo_eri_half(basis, {2, values}, c, c, count), std::invalid_argument);
  CHECK(calls == 0);
  mo_eri_half(basis, c, no_mo, c, count);
  CHECK(calls == 2);

  calls = 0;
  const Basis no_ao({}, Angular::Spherical);
  const MOCoefficients zero_rows{1, {}};
  mo_eri_half(no_ao, zero_rows, zero_rows, zero_rows, count);
  CHECK(calls == 0);

  CHECK_THROWS_AS(mo_eri_half(basis, c, c, c, [](std::size_t, std::size_t, std::span<const double>) {
                    throw std::runtime_error("sink");
                  }), std::runtime_error);
}
