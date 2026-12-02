#include <doctest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "bite/drivers.hpp"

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
