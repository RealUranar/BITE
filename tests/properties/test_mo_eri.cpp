#include <doctest.h>

#include <cmath>
#include <cstring>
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
