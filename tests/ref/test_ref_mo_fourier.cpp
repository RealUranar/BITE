#include <doctest.h>

#include <cmath>
#include <vector>

#include "bite/drivers.hpp"
#include "bite/fourier.hpp"
#include "libcint_adapter.hpp"

using namespace bite;

TEST_CASE("mo_eri: rectangular MO transform of libcint ERIs") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {}, {0.7, 0.3}, {0.5, 0.4}},
                       {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}}}, angular);
    const std::size_t n = basis.nbf();
    std::vector<double> a(2 * n), b(n), c(n), d(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
      const double x = static_cast<double>(i);
      a[2 * i] = 0.2 * (x + 1.0);
      a[2 * i + 1] = std::sin(x);
      b[i] = std::cos(x);
      c[i] = 0.1 * (x - 2.0);
      d[2 * i] = std::cos(2.0 * x);
      d[2 * i + 1] = 0.3 * (x + 1.0);
    }
    for (double omega : {0.0, 0.4, -0.4}) {
      CAPTURE(omega);
      ExecOptions opt;
      opt.omega = omega;
      opt.screening = Screening::off();
      const auto eri = ref::coulomb_4c(basis, omega);
      double out[4];
      mo_eri(basis, {2, a}, {1, b}, {1, c}, {2, d}, out, opt);
      for (std::size_t p = 0; p < 2; ++p)
        for (std::size_t q = 0; q < 2; ++q) {
          double expected = 0.0;
          for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
              for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = 0; l < n; ++l)
                  expected += eri[((i * n + j) * n + k) * n + l] * a[2 * i + p] * b[j] * c[k] * d[2 * l + q];
          CHECK(std::abs(out[2 * p + q] - expected) < 1e-11 * (1.0 + std::abs(expected)));
        }
    }
  }
}

TEST_CASE("Fourier overlap and contractions at k=0 agree with libcint overlap") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {}, {0.7}, {1.0}}, {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}}}, angular);
    const auto overlap = ref::overlap(basis);
    const WaveVector waves[] = {{}};
    using Complex = std::complex<double>;
    std::vector<Complex> block(static_cast<std::size_t>(basis.shell(1).nfunc));
    fourier_overlap(basis, 0, 1, waves, block);
    for (std::size_t j = 0; j < block.size(); ++j)
      CHECK(std::abs(block[j] - overlap[basis.offset(1) + j]) < 1e-13);
    std::vector<double> density(overlap.size()), adjoint(overlap.size());
    double expected = 0.0;
    for (std::size_t i = 0; i < density.size(); ++i) {
      density[i] = std::sin(static_cast<double>(i));
      expected += density[i] * overlap[i];
    }
    Complex f[1];
    contract_fourier_overlap(basis, waves, density, f);
    CHECK(std::abs(f[0] - expected) < 1e-12);
    const Complex weight[] = {{1.7, 0.6}};
    contract_fourier_overlap_adjoint(basis, waves, weight, adjoint);
    for (std::size_t i = 0; i < adjoint.size(); ++i)
      CHECK(std::abs(adjoint[i] - weight[0].real() * overlap[i]) < 1e-12);
  }
}
