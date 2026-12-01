#include <doctest.h>

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "bite/drivers.hpp"
#include "bite/fourier.hpp"

using namespace bite;
using Complex = std::complex<double>;

TEST_CASE("fourier_overlap: Cartesian s and p Gaussian moments from their closed forms") {
  const Basis basis({{0, {0.4, -0.5, 0.2}, {0.75}, {2.0}}, {1, {0.4, -0.5, 0.2}, {1.25}, {3.0}}},
                    Angular::Cartesian, Normalization::Raw);
  const WaveVector waves[] = {{0.8, -0.3, 0.4}, {-0.8, 0.3, -0.4}, {}};
  Complex out[9];
  fourier_overlap(basis, 0, 1, waves, out);
  for (std::size_t g = 0; g < 3; ++g) {
    const auto& k = waves[g];
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const double phase = 0.4 * k[0] - 0.5 * k[1] + 0.2 * k[2];
    const Complex s = std::polar(6.0 * std::pow(std::numbers::pi / 2.0, 1.5) * std::exp(-k2 / 8.0), phase);
    for (std::size_t d = 0; d < 3; ++d)
      CHECK(std::abs(out[g * 3 + d] - Complex(0, k[d] / 4.0) * s) < 2e-15);
  }
}

TEST_CASE("fourier_overlap: overlap limit, conjugacy, contractions and adjoint") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {0.0, 0.1, 0.0}, {0.7, 0.3}, {0.5, 0.4, -0.5, 0.1}, 2, 0},
                       {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}, 1, 1}}, angular);
    const std::size_t n = basis.nbf();
    std::vector<WaveVector> waves(67);
    for (std::size_t g = 1; g < waves.size(); g += 2) {
      const double scale = 0.05 * static_cast<double>(g);
      waves[g] = {scale, 0.3 * scale, -0.5 * scale};
      waves[g + 1] = {-scale, -0.3 * scale, 0.5 * scale};
    }
    std::vector<Complex> weights(waves.size());
    for (std::size_t g = 0; g < weights.size(); ++g)
      weights[g] = {std::sin(static_cast<double>(g)), std::cos(static_cast<double>(g))};
    std::vector<double> D(n * n), adj(n * n), adj_mt(n * n), adj_ref(n * n, 0.0);
    for (std::size_t i = 0; i < D.size(); ++i) D[i] = 0.3 * std::sin(static_cast<double>(i));
    std::vector<Complex> ref(waves.size()), f(waves.size()), f_mt(waves.size());
    const auto ov = overlap(basis);
    for (std::size_t i = 0; i < basis.nshell(); ++i)
      for (std::size_t j = 0; j < basis.nshell(); ++j) {
        const ShellView a = basis.shell(i), b = basis.shell(j);
        const auto na = static_cast<std::size_t>(a.nfunc), nb = static_cast<std::size_t>(b.nfunc);
        std::vector<Complex> block(waves.size() * na * nb), other(block.size());
        fourier_overlap(basis, i, j, waves, block, 1);
        fourier_overlap(basis, i, j, waves, other, 4);
        CHECK(other == block);
        for (std::size_t u = 0; u < na; ++u)
          for (std::size_t v = 0; v < nb; ++v) {
            const std::size_t pos = (a.offset + u) * n + b.offset + v, row = u * nb + v;
            CHECK(std::abs(block[row] - ov[pos]) < 5e-14);
            for (std::size_t g = 1; g < waves.size(); g += 2)
              CHECK(std::abs(block[g * na * nb + row] - std::conj(block[(g + 1) * na * nb + row])) < 1e-14);
            for (std::size_t g = 0; g < waves.size(); ++g) {
              const Complex value = block[g * na * nb + row];
              ref[g] += D[pos] * value;
              adj_ref[pos] += (std::conj(value) * weights[g]).real();
            }
          }
      }

    contract_fourier_overlap(basis, waves, D, f, 1);
    contract_fourier_overlap(basis, waves, D, f_mt, 4);
    contract_fourier_overlap_adjoint(basis, waves, weights, adj, 1);
    contract_fourier_overlap_adjoint(basis, waves, weights, adj_mt, 4);
    CHECK(f == f_mt);
    CHECK(adj == adj_mt);
    double lhs = 0.0, rhs = 0.0;
    for (std::size_t g = 0; g < weights.size(); ++g) {
      CHECK(std::abs(ref[g] - f[g]) < 5e-14);
      lhs += (std::conj(f[g]) * weights[g]).real();
    }
    for (std::size_t pos = 0; pos < D.size(); ++pos) {
      CHECK(std::abs(adj_ref[pos] - adj[pos]) < 8e-14);
      rhs += D[pos] * adj[pos];
    }
    CHECK(std::abs(lhs - rhs) < 8e-14);
  }
}

TEST_CASE("fourier_overlap: far wave vectors, empty batches and invalid extents") {
  const Basis basis({{0, {}, {1.0}, {1.0}}}, Angular::Spherical);
  const WaveVector wave[] = {{1e100, 1e90, 0.0}};
  const WaveVector bad[] = {{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}};
  Complex f[] = {42.0};
  double d[] = {1.0};
  fourier_overlap(basis, 0, 0, wave, f);
  CHECK(f[0] == Complex{});
  CHECK_THROWS_AS(fourier_overlap(basis, 0, 0, bad, f), std::invalid_argument);
  CHECK_THROWS_AS(contract_fourier_overlap(basis, wave, {}, f), std::invalid_argument);
  CHECK_THROWS_AS(contract_fourier_overlap_adjoint(basis, wave, {}, d), std::invalid_argument);
  contract_fourier_overlap_adjoint(basis, {}, {}, d);
  CHECK(d[0] == 0.0);
}
