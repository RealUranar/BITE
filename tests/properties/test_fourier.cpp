#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "bite/drivers.hpp"
#include "bite/fourier.hpp"
#include "bite/grid.hpp"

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

// Independent reference at k != 0 for every shell pair: the trapezoid sum of exp(ik.r) chi_mu chi_nu over
// ao_values on a uniform grid (exact to rounding for Gaussians at this spacing, as in test_ao_grid.cpp).
// Covers off-centre d and p shells, a general contraction and both angular types.
TEST_CASE("fourier_overlap: grid quadrature of ao_values at k != 0") {
  for (Angular angular : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis({{0, {0.0, 0.1, 0.0}, {0.7, 0.3}, {0.5, 0.4, -0.5, 0.1}, 2, 0},
                       {2, {0.3, -0.2, 0.5}, {1.3}, {1.0}, 1, 1},
                       {1, {-0.4, 0.2, -0.3}, {0.9}, {1.0}, 1, 2}}, angular);
    const std::size_t n = basis.nbf();
    const WaveVector waves[] = {{0.7, -0.4, 0.9}, {-1.1, 0.2, 0.3}};
    constexpr std::size_t nw = 2;
    const double h = 0.2;
    const int m = 91;  // points per axis, -9 .. 9
    const std::size_t np = static_cast<std::size_t>(m) * m;
    std::vector<double> pts(3 * np), ao(np * n);
    std::vector<Complex> quad(nw * n * n);
    for (int iz = 0; iz < m; ++iz) {
      for (int iy = 0; iy < m; ++iy)
        for (int ix = 0; ix < m; ++ix) {
          double* p = &pts[3 * (static_cast<std::size_t>(iy) * m + ix)];
          p[0] = -9.0 + h * ix;
          p[1] = -9.0 + h * iy;
          p[2] = -9.0 + h * iz;
        }
      ao_values(basis, np, pts.data(), 0, ao.data());
      for (std::size_t g = 0; g < nw; ++g)
        for (std::size_t q = 0; q < np; ++q) {
          const double* r = &pts[3 * q];
          const Complex e = std::polar(h * h * h, waves[g][0] * r[0] + waves[g][1] * r[1] + waves[g][2] * r[2]);
          for (std::size_t i = 0; i < n; ++i) {
            const Complex ei = e * ao[q * n + i];
            for (std::size_t j = 0; j < n; ++j) quad[(g * n + i) * n + j] += ei * ao[q * n + j];
          }
        }
    }
    double err = 0.0;
    for (std::size_t i = 0; i < basis.nshell(); ++i)
      for (std::size_t j = 0; j < basis.nshell(); ++j) {
        const ShellView a = basis.shell(i), b = basis.shell(j);
        const auto na = static_cast<std::size_t>(a.nfunc), nb = static_cast<std::size_t>(b.nfunc);
        std::vector<Complex> block(nw * na * nb);
        fourier_overlap(basis, i, j, waves, block, 1);
        for (std::size_t g = 0; g < nw; ++g)
          for (std::size_t u = 0; u < na; ++u)
            for (std::size_t v = 0; v < nb; ++v)
              err = std::max(err, std::abs(block[(g * na + u) * nb + v] -
                                           quad[(g * n + a.offset + u) * n + b.offset + v]));
      }
    CAPTURE(static_cast<int>(angular));
    CHECK(err < 1e-11);
  }
}

TEST_CASE("Fourier routes handle 100,000 reflections against a Gaussian closed form") {
  const Basis basis({{0, {0.4, -0.5, 0.2}, {0.75}, {1.0}}}, Angular::Spherical);
  std::vector<WaveVector> waves(100000);
  std::vector<Complex> weights(waves.size()), shell(waves.size()), f(waves.size()), f1(waves.size());
  for (std::size_t g = 0; g < waves.size(); ++g) {
    waves[g] = {0.0625 * (static_cast<int>(g % 97) - 48), 0.125 * (static_cast<int>(g % 17) - 8), 0.2};
    weights[g] = {0.5 / (g + 1.0), -0.25 / (g + 1.0)};
  }
  const double density[] = {0.75};
  double adj[] = {0.0};
  fourier_overlap(basis, 0, 0, waves, shell, 4);
  contract_fourier_overlap(basis, waves, density, f, 4);
  contract_fourier_overlap(basis, waves, density, f1, 1);
  contract_fourier_overlap_adjoint(basis, waves, weights, adj, 4);
  CHECK(f == f1);
  double max_shell_error = 0.0, max_f_error = 0.0, expected_adj = 0.0;
  for (std::size_t g = 0; g < waves.size(); ++g) {
    const auto [x, y, z] = waves[g];
    const Complex expected = std::polar(std::exp(-(x * x + y * y + z * z) / 6.0), 0.4 * x - 0.5 * y + 0.2 * z);
    max_shell_error = std::max(max_shell_error, std::abs(shell[g] - expected));
    max_f_error = std::max(max_f_error, std::abs(f[g] - density[0] * expected));
    expected_adj += std::real(std::conj(expected) * weights[g]);
  }
  CHECK(max_shell_error < 2e-15);
  CHECK(max_f_error < 2e-15);
  CHECK(std::abs(adj[0] - expected_adj) < 1e-12);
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
  CHECK_THROWS_AS(fourier_overlap(basis, 1, 0, wave, f), std::invalid_argument);
  CHECK_THROWS_AS(contract_fourier_overlap(basis, wave, {}, f), std::invalid_argument);
  CHECK_THROWS_AS(contract_fourier_overlap_adjoint(basis, wave, {}, d), std::invalid_argument);
  contract_fourier_overlap_adjoint(basis, {}, {}, d);
  CHECK(d[0] == 0.0);
}
