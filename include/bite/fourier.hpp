// Fourier transforms of products of real Gaussian basis functions.
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <span>

#include "bite/basis.hpp"

namespace bite {

/// Cartesian wave vector in inverse bohr. The phase is k dot r, with no additional factor of 2 pi.
using WaveVector = std::array<double, 3>;

/// A[g][mu in shell i][nu in shell j] = <mu|exp(+i k_g dot r)|nu>, row-major.
/// The shells are in the order requested. out must have waves.size() * nfunc(i) * nfunc(j) entries.
/// Wave vectors must be finite. Input and output arrays must not overlap.
/// Wave powers are computed as each block is consumed, with fixed scratch space per thread.
void fourier_overlap(const Basis& basis, std::size_t i, std::size_t j, std::span<const WaveVector> waves,
                     std::span<std::complex<double>> out, int nthreads = 0);

/// F[g] = sum_mu,nu D[mu][nu] A[g][mu][nu]. D is a real row-major nbf x nbf matrix.
/// out has one entry per wave. D need not be symmetric.
/// The density is projected once per shell pair. Wave powers are computed as each wave is consumed.
void contract_fourier_overlap(const Basis& basis, std::span<const WaveVector> waves, std::span<const double> D,
                              std::span<std::complex<double>> out, int nthreads = 0);

/// Real adjoint, out[mu][nu] = Re sum_g conj(A[g][mu][nu]) weights[g].
/// With the real inner product on complex vectors, Re(sum_g conj(F[g]) weights[g]) = sum_mu,nu D[mu][nu] out[mu][nu].
/// out is a real row-major nbf x nbf matrix. The two contraction routes never store the AO-pair/reflection tensor.
/// All routes overwrite the output and are bit-identical across thread counts.
void contract_fourier_overlap_adjoint(const Basis& basis, std::span<const WaveVector> waves,
                                      std::span<const std::complex<double>> weights, std::span<double> out,
                                      int nthreads = 0);

}  // namespace bite
