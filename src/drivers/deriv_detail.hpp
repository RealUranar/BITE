// Weighted three-index and two-index Coulomb gradient passes (internal header; deriv_drivers.cpp).
// Used by the RI-J/K gradient (ri_jk_gradient.cpp) whose weights do not factorise into a density and a
// coefficient vector (RI-K). Conventions of bite/derivatives.hpp: total derivative w.r.t. atom positions
// (Shell::atom), operator of opt.omega, out[natom][3] OVERWRITTEN, bit-identical for every thread count
// (row slots summed in row order).
#pragma once

#include <cstddef>
#include <functional>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite::detail {

/// fill(i, j, w): weights of the orbital shell pair (i >= j) as w[mu in i][nu in j][P] (nfunc(i) nfunc(j) naux
/// doubles, P over the whole auxiliary basis). The pair contributes sum w d(mu nu|P)/dR exactly as written,
/// so for i != j the caller folds the (nu, mu) image into w. Return false to skip the pair (all zero).
/// Called concurrently from several threads with different (i, j); w is thread-local scratch.
using PairWeightFill = std::function<bool(std::size_t i, std::size_t j, double* w)>;

/// out[3 A + x] = sum_{i >= j} sum_{mu nu P} w_ij[mu][nu][P] d(mu nu|P)/dR_{A,x}.
/// Screening (opt.screening): a (pair, auxiliary shell) contribution is skipped when
/// 2 (Qd_ab Q_P + Q_ab Qd_P) sum|w block| < threshold (the rule of coulomb_3c_gradient).
void coulomb_3c_gradient_weighted(const Basis& orb, const Basis& aux, int natom, double* out, const ExecOptions& opt,
                                  const PairWeightFill& fill);

/// out[3 A + x] = sum_{PQ} G[P][Q] d(P|Q)/dR_{A,x}, G: naux x naux row-major (both triangles used as given).
/// Every block is computed (no screening), as coulomb_2c_gradient.
void coulomb_2c_gradient_matrix(const Basis& aux, const double* G, int natom, double* out, const ExecOptions& opt);

/// std::invalid_argument unless every shell has 0 <= atom < natom (message names `what`).
void check_gradient_atoms(const Basis& b, int natom, const char* what);

/// Size check of the K part of ri_jk_gradient (ri_jk_gradient.cpp; separate so that tests reach it without
/// allocating): nbf * naux (row stride of the half-transformed tensor), nbf^2 (bound of rank^2) and nk * nbf
/// (bound of the combined rank R, nk = terms with ck != 0) must fit the 32-bit BLAS int; std::length_error otherwise.
void ri_jk_check_blas_sizes(std::size_t nbf, std::size_t naux, std::size_t nk);

}  // namespace bite::detail
