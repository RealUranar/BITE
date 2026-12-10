// bite - direct (integral-direct) Coulomb and exchange matrices from four-centre integrals.
//
//   J[d][mu][nu] = sum_{la si} (mu nu|la si) D[d][la][si]
//   K[d][mu][nu] = sum_{la si} (mu la|nu si) D[d][la][si]
// for d < ndens symmetric densities (row-major nbf x nbf, stored one after another). The operator is
// that of ExecOptions::omega (0: 1/r; > 0: erf(w r)/r, long-range; < 0: erfc(|w| r)/r, short-range),
// so range-separated exchange is build_jk(orb, D, nullptr, K, {.omega = w}). No integral is stored.
//
// NON-SYMMETRIC D: the routines use (D + D^T)/2 (J depends only on it anyway; for K this is a
// definition). J and K are exactly symmetric (mirror elements bit-identical).
// With ExecOptions::nonsymmetric_k = true K is built from D as passed instead (response and trial densities):
// K[D] = K[(D+D^T)/2] + K[(D-D^T)/2], the second part being exactly antisymmetric.
//
// ALGORITHM. Unique shell quartets (ab|cd), ab >= cd (8-fold permutational symmetry), each computed once
// by the four-centre kernel from shell-pair data built once per call; every quartet updates the J/K
// blocks of all of its symmetric images with the degeneracy factor.
//
// SCREENING (ExecOptions::screening; Estimate treated as Rigorous). A quartet is skipped if
//     Q_ab Q_cd < threshold                          (rigorous Schwarz, as coulomb_4c)
//  or Q_ab Q_cd * w < threshold,  w = max( max|D_ab|, max|D_cd| [J],  max|D_ac|,|D_ad|,|D_bc|,|D_bd| [K] )
// (block maxima over all densities; only the requested matrices enter w). Each skipped quartet changes an
// element of J or K by at most nfunc^2 * threshold * max(1, max|D|). Default threshold 1e-14; measured
// deviation from the unscreened build (screening plus the rounding of the other summation order) up to
// 2.2e-14 relative to max|J|, max|K| (def2-SVP core densities of decane, water18, eicosane, 2026-12-10); at
// 1e-12 / 1e-9 the absolute error is <= 8e-13 / 8e-10 (tests/ref/test_contracted_jk.cpp, water dimer 10 A apart).
// Screening::off() computes every unique quartet.
//
// REPRODUCIBILITY. Quartets are split into chunks independent of the thread count; every chunk
// accumulates into its own buffer and the buffers are folded in chunk order (the number of buffers alive
// at a time is capped by ExecOptions::buffer_bytes): J and K are BIT-IDENTICAL for every thread count.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// J and/or K for ndens densities (D: ndens * nbf^2 doubles). J or K may be null (not computed); each
/// non-null output receives ndens * nbf^2 doubles (overwritten).
void build_jk(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt = {});

struct JKResult {
  std::vector<double> J, K;  ///< empty if not requested
};
/// ndens = D.size() / nbf^2 (must divide exactly).
JKResult build_jk(const Basis& orb, std::span<const double> D, bool want_j = true, bool want_k = true,
                  const ExecOptions& opt = {});

}  // namespace bite
