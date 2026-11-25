// gtoint - whole-tensor drivers (OpenMP parallel).
//
// Every driver computes a complete integral tensor over the basis function indices and writes it to
// caller memory (`double* out`, row-major, last index fastest, operator components first), or
// returns it in a std::vector<double>. nbf = Basis::nbf().
//
//   function                              output layout           number of doubles
//   overlap(b)  kinetic(b)  nuclear(b,q)  [mu][nu]                nbf^2
//   overlap(bra, ket)                     [mu in bra][nu in ket]  nbf_bra * nbf_ket
//   multipole(b, O, order)                [comp][mu][nu]          ncomp * nbf^2, ncomp = (order+1)(order+2)/2
//   coulomb_2c(aux)                       [P][Q]                  naux^2
//   coulomb_2c(bra, ket)                  [P in bra][Q in ket]    nbf_bra * nbf_ket
//   coulomb_3c(orb, aux)   (mu nu|P)      [mu][nu][P]             nbf^2 * naux
//   overlap_3c(orb, aux)   <mu nu P>      [mu][nu][P]             nbf^2 * naux
//   coulomb_4c(orb)        (mu nu|lam sig)[mu][nu][lam][sig]      nbf^4
//
// `out` must point to at least that many doubles; it is completely overwritten. Operator
// definitions, component order and the omega convention are those of gtoint/engine.hpp.
//
// Implementation notes (observable behaviour):
//   * Permutational symmetry is exploited (only unique shell tuples are computed) and the symmetric
//     partners are filled by copying, so symmetric outputs are EXACTLY symmetric (bit-identical
//     mirror elements, also inside diagonal shell blocks).
//   * Parallelisation: OpenMP `parallel` with num_threads taken from ExecOptions (the library never
//     calls omp_set_num_threads), dynamic scheduling, largest shell tuples first, one scratch
//     workspace per thread. Every output element is produced by exactly one kernel call that does
//     not depend on the scheduling, so results are BIT-IDENTICAL for every thread count.
//   * Without OpenMP (GTOINT_OPENMP=OFF) the drivers run serially and ignore nthreads.
//   * Bases combined in one call must have the same Angular, else std::invalid_argument is thrown.
//   * Other exceptions: std::bad_alloc (the vector overloads; or workspace growth), and
//     std::invalid_argument for bad arguments (null `out` with a non-empty tensor, multipole
//     order outside [0,4]).
#pragma once

#include <array>
#include <span>
#include <vector>

#include "gtoint/basis.hpp"

namespace gtoint {

/// Integral screening (reserved; NOT implemented yet). With `enabled == false` (the default) every
/// driver is exact: all unique shell tuples are computed, nothing is skipped. Future versions will
/// skip shell tuples whose Schwarz-type bound is below `threshold` (absolute, in the integral's
/// natural unit); enabling it is then an explicit accuracy trade-off. Currently ignored.
struct Screening {
  bool enabled = false;
  double threshold = 1e-12;
};

struct ExecOptions {
  int nthreads = 0;       ///< threads of the OpenMP team; <= 0: the OpenMP default (omp_get_max_threads)
  double omega = 0.0;     ///< range separation of the Coulomb classes: 0 = 1/r, >0 erf(w r)/r, <0 erfc(|w| r)/r
  Screening screening{};  ///< reserved, see Screening
};

// ---- one-electron ------------------------------------------------------------------------------
void overlap(const Basis& basis, double* out, const ExecOptions& opt = {});
void overlap(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt = {});
void kinetic(const Basis& basis, double* out, const ExecOptions& opt = {});
/// -sum_C q_C <mu|1/|r-R_C||nu>
void nuclear(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
/// <mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu>, i+j+k = order (0..4), [comp][mu][nu]
void multipole(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
               const ExecOptions& opt = {});

// ---- Coulomb and three-centre overlap (opt.omega applies to the Coulomb classes) -----------------
void coulomb_2c(const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_2c(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt = {});
void coulomb_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_4c(const Basis& orb, double* out, const ExecOptions& opt = {});

// ---- convenience overloads returning the tensor ---------------------------------------------------
std::vector<double> overlap(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> overlap(const Basis& bra, const Basis& ket, const ExecOptions& opt = {});
std::vector<double> kinetic(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> nuclear(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt = {});
std::vector<double> multipole(const Basis& basis, const std::array<double, 3>& origin, int order,
                              const ExecOptions& opt = {});
std::vector<double> coulomb_2c(const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_2c(const Basis& bra, const Basis& ket, const ExecOptions& opt = {});
std::vector<double> coulomb_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_4c(const Basis& orb, const ExecOptions& opt = {});

}  // namespace gtoint
