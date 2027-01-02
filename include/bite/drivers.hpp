// bite - whole-tensor drivers (OpenMP parallel).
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
//   coulomb_3c_packed, overlap_3c_packed [pair(mu>=nu)][P]       nbf(nbf+1)/2 * naux
//   coulomb_3c_pairs, overlap_3c_pairs   blocks [mu][nu][P] of a shell-pair list (see below)
//
// `out` must point to at least that many doubles; it is completely overwritten. Operator
// definitions, component order and the omega convention are those of bite/engine.hpp.
// The Coulomb / three-centre drivers are SCREENED by default (ExecOptions::screening, rigorous
// Schwarz, threshold 1e-14: every element differs from the unscreened value by less than 1e-14);
// Screening::off() gives the unscreened tensors.
//
// Implementation notes (observable behaviour):
//   * Permutational symmetry is exploited (only unique shell tuples are computed) and the symmetric
//     partners are filled by copying, so symmetric outputs are EXACTLY symmetric (bit-identical
//     mirror elements, also inside diagonal shell blocks).
//   * Parallelisation: OpenMP `parallel` with num_threads taken from ExecOptions (the library never
//     calls omp_set_num_threads). Unique shell tuples are grouped into tasks of about equal
//     estimated cost (bra pair x range of kets / auxiliary shells), handed out dynamically, largest
//     first (balances hybrid P/E-core CPUs); one scratch workspace per thread; pair data and Schwarz
//     factors are built once per call, in parallel. Every output element (including the zeros of
//     screened blocks) is written exactly once, by one kernel call that does not depend on the
//     scheduling, so results are BIT-IDENTICAL for every thread count.
//   * Memory kept between calls (to avoid re-faulting fresh pages in every call): each OS thread that ran
//     a driver keeps its scratch workspace (released after a call if it grew beyond 64 MiB), and the
//     pair-data arenas are recycled through a process-wide pool (at most 256 MiB). release_memory()
//     (end of this header) frees all of it. The angular tables of the ECP functions are not kept (bite/ecp.hpp).
//   * coulomb_4c computes the unique quartet blocks into a packed scratch buffer (about nbf^4 / 8
//     doubles; one buffer of up to 512 MiB is kept for the next call) and then writes the dense tensor
//     row by row; if the scratch buffer cannot be allocated it scatters the blocks directly (slower).
//   * Outputs of 32 MiB or more (3c, 4c tensors) are written with streaming (non-temporal) stores; the
//     values are the same bits.
//   * The vector-returning overloads value-initialise their result serially; for very large tensors
//     prefer the pointer API with a buffer the caller allocated (and touched) once.
//   * Without OpenMP (BITE_OPENMP=OFF) the drivers run serially and ignore nthreads (but still reject
//     nthreads > max_nthreads).
//   * Bases combined in one call must have the same Angular, else std::invalid_argument is thrown.
//   * Other exceptions: std::bad_alloc (the vector overloads; or workspace growth), and
//     std::invalid_argument for bad arguments (null `out` with a non-empty tensor, multipole
//     order outside [0,4], nthreads > max_nthreads).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/basis.hpp"

namespace bite {

/// Integral screening of the Coulomb and three-centre drivers.
///
/// WHAT IS SKIPPED. A shell block (all integrals of one shell tuple) is skipped -- written as exact
/// zeros in every output layout -- only if an upper bound of |integral| for every element of the block
/// is below `threshold` (absolute, in the integral's natural unit). Blocks that are computed are
/// bit-identical to the unscreened ones (same kernel call); screening never changes a computed value.
///   coulomb_4c      |(mu nu|la si)| <= Q_ab Q_cd        Schwarz, rigorous (every operator)
///   coulomb_3c*     |(mu nu|P)|     <= Q_ab Q_P         Schwarz, rigorous (every operator)
///   coulomb_2c      |(P|Q)|         <= Q_P Q_Q          Schwarz, rigorous (every operator)
///   overlap_3c*     |<mu nu P>|     <= Gaussian-envelope product bound, rigorous
///   one-electron drivers: never screened (cheap, dense)
/// with Q_ab = sqrt(max (mu nu|mu nu) over the block) computed for the operator of the call
/// (1/r, erf or erfc: all positive definite); for coulomb_3c* a rigorous Gaussian-envelope upper
/// bound of Q_ab replaces the exact value wherever it already decides (saves most diagonal blocks).
/// Rigorous mode therefore GUARANTEES
///     |screened - unscreened| < threshold   for every element
/// (up to the rounding of the bound itself, ~1e-16 relative). With the default threshold 1e-14 the
/// screened tensors are indistinguishable from the unscreened ones at the kernels' own accuracy.
///
/// Mode::Estimate additionally applies a NON-rigorous distance-dependent estimate to coulomb_3c*
/// (SQV_l-type: bra envelope charge times the 2^l-pole far field of P beyond the extents of both
/// distributions; for erfc the short-range potential of a well-separated P is taken as zero). It
/// skips more blocks for long molecules and, above all, for erfc. Its error is not guaranteed; the
/// extents are chosen so that the neglected tails are at the threshold scale. Measured maximum error
/// (tests/unit/test_screening.cpp: water dimer 10 A apart, decane, benzene / def2-SVP + jkfit; 1/r,
/// erf, erfc with |omega| = 0.3; thresholds 1e-14, 1e-10, 1e-8): <= 1.0 * threshold; the test enforces
/// 10 * threshold, the documented limit. Bases with very diffuse auxiliary functions or cartesian
/// high-l auxiliaries (lower multipoles, estimated only) are where it is least tight. The gain over
/// Rigorous is small for 1/r and erf (the 1/R^{l+1} far field of (ab|P) is rarely below 1e-14) and
/// largest for erfc with large |omega|. Other drivers treat Estimate like Rigorous.
///
/// Screening::off() (or enabled = false, or threshold <= 0, or threshold = +inf) computes every unique shell
/// tuple: bit-exact unscreened reference. A NaN threshold with enabled = true is rejected
/// (std::invalid_argument) by every driver that screens.
struct Screening {
  enum class Mode : std::uint8_t { Rigorous, Estimate };
  bool enabled = true;
  double threshold = 1e-14;
  Mode mode = Mode::Rigorous;

  static Screening off() noexcept {
    Screening s;
    s.enabled = false;
    return s;
  }
};

/// Largest |omega| accepted by every Coulomb-class driver (ExecOptions::omega) and by the per-call omega of
/// Engine / DerivEngine. A NaN, infinite or larger omega throws std::invalid_argument. Nothing useful is excluded:
/// from |omega| ~ 1e8 on, erf(omega r)/r equals 1/r and erfc(|omega| r)/r vanishes to double precision for every
/// supported exponent (bite/basis.hpp, max_exponent), and the bound keeps omega^2 and its products with exponents
/// finite. One-electron drivers ignore omega and do not check it. At the other end, 0 < omega < ~1e-155: omega^2
/// underflows, the erf integrals lose relative accuracy and from ~1e-162 on are exact zeros; their absolute value
/// is below 1e-150 there (erf(omega r)/r ~ 2 omega / sqrt(pi)), so the absolute error is too.
inline constexpr double max_abs_omega = 1e100;

/// Largest ExecOptions::nthreads (and DensityFitter metric_threads) accepted; a larger value throws
/// std::invalid_argument (C API: BITE_ERR_INVALID_ARGUMENT) in every build, also without OpenMP. A fixed bound
/// rather than omp_get_thread_limit(), which is INT_MAX unless OMP_THREAD_LIMIT is set and so excludes nothing:
/// results are bit-identical for every thread count, more threads than cores only add overhead, and 4096 is above
/// the hardware threads of any current shared-memory node, while far larger values (1e5) made libomp abort the
/// process ("OMP: Error #34") instead of returning an error. Zero and negative values keep meaning "OpenMP default".
inline constexpr int max_nthreads = 4096;

/// How StoredJK (stored_jk.hpp) keeps its integrals; see ExecOptions::stored_precision.
enum class StoredPrecision : std::uint8_t { Full, Mixed };

struct ExecOptions {
  int nthreads = 0;       ///< threads of the team, <= max_nthreads; <= 0: the OpenMP default (omp_get_max_threads)
  /// range separation of the Coulomb classes: 0 = 1/r, >0 erf(w r)/r, <0 erfc(|w| r)/r; finite, |w| <= max_abs_omega
  double omega = 0.0;
  /// contract_point_potential with omega != 0: the operator full_part / r + omega_part times the one of omega, in one pass
  /// (both ranges of a range-separated hybrid). |full_part|, |omega_part| finite; the other drivers ignore them.
  double full_part = 0.0, omega_part = 1.0;
  Screening screening{};  ///< see Screening (default: rigorous Schwarz, threshold 1e-14)
  /// build_jk: cap (bytes) on its per-chunk accumulation buffers alive at a time (each 8 x ndens x nbf^2 per
  /// requested J / K; at least one is always allowed). Fewer buffers than threads idle some threads; the
  /// results do not depend on it (bit-identical). Default 4 GiB.
  /// coulomb_4c_deriv_jk (hessians.hpp): the same for its per-chunk buffers (each 8 x ndens x natoms x 3 nbf^2 per
  /// requested J / K; one reduction buffer of that size exists besides them for the whole call).
  /// coulomb_4c_hessian: cap (bytes) on its derivative pair views. If the views of all kept shell pairs exceed it,
  /// they are built in phases over blocks of ket tiles instead of once (slower; threads wait while the cap admits no
  /// further work; one tile of 32 ket pairs and one bra pair are always allowed); the results do not depend on it.
  /// coulomb_3c_deriv_atoms_mo / _half (derivatives.hpp): cap on their work buffers (column blocks of the rows and
  /// auxiliary part; streamed form: half for these, half for the atom batch's output blocks), not on the RSS: one
  /// atom's output block, the pair data (<= 256 MiB) and scratch always come on top (decane def2-SVP + jkfit, all MOs
  /// x occupied: about 430 MiB at the smallest cap), and a cap below one atom's block is exceeded by that block.
  /// For them the results depend on the cap at the rounding level (about 1e-14; blocking of the products) and are
  /// bit-identical only across thread counts. Recommended there: 2 GiB (decane: 0.83 of the dense route's time at
  /// 1870 MiB; the default 4 GiB is filled: 0.80 at 4044 MiB, more than the dense route's 3691 MiB).
  std::size_t buffer_bytes = std::size_t{4} << 30;
  /// build_jk: false (default) builds K from (D + D^T)/2. true: K[mu][nu] = sum (mu la|nu si) D[la][si] for D
  /// exactly as passed. Each nonsymmetric density adds one antisymmetric K contraction. The integrals are
  /// computed once, and J uses only the symmetric parts.
  bool nonsymmetric_k = false;
  /// Cap (bytes) on the per-thread scratch of one call, summed over the team: the integral workspaces and block
  /// buffers every thread holds (what workspace_bytes() estimates; not the output, not the per-call buffers that
  /// buffer_bytes caps, not the shell-pair tables). 0 (default): no cap, no effect. With a cap the drivers listed at
  /// workspace_bytes() run on at most floor(cap / one thread's estimate) threads -- results are bit-identical for
  /// every thread count, so only the time changes -- and every thread starts from fresh scratch and holds at most
  /// cap / threads bytes; a cap below one thread's need throws workspace_limit_error before any work and before the
  /// output is touched. The drivers listed in docs/guide.md section 11.2 honour it, the others ignore it. C ABI: bite_set_workspace_bytes_max (not a bite_exec_options field).
  std::size_t workspace_bytes_max = 0;
  /// contract_point_potential, one density: > 0 allows single precision for the shell pairs whose bound of
  /// |A| |F| in a block of points is below it (relative error about 1e-7 of their part of G; infinity: all pairs), and
  /// leaves out primitive pairs below 0.3 x the screening threshold. For K on a grid (COSX) this takes a third to a half
  /// of the time. Default 0: everything in double precision, results as documented at contract_point_potential.
  /// With workspace_bytes_max it is ignored, and so is pp_store.
  double single_below = 0.0;
  /// contract_point_potential with single_below: potentials kept between calls for the SAME points (null: none kept).
  class PointPotentialStore* pp_store = nullptr;
  /// contract_point_potential with single_below: factors L [npts][nbf] of which only sum_g L[g]^T G[g] is wanted (the exchange
  /// energy). The screening threshold then applies to |L| |A| |F|, which leaves out more; G by itself is of no use, and
  /// pp_store is ignored. Null: none.
  const double* pp_left = nullptr;
  /// contract_3c_coefficients: one byte per orbital shell pair i >= j (index i (i + 1) / 2 + j), the pairs with 0 are left
  /// out (their J is zero). Empty: all pairs. (contract_3c_density leaves out a pair whose density is zero by itself.)
  std::span<const unsigned char> pair_mask{};
  /// contract_3c_density / _coefficients with omega = 0 and spherical shells: > 0 takes the auxiliary shells far from a pair
  /// of orbital shells through multipoles, to about this accuracy relative to their integrals (below 1, else
  /// std::invalid_argument; below 1e-16 counts as 1e-16). For molecules of 100 atoms and more. No effect with orbital
  /// shells of l >= 5. <= 0 (default 0): every integral is computed.
  double far_field = 0.0;
  /// StoredJK only, fixed when the object is built: Mixed keeps every shell-quartet block whose Schwarz bound is at most
  /// 2^24 x the storage threshold in single precision (rounding error per integral <= the threshold, so the error bound
  /// of the store is unchanged), Full keeps doubles. Without screening both are the same. C ABI:
  /// bite_set_stored_jk_precision (not a bite_exec_options field).
  StoredPrecision stored_precision = StoredPrecision::Mixed;
};

/// A driver's per-thread scratch does not fit ExecOptions::workspace_bytes_max (C ABI: BITE_ERR_OUT_OF_MEMORY with
/// the message). A std::bad_alloc, so code that handles allocation failures handles it too.
class workspace_limit_error : public std::bad_alloc {
 public:
  explicit workspace_limit_error(const std::string& msg) : msg_(msg) {}
  const char* what() const noexcept override { return msg_.what(); }

 private:
  std::runtime_error msg_;  // reference-counted message: copies cannot throw
};

/// An orbital shell pair (shell indices, i >= j).
struct ShellPair {
  std::uint32_t i, j;
};

/// Index of the basis-function pair (mu, nu), mu >= nu, in the packed layouts:
///     pair(mu, nu) = mu (mu + 1) / 2 + nu,   npair = nbf (nbf + 1) / 2.
constexpr std::size_t packed_pair_index(std::size_t mu, std::size_t nu) noexcept { return mu * (mu + 1) / 2 + nu; }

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

/// One AO-to-MO coefficient matrix, row-major [AO][MO].
struct MOCoefficients {
  std::size_t nmo;
  std::span<const double> values;
};

/// Four-centre integrals in an MO basis, out[p][q][r][s], last index fastest. The four coefficient
/// matrices may have different numbers of columns. Each must contain exactly orb.nbf() * nmo
/// values, and out must have the exact product of the four nmo dimensions and not overlap them.
/// Pass the desired columns of each coefficient matrix to compute a slice of the tensor.
/// Transforms shell blocks on the fly, with no dense AO tensor. Schwarz screening is applied in
/// the AO basis as in coulomb_4c. In rigorous mode the resulting error in an MO element is bounded
/// by threshold times the product of the four corresponding coefficient-column 1-norms, up to rounding.
/// The result is bit-identical across thread counts for a fixed choice of coefficient matrices.
/// One integral pass over the bra shell pairs a >= b (bra and ket pair symmetry). Working memory, in
/// doubles, with d and T as for mo_eri_half below and R = max(d, min(64, M / ((nmo1 + nmo2) * nmo3 * nmo4)))
/// rows per update of out, M = max(out.size() / 2, 2^22):
///   d * nbf * nmo3 * nmo4 + R * (nmo1 + nmo2) * nmo3 * nmo4 + T * (d^2 * nbf * nmo4 + d^4).
/// That pass is used when R * nmo1 * nmo3 * nmo4 <= max(d * nmo2 * nmo3 * nmo4, M) and nmo1 * nmo3 * nmo4
/// fits an int. Otherwise (nmo1 much larger than nmo2) mo_eri is mo_eri_half followed by the first-index
/// product, with the memory of mo_eri_half and about twice the integral work.
void mo_eri(const Basis& orb, MOCoefficients c1, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
            std::span<double> out, const ExecOptions& opt = {});

/// mo_eri without the first-index transform, streamed per bra shell for an out-of-core transform.
/// For each bra shell a, in shell order, calls sink(a_offset, a_size, block) with
///   block[ia][q][r][s] = sum_{nu la si} (mu_{a_offset+ia} nu | la si) c2[nu][q] c3[la][r] c4[si][s],
/// a_size * nmo2 * nmo3 * nmo4 doubles. The buffer is reused once sink returns; sink runs on the
/// calling thread, outside any parallel region, and an exception from it propagates. With an empty MO
/// axis sink still sees every shell, with an empty block; an empty basis gives no call.
/// mo_eri(c1, ...) equals, up to rounding, out[p] = sum_mu c1[mu][p] block_mu over all shells, with the
/// same screened AO quartets and error bound; mo_eri uses the bra pair symmetry, which this shell-ordered
/// stream cannot, so mo_eri_half evaluates each quartet about twice as often. The blocks are
/// bit-identical across thread counts.
/// Working memory, in doubles, with d = largest shell's function count and T = threads:
///   d * nbf * nmo3 * nmo4 + d * nmo2 * nmo3 * nmo4 + T * (d^2 * nbf * nmo4 + d^4),
/// plus the shell-pair table of coulomb_4c and the per-thread kernel workspace.
void mo_eri_half(const Basis& orb, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
                 const std::function<void(std::size_t, std::size_t, std::span<const double>)>& sink,
                 const ExecOptions& opt = {});

// ---- three-centre tensors for larger systems ------------------------------------------------------
/// Packed (mu nu|P) / <mu nu P> over mu >= nu only: out[packed_pair_index(mu, nu)][P],
/// nbf_orb (nbf_orb + 1) / 2 * nbf_aux doubles. Same values as the dense drivers.
void coulomb_3c_packed(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c_packed(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});

/// Orbital shell pairs (i >= j, sorted by i then j) that have at least one auxiliary block surviving
/// opt.screening (Rigorous: Q_ab max_P Q_P >= threshold). Screening off: all pairs.
std::vector<ShellPair> coulomb_3c_significant_pairs(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<ShellPair> overlap_3c_significant_pairs(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
/// Doubles needed by the *_pairs drivers: sum over the list of nfunc(i) nfunc(j) nbf_aux.
std::size_t pair_blocks_size(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs);
/// Sparse (pair-list) layout: for every listed shell pair (i, j) one block [mu in i][nu in j][P]
/// (nfunc(i) * nfunc(j) * nbf_aux doubles), blocks one after another in list order. Every pair must
/// satisfy j <= i (std::invalid_argument otherwise); the LIST itself may be in any order and may repeat
/// pairs. Screened auxiliary blocks are exact zeros. Diagonal pairs (i == j) hold the full symmetric block.
void coulomb_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs, double* out,
                      const ExecOptions& opt = {});
void overlap_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs, double* out,
                      const ExecOptions& opt = {});

// PERFORMANCE NOTE (large outputs): every std::vector-returning overload below value-initialises its result serially
// (one thread zero-fills and page-faults the whole block before the kernel runs; for the dense coulomb_4c at alanine /
// def2-TZVP size that is about three quarters of the call at 16 threads). For large outputs use the pointer overload
// with caller-allocated memory, e.g. make_buffer() below, which is first-touched by the team.
// ---- convenience overloads returning the tensor ---------------------------------------------------
std::vector<double> coulomb_3c_packed(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c_packed(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs,
                                     const ExecOptions& opt = {});
std::vector<double> overlap_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs,
                                     const ExecOptions& opt = {});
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

// ---- uninitialised / first-touched output buffers -------------------------------------------------------
/// Sets p[0..n) to zero with nthreads threads (<= 0: omp_get_max_threads(); one thread without OpenMP; > max_nthreads
/// throws std::invalid_argument), in static chunks, so that the pages are first touched in parallel. Never call it from
/// inside a parallel region of your own that should not nest.
void parallel_zero(double* p, std::size_t n, int nthreads = 0);

/// Allocates n doubles WITHOUT value-initialisation (new double[n]) and zeroes them with parallel_zero. Use it as the
/// output of a pointer overload when the std::vector overload's serial fill matters (large dense outputs); the drivers
/// that write every element do not need the zeros, but elements a driver does not write (e.g. the unused half of a
/// packed result) stay zero as with the vector overloads. n == 0 returns nullptr.
std::unique_ptr<double[]> make_buffer(std::size_t n, int nthreads = 0);

// ---- memory kept between calls ------------------------------------------------------------------------
/// Frees every buffer the library keeps alive between driver calls (see "Memory kept between calls" above
/// and docs/guide.md): the scratch workspace of every thread that ran a driver (up to 64 MiB each), the
/// pair-data arena pool (up to 256 MiB) and the coulomb_4c scratch buffer (up to 512 MiB); in MKL builds
/// also the idle work buffers MKL keeps per thread after the dense linear algebra of the density-fitting
/// drivers (mkl_free_buffers(), which also frees idle buffers of the caller's own MKL calls). The next driver
/// call allocates afresh (slightly slower: new pages). Thread-safe; meant to be called while no driver is
/// running (a buffer in use by a concurrent call is skipped and kept).
void release_memory();

/// Bytes held now by the buffers release_memory() frees (thread workspaces, pair-data arena pool, coulomb_4c scratch
/// buffer; not MKL's). Approximate while drivers run. Engine / DerivEngine, PointPotentialPlan and
/// PointPotentialGrid hold their own memory (Engine::workspace_bytes(), PointPotentialPlan::memory_bytes(),
/// PointPotentialGrid::memory_bytes()). C: bite_retained_bytes.
std::size_t retained_bytes();

// ---- scratch estimate -------------------------------------------------------------------------------------------
/// The entry points workspace_bytes() estimates (C: bite_workload).
enum class Workload : int {
  Engine = 0,               ///< one Engine per thread: every block class of orb; with args.aux also (orb orb|aux), (aux|aux)
  DerivEngine = 1,          ///< one DerivEngine per thread: the first-derivative classes of orb (and with args.aux)
  BuildJK = 2,              ///< build_jk (args.ndens densities)
  ThreeCenter = 3,          ///< coulomb_3c_packed / coulomb_3c_pairs, DensityFitter::b_tensor_packed / b_tensor_pairs
  ContractThreeCenter = 4,  ///< contract_3c_density / _coefficients (args.ndens), DensityFitter::fit / coulomb_matrix,
                            ///< coulomb_matrix_ri, fit_density; Coulomb metric (args.aux)
  Coulomb4cHessian = 5,     ///< coulomb_4c_hessian
  PointPotential = 6,       ///< point_potential, contract_point_potential, with or without a PointPotentialPlan;
                            ///< args.gradient: contract_point_potential_gradient too
  AOValues = 7,             ///< ao_values from args.deriv (0..4, #48), one call per thread
  MoEri = 8,                ///< mo_eri and mo_eri_half with args.nmo = {nmo1, nmo2, nmo3, nmo4}
  // 9 is the C-only B_TENSOR_Q_SLICE (BITE_WORKLOAD_B_TENSOR_Q_SLICE)
  NuclearDerivAtoms = 10,   ///< nuclear_deriv_atoms, multipole_deriv_atoms (args.order), pnucp_deriv_atoms, pnucp_gradient
                            ///< (args.natoms listed atoms; the pnucp ones with more point charges than atoms in orb:
                            ///< args.ndens = number of charges)
  CoulombDerivAtoms = 11,   ///< coulomb_3c_deriv_atoms_density / _coefficients (args.aux, args.ndens densities or vectors,
                            ///< args.natoms); without args.aux: coulomb_2c_deriv_atoms of orb as auxiliary basis
  CoulombDerivAtomsMo = 12, ///< coulomb_3c_deriv_atoms_mo / _half (args.aux, args.natoms, args.nmo = {nmo1, nmo2}; _half:
                            ///< nmo1 = 0 means nbf); the per-call blocks batch to fit the cap
  Coulomb4cDerivJK = 13,    ///< coulomb_4c_deriv_jk (args.ndens, args.natoms; both J and K); the accumulator window
                            ///< batches to fit the cap
  HessianGeneral = 14,      ///< coulomb_3c_hessian_general / _lowrank (args.aux; args.ndens = rank of _lowrank), args.natoms
                            ///< = natom of the Hessian; without args.aux: coulomb_2c_hessian_general of orb as auxiliary basis
  MultipoleHessian = 15,    ///< multipole_hessian (args.order, args.natoms = natom)
};

struct WorkspaceArgs {
  const Basis* aux = nullptr;           ///< auxiliary basis (ThreeCenter, ContractThreeCenter; optional for the engines)
  std::size_t ndens = 1;                ///< densities / coefficient vectors (BuildJK, ContractThreeCenter, PointPotential)
  int deriv = 0;                        ///< AOValues: derivative order 0..4
  bool gradient = false;                ///< PointPotential: also the gradient driver
  bool q_slice = false;                 ///< ThreeCenter: the Q-slice DensityFitter::b_tensor_pairs (its batch buffers)
  std::array<std::size_t, 4> nmo{};     ///< MoEri: columns of c1..c4 (mo_eri_half: nmo1 = 0)
  std::size_t natoms = 1;               ///< listed atoms (the per-atom derivative drivers, Coulomb4cDerivJK) or natom
                                        ///< (HessianGeneral, MultipoleHessian)
  int order = 2;                        ///< NuclearDerivAtoms, MultipoleHessian: multipole order 0..4
};

/// Estimate (bytes) of the per-thread scratch of `what` for orb (and args), summed over resolve(opt.nthreads)
/// threads -- opt.nthreads = 1 gives one thread's share. Counted: what each thread of the call holds -- integral
/// workspace arenas and block / row buffers (ExecOptions::workspace_bytes_max caps the same quantity); not counted:
/// the output, buffers capped by ExecOptions::buffer_bytes, shell-pair tables and other per-call data, and MKL.
/// The estimate runs the entry point once on one thread for a small basis of envelope shells (per angular momentum
/// the most primitives and contractions of orb, on two centres; the full auxiliary basis) and records the high-water
/// marks of the workspaces and buffers, then adds the parts that grow with nbf / naux / nmo (mo_eri, ao_values, the
/// row buffers). A call capped at the estimate runs within it (capped calls reserve the arena estimate in one block and
/// size their buffers exactly); uncapped, a thread's vectors and arenas grow by doubling, so what it holds or even its
/// high-water mark may exceed the estimate a little (docs/guide.md, section 11.2, gives the ratios). Results are cached
/// per basis content and options; the first call of a basis runs the probe single-threaded: milliseconds for d
/// functions, about a second for g, and with i functions (cc-pV6Z) up to about 30 s for Coulomb4cHessian, 5 s for
/// MoEri, 2 s for BuildJK. workspace_bytes_max is honoured by BuildJK, ThreeCenter (args.q_slice for the Q-slice
/// b_tensor_pairs, which adds 4 x (2^17 + one pair block of naux) doubles per thread for its batch buffers),
/// ContractThreeCenter (Coulomb metric), Coulomb4cHessian, PointPotential (not the Hessians), MoEri and, with their own
/// workloads, the per-atom derivative drivers (#45, #49, #51, i51b), the general / low-rank Hessians (#50) and
/// multipole_hessian. For these the estimate also counts ThreadNeed::shared, the fixed per-call buffers of the
/// driver's plan (Hessian chunk accumulators, multipole_hessian slots, one batch unit), once (not per thread). Throws
/// std::invalid_argument for a missing args.aux where it is required, a bad deriv or workload.
std::size_t workspace_bytes(Workload what, const Basis& orb, const ExecOptions& opt = {}, const WorkspaceArgs& args = {});

}  // namespace bite
