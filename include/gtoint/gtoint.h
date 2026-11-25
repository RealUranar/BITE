/* gtoint - C ABI (C99). Usable from C, and through C from Fortran (iso_c_binding), Python
 * (ctypes/cffi), Rust, ...
 *
 * GENERAL RULES
 *   - Every function returns an int status: 0 = GTOINT_OK, non-zero = error (see gtoint_status).
 *     No C++ exception ever crosses this boundary. After a failure gtoint_last_error() returns a
 *     human-readable message of the CALLING THREAD (valid until the next gtoint call on that
 *     thread; the message of a successful call is not touched).
 *   - Objects are opaque handles. *_create stores the handle in *out (set to NULL on failure);
 *     *_destroy accepts NULL and always returns 0. A gtoint_basis is immutable after creation and may
 *     be used concurrently by many threads. A gtoint_engine is NOT thread-safe: one per thread.
 *   - Units: lengths in bohr, exponents in bohr^-2. Matrices/tensors are dense double arrays in
 *     ROW-MAJOR (C) order, last index fastest, operator components first. Fortran callers see them
 *     transposed (reverse the index order, or treat them as flat arrays).
 *   - All sizes of output arrays are given below; every driver takes the capacity `nout` of the
 *     caller's buffer (in doubles) and returns GTOINT_ERR_BUFFER_TOO_SMALL instead of writing if it
 *     is smaller than required.
 *   - nthreads <= 0 means "OpenMP default". Results do not depend on nthreads (bit-identical).
 *     omega is the range-separation parameter of the Coulomb classes: 0 -> 1/r, > 0 ->
 *     erf(omega r)/r, < 0 -> erfc(|omega| r)/r.
 *
 * BASIS FUNCTION ORDER
 *   Shells are numbered 0..nshell-1 in creation order; shell i starts at basis function
 *   offset(i) = sum of the sizes of the shells before it. Inside a shell the contraction index is
 *   the slowest, the angular component the fastest: function = offset + k*nang + c with
 *   nang = 2l+1 (spherical, m = -l..l of REAL solid harmonics, p order: y z x) or (l+1)(l+2)/2
 *   (cartesian, lexicographic: l=1 x y z; l=2 xx xy xz yy yz zz; ...). Shell size = ncontr * nang.
 *
 * TENSOR LAYOUTS (nbf = gtoint_basis_nbf)
 *   overlap, kinetic, nuclear, coulomb_2c   [mu][nu]                nbf*nbf
 *   *_mixed (bra, ket)                      [mu in bra][nu in ket]  nbf_bra*nbf_ket
 *   multipole                               [comp][mu][nu]          ncomp*nbf*nbf, ncomp=(order+1)(order+2)/2,
 *                                           components x^i y^j z^k (i+j+k=order, lexicographic)
 *   coulomb_3c (mu nu|P), overlap_3c        [mu][nu][P]             nbf_orb*nbf_orb*nbf_aux
 *   coulomb_4c (mu nu|lam sig)              [mu][nu][lam][sig]      nbf^4
 *   *_3c_packed                             [mu*(mu+1)/2+nu][P]     nbf_orb*(nbf_orb+1)/2*nbf_aux (mu >= nu)
 *   *_3c_pairs                              blocks [mu][nu][P] of a shell-pair list
 *   Shell blocks (gtoint_engine_*)          same layouts with the shell block extents.
 */
#ifndef GTOINT_GTOINT_H
#define GTOINT_GTOINT_H

#include <stddef.h>
#include <stdint.h>

/* Export macro: define GTOINT_SHARED when linking against a shared build, GTOINT_BUILDING_SHARED
 * while building it. Static builds (the default) leave it empty. */
#if defined(GTOINT_SHARED) || defined(GTOINT_BUILDING_SHARED)
#if defined(_WIN32)
#if defined(GTOINT_BUILDING_SHARED)
#define GTOINT_API __declspec(dllexport)
#else
#define GTOINT_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define GTOINT_API __attribute__((visibility("default")))
#else
#define GTOINT_API
#endif
#else
#define GTOINT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- status codes ------------------------------------------------------------------------ */
typedef enum gtoint_status {
  GTOINT_OK = 0,
  GTOINT_ERR_INVALID_ARGUMENT = 1, /* null pointer, bad l/order/index, inconsistent bases, ... */
  GTOINT_ERR_BUFFER_TOO_SMALL = 2, /* capacity smaller than the required number of doubles */
  GTOINT_ERR_IO = 3,               /* basis-set file could not be read or parsed, element missing */
  GTOINT_ERR_OUT_OF_MEMORY = 4,
  GTOINT_ERR_INTERNAL = 5          /* any other failure */
} gtoint_status;

/* Basis normalisation (see gtoint/basis.hpp). UNIT: coefficients refer to normalised primitives,
 * contracted functions are normalised (the usual basis-set-file convention). */
typedef enum gtoint_normalization {
  GTOINT_NORM_UNIT = 0,
  GTOINT_NORM_PRIMITIVE = 1,
  GTOINT_NORM_RAW = 2
} gtoint_normalization;

typedef struct gtoint_basis gtoint_basis;   /* opaque, immutable */
typedef struct gtoint_engine gtoint_engine; /* opaque, one per thread */

/* ---- library info ------------------------------------------------------------------------ */
GTOINT_API int gtoint_version(int* major, int* minor, int* patch);
GTOINT_API const char* gtoint_version_string(void); /* "major.minor.patch", never NULL */
GTOINT_API const char* gtoint_build_info(void);     /* openmp/blas/arch of this build */
/* Message of the last failure on the calling thread ("" if none yet). Never NULL. */
GTOINT_API const char* gtoint_last_error(void);

/* ---- basis ------------------------------------------------------------------------------- */
/* Creates a basis from flat arrays (all copied):
 *   nshell                  number of shells (>= 0)
 *   l[nshell]               angular momentum of each shell, 0..10
 *   centers[3*nshell]       x,y,z of each shell centre (bohr)
 *   nprim[nshell]           primitives per shell (>= 1)
 *   ncontr[nshell]          contracted functions per shell (>= 1), sharing the primitives
 *   exponents[sum nprim]    exponents of shell 0, then shell 1, ...
 *   coefficients[sum ncontr*nprim]  per shell ncontr*nprim values, CONTRACTION-MAJOR:
 *                           coefficient of primitive p in contraction k at [k*nprim + p]
 *                           (user coefficients for NORM_UNIT: refer to normalised primitives)
 *   spherical               non-zero: real spherical functions, 0: cartesian
 *   normalization           gtoint_normalization */
GTOINT_API int gtoint_basis_create(gtoint_basis** out, int nshell, const int* l, const double* centers,
                                   const int* nprim, const int* ncontr, const double* exponents,
                                   const double* coefficients, int spherical, int normalization);

/* Creates the basis of a molecule from a Gaussian94 (.gbs) basis-set file: atoms Z[natom] with
 * positions xyz[3*natom] in bohr; shells in atom order. */
GTOINT_API int gtoint_basis_from_gaussian94(gtoint_basis** out, const char* path, int natom, const int* Z,
                                            const double* xyz, int spherical, int normalization);

GTOINT_API int gtoint_basis_destroy(gtoint_basis* basis);

GTOINT_API int gtoint_basis_nbf(const gtoint_basis* basis, int64_t* nbf);
GTOINT_API int gtoint_basis_nshell(const gtoint_basis* basis, int* nshell);
GTOINT_API int gtoint_basis_is_spherical(const gtoint_basis* basis, int* spherical);
GTOINT_API int gtoint_basis_shell_offset(const gtoint_basis* basis, int ishell, int64_t* offset);
GTOINT_API int gtoint_basis_shell_size(const gtoint_basis* basis, int ishell, int* size);
GTOINT_API int gtoint_basis_shell_l(const gtoint_basis* basis, int ishell, int* l);

/* ---- whole-tensor drivers (OpenMP) ---------------------------------------------------------- */
GTOINT_API int gtoint_overlap(const gtoint_basis* basis, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_overlap_mixed(const gtoint_basis* bra, const gtoint_basis* ket, double* out, int64_t nout,
                                    int nthreads);
GTOINT_API int gtoint_kinetic(const gtoint_basis* basis, double* out, int64_t nout, int nthreads);
/* point charges: charge[ncharge], position xyz[3*ncharge] (bohr); V = -sum_C q_C/|r-R_C| */
GTOINT_API int gtoint_nuclear(const gtoint_basis* basis, int ncharge, const double* charge, const double* xyz,
                              double* out, int64_t nout, int nthreads);
/* origin[3]; order 0..4 */
GTOINT_API int gtoint_multipole(const gtoint_basis* basis, const double* origin, int order, double* out,
                                int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_2c(const gtoint_basis* aux, double omega, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_2c_mixed(const gtoint_basis* bra, const gtoint_basis* ket, double omega, double* out,
                                       int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_3c(const gtoint_basis* orb, const gtoint_basis* aux, double omega, double* out,
                                 int64_t nout, int nthreads);
GTOINT_API int gtoint_overlap_3c(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                 int nthreads);
GTOINT_API int gtoint_coulomb_4c(const gtoint_basis* orb, double omega, double* out, int64_t nout, int nthreads);

/* ---- screening, packed and pair-list three-centre tensors ------------------------------------- */
/* The Coulomb / three-centre drivers above use the DEFAULT screening (rigorous Schwarz / overlap
 * envelope bound, threshold 1e-14: a shell block is written as exact zeros only if a rigorous upper
 * bound of every element is below the threshold, so every element differs from the unscreened value
 * by less than 1e-14). The *_ex functions take explicit options (see gtoint/drivers.hpp, Screening):
 *   screening: GTOINT_SCREEN_OFF (every unique shell tuple computed, bit-exact unscreened reference),
 *              GTOINT_SCREEN_RIGOROUS (default), GTOINT_SCREEN_ESTIMATE (additionally a NON-rigorous
 *              distance-dependent estimate for (mu nu|P); measured error < 10 * threshold)
 *   threshold: absolute (<= 0: off)
 * A NULL options pointer means the defaults (gtoint_exec_options_init). */
typedef enum gtoint_screening_mode {
  GTOINT_SCREEN_OFF = 0,
  GTOINT_SCREEN_RIGOROUS = 1,
  GTOINT_SCREEN_ESTIMATE = 2
} gtoint_screening_mode;

typedef struct gtoint_exec_options {
  int nthreads;     /* <= 0: OpenMP default */
  double omega;     /* range separation of the Coulomb classes (0, > 0 erf, < 0 erfc) */
  int screening;    /* gtoint_screening_mode */
  double threshold; /* absolute screening threshold */
} gtoint_exec_options;

/* nthreads = 0, omega = 0, screening = GTOINT_SCREEN_RIGOROUS, threshold = 1e-14 */
GTOINT_API int gtoint_exec_options_init(gtoint_exec_options* opt);

GTOINT_API int gtoint_coulomb_2c_ex(const gtoint_basis* aux, const gtoint_exec_options* opt, double* out, int64_t nout);
GTOINT_API int gtoint_coulomb_3c_ex(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                    double* out, int64_t nout);
GTOINT_API int gtoint_overlap_3c_ex(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                    double* out, int64_t nout);
GTOINT_API int gtoint_coulomb_4c_ex(const gtoint_basis* orb, const gtoint_exec_options* opt, double* out, int64_t nout);

/* Packed three-centre tensors over mu >= nu:  out[pair][P], pair = mu*(mu+1)/2 + nu,
 * nout >= nbf_orb*(nbf_orb+1)/2 * nbf_aux. */
GTOINT_API int gtoint_coulomb_3c_packed(const gtoint_basis* orb, const gtoint_basis* aux,
                                        const gtoint_exec_options* opt, double* out, int64_t nout);
GTOINT_API int gtoint_overlap_3c_packed(const gtoint_basis* orb, const gtoint_basis* aux,
                                        const gtoint_exec_options* opt, double* out, int64_t nout);

/* Significant orbital shell pairs (i >= j, sorted by i then j) under the given screening:
 * pairs[2*p] = i, pairs[2*p+1] = j for p < *npair. *npair always receives the number of pairs; if
 * `pairs` is NULL or capacity (in pairs) < *npair, nothing is written to `pairs` and
 * GTOINT_ERR_BUFFER_TOO_SMALL is returned (pairs == NULL: GTOINT_OK, size query). */
GTOINT_API int gtoint_coulomb_3c_significant_pairs(const gtoint_basis* orb, const gtoint_basis* aux,
                                                   const gtoint_exec_options* opt, int* pairs, int64_t capacity,
                                                   int64_t* npair);
GTOINT_API int gtoint_overlap_3c_significant_pairs(const gtoint_basis* orb, const gtoint_basis* aux,
                                                   const gtoint_exec_options* opt, int* pairs, int64_t capacity,
                                                   int64_t* npair);
/* Doubles needed for a pair list: sum over p of nfunc(i_p) * nfunc(j_p) * nbf_aux. */
GTOINT_API int gtoint_pair_blocks_size(const gtoint_basis* orb, const gtoint_basis* aux, const int* pairs,
                                       int64_t npair, int64_t* ndoubles);
/* Pair-list layout: for every listed pair (j <= i) one block [mu in i][nu in j][P], blocks in list order. */
GTOINT_API int gtoint_coulomb_3c_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                       const int* pairs, int64_t npair, double* out, int64_t nout);
GTOINT_API int gtoint_overlap_3c_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                       const int* pairs, int64_t npair, double* out, int64_t nout);

/* ---- shell-block engine ------------------------------------------------------------------------ */
/* An engine computes one shell block at a time (shells are addressed as (basis, index)). All bases
 * used with an engine must have the engine's angular type. The block is written to out[0..nout) and
 * its size is stored in *nwritten (may be NULL); if nout is too small nothing is written,
 * GTOINT_ERR_BUFFER_TOO_SMALL is returned and *nwritten holds the REQUIRED number of doubles. */
GTOINT_API int gtoint_engine_create(gtoint_engine** out, int spherical);
GTOINT_API int gtoint_engine_destroy(gtoint_engine* engine);

GTOINT_API int gtoint_engine_overlap(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                                     double* out, int64_t nout, int64_t* nwritten);
GTOINT_API int gtoint_engine_kinetic(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                                     double* out, int64_t nout, int64_t* nwritten);
GTOINT_API int gtoint_engine_nuclear(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                                     int ncharge, const double* charge, const double* xyz, double* out,
                                     int64_t nout, int64_t* nwritten);
GTOINT_API int gtoint_engine_multipole(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb,
                                       int ib, const double* origin, int order, double* out, int64_t nout,
                                       int64_t* nwritten);
GTOINT_API int gtoint_engine_coulomb_2c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb,
                                        int ib, double omega, double* out, int64_t nout, int64_t* nwritten);
GTOINT_API int gtoint_engine_coulomb_3c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb,
                                        int ib, const gtoint_basis* bc, int ic, double omega, double* out,
                                        int64_t nout, int64_t* nwritten);
GTOINT_API int gtoint_engine_overlap_3c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb,
                                        int ib, const gtoint_basis* bc, int ic, double* out, int64_t nout,
                                        int64_t* nwritten);
GTOINT_API int gtoint_engine_coulomb_4c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb,
                                        int ib, const gtoint_basis* bc, int ic, const gtoint_basis* bd, int id,
                                        double omega, double* out, int64_t nout, int64_t* nwritten);

/* ===== derivatives (gtoint/derivatives.hpp) ================================================== *
 * First derivatives with respect to CENTRE coordinates d/dA (libcint "ip" integrals are -d/dA).
 * Layouts (n = nbf of the basis / orb, m = nbf of aux), "ip1" = derivative w.r.t. the centre of the
 * FIRST function index:
 *   overlap/kinetic/nuclear_deriv      [3][mu][nu]            3 n^2        (nuclear: function part)
 *   multipole_deriv                    [3][comp][mu][nu]      3 ncomp n^2
 *   nuclear_charge_deriv               [ncharge][3]           sum_mn D_mn dV_mn/dC_k
 *   coulomb_2c_deriv                   [3][P][Q]              3 m^2
 *   coulomb_3c_deriv_orb, overlap_3c_deriv_orb   [3][mu][nu][P]   d/d centre of mu
 *   coulomb_3c_deriv_aux, overlap_3c_deriv_aux   [3][mu][nu][P]   d/d centre of P
 *   coulomb_4c_deriv                   [3][mu][nu][lam][sig]  3 n^4 (small systems only)
 * Gradient helpers write [natom][3] (nout >= 3*natom): dE/dR_atom of
 *   overlap: sum W_mn S_mn; kinetic: sum D_mn T_mn; nuclear: sum D_mn V_mn (function centres AND charge
 *   positions; charge k belongs to atom charge_atom[k], -1 = dropped; charge_atom NULL: charge k -> atom k);
 *   coulomb_3c: sum D_mn c_P (mn|P); coulomb_2c: sum c_P c2_Q (P|Q).
 *   shell_atom[nshell] gives the atom of every shell (NULL: the basis' own atoms, set by
 *   gtoint_basis_from_gaussian94; gtoint_basis_create leaves them unset -> error). Every atom index must
 *   be < natom. Matrices are n x n row-major and need not be symmetric.
 * Differentiated shells must have l <= 9. Errors: these functions report their message through
 * gtoint_deriv_last_error() (thread-local; gtoint_last_error() is not updated by them). */
GTOINT_API const char* gtoint_deriv_last_error(void);

GTOINT_API int gtoint_overlap_deriv(const gtoint_basis* basis, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_kinetic_deriv(const gtoint_basis* basis, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_nuclear_deriv(const gtoint_basis* basis, int ncharge, const double* charge, const double* xyz,
                                    double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_nuclear_charge_deriv(const gtoint_basis* basis, int ncharge, const double* charge,
                                           const double* xyz, const double* D, double* out, int64_t nout,
                                           int nthreads);
GTOINT_API int gtoint_multipole_deriv(const gtoint_basis* basis, const double* origin, int order, double* out,
                                      int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_2c_deriv(const gtoint_basis* aux, double omega, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double omega,
                                           double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double omega,
                                           double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_overlap_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double* out,
                                           int64_t nout, int nthreads);
GTOINT_API int gtoint_overlap_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double* out,
                                           int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_4c_deriv(const gtoint_basis* orb, double omega, double* out, int64_t nout,
                                       int nthreads);

GTOINT_API int gtoint_overlap_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, const double* W,
                                       double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_kinetic_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, const double* D,
                                       double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_nuclear_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, int ncharge,
                                       const double* charge, const double* xyz, const int* charge_atom,
                                       const double* D, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_3c_gradient(const gtoint_basis* orb, const int* orb_shell_atom, const gtoint_basis* aux,
                                          const int* aux_shell_atom, int natom, double omega, const double* D,
                                          const double* c, double* out, int64_t nout, int nthreads);
GTOINT_API int gtoint_coulomb_2c_gradient(const gtoint_basis* aux, const int* shell_atom, int natom, double omega,
                                          const double* c, const double* c2, double* out, int64_t nout,
                                          int nthreads);
/* ===== end of derivatives ===================================================================== */

#ifdef __cplusplus
}
#endif

#endif /* GTOINT_GTOINT_H */
