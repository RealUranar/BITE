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

#ifdef __cplusplus
}
#endif

#endif /* GTOINT_GTOINT_H */
