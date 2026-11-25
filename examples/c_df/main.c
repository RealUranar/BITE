/* gtoint C example (compiled as C): density fitting through the C ABI.
 *   water / def2-SVP orbital basis, def2-universal-jkfit auxiliary basis, spherical functions.
 *   usage: c_df [path/to/data/basis]
 *
 * The density is a simple diagonal "superposition" density (no SCF, no eigen-solver):
 *     D = diag(n_mu) with occupation 2 on the O 1s-like and O 2s-like functions and 1 on the first
 *     (1s-like) function of each H atom, i.e. N = Tr(D S) = 6 electrons (all functions are normalised).
 * It is not a physical density; it only has to be a symmetric matrix to demonstrate the workflow:
 *   fit (Coulomb metric, exact charge conservation) -> electrons recovered, fit error -> RI-J versus
 *   the exact J of gtoint_build_jk.                                                                  */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gtoint/gtoint.h>

/* Error messages: the basis / driver functions report through gtoint_last_error(), the contracted
 * drivers (fitter, build_jk, ...) through gtoint_contracted_last_error(); print both (one is empty). */
#define CHECK(call)                                                                                    \
  do {                                                                                                 \
    int status_ = (call);                                                                              \
    if (status_ != 0) {                                                                                \
      fprintf(stderr, "error in %s (status %d): %s%s\n", #call, status_, gtoint_last_error(),          \
              gtoint_contracted_last_error());                                                         \
      rc = 1;                                                                                          \
      goto cleanup;                                                                                    \
    }                                                                                                  \
  } while (0)

static double dot(const double* a, const double* b, int64_t n) {
  double s = 0.0;
  int64_t i;
  for (i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

int main(int argc, char** argv) {
  const char* dir = argc > 1 ? argv[1] : "data/basis";
  char orb_path[1024], aux_path[1024];
  const double f = 1.8897261246257702; /* angstrom -> bohr */
  const int Z[3] = {8, 1, 1};
  const double xyz[9] = {0.0, 0.0,         0.1173 * f,   /* O  */
                         0.0, 0.7572 * f, -0.4692 * f,   /* H  */
                         0.0, -0.7572 * f, -0.4692 * f}; /* H  */
  /* shells of def2-SVP water: O 0..5 (s s s p p d), H1 6..8 (s s p), H2 9..11 */
  const int occ_shell[4] = {0, 1, 6, 9};
  const double occ[4] = {2.0, 2.0, 1.0, 1.0};
  gtoint_basis *orb = NULL, *aux = NULL;
  gtoint_fitter* fitter = NULL;
  double *D = NULL, *c = NULL, *J_ri = NULL, *J = NULL;
  int64_t n = 0, m = 0, i, off;
  int rc = 0;
  gtoint_fit_options fopt;
  gtoint_fit_info info;
  gtoint_fit_result res;
  gtoint_exec_options eopt;
  double rho_rho, err2, trJ = 0.0, trJri = 0.0, maxdiff = 0.0;

  snprintf(orb_path, sizeof orb_path, "%s/def2-svp.gbs", dir);
  snprintf(aux_path, sizeof aux_path, "%s/def2-universal-jkfit.gbs", dir);
  CHECK(gtoint_basis_from_gaussian94(&orb, orb_path, 3, Z, xyz, 1, GTOINT_NORM_UNIT));
  CHECK(gtoint_basis_from_gaussian94(&aux, aux_path, 3, Z, xyz, 1, GTOINT_NORM_UNIT));
  CHECK(gtoint_basis_nbf(orb, &n));
  CHECK(gtoint_basis_nbf(aux, &m));
  D = (double*)calloc((size_t)(n * n), sizeof(double));
  c = (double*)calloc((size_t)m, sizeof(double));
  J_ri = (double*)calloc((size_t)(n * n), sizeof(double));
  J = (double*)calloc((size_t)(n * n), sizeof(double));
  if (!D || !c || !J_ri || !J) {
    fprintf(stderr, "error: out of memory\n");
    rc = 1;
    goto cleanup;
  }
  for (i = 0; i < 4; ++i) {
    CHECK(gtoint_basis_shell_offset(orb, occ_shell[i], &off));
    D[off * n + off] = occ[i];
  }

  /* exact J (four-centre, integral-direct): the reference for the fit */
  CHECK(gtoint_exec_options_init(&eopt));
  CHECK(gtoint_build_jk(orb, &eopt, 1, D, n * n, J, n * n, NULL, 0));
  rho_rho = dot(D, J, n * n); /* (rho|rho) = Tr(D J[D]) */

  /* Coulomb-metric fit with exact charge conservation */
  CHECK(gtoint_fit_options_init(&fopt));
  fopt.conserve_charge = 1;
  CHECK(gtoint_fitter_create(&fitter, aux, &fopt));
  CHECK(gtoint_fitter_info(fitter, &info));
  CHECK(gtoint_fitter_fit(fitter, orb, 1, D, n * n, c, m, &res));
  err2 = rho_rho - 2.0 * res.projection + res.metric_norm; /* ||rho - rho_fit||^2, Coulomb metric */

  /* RI-J with the same fitter, compared with the direct J */
  CHECK(gtoint_fitter_coulomb_matrix(fitter, orb, 1, D, n * n, J_ri, n * n));
  for (i = 0; i < n; ++i) {
    trJ += J[i * n + i];
    trJri += J_ri[i * n + i];
  }
  for (i = 0; i < n * n; ++i)
    if (fabs(J_ri[i] - J[i]) > maxdiff) maxdiff = fabs(J_ri[i] - J[i]);

  printf("nbf = %lld\n", (long long)n);
  printf("naux = %lld\n", (long long)m);
  printf("electrons Tr(DS) = %.10f\n", res.charge_target);
  printf("electrons in fit = %.10f\n", res.charge_fit);
  printf("(rho|rho) = %.10f\n", rho_rho);
  printf("fit error (rho-rho_fit|rho-rho_fit) = %.6e\n", err2);
  printf("relative fit error = %.6e\n", err2 / rho_rho);
  printf("solver: %s, condition %.3e\n", info.method == GTOINT_FIT_CHOLESKY ? "Cholesky" : "eigen", info.condition);
  printf("trace(J direct) = %.10f\n", trJ);
  printf("trace(J RI) = %.10f\n", trJri);
  printf("max |J RI - J direct| = %.6e\n", maxdiff);

cleanup:
  free(D);
  free(c);
  free(J_ri);
  free(J);
  gtoint_fitter_destroy(fitter);
  gtoint_basis_destroy(orb);
  gtoint_basis_destroy(aux);
  return rc;
}
