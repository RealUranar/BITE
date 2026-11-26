/* gtoint C example (compiled as C): water / def2-SVP, trace of the overlap and kinetic matrices.
 *   usage: c_api [path/to/def2-svp.gbs]                                                          */
#include <stdio.h>
#include <stdlib.h>

#include <gtoint/gtoint.h>

#define CHECK(call)                                                          \
  do {                                                                       \
    if ((call) != 0) {                                                       \
      fprintf(stderr, "error: %s\n", gtoint_last_error());                   \
      rc = 1;                                                                \
      goto cleanup;                                                          \
    }                                                                        \
  } while (0)

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "data/basis/def2-svp.gbs";
  const double f = 1.8897261246257702; /* angstrom -> bohr */
  const int Z[3] = {8, 1, 1};
  const double xyz[9] = {0.0, 0.0,         0.1173 * f,   /* O  */
                         0.0, 0.7572 * f, -0.4692 * f,   /* H  */
                         0.0, -0.7572 * f, -0.4692 * f}; /* H  */
  gtoint_basis* basis = NULL;
  double *S = NULL, *T = NULL;
  int64_t nbf = 0, i;
  double trS = 0.0, trT = 0.0;
  int rc = 0;

  CHECK(gtoint_basis_from_gaussian94(&basis, path, 3, Z, xyz, 1, GTOINT_NORM_UNIT));
  CHECK(gtoint_basis_nbf(basis, &nbf));
  S = (double*)malloc((size_t)(nbf * nbf) * sizeof(double));
  T = (double*)malloc((size_t)(nbf * nbf) * sizeof(double));
  if (!S || !T) {
    fprintf(stderr, "error: out of memory\n");
    rc = 1;
    goto cleanup;
  }
  CHECK(gtoint_overlap(basis, S, nbf * nbf, NULL)); /* NULL options = defaults (all threads) */
  CHECK(gtoint_kinetic(basis, T, nbf * nbf, NULL));
  for (i = 0; i < nbf; ++i) {
    trS += S[i * nbf + i];
    trT += T[i * nbf + i];
  }
  printf("gtoint %s (%s)\n", gtoint_version_string(), gtoint_build_info());
  printf("nbf = %lld\n", (long long)nbf);
  printf("trace(S) = %.10f\n", trS);
  printf("trace(T) = %.10f\n", trT);

cleanup:
  free(S);
  free(T);
  gtoint_basis_destroy(basis);
  return rc;
}
