/* Stand-alone libcint check: int3c1e_cart, int1e_ovlp_cart, int1e_kin_cart for single-primitive
   shells (coefficient 1.0), opt=NULL, cache=NULL, dims=NULL.
   usage: driver cases.txt outdir expcutoff     (expcutoff 0 = libcint default 60) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cint.h"
typedef int (IntFn)(double*, int*, int*, int*, int, int*, int, double*, CINTOpt*, double*);
extern IntFn int3c1e_cart, int1e_ovlp_cart, int1e_kin_cart;

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  FILE* f = fopen(argv[1], "r");
  double cut = atof(argv[3]);
  char line[2048];
  int idx = -1;
  while (fgets(line, sizeof line, f)) {
    idx++;
    char* tok = strtok(line, " \n");
    char op[16]; strcpy(op, tok);
    int n = atoi(strtok(NULL, " \n"));
    int l[3]; double e[3], c[3][3];
    for (int i = 0; i < n; i++) l[i] = atoi(strtok(NULL, " \n"));
    for (int i = 0; i < n; i++) e[i] = atof(strtok(NULL, " \n"));
    for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) c[i][k] = atof(strtok(NULL, " \n"));
    int atm[3 * ATM_SLOTS] = {0}, bas[3 * BAS_SLOTS] = {0};
    double* env = calloc(1000, sizeof(double));
    env[PTR_EXPCUTOFF] = cut;
    int off = PTR_ENV_START;
    for (int i = 0; i < n; i++) {
      atm[CHARGE_OF + ATM_SLOTS * i] = 0;
      atm[PTR_COORD + ATM_SLOTS * i] = off;
      for (int k = 0; k < 3; k++) env[off + k] = c[i][k];
      off += 3;
    }
    for (int i = 0; i < n; i++) {
      bas[ATOM_OF + BAS_SLOTS * i] = i;
      bas[ANG_OF + BAS_SLOTS * i] = l[i];
      bas[NPRIM_OF + BAS_SLOTS * i] = 1;
      bas[NCTR_OF + BAS_SLOTS * i] = 1;
      bas[PTR_EXP + BAS_SLOTS * i] = off; env[off++] = e[i];
      bas[PTR_COEFF + BAS_SLOTS * i] = off; env[off++] = 1.0;
    }
    int nf[3]; long tot = 1;
    for (int i = 0; i < n; i++) { nf[i] = (l[i] + 1) * (l[i] + 2) / 2; tot *= nf[i]; }
    double* out = calloc(tot + 16, sizeof(double));
    for (long k = 0; k < tot; k++) out[k] = 1e300;  /* poison: detect unwritten */
    int shls[4] = {0, 1, 2, 0};
    char fn[512];
    if (!strcmp(op, "ovlp3")) int3c1e_cart(out, NULL, shls, atm, n, bas, n, env, NULL, NULL);
    else {
      IntFn* fp = !strcmp(op, "ovlp2") ? int1e_ovlp_cart : int1e_kin_cart;
      fp(out, NULL, shls, atm, n, bas, n, env, NULL, NULL);
    }
    snprintf(fn, sizeof fn, "%s/res_%d_%d.bin", argv[2], (int)cut, idx);
    FILE* o = fopen(fn, "wb"); fwrite(out, sizeof(double), tot, o); fclose(o);
    if (n == 2) {  /* swapped shell order */
      int sw[4] = {1, 0, 0, 0};
      for (long k = 0; k < tot; k++) out[k] = 1e300;
      IntFn* fp = !strcmp(op, "ovlp2") ? int1e_ovlp_cart : int1e_kin_cart;
      fp(out, NULL, sw, atm, n, bas, n, env, NULL, NULL);
      snprintf(fn, sizeof fn, "%s/res_%d_%d_sw.bin", argv[2], (int)cut, idx);
      o = fopen(fn, "wb"); fwrite(out, sizeof(double), tot, o); fclose(o);
    }
    free(out); free(env);
  }
  return 0;
}
