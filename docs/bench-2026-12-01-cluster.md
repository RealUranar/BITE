# Cluster night run, 2026-12-01 (AKL029, Xeon Platinum 8160)

All cases of the night run behind the tables in `docs/benchmarks.md`: binary built from 78931c4 plus b5788ee, clang 22.1.8,
RelWithDebInfo, `x86-64-v3`, 48 of 96 logical CPUs of a shared node (load 35-48), 2026-12-01 20:12 to
2026-12-02 08:29. Machine, method and caveats: `docs/benchmarks.md`. Raw JSON files and the driver log:
`/work/akkleemiss/lukas/agent-work/bite-linux/2026-12-01_bench-night/results/` on AKL007 (not in git).

n = runs; times = median over the runs of the per-run minimum; ratio = first side / second side, geometric
mean over the runs with a 95 % t interval; an interval containing 1 = "no difference". Rows marked "(fixed
sampling)" come from the follow-up run with 934888f (`results-abP/`, 3c suite filtered to benzene).

The `scf` and `batch` rows compare bite with bite: the second side is a reference implementation, an older
version of the same routine (`old`, `v1`, `batched`, `nsk off`, `noscr`) or a different quantity used as a
yardstick. `b_tensor_* vs coulomb_3c_*` times the B tensor (integrals and transformation by the inverse
Cholesky factor) against the bare integrals; the ratio is the cost of the transformation, which grows with the
auxiliary basis (1.6 for benzene, 2.1-2.2 for decane, 3.2-3.9 for eicosane and sucrose). `pnucp vs nuclear`
compares the pVp-type nuclear integral with the plain nuclear attraction of the same basis. Rows without a
second side are timings of one routine (thread scaling, problem sizes).

## Single thread, whole molecules (ms)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| benzene/def2-TZVP overlap | 19 | 2.09 | 3.13 | 0.663 | 0.658 – 0.669 | faster |
| benzene/def2-TZVP kinetic | 19 | 2.58 | 6.31 | 0.409 | 0.406 – 0.412 | faster |
| benzene/def2-TZVP nuclear | 19 | 19.6 | 183 | 0.109 | 0.108 – 0.110 | faster |
| benzene/def2-TZVP dipole | 19 | 4.27 | 5.07 | 0.847 | 0.841 – 0.854 | faster |
| benzene/def2-TZVP second moment | 19 | 7.18 | 9.04 | 0.787 | 0.781 – 0.793 | faster |
| benzene/def2-universal-jkfit (P\|Q) | 19 | 10.3 | 11.9 | 0.855 | 0.845 – 0.865 | faster |
| water/cc-pv6z-rifit (P\|Q) | 19 | 10.2 | 13.6 | 0.753 | 0.745 – 0.761 | faster |
| water/def2-svp+jkfit (ab\|P) | 19 | 2.36 | 4.14 | 0.576 | 0.571 – 0.582 | faster |
| benzene/def2-svp+jkfit (ab\|P) (fixed sampling) | 10 | 156 | 375 | 0.416 | 0.412 – 0.420 | faster |
| benzene/def2-tzvp+jkfit (ab\|P) a>=b (fixed sampling) | 10 | 260 | 547 | 0.475 | 0.470 – 0.480 | faster |
| benzene/def2-svp+jkfit <abP> | 19 | 216 | 359 | 0.604 | 0.596 – 0.611 | faster |
| water/def2-SVP (ab\|cd) | 19 | 2.72 | 5.59 | 0.491 | 0.485 – 0.497 | faster |
| water/cc-pVTZ (ab\|cd) | 19 | 74.9 | 184 | 0.412 | 0.408 – 0.416 | faster |
| benzene/def2-SVP (ab\|cd) | 19 | 1030 | 1965 | 0.529 | 0.524 – 0.534 | faster |

## Micro, per shell tuple (us)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| (ss\|ss) K=1 | 19 | 0.0575 | 0.188 | 0.303 | 0.299 – 0.306 | faster |
| (pp\|pp) K=1 | 19 | 0.836 | 1.08 | 0.776 | 0.771 – 0.781 | faster |
| (dd\|dd) K=1 | 19 | 6.86 | 9.7 | 0.713 | 0.705 – 0.721 | faster |
| (ff\|ff) K=1 | 19 | 53.6 | 86.4 | 0.623 | 0.620 – 0.626 | faster |
| (gg\|gg) K=1 | 19 | 291 | 561 | 0.523 | 0.516 – 0.531 | faster |
| (ii\|ii) K=1 | 19 | 4433 | 16247 | 0.276 | 0.269 – 0.282 | faster |
| (ss\|s) K=1 | 19 | 0.0839 | 0.189 | 0.45 | 0.448 – 0.452 | faster |
| (pp\|d) K=1 | 19 | 0.552 | 0.894 | 0.629 | 0.616 – 0.642 | faster |
| (dd\|f) K=1 | 19 | 3.39 | 2.38 | 1.43 | 1.414 – 1.439 | slower |
| (ff\|g) K=1 | 19 | 16.4 | 15.2 | 1.08 | 1.069 – 1.084 | slower |
| (gg\|i) K=1 | 19 | 71.3 | 95.1 | 0.748 | 0.742 – 0.754 | faster |
| (ss\|ss) K=3 | 19 | 1.48 | 5 | 0.298 | 0.294 – 0.301 | faster |
| (pp\|pp) K=3 | 19 | 13.4 | 49.5 | 0.273 | 0.270 – 0.275 | faster |
| (dd\|dd) K=3 | 19 | 298 | 546 | 0.542 | 0.537 – 0.547 | faster |
| (ff\|ff) K=3 | 19 | 2523 | 5363 | 0.477 | 0.474 – 0.479 | faster |
| (gg\|gg) K=3 | 19 | 14655 | 37492 | 0.39 | 0.386 – 0.395 | faster |
| (ii\|ii) K=3 | 19 | 355978 | 681399 | 0.523 | 0.501 – 0.546 | faster |
| (ss\|s) K=3 | 19 | 0.968 | 1.82 | 0.534 | 0.530 – 0.537 | faster |
| (pp\|d) K=3 | 19 | 6.47 | 12.8 | 0.504 | 0.499 – 0.510 | faster |
| (dd\|f) K=3 | 19 | 28.3 | 50.2 | 0.556 | 0.551 – 0.562 | faster |
| (ff\|g) K=3 | 19 | 147 | 365 | 0.402 | 0.400 – 0.404 | faster |
| (gg\|i) K=3 | 19 | 729 | 1396 | 0.522 | 0.510 – 0.533 | faster |

## SIMD helpers vs their scalar versions (ms)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| Boys mmax=0 x256 SIMD vs scalar [W=4] | 19 | 0.171 | 0.312 | 0.554 | 0.549 – 0.560 | faster |
| Boys mmax=4 x256 SIMD vs scalar [W=4] | 19 | 0.4 | 0.76 | 0.53 | 0.526 – 0.534 | faster |
| Boys mmax=8 x256 SIMD vs scalar [W=4] | 19 | 0.447 | 1.08 | 0.42 | 0.415 – 0.425 | faster |
| Boys mmax=16 x256 SIMD vs scalar [W=4] | 19 | 0.618 | 1.66 | 0.372 | 0.371 – 0.374 | faster |
| Boys mmax=24 x256 SIMD vs scalar [W=4] | 19 | 0.788 | 2.28 | 0.344 | 0.341 – 0.347 | faster |
| Hermite R L=0 x64 batch vs scalar loop [W=4] | 19 | 0.0173 | 0.0687 | 0.252 | 0.249 – 0.255 | faster |
| Hermite R L=4 x64 batch vs scalar loop [W=4] | 19 | 0.078 | 0.567 | 0.137 | 0.137 – 0.138 | faster |
| Hermite R L=8 x64 batch vs scalar loop [W=4] | 19 | 0.3 | 3.37 | 0.0886 | 0.088 – 0.089 | faster |
| Hermite R L=12 x64 batch vs scalar loop [W=4] | 19 | 0.86 | 10.7 | 0.0816 | 0.080 – 0.083 | faster |
| Hermite R L=20 x64 batch vs scalar loop [W=4] | 19 | 4.72 | 53.3 | 0.0882 | 0.086 – 0.091 | faster |
| benzene/def2-TZVP nuclear 12 nuclei vs libcint | 19 | 19.6 | 177 | 0.11 | 0.109 – 0.111 | faster |
| benzene/def2-TZVP nuclear 12 nuclei vs previous scalar | 19 | 19.6 | 47.1 | 0.416 | 0.413 – 0.419 | faster |
| benzene/def2-TZVP 2000 point charges vs previous scalar (a>=b) | 19 | 437 | 2775 | 0.159 | 0.158 – 0.160 | faster |

## Thread scaling, suite `mt` (ms)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| (ab\|P) benzene/def2-TZVP+jkfit dense @1t | 18 | 231 | 596 | 0.388 | 0.380 – 0.397 | faster |
| (ab\|P) benzene/def2-TZVP+jkfit dense @8t | 18 | 34.4 | 79.2 | 0.429 | 0.423 – 0.435 | faster |
| (ab\|P) benzene/def2-TZVP+jkfit dense @32t | 18 | 16.5 | 36.3 | 0.47 | 0.457 – 0.485 | faster |
| (ab\|P) decane/def2-SVP+jkfit packed @1t | 18 | 487 | 1599 | 0.304 | 0.303 – 0.306 | faster |
| (ab\|P) decane/def2-SVP+jkfit packed @8t | 18 | 69.3 | 213 | 0.321 | 0.317 – 0.326 | faster |
| (ab\|P) decane/def2-SVP+jkfit packed @32t | 18 | 32.9 | 97.6 | 0.347 | 0.340 – 0.355 | faster |
| (ab\|cd) benzene/def2-SVP dense @1t | 18 | 1324 | 3136 | 0.418 | 0.414 – 0.423 | faster |
| (ab\|cd) benzene/def2-SVP dense @8t | 18 | 183 | 423 | 0.427 | 0.424 – 0.431 | faster |
| (ab\|cd) benzene/def2-SVP dense @32t | 18 | 78.1 | 162 | 0.48 | 0.475 – 0.486 | faster |
| (P\|Q) decane/jkfit @1t | 18 | 29.4 | 30.3 | 0.975 | 0.960 – 0.991 | faster |
| (P\|Q) decane/jkfit @8t | 18 | 3.78 | 3.91 | 0.981 | 0.958 – 1.006 | no difference |
| (P\|Q) decane/jkfit @32t | 18 | 2.19 | 1.88 | 1.2 | 1.117 – 1.289 | slower |
| <abP> decane/def2-SVP+jkfit packed @1t | 18 | 612 | 1228 | 0.492 | 0.487 – 0.498 | faster |
| <abP> decane/def2-SVP+jkfit packed @8t | 18 | 87.1 | 166 | 0.522 | 0.519 – 0.525 | faster |
| <abP> decane/def2-SVP+jkfit packed @32t | 18 | 39.2 | 75.4 | 0.523 | 0.508 – 0.539 | faster |

## Derivatives, suite `deriv` (ms; micro rows in us)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| benzene/def2-SVP int1e_ovlp | 18 | 0.667 | 1.14 | 0.587 | 0.582 – 0.592 | faster |
| benzene/def2-SVP int1e_ipovlp | 18 | 1.13 | 1.96 | 0.576 | 0.572 – 0.580 | faster |
| benzene/def2-SVP int1e_kin | 18 | 0.794 | 2.45 | 0.324 | 0.322 – 0.326 | faster |
| benzene/def2-SVP int1e_ipkin | 18 | 2.75 | 4.74 | 0.582 | 0.578 – 0.587 | faster |
| benzene/def2-SVP int1e_nuc | 18 | 6.77 | 42.3 | 0.16 | 0.158 – 0.162 | faster |
| benzene/def2-SVP int1e_ipnuc | 18 | 26.7 | 101 | 0.267 | 0.264 – 0.270 | faster |
| benzene/jkfit int2c2e | 18 | 10.4 | 12.4 | 0.839 | 0.834 – 0.843 | faster |
| benzene/jkfit int2c2e_ip1 | 18 | 25.1 | 26.8 | 0.937 | 0.931 – 0.942 | faster |
| benzene/def2-SVP+jkfit int3c2e | 18 | 331 | 435 | 0.754 | 0.743 – 0.765 | faster |
| benzene/def2-SVP+jkfit int3c2e_ip1 | 18 | 570 | 1040 | 0.548 | 0.542 – 0.553 | faster |
| benzene/def2-SVP+jkfit int3c2e_ip2 | 18 | 613 | 1055 | 0.58 | 0.574 – 0.586 | faster |
| water/cc-pVTZ int2e | 18 | 75 | 182 | 0.414 | 0.411 – 0.418 | faster |
| water/cc-pVTZ int2e_ip1 | 18 | 144 | 429 | 0.337 | 0.334 – 0.339 | faster |
| (pp\|pp) K=1 int2e | 18 | 0.826 | 0.992 | 0.832 | 0.829 – 0.835 | faster |
| (pp\|pp) K=1 int2e_ip1 | 18 | 2.03 | 2.39 | 0.851 | 0.844 – 0.859 | faster |
| (dd\|dd) K=1 int2e | 18 | 6.85 | 9.73 | 0.714 | 0.705 – 0.722 | faster |
| (dd\|dd) K=1 int2e_ip1 | 18 | 17.8 | 31.2 | 0.572 | 0.568 – 0.576 | faster |
| (ff\|ff) K=1 int2e | 18 | 52.7 | 80 | 0.662 | 0.657 – 0.668 | faster |
| (ff\|ff) K=1 int2e_ip1 | 18 | 133 | 233 | 0.576 | 0.567 – 0.585 | faster |
| (dd\|f) K=1 int3c2e | 18 | 3.41 | 2.7 | 1.27 | 1.261 – 1.285 | slower |
| (dd\|f) K=1 int3c2e_ip1 | 18 | 14.5 | 8.79 | 1.67 | 1.651 – 1.689 | slower |
| (dd\|f) K=1 int3c2e_ip2 | 18 | 6.14 | 9.29 | 0.673 | 0.665 – 0.681 | faster |
| (dd\|f) K=1 int3c2e warm Engine | 18 | 1.98 | 2.78 | 0.728 | 0.721 – 0.735 | faster |
| (dd\|f) K=1 int3c2e_ip1 cached bra | 18 | 4.52 | 8.79 | 0.521 | 0.515 – 0.527 | faster |
| (dd\|f) K=1 int3c2e_ip1 warm DerivEngine (all centres) | 18 | 8.02 | 8.79 | 0.915 | 0.906 – 0.924 | faster |
| (ff\|g) K=1 int3c2e | 18 | 16.5 | 15 | 1.1 | 1.094 – 1.105 | slower |
| (ff\|g) K=1 int3c2e_ip1 | 18 | 75.8 | 38.6 | 1.97 | 1.958 – 1.978 | slower |
| (ff\|g) K=1 int3c2e_ip2 | 18 | 25.8 | 39.3 | 0.654 | 0.651 – 0.656 | faster |
| (ff\|g) K=1 int3c2e warm Engine | 18 | 7.15 | 15.1 | 0.475 | 0.471 – 0.479 | faster |
| (ff\|g) K=1 int3c2e_ip1 cached bra | 18 | 26 | 38.7 | 0.677 | 0.674 – 0.680 | faster |
| (ff\|g) K=1 int3c2e_ip1 warm DerivEngine (all centres) | 18 | 40 | 38.7 | 1.04 | 1.032 – 1.055 | slower |
| (dp\|h) K=1 int3c2e | 18 | 2.53 | 6.52 | 0.39 | 0.385 – 0.396 | faster |
| (dp\|h) K=1 int3c2e_ip1 | 18 | 8.1 | 19.6 | 0.412 | 0.409 – 0.415 | faster |
| (dp\|h) K=1 int3c2e_ip2 | 18 | 5.08 | 19.7 | 0.254 | 0.251 – 0.257 | faster |
| (pp\|pp) K=3 int2e | 18 | 13.4 | 44.7 | 0.298 | 0.293 – 0.303 | faster |
| (pp\|pp) K=3 int2e_ip1 | 18 | 26.2 | 91.6 | 0.286 | 0.283 – 0.289 | faster |
| (dd\|dd) K=3 int2e | 18 | 278 | 535 | 0.521 | 0.514 – 0.528 | faster |
| (dd\|dd) K=3 int2e_ip1 | 18 | 547 | 1450 | 0.377 | 0.373 – 0.380 | faster |
| (ff\|ff) K=3 int2e | 18 | 2609 | 5534 | 0.473 | 0.469 – 0.476 | faster |
| (ff\|ff) K=3 int2e_ip1 | 18 | 4623 | 13379 | 0.347 | 0.343 – 0.350 | faster |
| (dd\|f) K=3 int3c2e | 18 | 29.3 | 52.9 | 0.561 | 0.555 – 0.568 | faster |
| (dd\|f) K=3 int3c2e_ip1 | 18 | 112 | 151 | 0.747 | 0.741 – 0.752 | faster |
| (dd\|f) K=3 int3c2e_ip2 | 18 | 47.4 | 166 | 0.286 | 0.284 – 0.288 | faster |
| (ff\|g) K=3 int3c2e | 18 | 148 | 358 | 0.411 | 0.408 – 0.413 | faster |
| (ff\|g) K=3 int3c2e_ip1 | 18 | 921 | 731 | 1.26 | 1.248 – 1.264 | slower |
| (ff\|g) K=3 int3c2e_ip2 | 18 | 223 | 749 | 0.295 | 0.292 – 0.298 | faster |
| (dp\|h) K=3 int3c2e | 18 | 21.3 | 61.9 | 0.339 | 0.335 – 0.342 | faster |
| (dp\|h) K=3 int3c2e_ip1 | 18 | 62.7 | 164 | 0.377 | 0.374 – 0.379 | faster |
| (dp\|h) K=3 int3c2e_ip2 | 18 | 37.5 | 171 | 0.217 | 0.216 – 0.218 | faster |
| benzene/def2-SVP overlap @8t | 18 | 0.259 | 0.259 | 0.969 | 0.804 – 1.168 | no difference |
| benzene/def2-SVP overlap_deriv @8t | 18 | 0.355 | 0.686 | 0.496 | 0.438 – 0.560 | faster |
| benzene/def2-SVP kinetic @8t | 18 | 0.301 | 0.47 | 0.573 | 0.422 – 0.779 | faster |
| benzene/def2-SVP kinetic_deriv @8t | 18 | 0.676 | 2.26 | 0.357 | 0.272 – 0.469 | faster |
| benzene/def2-SVP nuclear @8t | 18 | 1.04 | 11.8 | 0.122 | 0.098 – 0.151 | faster |
| benzene/def2-SVP nuclear_deriv @8t | 18 | 3.35 | 28.3 | 0.135 | 0.111 – 0.163 | faster |
| benzene/jkfit coulomb_2c @8t | 18 | 1.6 | 1.96 | 0.836 | 0.772 – 0.904 | faster |
| benzene/jkfit coulomb_2c_deriv @8t | 18 | 2.69 | 6.16 | 0.449 | 0.426 – 0.472 | faster |
| benzene/def2-SVP+jkfit coulomb_3c @8t | 18 | 15.2 | 40.5 | 0.374 | 0.367 – 0.382 | faster |
| benzene/def2-SVP+jkfit coulomb_3c_deriv_orb @8t | 18 | 73.4 | 177 | 0.412 | 0.406 – 0.418 | faster |
| benzene/def2-SVP+jkfit coulomb_3c_deriv_aux @8t | 18 | 54.9 | 98.2 | 0.556 | 0.549 – 0.563 | faster |
| benzene/def2-SVP+jkfit coulomb_3c_gradient (RI-J) @8t | 18 | 31.9 | 259 | 0.126 | 0.124 – 0.129 | faster |
| water/cc-pVTZ coulomb_4c @8t | 18 | 18.7 | 47.7 | 0.379 | 0.368 – 0.391 | faster |
| water/cc-pVTZ coulomb_4c_deriv @8t | 18 | 105 | 276 | 0.378 | 0.364 – 0.393 | faster |
| water/cc-pVTZ coulomb_4c_gradient J+K @1t | 18 | 187 | 1244 | 0.151 | 0.149 – 0.152 | faster |
| water/cc-pVTZ coulomb_4c_gradient J+K @8t | 18 | 34.2 | 207 | 0.168 | 0.163 – 0.173 | faster |
| benzene/def2-SVP coulomb_4c_gradient J+K @1t | 18 | 3239 | 14649 | 0.221 | 0.219 – 0.223 | faster |
| benzene/def2-SVP coulomb_4c_gradient J+K @8t | 18 | 482 | 2080 | 0.23 | 0.226 – 0.235 | faster |

## Density-contracted drivers, suite `contracted` (ms)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| gamma decane/def2-SVP+jkfit vs dense @1t | 18 | 237 | 495 | 0.48 | 0.478 – 0.482 | faster |
| gamma decane/def2-SVP+jkfit vs libcint @1t | 18 | 237 | 1569 | 0.151 | 0.150 – 0.152 | faster |
| gamma decane/def2-SVP+jkfit vs dense @8t | 18 | 36.4 | 72.5 | 0.499 | 0.496 – 0.503 | faster |
| gamma decane/def2-SVP+jkfit vs libcint @8t | 18 | 36.4 | 214 | 0.169 | 0.167 – 0.171 | faster |
| gamma decane/def2-SVP+jkfit vs dense @32t | 18 | 18.9 | 37.2 | 0.504 | 0.495 – 0.512 | faster |
| gamma decane/def2-SVP+jkfit vs libcint @32t | 18 | 18.9 | 97.1 | 0.197 | 0.193 – 0.200 | faster |
| J(c) decane/def2-SVP+jkfit vs dense @1t | 18 | 249 | 498 | 0.508 | 0.491 – 0.524 | faster |
| J(c) decane/def2-SVP+jkfit vs libcint @1t | 18 | 249 | 1535 | 0.164 | 0.159 – 0.169 | faster |
| J(c) decane/def2-SVP+jkfit vs dense @8t | 18 | 37.2 | 72.9 | 0.507 | 0.505 – 0.510 | faster |
| J(c) decane/def2-SVP+jkfit vs libcint @8t | 18 | 37.2 | 209 | 0.176 | 0.175 – 0.178 | faster |
| J(c) decane/def2-SVP+jkfit vs dense @32t | 18 | 17.1 | 36.5 | 0.465 | 0.457 – 0.472 | faster |
| J(c) decane/def2-SVP+jkfit vs libcint @32t | 18 | 17.1 | 91.9 | 0.186 | 0.183 – 0.190 | faster |
| RI fit decane/def2-SVP+jkfit vs dense @1t | 18 | 292 | 545 | 0.534 | 0.532 – 0.536 | faster |
| RI fit decane/def2-SVP+jkfit vs libcint @1t | 18 | 292 | 1618 | 0.179 | 0.178 – 0.180 | faster |
| RI fit decane/def2-SVP+jkfit vs dense @8t | 18 | 55.8 | 85.8 | 0.647 | 0.641 – 0.654 | faster |
| RI fit decane/def2-SVP+jkfit vs libcint @8t | 18 | 55.8 | 228 | 0.244 | 0.241 – 0.247 | faster |
| RI fit decane/def2-SVP+jkfit vs dense @32t | 18 | 38.7 | 49.2 | 0.776 | 0.759 – 0.794 | faster |
| RI fit decane/def2-SVP+jkfit vs libcint @32t | 18 | 38.7 | 109 | 0.356 | 0.347 – 0.366 | faster |
| gamma benzene/def2-TZVP+jkfit vs dense @1t | 18 | 86.9 | 228 | 0.382 | 0.380 – 0.383 | faster |
| gamma benzene/def2-TZVP+jkfit vs libcint @1t | 18 | 86.9 | 540 | 0.161 | 0.160 – 0.162 | faster |
| gamma benzene/def2-TZVP+jkfit vs dense @8t | 18 | 14 | 33.6 | 0.418 | 0.412 – 0.424 | faster |
| gamma benzene/def2-TZVP+jkfit vs libcint @8t | 18 | 14 | 74.1 | 0.188 | 0.186 – 0.191 | faster |
| gamma benzene/def2-TZVP+jkfit vs dense @32t | 18 | 7.92 | 16.9 | 0.466 | 0.458 – 0.475 | faster |
| gamma benzene/def2-TZVP+jkfit vs libcint @32t | 18 | 7.92 | 33.7 | 0.238 | 0.232 – 0.245 | faster |
| J(c) benzene/def2-TZVP+jkfit vs dense @1t | 18 | 90.9 | 230 | 0.396 | 0.395 – 0.397 | faster |
| J(c) benzene/def2-TZVP+jkfit vs libcint @1t | 18 | 90.9 | 524 | 0.173 | 0.172 – 0.174 | faster |
| J(c) benzene/def2-TZVP+jkfit vs dense @8t | 18 | 14.2 | 33.8 | 0.415 | 0.412 – 0.418 | faster |
| J(c) benzene/def2-TZVP+jkfit vs libcint @8t | 18 | 14.2 | 72 | 0.194 | 0.192 – 0.197 | faster |
| J(c) benzene/def2-TZVP+jkfit vs dense @32t | 18 | 7.17 | 17.1 | 0.419 | 0.412 – 0.426 | faster |
| J(c) benzene/def2-TZVP+jkfit vs libcint @32t | 18 | 7.17 | 32.3 | 0.225 | 0.221 – 0.229 | faster |
| J+K benzene/def2-SVP vs dense @1t | 18 | 972 | 1527 | 0.638 | 0.636 – 0.640 | faster |
| J+K benzene/def2-SVP vs libcint @1t | 18 | 972 | 1576 | 0.617 | 0.615 – 0.619 | faster |
| J+K benzene/def2-SVP vs dense @8t | 18 | 144 | 216 | 0.657 | 0.648 – 0.667 | faster |
| J+K benzene/def2-SVP vs libcint @8t | 18 | 144 | 211 | 0.675 | 0.665 – 0.686 | faster |
| J+K benzene/def2-SVP vs dense @32t | 18 | 70.9 | 110 | 0.635 | 0.620 – 0.651 | faster |
| J+K benzene/def2-SVP vs libcint @32t | 18 | 70.9 | 97.6 | 0.736 | 0.711 – 0.761 | faster |
| J+K decane/def2-SVP vs libcint @1t | 18 | 11133 | 16107 | 0.69 | 0.688 – 0.692 | faster |
| J+K decane/def2-SVP vs libcint @8t | 18 | 1610 | 2174 | 0.73 | 0.721 – 0.740 | faster |
| J+K decane/def2-SVP vs libcint @32t | 18 | 753 | 961 | 0.791 | 0.772 – 0.810 | faster |

## SCF building blocks, suite `scf` (ms)

| case | n | first side | second side | ratio | 95 % interval | first side is |
|---|---:|---:|---:|---:|---|---|
| ao_values benzene/def2-SVP d0 all vs scalar-ref | 16 | 11 | 48.3 | 0.225 | 0.220 – 0.230 | faster |
| ao_values benzene/def2-SVP d1 all vs scalar-ref | 16 | 18.1 | 75.6 | 0.238 | 0.236 – 0.240 | faster |
| ao_values benzene/def2-SVP d2 all vs scalar-ref | 16 | 31.7 | 139 | 0.226 | 0.225 – 0.228 | faster |
| ao_values benzene/def2-SVP d0 list vs scalar-ref | 16 | 9.79 | 43 | 0.227 | 0.225 – 0.230 | faster |
| ao_values benzene/def2-SVP d1 list vs scalar-ref | 16 | 16.1 | 65.5 | 0.244 | 0.243 – 0.245 | faster |
| ao_values benzene/def2-SVP d2 list vs scalar-ref | 16 | 29 | 122 | 0.237 | 0.235 – 0.239 | faster |
| ao_values benzene/def2-TZVP d0 all vs scalar-ref | 16 | 18.8 | 83.5 | 0.221 | 0.218 – 0.224 | faster |
| ao_values benzene/def2-TZVP d1 all vs scalar-ref | 16 | 34.8 | 134 | 0.258 | 0.255 – 0.261 | faster |
| ao_values benzene/def2-TZVP d2 all vs scalar-ref | 16 | 60.5 | 269 | 0.225 | 0.223 – 0.228 | faster |
| ao_values benzene/def2-TZVP d0 list vs scalar-ref | 16 | 15.6 | 69.9 | 0.222 | 0.219 – 0.225 | faster |
| ao_values benzene/def2-TZVP d1 list vs scalar-ref | 16 | 29.9 | 116 | 0.256 | 0.254 – 0.257 | faster |
| ao_values benzene/def2-TZVP d2 list vs scalar-ref | 16 | 53.4 | 227 | 0.235 | 0.231 – 0.239 | faster |
| ao_values decane/def2-SVP d0 all vs scalar-ref | 16 | 67.6 | 306 | 0.222 | 0.219 – 0.225 | faster |
| ao_values decane/def2-SVP d1 all vs scalar-ref | 16 | 116 | 456 | 0.253 | 0.251 – 0.255 | faster |
| ao_values decane/def2-SVP d2 all vs scalar-ref | 16 | 190 | 837 | 0.228 | 0.222 – 0.234 | faster |
| ao_values decane/def2-SVP d0 list vs scalar-ref | 16 | 43.4 | 189 | 0.229 | 0.226 – 0.231 | faster |
| ao_values decane/def2-SVP d1 list vs scalar-ref | 16 | 73.6 | 286 | 0.257 | 0.256 – 0.258 | faster |
| ao_values decane/def2-SVP d2 list vs scalar-ref | 16 | 129 | 517 | 0.246 | 0.242 – 0.250 | faster |
| contract_point_potential benzene/def2-SVP 200pt vs dense @1t | 16 | 15.9 | 35.9 | 0.439 | 0.418 – 0.461 | faster |
| contract_point_potential benzene/def2-SVP 200pt vs dense @8t | 16 | 12.3 | 29.1 | 0.422 | 0.412 – 0.432 | faster |
| contract_point_potential benzene/def2-SVP 20000pt @1t | 16 | 1451 | - | - | - |  |
| contract_point_potential benzene/def2-SVP 20000pt @8t | 16 | 281 | - | - | - |  |
| b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 16 | 110 | 69.9 | 1.57 | 1.558 – 1.590 | slower |
| b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 16 | 21.5 | 13.4 | 1.59 | 1.576 – 1.605 | slower |
| coulomb_4c_gradient J+K water/cc-pVTZ vs dense @1t | 16 | 187 | 558 | 0.327 | 0.316 – 0.338 | faster |
| coulomb_4c_gradient J+K water/cc-pVTZ vs dense @8t | 16 | 36.3 | 111 | 0.327 | 0.317 – 0.338 | faster |
| coulomb_4c_gradient J+K benzene/def2-SVP @1t | 16 | 3293 | - | - | - |  |
| coulomb_4c_gradient J+K benzene/def2-SVP @8t | 16 | 574 | - | - | - |  |
| build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @1t | 16 | 978 | 974 | 1.01 | 0.993 – 1.030 | no difference |
| build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @8t | 16 | 164 | 164 | 0.999 | 0.993 – 1.005 | no difference |
| stored_jk build water/cc-pVTZ @1t | 16 | 60.4 | - | - | - |  |
| stored_jk build water/cc-pVTZ @8t | 16 | 9.42 | - | - | - |  |
| stored_jk contract D water/cc-pVTZ vs build_jk @1t | 16 | 7.03 | 72.3 | 0.0966 | 0.096 – 0.097 | faster |
| stored_jk contract D water/cc-pVTZ vs build_jk @8t | 16 | 1.58 | 13.2 | 0.119 | 0.117 – 0.122 | faster |
| stored_jk contract dD water/cc-pVTZ vs build_jk @1t | 16 | 6.97 | 72.2 | 0.096 | 0.096 – 0.096 | faster |
| stored_jk contract dD water/cc-pVTZ vs build_jk @8t | 16 | 1.57 | 12.8 | 0.12 | 0.117 – 0.124 | faster |
| stored_jk build benzene/def2-SVP @1t | 16 | 836 | - | - | - |  |
| stored_jk build benzene/def2-SVP @8t | 16 | 126 | - | - | - |  |
| stored_jk contract D benzene/def2-SVP vs build_jk @1t | 16 | 116 | 973 | 0.119 | 0.119 – 0.119 | faster |
| stored_jk contract D benzene/def2-SVP vs build_jk @8t | 16 | 17.7 | 149 | 0.12 | 0.119 – 0.121 | faster |
| stored_jk contract dD benzene/def2-SVP vs build_jk @1t | 16 | 103 | 846 | 0.121 | 0.121 – 0.122 | faster |
| stored_jk contract dD benzene/def2-SVP vs build_jk @8t | 16 | 15.7 | 127 | 0.123 | 0.122 – 0.125 | faster |
| invert_lower n=1000 vs forward-substitution @1t | 16 | 10.5 | 62.2 | 0.173 | 0.165 – 0.180 | faster |
| invert_lower n=1000 vs forward-substitution @8t | 16 | 5.22 | 65.6 | 0.073 | 0.068 – 0.078 | faster |
| invert_lower n=3000 vs forward-substitution @1t | 16 | 181 | 2152 | 0.0853 | 0.083 – 0.087 | faster |
| invert_lower n=3000 vs forward-substitution @8t | 16 | 59.4 | 2142 | 0.0279 | 0.026 – 0.030 | faster |
| pnucp benzene/def2-svp vs nuclear @1t | 16 | 5.75 | 2.77 | 2.07 | 2.061 – 2.073 | slower |
| pnucp benzene/def2-svp vs nuclear @8t | 16 | 0.872 | 0.467 | 1.87 | 1.826 – 1.922 | slower |
| pnucp benzene/def2-tzvp vs nuclear @1t | 16 | 17.6 | 8.3 | 2.12 | 2.106 – 2.134 | slower |
| pnucp benzene/def2-tzvp vs nuclear @8t | 16 | 2.5 | 1.23 | 2.01 | 1.977 – 2.047 | slower |
| build_jk scaling water18/def2-SVP @1t | 16 | 48148 | - | - | - |  |
| build_jk scaling water18/def2-SVP @2t | 16 | 24423 | - | - | - |  |
| build_jk scaling water18/def2-SVP @4t | 16 | 12568 | - | - | - |  |
| build_jk scaling water18/def2-SVP @8t | 16 | 6979 | - | - | - |  |
| build_jk scaling water18/def2-SVP @16t | 16 | 4354 | - | - | - |  |
| build_jk scaling water18/def2-SVP @24t | 16 | 3516 | - | - | - |  |
| build_jk scaling water18/def2-SVP @32t | 16 | 3319 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @1t | 16 | 54864 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @2t | 16 | 27781 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @4t | 16 | 14415 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @8t | 16 | 7978 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @16t | 16 | 4895 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @24t | 16 | 4012 | - | - | - |  |
| build_jk scaling eicosane/def2-SVP @32t | 16 | 3838 | - | - | - |  |
| build_jk scaling decane/def2-SVP @1t | 16 | 11138 | - | - | - |  |
| build_jk scaling decane/def2-SVP @2t | 16 | 5626 | - | - | - |  |
| build_jk scaling decane/def2-SVP @4t | 16 | 2905 | - | - | - |  |
| build_jk scaling decane/def2-SVP @8t | 16 | 1622 | - | - | - |  |
| build_jk scaling decane/def2-SVP @16t | 16 | 998 | - | - | - |  |
| build_jk scaling decane/def2-SVP @24t | 16 | 856 | - | - | - |  |
| build_jk scaling decane/def2-SVP @32t | 16 | 787 | - | - | - |  |
| pnucp A/B benzene/def2-svp vs nuclear @1t | 16 | 8.1 | 3.96 | 2.06 | 2.057 – 2.073 | slower |
| pnucp A/B benzene/def2-svp vs nuclear @8t | 16 | 1.28 | 0.675 | 1.91 | 1.863 – 1.950 | slower |
| pnucp A/B benzene/def2-tzvp vs nuclear @1t | 16 | 23 | 10.7 | 2.29 | 2.167 – 2.410 | slower |
| pnucp A/B benzene/def2-tzvp vs nuclear @8t | 16 | 3.26 | 1.6 | 2.04 | 2.002 – 2.069 | slower |
| ao_values threads water18/def2-SVP d1 buf @1t | 16 | 1168 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 buf @4t | 16 | 1197 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 buf @8t | 16 | 1339 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 buf @16t | 16 | 1675 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 buf @24t | 16 | 1983 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 fresh @1t | 16 | 1298 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 fresh @4t | 16 | 1379 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 fresh @8t | 16 | 1603 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 fresh @16t | 16 | 2021 | - | - | - |  |
| ao_values threads water18/def2-SVP d1 fresh @24t | 16 | 2423 | - | - | - |  |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @1t | 16 | 110 | 109 | 1.01 | 1.001 – 1.009 | slower |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @1t | 16 | 110 | 109 | 1.01 | 1.002 – 1.011 | slower |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 16 | 110 | 69.3 | 1.59 | 1.573 – 1.598 | slower |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @8t | 16 | 16.9 | 16.8 | 1.01 | 1.001 – 1.011 | slower |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @8t | 16 | 16.9 | 16.9 | 1 | 0.998 – 1.008 | no difference |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 16 | 16.9 | 10.4 | 1.62 | 1.611 – 1.631 | slower |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @16t | 16 | 11.2 | 11 | 1.01 | 0.998 – 1.032 | no difference |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @16t | 16 | 11.2 | 11 | 1.01 | 0.991 – 1.030 | no difference |
| b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @16t | 16 | 11.2 | 6.87 | 1.6 | 1.584 – 1.621 | slower |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @1t | 16 | 110 | 116 | 0.953 | 0.939 – 0.967 | faster |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 16 | 110 | 69.8 | 1.59 | 1.575 – 1.599 | slower |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @8t | 16 | 16.9 | 19.9 | 0.851 | 0.833 – 0.869 | faster |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 16 | 16.9 | 10.4 | 1.62 | 1.616 – 1.633 | slower |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @16t | 16 | 11.1 | 13.1 | 0.859 | 0.843 – 0.875 | faster |
| b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 16 | 11.1 | 6.89 | 1.6 | 1.583 – 1.627 | slower |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs old @1t | 16 | 1016 | 1295 | 0.785 | 0.775 – 0.795 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @1t | 16 | 1016 | 1127 | 0.9 | 0.890 – 0.910 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @1t | 16 | 1016 | 480 | 2.14 | 2.107 – 2.173 | slower |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs old @8t | 16 | 154 | 193 | 0.786 | 0.780 – 0.793 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @8t | 16 | 154 | 168 | 0.904 | 0.897 – 0.912 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @8t | 16 | 154 | 69.2 | 2.21 | 2.192 – 2.226 | slower |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs old @16t | 16 | 93.4 | 118 | 0.785 | 0.779 – 0.792 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @16t | 16 | 93.4 | 104 | 0.901 | 0.888 – 0.913 | faster |
| b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @16t | 16 | 93.4 | 43 | 2.17 | 2.146 – 2.189 | slower |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @1t | 16 | 981 | 1078 | 0.914 | 0.905 – 0.924 | faster |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 16 | 981 | 469 | 2.1 | 2.071 – 2.134 | slower |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @8t | 16 | 148 | 161 | 0.917 | 0.909 – 0.925 | faster |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 16 | 148 | 67.5 | 2.18 | 2.165 – 2.196 | slower |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @16t | 16 | 88.1 | 95.4 | 0.908 | 0.896 – 0.920 | faster |
| b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 16 | 88.1 | 41.3 | 2.13 | 2.112 – 2.153 | slower |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @1t | 16 | 7371 | 16471 | 0.447 | 0.439 – 0.455 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @1t | 16 | 7371 | 9029 | 0.819 | 0.808 – 0.830 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @1t | 16 | 7371 | 2195 | 3.45 | 3.210 – 3.698 | slower |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @8t | 16 | 1204 | 2588 | 0.46 | 0.456 – 0.465 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @8t | 16 | 1204 | 1468 | 0.812 | 0.802 – 0.822 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @8t | 16 | 1204 | 321 | 3.72 | 3.630 – 3.819 | slower |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @16t | 16 | 743 | 1585 | 0.468 | 0.462 – 0.474 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @16t | 16 | 743 | 923 | 0.809 | 0.798 – 0.819 | faster |
| b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @16t | 16 | 743 | 199 | 3.71 | 3.651 – 3.766 | slower |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @1t | 16 | 7022 | 7982 | 0.883 | 0.876 – 0.890 | faster |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 16 | 7022 | 1989 | 3.53 | 3.409 – 3.661 | slower |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @8t | 16 | 1138 | 1181 | 0.952 | 0.930 – 0.976 | faster |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 16 | 1138 | 288 | 3.89 | 3.786 – 4.000 | slower |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @16t | 16 | 695 | 708 | 0.972 | 0.952 – 0.992 | faster |
| b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 16 | 695 | 177 | 3.89 | 3.828 – 3.944 | slower |
| ecp RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 16 | 38.6 | 38.6 | 1 | 0.999 – 1.008 | no difference |
| ecp RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 16 | 14.9 | 14.9 | 1.01 | 0.958 – 1.057 | no difference |
| ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 16 | 144 | 144 | 1 | 0.999 – 1.001 | no difference |
| ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 16 | 61.2 | 58.6 | 1.01 | 0.990 – 1.039 | no difference |
| ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 16 | 458 | 458 | 1 | 0.999 – 1.001 | no difference |
| ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 16 | 77.3 | 76 | 1.01 | 0.999 – 1.019 | no difference |
| ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 16 | 1703 | 1702 | 1 | 0.998 – 1.002 | no difference |
| ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 16 | 291 | 291 | 1 | 0.998 – 1.007 | no difference |
| StoredJK contract J water/cc-pVTZ @1t | 16 | 5.64 | - | - | - |  |
| StoredJK contract J water/cc-pVTZ @8t | 16 | 1.13 | - | - | - |  |
| StoredJK contract K water/cc-pVTZ @1t | 16 | 7.82 | - | - | - |  |
| StoredJK contract K water/cc-pVTZ @8t | 16 | 1.55 | - | - | - |  |
| StoredJK contract J+K water/cc-pVTZ @1t | 16 | 12.4 | - | - | - |  |
| StoredJK contract J+K water/cc-pVTZ @8t | 16 | 2.46 | - | - | - |  |
| StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @1t | 16 | 11.6 | 9.99 | 1.06 | 0.996 – 1.131 | no difference |
| StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @8t | 16 | 1.75 | 1.69 | 1.04 | 0.971 – 1.112 | no difference |
| StoredJK contract J benzene/def2-SVP @1t | 16 | 60 | - | - | - |  |
| StoredJK contract J benzene/def2-SVP @8t | 16 | 9.12 | - | - | - |  |
| StoredJK contract K benzene/def2-SVP @1t | 16 | 74.7 | - | - | - |  |
| StoredJK contract K benzene/def2-SVP @8t | 16 | 11.3 | - | - | - |  |
| StoredJK contract J+K benzene/def2-SVP @1t | 16 | 116 | - | - | - |  |
| StoredJK contract J+K benzene/def2-SVP @8t | 16 | 17.5 | - | - | - |  |
| StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @1t | 16 | 116 | 116 | 1 | 0.999 – 1.000 | no difference |
| StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @8t | 16 | 17.5 | 17.5 | 1 | 0.997 – 1.006 | no difference |
| pointpot contract benzene/def2-SVP 4000pt @1t | 16 | 293 | - | - | - |  |
| pointpot contract benzene/def2-SVP 4000pt @8t | 16 | 51.5 | - | - | - |  |
| pointpot contract decane/def2-SVP 4000pt @1t | 16 | 1047 | - | - | - |  |
| pointpot contract decane/def2-SVP 4000pt @8t | 16 | 178 | - | - | - |  |
| pointpot dense benzene/def2-SVP 100pt @1t | 16 | 18.9 | - | - | - |  |
| pointpot dense benzene/def2-SVP 100pt @8t | 16 | 17.7 | - | - | - |  |
| night ecp 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @1t | 16 | 12386 | 14686 | 0.844 | 0.843 – 0.845 | faster |
| night ecp 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @8t | 16 | 1741 | 2062 | 0.847 | 0.838 – 0.856 | faster |
| night ecp_gradient 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @1t | 16 | 47702 | 54721 | 0.87 | 0.869 – 0.871 | faster |
| night ecp_gradient 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @8t | 16 | 6612 | 7619 | 0.872 | 0.862 – 0.882 | faster |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @1t | 16 | 8455 | 12595 | 0.672 | 0.663 – 0.681 | faster |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @1t | 16 | 8455 | 2618 | 3.2 | 3.131 – 3.262 | slower |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @8t | 16 | 1339 | 2014 | 0.669 | 0.657 – 0.680 | faster |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @8t | 16 | 1339 | 383 | 3.47 | 3.426 – 3.518 | slower |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @16t | 16 | 839 | 1272 | 0.671 | 0.659 – 0.683 | faster |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @16t | 16 | 839 | 236 | 3.55 | 3.517 – 3.590 | slower |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @32t | 16 | 631 | 922 | 0.678 | 0.671 – 0.686 | faster |
| night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @32t | 16 | 631 | 182 | 3.46 | 3.437 – 3.482 | slower |
| night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 16 | 8383 | 2574 | 3.26 | 3.185 – 3.334 | slower |
| night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 16 | 1340 | 367 | 3.65 | 3.604 – 3.703 | slower |
| night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 16 | 826 | 228 | 3.61 | 3.551 – 3.666 | slower |
| night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @32t | 16 | 592 | 172 | 3.47 | 3.442 – 3.504 | slower |
| night b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @32t | 16 | 538 | 1187 | 0.449 | 0.440 – 0.458 | faster |
| night b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @32t | 16 | 538 | 165 | 3.33 | 3.249 – 3.406 | slower |
