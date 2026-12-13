# Benchmarks: bite vs libcint

The tables in this section come from one night on the AKL007 cluster, 2026-12-01 20:12 to 2026-12-02 08:29,
binary built from 78931c4 of `codex/open-issues` plus the Linux port of `bite_bench` (b5788ee). The two
benzene (ab|P) rows come from a follow-up run with the sampling fix 934888f (see "Measurement caveats").
Full tables, including the SCF building blocks and the SIMD helpers: `docs/bench-2026-12-01-cluster.md`.

**ratio = first side / second side (bite / libcint unless the case names another reference); below 1 means
bite is faster.** n = number of runs (rounds of the whole suite); times are the median over the runs of the
per-run minimum; the ratio is the geometric mean over the runs with a 95 % t interval on the log ratios. An
interval that contains 1 is reported as "no difference".

## Reproduce
Windows, one run:

    tools\run_bench.ps1 -Label <name> [-BuildDir ..] [-Suite <list>] [-Pin <cpu>] [-Quick] [-Filter <text>]

The script builds `bite_bench` (it sets `BITE_BUILD_BENCH=ON` in the build directory's cache), runs it and
writes `bench/results/<name>.json`; `py -3.11 tools\compare_bench.py new.json old.json` compares two runs.

Linux or a Slurm node, repeated rounds until a deadline (pins the single-thread suites to the first CPU of the
job's allowed set):

    tools/overnight_bench.sh <path to bite_bench> <out dir> "<deadline, date syntax>" [suites]

Summarise either kind of run with `py -3 tools/overnight_summary.py <out dir> --md <file.md>` (needs scipy).

- Suites: `1e`, `2c`, `3c`, `4c`, `micro` (single shell block), `batch` (SIMD helpers vs their scalar
  versions); `--suite all` runs these. `mt` (thread scaling of the tensor drivers), `deriv`, `contracted` and
  `scf` run only when named.
- Pinning: the single-thread suites are pinned to one logical CPU. `mt`, `contracted`, `scf` and the driver
  cases of `deriv` release the pin and set the thread count with `num_threads` only.

## Method
- Same shell tuples, same order, both sides spherical. bite calls `bite::kernel::*` with one warm
  `Workspace`; libcint 6.1.3 calls the `*_sph` function with its optimizer (`CINTOpt`) and a preallocated
  cache. Nuclear: libcint gets all nuclei as atoms. Every case is checked once (sum, sum |x|, sum x^2 agree to
  1e-8; 1e-5 for micro classes with an i shell) before it is timed.
- Each side is repeated, interleaved, until >= 5 repetitions and >= 0.3 s. Cases whose pass would exceed 20 s
  time a subset of the leading shell pairs and extrapolate (`sampled`); no case in the tables is sampled.
- Micro cases cycle over 16 (3 for l >= 6) random shell sets (seed 20240607, exponents 0.08-60, centres in a
  4 bohr box); time is per shell tuple, K = primitives per shell.
- Multi-thread drivers (`bite/drivers.hpp`, default screening 1e-14) are compared with a PySCF-style libcint
  OpenMP loop (`schedule(dynamic)`, per-thread cache and block buffer, `CINTOpt`, same permutational symmetry,
  same output layout). Results are cross-checked element-wise before timing.
- `contracted`: `gamma` (`contract_3c_density`), `J(c)` (`contract_3c_coefficients`), full RI fit
  (`DensityFitter::fit`: metric, Cholesky, gamma, solve) and `build_jk` (J+K), default screening. **dense** =
  the tensor driver (`coulomb_3c_packed` / `coulomb_4c`) followed by an MKL contraction, buffer allocated
  outside the timing; **libcint** = OpenMP loop over `int3c2e_sph` / `int2e_sph` blocks contracted on the fly
  (J+K: unique quartets, same Schwarz and density screening). J+K decane is not run against dense (the (ab|cd)
  tensor would be 31 GB).
- `deriv`: libcint `ip` integrals with optimizer (libcint ip = -d/dA; bite negates inside the timed loop).
  The RI-J gradient row is compared with the energy `coulomb_3c` driver of libcint's loop.

## Machine
- Node AKL029: 2 x Xeon Platinum 8160 (Skylake-SP, 24 cores each, 2.1 GHz, 96 logical CPUs), Rocky Linux 9.7.
  Build: clang 22.1.8, RelWithDebInfo, `x86-64-v3` (AVX2; the CPU's AVX-512 is not used), static MKL, Intel
  OpenMP runtime.
- No exclusive node was free: the job had 48 of the 96 logical CPUs (`-c 48`), spread over both sockets and
  hyperthread siblings, while other users' jobs ran on the rest. Node load was 35-48 all night (about 36
  from 02:10 to 04:20, about 46 otherwise). Thread counts of 32 therefore share cores with foreign work.
- 19 rounds of `all`, 18 of `mt`, `contracted` and `deriv`, 16 of `scf` (one round of everything took
  about 45 min; the run stopped at its deadline, not on convergence).

## Single thread, per integral class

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

## Micro: one shell block
Time per shell tuple in microseconds; (xx|xx) are four-centre, (xx|x) three-centre classes.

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

## Thread scaling (suite `mt`)
Wall time of the public tensor drivers, ms. Output buffers are allocated and touched outside the timing.
Systems: benzene/def2-TZVP + jkfit (dense, 27.5 M integrals), decane/def2-SVP + jkfit (packed),
benzene/def2-SVP (ab|cd) dense, decane/jkfit (P|Q).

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

- 8-thread efficiency, t(1) / (8 t(8)): dense (ab|P) 84 % for bite and 94 % for the libcint loop; packed
  (ab|P) 88 % and 94 %; (ab|cd) 90 % and 93 %. At 32 threads the job's CPUs are shared with other jobs and
  efficiencies (44-60 %) say more about the node than about the code.
- (P|Q) decane/jkfit takes 2-30 ms; bite is ahead at one thread (0.975), on par at 8 and behind at 32 (1.20,
  2.2 ms vs 1.9 ms). The Windows numbers of 2026-11-26 were the other way round (1.18 at one thread, 0.21 at
  32).

## First derivatives (suite `deriv`)
Kernels over all pairs of a molecule (ms), micro classes per tuple (us; ip1/ip2 = derivative on the orbital /
auxiliary side; 3c `ip1` without a suffix goes through the single-use ShellView entry, which builds the pair
data per call), and drivers at 8 threads (ms).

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

## Second derivatives (`hessians.hpp`, indicative)

Each Hessian helper against the gradient helper of the same class on the same weights (full 3N x 3N output), and the
per-atom derivative matrices of `nuclear_deriv_atoms` / `ecp_deriv_atoms` against `nuclear_gradient` / `ecp_gradient`
(`ecp_hessian` and `ecp_deriv_atoms` live in `ecp.hpp`). None of these is an `ab.sh` run
(there is no old side); they place the cost in units of the gradient. A 5-point finite difference of a gradient needs
12 N gradients.

### One-electron Hessians against the gradients (AKL007, 2026-12-11)

`overlap_hessian` / `kinetic_hessian` (full 3N x 3N, random non-symmetric weights, spherical) against
`overlap_gradient` / `kinetic_gradient` on the same weights, minimum of 7 calls, Slurm node AKL050 (Xeon Platinum 8160,
16 cpus reserved, `OMP_PROC_BIND=close`), commit c55b3f1:

| Molecule | threads | overlap gradient / Hessian (ms) | ratio | kinetic gradient / Hessian (ms) | ratio |
|---|---|---|---|---|---|
| benzene/def2-TZVP (222) | 1 | 2.55 / 3.61 | 1.41 | 4.79 / 4.55 | 0.95 |
| benzene/def2-TZVP (222) | 8 | 0.35 / 0.55 | 1.56 | 0.75 / 0.69 | 0.93 |
| decane/def2-SVP (250) | 1 | 3.55 / 5.82 | 1.64 | 7.54 / 7.47 | 0.99 |
| decane/def2-SVP (250) | 8 | 0.47 / 0.85 | 1.82 | 0.98 / 1.04 | 1.06 |
| decane/def2-TZVP (442) | 1 | 10.6 / 17.3 | 1.63 | 19.6 / 19.9 | 1.01 |
| decane/def2-TZVP (442) | 8 | 1.32 / 2.34 | 1.76 | 2.72 / 2.90 | 1.07 |

One Gauss-Hermite pass per shell pair gives all six second-derivative components (pairs on one atom skipped); the
kinetic gradient builds its derivative from the l+-1 auxiliary shells and is not cheaper. The Hessian pass has no
compile-time specialisation for l <= 3 (the gradient's overlap pass has); at these ratios that is not worth a backlog row.

### Nuclear-attraction Hessian against the gradient (AKL007, 2026-12-11)

`nuclear_hessian` (full 3N x 3N, nuclei as charges, random non-symmetric density, spherical) against `nuclear_gradient`
on the same density, minimum of 7 calls, Slurm node AKL050 (Xeon Platinum 8160, 16 cpus reserved,
`OMP_PROC_BIND=close`), commit 6943b21:

| Molecule | threads | gradient (ms) | Hessian (ms) | ratio |
|---|---|---|---|---|
| benzene/def2-TZVP (222) | 1 | 31.9 | 58.7 | 1.84 |
| benzene/def2-TZVP (222) | 8 | 4.50 | 8.64 | 1.92 |
| decane/def2-SVP (250) | 1 | 65.1 | 155.4 | 2.39 |
| decane/def2-SVP (250) | 8 | 9.05 | 22.4 | 2.48 |
| decane/def2-TZVP (442) | 1 | 176.4 | 428.1 | 2.43 |
| decane/def2-TZVP (442) | 8 | 24.4 | 61.7 | 2.53 |

Per (primitive pair, charge) the Hessian evaluates R to order L + 2 (the gradient: L + 1) and contracts it into 15
numbers (d2/dA dC: 9, d2/dC2: 6) instead of 3, plus one d2/dA2 contraction per primitive pair over the summed R. The
contracted second-derivative bra is built per primitive pair from the cartesian 1-D tables (no compile-time
specialisation). At 2.5 x the gradient for 3N x 3N output this is inside the design estimate and has no backlog row.

### `coulomb_2c_hessian` against the gradient (AKL007, 2026-12-11)

decane (32 atoms) / def2-universal-jkfit (382 shells, 1146 functions), random c, c2, best of 5, one Slurm job on a
shared Xeon Platinum 8160 node (16 cpus = 8 cores with their hyperthreads), commit of S6-1: `coulomb_2c_hessian`
58.5 ms at 1 thread and 8.4 ms at 8 threads, against `coulomb_2c_gradient` 42.9 ms and 6.1 ms: the Hessian costs
1.36 and 1.39 gradients. A 5-point finite difference of the gradient needs 12 x 32 = 384 gradients (16 s at 1 thread).
Not an `ab.sh` run (no old side); `properties.test_hessian_coulomb_2c` "timing" case (`--no-skip`).

### `coulomb_3c_hessian` against the gradient (AKL007, 2026-12-11)

decane (32 atoms) def2-SVP (250 functions) / def2-universal-jkfit (1146 functions), random D and c, best of 2 (1
thread) / 3 (8 threads), one Slurm job on an exclusive Xeon Platinum 8160 node (AKL008, OMP_PROC_BIND=close), S6-4:
`coulomb_3c_hessian` 2132 ms at 1 thread and 304 ms at 8 threads, against `coulomb_3c_gradient` 1114 ms and 154 ms
(default screening) or 1273 ms and 176 ms (screening off): the Hessian costs 1.91 / 1.98 screened and 1.68 / 1.73
unscreened gradients (it screens nothing). A 5-point finite difference needs 12 x 32 = 384 gradients (428 s at 1
thread). Same job, `coulomb_2c_hessian` 1.34 / 1.36 gradients. `properties.test_hessian_coulomb_3c` "timing" case
(`--no-skip`).

### `coulomb_3c_hessian` screening (S6-8, AKL007, 2026-12-12)

`ab.sh` scf `--filter hess3c`, n = 10 paired rounds, exclusive Xeon Platinum 8160 node (AKL011); old = 3b5a79f with
the bench cases only (b46a1e1), new = c8c0205. Core-Hamiltonian density and its Coulomb-metric fit coefficients,
def2-SVP + def2-universal-jkfit, default screening (1e-14); minimum times, ratio = geometric mean over the rounds
with 95 % interval (`bench/20261212-004909-s68-hess3c`):

| case | threads | old (s) | new (s) | new / old | triples skipped |
|---|---|---|---|---|---|
| decane (32 atoms) | 1 | 2.115 | 1.729 | 0.820 [0.818, 0.822] | 19.8 % of 3.05 M |
| decane | 8 | 0.294 | 0.241 | 0.819 [0.812, 0.826] | 19.8 % |
| eicosane (62 atoms) | 1 | 13.97 | 7.72 | 0.557 [0.555, 0.559] | 49.5 % of 22.8 M |
| eicosane | 8 | 1.933 | 1.071 | 0.554 [0.551, 0.556] | 49.5 % |
| decane, `Screening::off()` | 1 | 2.103 | 2.114 | 1.003 [1.001, 1.006] | none |
| decane, `Screening::off()` | 8 | 0.295 | 0.295 | 1.010 [1.002, 1.017] | none |

With screening off both sides give the same result bits (FNV-1a hash of the Hessian printed by the case: one value in
all 40 runs); the 0.3 / 1 % are the screening branches and counter hooks the off path passes. Against the screened
`coulomb_3c_gradient` (skipped test case "measure:" of `properties.test_hessian_3c_screening`, one Slurm job on a
shared node, AKL008, best of 2 / 3): decane 1738 / 276 ms against 1023 / 142 ms = 1.70 / 1.95 gradients at 1 / 8
threads, eicosane 7735 / 1230 ms against 4503 / 620 ms = 1.72 / 1.99; with the random D and c of the S6-4 run
(decane) 14.2 % of the triples are skipped, 1860 / 297 ms = 1.69 / 1.94 gradients (before: 1.91 / 1.98). The
Hessian speeds up 6.3 times from 1 to 8 threads, the gradient 7.2 times (backlog row 28).

### `coulomb_4c_hessian` against the gradient (S6-15/16, AKL007, 2026-12-12)

RHF two-electron term (one term, Da = Db = core-Hamiltonian density, cj = 1/2, ck = -1/4), spherical, omega 0,
default screening (1e-14) on both sides; best of 2 (1 thread) / 3 (8 threads), one Slurm job on a shared node
(AKL008, `-c 8`); skipped test case "measure:" of `properties.test_hessian_coulomb_4c` (`--no-skip`):

| system | threads | `coulomb_4c_gradient` (ms) | `coulomb_4c_hessian` (ms) | gradients | screening off (ms) | quartets skipped |
|---|---|---|---|---|---|---|
| water def2-TZVP (43 functions, 19 shells) | 1 | 62.5 | 176.7 | 2.83 | 166.2 | 0 of 15 824 |
| water def2-TZVP | 8 | 10.7 | 44.5 | 4.15 | 44.5 | 0 |
| decane def2-SVP (250 functions, 126 shells) | 1 | 27 667 | 132 812 | 4.80 | 231 663 | 41.9 % of 32.0 M |
| decane def2-SVP | 8 | 6 650 | 32 302 | 4.86 | 54 683 | 41.9 % |

The design estimate was 45 contracted components per quartet against the gradient's 9, i.e. about 5 gradients. A
5-point finite difference needs 12 x natom gradients (36 for water, 384 for decane: 10.6 ks at 1 thread, against
133 s). Both drivers speed up only about 4.2 times from 1 to 8 threads on this shared node. Memory: the pair views of
the kept pairs (plain, d/dA, d2/dA2, d1, d2) take 23.6 MiB (water) and 451 MiB (decane) against 5.8 and 116 MiB for
the gradient's views (plain, d/dA, d/dB, d2/dAdB); peak resident memory of the job 0.99 GiB. Water def2-TZVP is
small enough that pair building and the cost pass weigh more at 8 threads (4.15 against 2.83 gradients).

### `coulomb_4c_hessian` with a memory cap (S6-15b, AKL008, 2026-12-12)

`ExecOptions::buffer_bytes` now caps the pair views (implementation.md part 2, section 5.6). Bench cases
`scf/hess4c <default|cap32MiB|cap4MiB> coulomb_4c_hessian <system> <n>t` (RHF term as above, default screening), one
process per case so that `ru_maxrss` is that configuration's peak resident memory; Slurm jobs on a shared node
(`-c 16`), decane once per job, water best of 3; 5bbcf91 = before the cap (it ignores `buffer_bytes`); ranges over
three jobs.

| system | threads | 5bbcf91 (s / peak RSS) | default (s / peak RSS) | 32 MiB (s / peak RSS) |
|---|---|---|---|---|
| decane def2-SVP (views 451 MiB) | 1 | 152.5 / 623 MiB | 150.8 to 154.2 / 625 to 639 MiB | 158.2 / 198 MiB |
| decane def2-SVP | 8 | 22.7 / 610 MiB | 22.4 to 22.7 / 613 to 618 MiB | 32.2 / 278 MiB |
| water def2-TZVP (views 24 MiB) | 1 | 0.217 / 206 MiB | 0.210 to 0.217 / 201 to 203 MiB | 0.208 / 199 MiB (resident); 4 MiB: 0.197 / 199 MiB |
| water def2-TZVP | 8 | 0.033 / 208 MiB | 0.033 to 0.036 / 203 to 206 MiB | 0.031 / 203 MiB (resident); 4 MiB: 0.084 / 204 MiB |

About 200 MiB of every process is the bench itself (water's views are 24 MiB). With 32 MiB, decane's peak drops by
about 430 MiB at 1 thread and 340 MiB at 8 threads (the rest at 8 threads: memory that the per-thread allocator
arenas keep after the groups' views are freed, and the thread workspaces). The time grows by 3 to 5 % at 1 thread
(the bra views are rebuilt once per phase) and 1.42 times at 8 threads (in addition fewer groups fit at once,
notably while the early chunks with many rows run, and every phase ends with a barrier). Water with 4 MiB (about one
ket tile) is not slower at 1 thread and 2.5 times slower at 8 threads (few groups per phase). Every configuration
gives the result hash of 5bbcf91 (decane aef4171c9d7ca4e9, water 29d34a4fe501af52) at 1 and 8 threads, default,
32 MiB and 4 MiB.
Default `buffer_bytes` against 5bbcf91 (`ab.sh`, n = 10 interleaved rounds, exclusive node AKL011, new/old with 95 %
interval): decane 1 thread 1.004 (0.996 .. 1.011), 8 threads 1.003 (0.998 .. 1.009), water 1 thread 1.017
(0.996 .. 1.038), 8 threads 1.004 (0.993 .. 1.014): no difference; identical result hashes in all 80 runs.

### Per-atom nuclear-attraction derivative matrices against the gradient (AKL007, 2026-12-11)

`nuclear_deriv_atoms` (nuclei as charges, spherical) against `nuclear_gradient` (random non-symmetric density),
decane/def2-SVP (32 atoms, 250 functions), minimum of 7 calls (3 for the per-atom loop), exclusive Slurm node AKL008
(Xeon Platinum 8160, `OMP_PROC_BIND=close`), skipped test case `timing: nuclear_deriv_atoms` at 19c012e:

| threads | gradient (ms) | all 32 atoms in one call (ms) | ratio | one atom per call, 32 calls (ms) |
|---|---|---|---|---|
| 1 | 51.6 | 102.7 | 1.99 | 642 |
| 8 | 7.13 | 16.9 | 2.37 | 123 |

The output is `3 natom nbf^2` doubles: 48 MB for all atoms of decane/def2-SVP, 1.5 MB per atom. Per (primitive pair,
charge) the work is that of the gradient (R of order L + 1); instead of contracting with the density, the summed R
of each listed atom goes through one product with the Hermite-to-AO table of the pair (`3 nherm(L) nrows` per atom
and primitive pair). At 8 threads part of the time is writing the 48 MB (an earlier run at 03adf34, which also
evaluated every charge for every pair, took 14.4 ms). A call for one atom visits every shell pair but evaluates only
the charges on that atom for pairs without a shell there, about 0.4 gradients per atom; batches of several atoms
amortise the pair setup. No backlog row.

### ECP Hessian and per-atom ECP derivative matrices against the gradient (AKL007, 2026-12-11)

`ecp_hessian` (full 3N x 3N) and `ecp_deriv_atoms` (all atoms in one call) against `ecp_gradient` (random
non-symmetric density, spherical), iodobenzene/def2-TZVP + ECP28MWB on I (12 atoms, 266 functions; the DUSK case of
`bench/scf_cases_ecp.hpp`), minimum of 5 calls (3 for `ecp_deriv_atoms`), exclusive Slurm node AKL008 (Xeon Platinum
8160, `OMP_PROC_BIND=close`), skipped test case `timing: ecp_hessian ...` of `test_ecp_hessian.cpp` at 960982d.
Neither new function screens; the ratios are against the gradient with default screening / screening off:

| threads | gradient (ms), default / off | `ecp_hessian` (ms) | ratio | `ecp_deriv_atoms` (ms) | ratio (off) |
|---|---|---|---|---|---|
| 1 | 3130 / 3273 | 6884 | 2.20 / 2.10 | 3168 | 0.97 |
| 8 | 446 / 471 | 1056 | 2.37 / 2.24 | 466 | 0.99 |

Per (shell pair, centre) with both functions off the ECP centre the Hessian kernel integrates nine primitive blocks
(degrees la + lb + 2 down to la + lb - 2) per radial integral against four in the gradient, on angular rules of one
degree more, with five projection degrees per shell instead of three; pairs with a function on the I centre need only
the other function's block (two calls). Memory: the accumulator's chunk buffers are 128 x 666 doubles (0.7 MB); the
peak RSS of the process rose by 24 MB (1 thread) and 164 MB (8 threads) over the gradient runs, mainly the per-thread
angular-table caches of the higher projection degrees (at most 64 MiB per thread, as for `ecp`); the `ecp_deriv_atoms`
output is 20 MB (`3 natom nbf^2` doubles) and its work that of one unscreened gradient. No backlog row.

## Density-contracted drivers (suite `contracted`)
Sizes: decane/def2-SVP nbf 250, naux 1146; benzene/def2-TZVP nbf 222, naux 558; benzene/def2-SVP nbf 114.
Times in ms.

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

- The three-index drivers (J-engine: density folded into the Hermite expansion of each pair) take 0.38-0.51 of
  the time of building the packed tensor and contracting it, and 0.15-0.24 of the libcint loop, without
  storing the tensor.
- The full RI fit is 0.53-0.78 of the dense route and 0.18-0.36 of libcint (metric and Cholesky are shared work).
- J+K (`build_jk`) is faster than the libcint loop at every thread count: 0.62-0.74 for benzene/def2-SVP,
  0.69-0.79 for decane/def2-SVP.

## Where bite is still slower than libcint
Every case whose interval lies above 1 (n = 18-19):
- Micro three-centre classes with K = 1: (dd|f) 1.43 (1.41-1.44; 3.4 us vs 2.4 us per tuple), (ff|g) 1.08
  (1.07-1.08). Since the K1 change (AKL007 2026-12-11, last section): (dd|f) 1.09, (ff|g) 0.95. The same classes in `deriv`: (dd|f) energy 1.27, ip1 1.67; (ff|g) energy 1.10, ip1 1.97.
  These go through the single-use ShellView entry; with a warm `Engine` the energy integrals are 0.73 and
  0.48, ip2 is 0.65-0.67, and the drivers, which reuse pair data, are below 1.
- (ff|g) K = 1 ip1 through a warm `DerivEngine` (all centres): 1.04 (1.03-1.06); (dd|f) is 0.92 the same way.
- (ff|g) K = 3 int3c2e ip1: 1.26 (1.25-1.26). On Windows (2026-11-26, one run) this was 0.97.
- (P|Q) decane/jkfit at 32 threads: 1.20 (1.12-1.29); see the thread-scaling notes.

No difference: `overlap` driver, benzene/def2-SVP at 8 threads, 0.97 (0.80-1.17); (P|Q) decane at 8 threads,
0.98 (0.96-1.01).

## Measurement caveats
- Shared node: the single-thread suites are pinned, but they share memory bandwidth and caches with foreign
  jobs. Their intervals are mostly within +-1 %; (ii|ii) K = 3 and (pp|d) K = 1 stay at +-2-4 %.
- The 8-thread one-electron drivers in `deriv` (overlap, kinetic, nuclear and their derivatives on
  benzene/def2-SVP) take 0.26-3.4 ms. Their intervals are +-13-36 % after 18 runs and shrink only slowly with more
  runs: thread start-up and the foreign load dominate. Only "bite faster" or "no difference" can be read from
  them, not the size of the gap. The same holds, less strongly, for `coulomb_2c` at 8 threads (+-8 %) and
  (P|Q) at 32 threads (+-7 %).
- Harness artefact, fixed in 934888f: the night binary sampled the two benzene (ab|P) cases per shell tuple,
  which made the (ab|P) driver recompute a whole auxiliary row for almost every tuple. They came out 4.7 and
  9.2 times slower than libcint (n = 19). The rows above come from the follow-up run with per-pair sampling, in
  which these cases are not sampled: 10 rounds of `--suite 3c --filter benzene`, 2026-12-02 08:45, on AKL046
  (same CPU model, same job shape, node load about 47). Ratios 0.42 (0.41-0.42) and 0.48 (0.47-0.48); Windows
  2026-11-26: 0.43 and 0.49.
- One check fails in every `scf` round: `b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched` differs by
  1.14e-12 against an absolute tolerance of 1e-12 (about 6e-13 relative). The run continues and the timings
  are kept; the failure is older than this run (also on f49f70d).
- The sections below are earlier runs, most of them on Windows (i9-13900, idle, pinned to a P-core); each
  names its machine. On the Xeon absolute times are 2-4 times longer. Single-thread ratios of the same case
  differ by less than 0.1 between the two machines; multi-thread ratios can differ much more ((P|Q) decane at
  32 threads: 0.21 on Windows, 1.20 here).

## Second machine, 2026-11-26 (commit eb8e903)

Full tables with n and 95 % intervals: `docs/bench-2026-11-26-second-machine.md` (generated by
`tools/overnight_summary.py` from `tools/overnight_bench.ps1`; raw files in the git-ignored
`bench/results/overnight-2026-11-26/`). Same CPU model as the first machine (i9-13900, 128 GB), Windows 11,
clang-cl 22.1.8, MKL 2026.2.1. Run 20:03–22:26 with no build or test running; background load from other programs
4–8 % of all cores throughout; 26 complete rounds of every suite (27 of `scf`), every job exit code 0. A time is the
minimum over the repetitions inside one benchmark run; a ratio is the geometric mean over the runs with its 95 %
interval (t distribution on log ratios). Median half-width of the interval: 0.3 % (`all`, `deriv`), 2–3.5 % (`mt`,
`contracted`, `scf`).

Against libcint (ratio = bite / libcint, below 1 = bite faster):

| Suite | Cases | Ratios | Not faster than libcint |
|---|---|---|---|
| `all` (single thread, pinned) | 49 | 0.12 – 1.42 | micro (dd\|f) K=1 1.42 [1.39, 1.46]; (ff\|g) K=1 1.035 [1.032, 1.039] |
| `mt` (drivers, 1 / 8 / 32 threads) | 15 | 0.20 – 1.11 | (P\|Q) decane/jkfit at 1 thread 1.11 [1.05, 1.17] |
| `contracted` | 39 | 0.16 – 0.88 | none |
| `deriv` | 57 | 0.13 – 1.99 | `int3c2e_ip1` K=1 (dd\|f) 1.76, (ff\|g) 1.99; `int3c2e` K=1 (dd\|f) 1.22, (ff\|g) 1.07; `int2c2e_ip1` benzene/jkfit 0.997 [0.991, 1.002]: no difference |

Single-thread classes: one-electron 0.13–0.88, (P\|Q) 0.89, (ab\|P) 0.42–0.61, three-centre overlap 0.64, (ab\|cd)
0.43–0.56. These reproduce the first machine's `speed-4` numbers (0.13–0.89, 0.83–0.87, 0.43–0.62, 0.62, 0.43–0.56)
within a few per cent; the cases that are slower than libcint are the same ones.

New functions (suite `scf`, same binary unless stated):

| Comparison | Ratio | 95 % interval | n |
|---|---|---|---|
| `ao_values` new / scalar reference, values | 0.25 – 0.26 | about ±0.01 | 27 |
| `ao_values`, with gradients | 0.39 – 0.40 | ±0.001 | 27 |
| `ao_values`, with second derivatives | 0.48 – 0.52 | ±0.004 | 27 |
| `StoredJK::contract` / `build_jk`, water cc-pVTZ, 1 / 8 threads | 0.12 / 0.20 | [0.107, 0.127] / [0.190, 0.217] | 27 |
| `StoredJK::contract` / `build_jk`, benzene def2-SVP, 1 / 8 threads | 0.16 / 0.14 | [0.152, 0.167] / [0.137, 0.145] | 27 |
| `la::invert_lower` (dtrtri) / forward substitution, n = 3000, 1 / 8 threads | 0.17 / 0.044 | [0.164, 0.178] / [0.043, 0.046] | 27 |
| `coulomb_4c_gradient` / dense derivative contraction, water cc-pVTZ, 1 / 8 threads | 0.60 / 0.53 | [0.565, 0.633] / [0.506, 0.548] | 27 |
| `b_tensor_packed` / bare `coulomb_3c_packed`, benzene def2-SVP + jkfit, 1 / 8 threads | 2.10 / 2.02 | [1.92, 2.31] / [1.94, 2.09] | 27 |
| `pnucp` / `nuclear`, benzene def2-SVP, 1 / 8 threads | 4.5 / 9.1 | [4.42, 4.64] / [8.6, 9.6] | 27 |
| `pnucp` / `nuclear`, benzene def2-TZVP, 1 / 8 threads | 4.8 / 12.6 | [4.40, 5.14] / [11.9, 13.3] | 27 |
| `build_jk` with `nonsymmetric_k` / without, symmetric density, 1 / 8 threads | 1.02 / 1.00 | [0.97, 1.06] / [0.96, 1.03]: no difference | 27 |
| `contract_point_potential` / dense route, 200 points, 1 thread | 0.98 | [0.91, 1.06]: no difference | 27 |

Paired A/B of two builds (base and new run alternately twice per round, 52 pairs):

| Change | new / base, 1 thread | 8 threads |
|---|---|---|
| Triangular product in `apply_inverse_root` (b6bbdf1 → eb8e903), case `b_tensor_packed` benzene def2-SVP + jkfit | 0.743 [0.737, 0.748] | 0.725 [0.711, 0.740] |
| `nonsymmetric_k` shortcut for symmetric input (1ba2e80 → eb8e903), case `build_jk nonsymmetric_k` benzene def2-SVP | 0.912 [0.909, 0.915] | 0.922 [0.897, 0.947] |

Absolute times of cases without a reference (minimum, median over the runs): `contract_point_potential` 20000
points benzene def2-SVP 3.16 s (1 thread), 0.57 s (8 threads); `coulomb_4c_gradient` J+K benzene def2-SVP 2.23 s,
0.38 s.

Not measured: ECP integrals (no benchmark case), `build_jk` beyond benzene and decane, thread counts other than
1, 8 and 32.

## Second machine, night of 2026-11-28 (speed wave; binary built at 0f12df1)

Full tables: `docs/bench-2026-11-28-second-machine.md`; raw files in the git-ignored
`bench/results/overnight-2026-11-28-scf/` and `-ab/`. Same machine and method as on 2026-11-26. 22:00–01:22: 6
rounds of the `scf` suite; 01:22–06:28: 84 rounds of suite `all`, the binary of eb8e903 and the new one
alternating (168 pairs). Every job exit code 0, background load 4–7 % of all cores. The Linux fixes committed
after 0f12df1 are not in the timed binary.

Old path against new path in the same binary (`drv::<name>_v0`, deleted after this run; ratio = new / old,
95 % interval in brackets, n = 6 rounds):

| Change | Case | 1 thread | 8 threads | Other thread counts |
|---|---|---|---|---|
| `build_jk`: screening test hoisted | water18 def2-SVP (432 functions) | 0.83 [0.81, 0.85] | 0.84 [0.84, 0.85] | 2–32: 0.83–0.84 |
| | eicosane def2-SVP (490) | 0.88 [0.84, 0.91] | 0.89 [0.87, 0.90] | 2–32: 0.87–0.88 |
| | decane def2-SVP (250) | 0.90 [0.88, 0.91] | 0.88 [0.86, 0.90] | 16: 0.86, 24: 0.86, 32: 0.84 [0.83, 0.85] |
| `pnucp` per shell pair, threaded | benzene def2-SVP | 0.91 [0.89, 0.92] | 0.42 [0.40, 0.44] | |
| | benzene def2-TZVP | 0.96 [0.84, 1.10]: no difference | 0.32 [0.29, 0.37] | |
| `ao_values` stores, values | benzene, decane, water18 def2-SVP | 0.86–0.87 (each ±0.02 or better) | | |
| `ao_values`, with gradients | same | 0.77–0.79 (±0.02) | | |
| `ao_values`, with second derivatives | same | 0.73–0.74 (±0.01) | | |
| `ecp`: angular cache | RbH def2-SVP + ECP (29 functions) | 0.74 [0.68, 0.81] | 0.67 [0.55, 0.81] | |
| | CH3I def2-SVP + ECP (55) | 0.74 [0.71, 0.76] | 0.78 [0.70, 0.87] | |
| `ecp_gradient` | RbH | 0.77 [0.73, 0.83] | 0.61 [0.55, 0.68] | |
| | CH3I | 0.78 [0.77, 0.79] | 0.81 [0.77, 0.85] | |
| `StoredJK::contract`, J only | water cc-pVTZ | 0.78 [0.77, 0.80] | 0.83 [0.79, 0.88] | |
| | benzene def2-SVP | 0.95 [0.86, 1.03]: no difference | 0.94 [0.88, 1.00]: no difference | |
| `StoredJK::contract`, K only | both | 0.98, 1.03: no difference | 0.99, 1.03: no difference | |
| `StoredJK::contract`, J + K | water cc-pVTZ | 0.88 [0.87, 0.89] | 0.91 [0.87, 0.94] | |
| | benzene def2-SVP | 0.98 [0.94, 1.03]: no difference | 0.96 [0.86, 1.08]: no difference | |
| `StoredJK::contract`, `nonsymmetric_k` with symmetric densities | water cc-pVTZ | 0.58 [0.55, 0.60] | 0.60 [0.59, 0.62] | |
| | benzene def2-SVP | 0.64 [0.57, 0.71] | 0.64 [0.61, 0.67] | |
| B tensor in batches, `b_tensor_packed` | benzene def2-SVP + jkfit | 1.06 [1.01, 1.12]: slower | 1.15 [1.06, 1.25]: slower | 16: 1.28 [1.18, 1.39]: slower |
| | decane def2-SVP + jkfit | 1.06 [1.05, 1.07]: slower | 0.83 [0.74, 0.92] | 16: 0.95 [0.90, 0.99] |
| B tensor in batches, `b_tensor_pairs` | benzene def2-SVP + jkfit | 1.08 [1.05, 1.10]: slower | 1.14 [1.06, 1.22]: slower | 16: 1.24 [1.18, 1.31]: slower |
| | decane def2-SVP + jkfit | 1.04 [1.02, 1.06]: slower | 0.80 [0.76, 0.83] | 16: 0.95 [0.91, 0.99] |
| `b_tensor_packed`, measured 2026-11-29 (see below) | eicosane def2-SVP + jkfit (490 functions) | 1.05 [1.03, 1.07]: slower | 1.00 [0.97, 1.04]: no difference | 16: 1.01 [1.00, 1.02]: no difference |
| `b_tensor_pairs`, measured 2026-11-29 | eicosane def2-SVP + jkfit | 1.05 [1.05, 1.06]: slower | 1.02 [1.00, 1.05]: slower | 16: 0.98 [0.96, 1.01]: no difference |

The eicosane rows were measured on 2026-11-29, 06:34–06:48, in a separate sitting of 6 rounds (binary of commit
43907d0, load 4–5 %, raw files `bench/results/btensor-eicosane-2026-11-29/`), because benzene and decane
disagreed. Reading: the batched B tensor is 4–8 % slower at 1 thread for all three molecules, faster only for
decane at 8 threads, and no different for the largest molecule at 8 and 16 threads. Consequence: `b_tensor_packed`
and `b_tensor_pairs(orb, pairs, out)` use the two-pass path again; the batched path remains for the Q-range
overload and `half_transform_pairs` (removed on 2026-11-29). On eicosane the B tensor costs 11.7–13.2 times the bare three-index
integrals for the packed form and 6.9–7.4 times for the pair list (2.1–2.8 on benzene): for large molecules the
transformation with the inverse root is the whole cost.

Other comparisons of that run (n = 6):

- ECP screening on against off (new path): no difference in 7 of 8 cases (0.83–1.02, every interval contains 1);
  CH3I `ecp` at 8 threads 0.91 [0.84, 0.99]. Molecules of two to five atoms have nothing to screen.
- `StoredJK::contract` with `nonsymmetric_k` on against off, symmetric densities: 0.99–1.01, no difference.
- `pnucp` / `nuclear` (each case is in the suite twice): 3.8–4.0 and 3.9–5.2 at 1 thread (the 5.2 is def2-TZVP
  with the interval [4.4, 6.3]; was 4.5–4.8), 3.6–4.5 at 8 threads (was 9–12.6).
- `b_tensor_packed` / bare `coulomb_3c_packed`: benzene 2.1–2.2 (1 and 8 threads), 2.8 at 16; decane 4.1 / 3.4 / 3.8.
- `build_jk` wall time, new path, median of minima, 1 / 8 / 16 / 32 threads: water18 23.7 / 5.41 / 3.72 / 2.76 s,
  eicosane 27.0 / 6.21 / 4.36 / 3.23 s, decane 5.43 / 1.23 / 0.87 / 0.66 s. The speed-up from 1 to 8 threads is
  4.3–4.4, from 1 to 32 threads 8.2–8.6; the old path scales nearly the same (new / old is constant over the
  thread counts for water18 and eicosane; for decane it goes from 0.90 at 1 thread to 0.84 at 32).
- `ao_values` called from N threads at once (water18 def2-SVP, gradients, 1728 blocks of 256 points; medians of
  the 6 rounds; "sum" = time inside the calls summed over the threads; wall time and time per element are from
  round 1):

  | Threads | Reused output buffer: sum (s) | wall (s) | ns per point and function | New `std::vector` per block: sum (s) | wall (s) |
  |---|---|---|---|---|---|
  | 1 | 0.64 | 0.65 | 6.4 | 1.13 | 1.23 |
  | 4 | 0.83 | 0.20 | 8.0 | 1.44 | 0.40 |
  | 8 | 1.03 | 0.14 | 10.6 | 2.06 | 0.27 |
  | 16 | 1.80 | 0.11 | 17.5 | 3.41 | 0.23 |
  | 24 | 2.38 | 0.10 | 23.8 | 4.53 | 0.22 |

  The summed time grows 3.7 times from 1 to 24 threads with a reused buffer too, and the thread CPU time equals
  the time inside the calls, so the threads are computing, not waiting. A fresh output vector per block costs
  1.7–2.0 times more at every thread count. Wall time still falls up to 24 threads (6.3 times faster than 1
  thread with a reused buffer).

Binary of eb8e903 against the new binary, suite `all` (49 single-thread cases, 168 pairs each): every ratio new /
base is between 0.979 and 1.037. 19 cases show no difference, 15 are faster (0.979–0.999) and 15 slower
(1.001–1.028; largest: dipole 1.028 [1.027, 1.029], (ab\|P) benzene def2-SVP 1.025 [1.024, 1.027]). The wave
changed none of these kernels on purpose; where the differences of up to 3 % come from was not investigated.

The same comparison for the tree after the clean-up of 2026-11-29 (old paths deleted, Linux fixes and the memory
check in `Engine` included; 07:36–08:08, 9 rounds = 18 pairs, load 4–5 %, raw files
`bench/results/ab-final-2026-11-29/`): every ratio is between 0.976 and 1.023; 36 of 49 cases show no
difference, 5 are faster (largest: (ab\|P) benzene def2-SVP 0.976 [0.974, 0.979]), 8 slower (largest: dipole and
second moment 1.023 [1.021, 1.025]). The micro cases, which go through `Engine` block by block, are within 0.4 %.
The `scf` suite was not repeated on this tree (quick run only: 105 cases, 0 failed).

## Windows machine, night of 2026-11-29 (quiet run of the speed wave of 2026-11-29)

Full tables: `docs/bench-2026-11-29-night.md` (generated by `py -3.12 tools\overnight_summary.py
bench\results\overnight-2026-11-29 --md <file>`; 460 lines, every case with n, medians, ratio, interval and
verdict, plus the driver log); raw files in the git-ignored `bench/results/overnight-2026-11-29/`. Same i9-13900 as
before. Tests and benchmarks ran between 22:00 and 06:30 with the machine otherwise idle: load 4 to 9 % of all
cores per the driver log (7.7 % before the start, 3.7 to 9.1 % after each job). 63 jobs, exit code 0 in all of
them: 15 rounds of `scf`, 17 of `deriv`, 16 of `ab` (32 pairs), 15 of `ab2` (30 pairs). `scf` and `ab2` were
skipped in rounds 16 and 17, `ab` in round 17 (not enough time left in the window).

How to read the tables. Ratio = first side / second side, geometric mean over the rounds, 95 % interval in
brackets. A ratio whose interval contains 1 is "no difference", not a trend. Names of the sides: "old" =
`drv::<name>_v0` (code before 2026-11-29), "v1" = code after the first wave of 2026-11-29, first side = today's code
in the same binary. Groups `ab` and `ab2` compare two binaries, today's tree (new) against the binary of commit
808ff6a (base), alternating inside each round; ratio = new / base. The timed binary is `build\t-bench-night`.

### 1. B tensor (`b_tensor_packed`, `b_tensor_pairs`), n = 15, def2-SVP + jkfit

Today's code (zero-row skip plus tiled triangular product) against old, and against v1 (zero-row skip, before the
tile). Cell = ratio [95 % interval].

`b_tensor_packed`:

| Molecule | Side | 1 thread | 8 threads | 16 threads | 32 threads |
|---|---|---|---|---|---|
| benzene | old | 0.991 [0.966, 1.017]: no difference | 1.002 [0.951, 1.055]: no difference | 1.080 [1.044, 1.117]: SLOWER | not run |
| | v1 | 1.006 [0.980, 1.032]: no difference | 0.970 [0.920, 1.022]: no difference | 1.007 [0.955, 1.063]: no difference | not run |
| decane | old | 0.832 [0.822, 0.841] | 0.696 [0.672, 0.720] | 0.783 [0.758, 0.809] | not run |
| | v1 | 0.972 [0.963, 0.981] | 0.776 [0.748, 0.804] | 0.877 [0.853, 0.901] | not run |
| eicosane | old | 0.469 [0.468, 0.471] | 0.505 [0.498, 0.513] | 0.520 [0.515, 0.526] | 0.413 [0.410, 0.416] |
| | v1 | 0.867 [0.864, 0.870] | 0.924 [0.908, 0.939] | 0.931 [0.921, 0.940] | not run |
| sucrose | old | 0.733 [0.732, 0.735] | 0.787 [0.779, 0.796] | 0.780 [0.769, 0.791] | 0.684 [0.678, 0.691] |

`b_tensor_pairs` (significant-pairs list):

| Molecule | Side | 1 thread | 8 threads | 16 threads | 32 threads |
|---|---|---|---|---|---|
| benzene | old | 0.975 [0.953, 0.997] | 0.923 [0.871, 0.978] | 0.950 [0.914, 0.987] | not run |
| | v1 | 0.957 [0.933, 0.981] | 0.880 [0.837, 0.924] | 0.924 [0.882, 0.968] | not run |
| decane | old | 0.973 [0.963, 0.983] | 0.787 [0.733, 0.844] | 0.906 [0.871, 0.943] | not run |
| | v1 | 0.972 [0.962, 0.983] | 0.796 [0.751, 0.843] | 0.891 [0.852, 0.932] | not run |
| eicosane | old | 0.863 [0.858, 0.868] | 0.909 [0.897, 0.922] | 0.910 [0.896, 0.924] | not run |
| | v1 | 0.862 [0.857, 0.867] | 0.913 [0.900, 0.926] | 0.922 [0.906, 0.938] | not run |
| sucrose | old | 0.855 [0.851, 0.858] | 0.914 [0.901, 0.928] | 0.909 [0.898, 0.919] | 0.791 [0.782, 0.800] |

- New against v1 (the tiled product): faster or no difference in every case. Packed benzene is no difference at 1,
  8 and 16 threads; every other case is faster. Decane pairs at 8 threads: 0.796 [0.751, 0.843], n = 15. The
  indicative run of 2026-11-29 (busy machine, N = 3) had 1.18 there; the quiet run does not confirm it.
- New against old, decane, eicosane and sucrose: faster in every case, at 1 to 16 threads, and at 32 threads where
  it was run (eicosane and sucrose packed, sucrose pairs). Range packed 0.413 to 0.832, pairs 0.787 to 0.973.
- Benzene pairs: slightly faster than old (0.923 to 0.975; the upper end of the interval at 1 thread is 0.997).
- Benzene packed against old: no difference at 1 and 8 threads, SLOWER at 16 threads: 1.080 [1.044, 1.117],
  n = 15; medians 9.34 ms against 8.68 ms. This is the only case of the night where today's code is slower than the
  old code. Against v1 the same case is no difference (1.007 [0.955, 1.063]). Cause not investigated. The case is
  open (`docs/optimization-backlog.md`, "Open" table, row 16).
- B tensor against the bare three-index integrals (`coulomb_3c_packed` / `coulomb_3c_pairs`; ratio B / bare, first
  slower by construction; n = 15):

| Molecule | Packed 1 thread | Packed 8 | Packed 16 | Pairs 1 thread | Pairs 8 | Pairs 16 |
|---|---|---|---|---|---|---|
| benzene | 2.077 [2.003, 2.154] | 1.885 [1.797, 1.977] | 2.080 [1.998, 2.166] | 2.072 [1.985, 2.163] | 1.957 [1.802, 2.126] | 1.905 [1.789, 2.028] |
| decane | 3.380 [3.333, 3.429] | 2.782 [2.676, 2.892] | 3.111 [3.022, 3.203] | 3.401 [3.358, 3.444] | 2.814 [2.632, 3.010] | 3.159 [3.027, 3.297] |
| eicosane | 5.927 [5.880, 5.975] | 5.933 [5.791, 6.078] | 5.956 [5.811, 6.105] | 5.997 [5.934, 6.062] | 6.317 [6.132, 6.507] | 6.395 [6.285, 6.508] |
| sucrose | 5.602 [5.574, 5.630] | 5.845 [5.691, 6.004] | 6.083 [5.999, 6.168] | 5.626 [5.577, 5.675] | 6.112 [5.990, 6.235] | 6.200 [6.108, 6.293] |

  At 32 threads: eicosane packed 7.442 [7.331, 7.556], sucrose packed 5.891 [5.822, 5.960], sucrose pairs 5.974
  [5.874, 6.075]. Eicosane packed was 11.7 to 13.2 times the bare integrals before the zero-row skip (section
  of 2026-11-28).

### 2. `pnucp`, `point_potential`, `StoredJK::contract`, `ao_values`

`pnucp`, fused kernel against old (n = 15, benzene): def2-SVP 0.588 [0.584, 0.593] at 1 thread and 0.546 [0.537,
0.555] at 8 threads; def2-TZVP 0.626 [0.563, 0.696] and 0.548 [0.528, 0.568]. Against `nuclear` (n = 15): 2.280
[2.250, 2.311] and 2.117 [2.086, 2.148] (def2-SVP, 1 and 8 threads), 2.668 [2.395, 2.971] and 2.393 [2.316, 2.471]
(def2-TZVP). Before the fused kernel it was 3.6 to 5.2 times.

`point_potential` and `contract_point_potential` (n = 15):

| Case | New / old, 1 thread | New / old, 8 threads | New / v1, 1 thread | New / v1, 8 threads |
|---|---|---|---|---|
| `contract_point_potential` benzene def2-SVP, 4000 points | 0.255 [0.252, 0.259] | 0.236 [0.216, 0.258] | 0.560 [0.539, 0.583] | 0.464 [0.425, 0.506] |
| `contract_point_potential` decane def2-SVP, 4000 points | 0.280 [0.273, 0.286] | 0.225 [0.214, 0.237] | 0.577 [0.552, 0.602] | 0.461 [0.437, 0.486] |
| `point_potential` (dense) benzene def2-SVP, 100 points | 0.385 [0.374, 0.397] | 0.371 [0.326, 0.421] | 0.669 [0.638, 0.700] | 0.650 [0.599, 0.706] |

`StoredJK::contract`, today against old (n = 15; screening tables):

| Case | 1 thread | 8 threads |
|---|---|---|
| K only, water cc-pVTZ | 0.856 [0.853, 0.860] | 0.900 [0.866, 0.936] |
| J + K, water cc-pVTZ | 0.892 [0.887, 0.898] | 0.935 [0.905, 0.965] |
| K only, benzene def2-SVP | 0.793 [0.760, 0.827] | 0.795 [0.772, 0.819] |
| J + K, benzene def2-SVP | 0.841 [0.806, 0.878] | 0.835 [0.806, 0.866] |

`StoredJK::contract` with `nonsymmetric_k` on against off, symmetric densities (n = 15): water cc-pVTZ 0.995 [0.988,
1.001] and 1.011 [0.992, 1.030] (1 and 8 threads), no difference; benzene def2-SVP 1.037 [1.004, 1.071] at 1 thread
and 0.982 [0.947, 1.017] at 8 threads. The 1.037 is not a change of this weekend (the flag takes the default path
for symmetric densities since 2026-11-28); its interval ends at 1.004 and it is one case of four. Not
investigated.

`ao_values`, hard-coded cart->sph against old, same binary (n = 15, benzene def2-SVP, 1 thread): value 0.892
[0.842, 0.944], gradients 0.831 [0.807, 0.855], second derivatives 0.787 [0.773, 0.801].

`ao_values`, all of today's changes against the binary of 808ff6a (group `ab`, n = 32 pairs). Cell = new / base
[95 % interval]:

| Case | Values (d0) | Gradients (d1) | Second derivatives (d2) |
|---|---|---|---|
| benzene def2-SVP, all points | 0.971 [0.940, 1.002]: no difference | 0.822 [0.809, 0.837] | 0.762 [0.751, 0.772] |
| benzene def2-SVP, shell list | 0.935 [0.899, 0.974] | 0.795 [0.778, 0.812] | 0.757 [0.747, 0.767] |
| benzene def2-TZVP, all points | 0.890 [0.881, 0.898] | 0.769 [0.754, 0.785] | 0.740 [0.732, 0.748] |
| benzene def2-TZVP, shell list | 0.888 [0.855, 0.922] | 0.748 [0.731, 0.764] | 0.761 [0.756, 0.766] |
| decane def2-SVP, all points | 0.902 [0.896, 0.908] | 0.816 [0.803, 0.829] | 0.764 [0.756, 0.772] |
| decane def2-SVP, shell list | 0.916 [0.881, 0.953] | 0.796 [0.778, 0.815] | 0.775 [0.768, 0.783] |

Called from N threads at once (water18 def2-SVP, gradients, n = 32 pairs):

| Output | 1 thread | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|
| reused buffer | 0.818 [0.799, 0.838] | 0.881 [0.844, 0.920] | 0.870 [0.835, 0.907] | 0.826 [0.805, 0.847] | 0.868 [0.845, 0.892] |
| fresh `std::vector` per block | 0.914 [0.899, 0.928] | 0.920 [0.905, 0.934] | 0.956 [0.935, 0.976] | 0.961 [0.948, 0.975] | 0.995 [0.980, 1.010]: no difference |

Of the 28 `ao_values` cases of group `ab`, 26 are faster (0.740 to 0.961) and 2 show no difference (benzene def2-SVP
values, all points, 0.971; fresh vector at 24 threads, 0.995). None is slower. This includes the lease per call
added on 2026-11-29 (F1 in the backlog): no case got slower.

### 3. `coulomb_4c_gradient` (J + K, `deriv` suite n = 17, `scf` suite n = 15)

| Case | New / old, 1 thread | New / old, 8 threads | New / libcint loop, 1 thread | New / libcint loop, 8 threads |
|---|---|---|---|---|
| water cc-pVTZ | 0.610 [0.603, 0.617] | 0.610 [0.583, 0.638] | 0.169 [0.165, 0.174] | 0.145 [0.139, 0.152] |
| benzene def2-SVP | 0.895 [0.890, 0.899] | 0.892 [0.874, 0.911] | 0.258 [0.254, 0.261] | 0.214 [0.206, 0.222] |

Against the dense derivative contraction (`scf` suite, water cc-pVTZ, n = 15): 0.365 [0.357, 0.373] at 1 thread,
0.325 [0.314, 0.335] at 8 threads. Absolute times, benzene def2-SVP: 1.65 s (1 thread) and 0.31 s (8 threads).

### 4. ECP screening against no screening (n = 15)

| Case | `ecp`, 1 thread | `ecp`, 8 threads | `ecp_gradient`, 1 thread | `ecp_gradient`, 8 threads |
|---|---|---|---|---|
| 12 CH3I def2-SVP + ECP (660 functions) | 0.869 [0.863, 0.876] | 0.868 [0.860, 0.877] | 0.888 [0.881, 0.896] | 0.892 [0.888, 0.895] |
| CH3I (55 functions) | 1.012 [0.991, 1.034]: no difference | 0.885 [0.811, 0.965] | 1.005 [0.995, 1.014]: no difference | 0.942 [0.903, 0.982] |
| RbH (29 functions) | 1.020 [0.971, 1.072]: no difference | 0.984 [0.922, 1.050]: no difference | 1.021 [0.993, 1.049]: no difference | 0.963 [0.862, 1.076]: no difference |

On the large molecule screening saves 11 to 13 % at 1 and 8 threads. The small molecules have little to screen.

### 5. Whole library against 808ff6a (group `ab2`, suite `all`)

49 single-thread cases, n = 30 pairs each. No case is slower. 8 cases are faster (ratios 0.984 to 0.992, each
interval below 1, for example kinetic 0.991 [0.987, 0.996] and second moment 0.984 [0.978, 0.990]); 41 show no
difference (ratios 0.997 to 1.027; the largest, micro (ss\|s) K=1, is 1.027 [0.986, 1.069]). Every case with its
interval: `docs/bench-2026-11-29-night.md`, group `ab2`. Compare the earlier whole-library runs above: 0.976 to
1.023 after the clean-up of 2026-11-29.

### Not a change of this weekend, same run

`deriv` suite, today's code against libcint (n = 17): the four cases that were slower before are unchanged:
(dd\|f) K=1 `int3c2e` 1.206 [1.199, 1.213] and `int3c2e_ip1` 1.746 [1.737, 1.754]; (ff\|g) K=1 `int3c2e` 1.065
[1.060, 1.069] and `int3c2e_ip1` 1.983 [1.978, 1.988] (backlog K1, K2). In every other
single-block and per-molecule case of the suite the ratio is below 1.

## Cluster node, end to end through DUSK, 2026-11-29 (BITE 808ff6a against 38a2474)

Run by the DUSK session at Lukas's request; this is its table, checked here against its raw result file. One
exclusive node (AKL043, Xeon, 2 x 24 cores), Slurm job 1950057, 39 minutes, one sitting. A = DUSK b8082ab
linked against BITE 808ff6a, B = the same DUSK against BITE 38a2474 (the speed wave of 2026-11-29); both BITE
builds clang 22 + static MKL + Intel OpenMP with identical cache settings. def2-SVP, def2-universal-jkfit,
23 threads on one socket (`OMP_PLACES=cores`, `OMP_PROC_BIND=close`), one SCF per process, A and B alternating
within each round. SCF wall time, mean with the half-width of the 95 % t-interval over n runs. DUSK's tests pass
14/14 against both. Raw data: DUSK repository, `bench/results/2026-11-29_cluster_bite_ab/` and
`docs/performance-cluster.md` section 5; on the cluster
`/work/akkleemiss/lukas/agent-work/dusk/2026-11-29_bite-ab/result-1950057.txt`.

| Case (mode) | n | A | B | B - A in % of A | Iterations A / B | max abs(E_B - E_A) in Eh |
|---|---|---|---|---|---|---|
| alanine HF (RI-JK in core) | 6 | 0.22 +- 0.00 s | 0.21 +- 0.00 s | -3.3 +- 1.8 | 11 / 11 | 9.7e-13 |
| alanine PBE (RI-JK in core) | 6 | 0.53 +- 0.00 s | 0.53 +- 0.00 s | no difference (-0.3 +- 1.2) | 16 / 16 | 3.6e-12 |
| alanine B3LYP (RI-JK in core) | 6 | 0.64 +- 0.00 s | 0.63 +- 0.00 s | -1.5 +- 0.9 | 14 / 14 | 2.5e-12 |
| sucrose HF (RI-JK in core) | 6 | 5.99 +- 0.02 s | 5.85 +- 0.03 s | -2.3 +- 0.5 | 10 / 10 | 1.1e-10 |
| sucrose PBE (RI-JK in core) | 6 | 7.42 +- 0.02 s | 7.14 +- 0.02 s | -3.8 +- 0.3 | 12 / 12 | 2.3e-11 |
| sucrose B3LYP (RI-JK in core) | 6 | 11.69 +- 0.04 s | 11.33 +- 0.03 s | -3.1 +- 0.1 | 11 / 11 | 8.2e-11 |
| sucrose HF (direct RI-K, `memory_mb` 1000) | 6 | 25.93 +- 0.13 s | 22.82 +- 0.07 s | -12.0 +- 0.6 | 10 / 10 | 5.5e-11 |
| sucrose HF (stored integrals) | 6 | 11.35 +- 0.05 s | 10.82 +- 0.00 s | -4.7 +- 0.4 | 10 / 10 | 0 |
| gly15 HF (RI-JK in core) | 4 | 97.48 +- 0.46 s | 93.70 +- 0.25 s | -3.9 +- 0.6 | 12 / 12 | 1.7e-10 |
| gly15 PBE (RI-JK in core) | 4 | 23.91 +- 0.08 s | 20.14 +- 0.03 s | -15.8 +- 0.4 | 14 / 14 | 1.1e-10 |

Where the time went, from DUSK's timing sections (means in s, no interval computed for the sections):

| BITE call | Section and case | A | B | B / A |
|---|---|---|---|---|
| `b_tensor_pairs` | `t_ri_btensor`, gly15 | 11.35 | 7.56 | 0.67 |
| `b_tensor_pairs` | `t_ri_btensor`, sucrose | 1.07 | 0.92 | 0.86 |
| `b_tensor_pairs` per batch | `t_ri_btensor_direct`, sucrose | 15.19 | 11.77 | 0.77 |
| `StoredJK::contract` | `t_jk_build`, sucrose HF | 6.84 | 6.27 | 0.92 |
| `ao_values` (inside the XC blocks) | `t_xc_blocks`, sucrose PBE / B3LYP | 4.99 / 4.73 | 4.85 / 4.55 | 0.97 / 0.96 |

- No BITE section is slower in B. The whole gain of gly15 is the B tensor (3.8 s of 3.8 s).
- The run does not separate the two B-tensor changes (zero-row skip, tiled product); that is the night run on
  the Windows machine. `pnucp`, `point_potential` and `coulomb_4c_gradient` are not called by DUSK.
- NOT EXPLAINED: DUSK's own `dgemm` after `b_tensor_pairs` in the direct RI-K path takes 2.06 s in A and 2.31 s
  in B (same DUSK code). BITE restores the MKL thread count after its calls (`src/drivers/linalg.cpp`); nothing
  else was looked at. Net the path is 3.1 s faster.
- `ao_shell_radii(basis, 1e-12, 1)` instead of `deriv = 0` (third arm, patched DUSK, n = 6): SCF 2.0 to 4.8 %
  SLOWER (sucrose PBE 7.14 -> 7.48 s), energy moves by 4.4e-11 Eh or less. The larger radii are a bound for the
  gradients, not a speed-up; DUSK keeps its call. A looser threshold with `deriv = 1` was not tried. One DUSK
  test of that arm failed on a file missing from the patched copy (`test_interface.cpp:171`), not on a number.
- One node, one sitting; other molecules, basis sets and thread counts were not run.

## Issue follow-up on Ryzen 5 3600, Windows, clang-cl 22.1.3

No confidence intervals were computed for the ratios in this section and the Linux follow-up below; only
the sample counts are given. Ratios within a few percent of 1 (for example 1.01, 0.98, 0.99–1.00) are
treated as no difference. One desktop host, one sitting per comparison.

### Three-centre overlap and ECP

For one primitive p,p bra pair and 64 p-shell kets, the strided overlap batch took 0.33 times the
median of individual shell calls in the same binary. The results were bit-identical.

For two off-centre Cartesian shells and the def2-SVP iodine ECP, the vectorized angular sums took
1.06, 1.02, 0.92 and 0.70 times the old median for angular momenta 0, 1, 2 and 4, respectively
(nine alternating samples per case). The resulting shell blocks were bit-identical.

The fused ECP gradient integrates the two shifted shells for each differentiated centre on a
shared radial interval and checks convergence for each degree. On def2-SVP/def2 ECP, fused over
separate-quadrature median ratios were 0.91 / 0.89 for RbH and 0.92 / 0.96 for CH3I at 1 / 4 threads
(nine alternating samples). The maximum difference relative to the largest gradient component
was 8.5e-15 across those cases.

### StoredJK density screening

For benzene/def2-SVP K-only builds at one thread, the density-bounded ket prefix took 1.01, 0.98 and
0.65 times the old median with density scales of 1, 1e-10 and 1e-13 (nine alternating samples per
case, same binary and OpenMP build flags). The Fock matrices were bit-identical.

Grouping adjacent ket blocks of identical shape allows unrolling the short exchange sum.
On water/cc-pVTZ the new path took 0.81–0.82 times the previous K-only median and 0.85–0.87
times the previous J+K median. On benzene/def2-SVP the ratios were 0.75–0.77 and 0.78–0.81.
The eight comparisons per molecule used 1 and 4 threads, density scales of 1 and 1e-10,
and nine alternating samples. Fock matrices were bit-identical.

### High-angular-momentum three-centre derivatives

In the `deriv` suite, cold single-centre `int3c2e_ip1` calls for the (dd|f) and (ff|g) K=1 probes took
1.73 and 2.15 times the median of libcint, respectively. Using a prebuilt bra pair with the same
derivative mask gave ratios of 0.57 and 0.54. The warmed public `DerivEngine` gave ratios of 0.94 and
0.87 while computing all three centres. All comparisons checked the first centre against libcint.
The benchmark now labels the cached results separately. Different consecutive bra pairs still
miss the engine's one-entry cache.

The corresponding warmed energy `Engine` took 0.67 and 0.46 times libcint for (dd|f) and (ff|g).
In a same-binary comparison with the previous engine, comparing the cached shell fields directly
took 0.88, 0.95 and 0.99 times the previous median for (pp|d), (dd|f) and (ff|g), with bit-identical
energies. Alternating between two bra pairs took 0.99–1.00 times the previous median.

### Two-centre Coulomb driver setup

Decane/def2-universal-jkfit with one thread and default screening took 19.04 ms per full matrix
(median of 31 samples). Timing the corresponding setup stages separately gave 0.053 ms for the
382 one-centre records, 0.100 ms for their Schwarz factors and 0.158 ms for task planning.
Together these stages account for about 1.6% of the total in this build.

### Point-potential block screening

A trial bounding-box rejection before per-point screening produced bit-identical contracted matrices
for 4096 decane/def2-SVP points, with erfc at omega = −0.5. At thresholds 1e-14 and 1e-9, the trial
took 1.00 and 0.99 times the previous median with points interleaved by atom, and 1.00 and 0.99 with
points grouped into single-atom blocks. The medians used nine alternating runs per case.
This trial did not produce a material speedup and was dropped.

The erfc Boys batch for points now uses one shared range-separation window per primitive pair.
It saves two lane arrays and uses the same Boys arithmetic. In a one-thread, same-binary run on
1,024 decane/def2-SVP points at omega = −0.5, the median of seven paired time ratios ranged from
0.974 to 0.993 across the four point ordering and threshold combinations above. The contracted
outputs were bit-identical in each case.

### Density-contracted point Hessian

For water/cc-pVTZ at 257 points, with erfc at omega = −0.5 and MKL, contracting in the Hermite basis
took 0.28 and 0.22 times the median of forming and contracting the dense Hessian at 1 and 4 threads
(nine alternating samples). The two results agreed to 9.2e-16 absolute. The dense intermediate held
41.5 MB of values. The contracted output held 12.3 kB, in addition to the per-pair workspace.

### Packed B-tensor thread counts with MKL

Benzene/def2-SVP plus def2-universal-jkfit, using oneAPI MKL 2025.3 and Intel OpenMP.
Each row uses the same prebuilt inverse root for all paths and 15 same-binary measurements with
rotating call order. Timings are medians, and the ratios are medians of the paired times.

| Threads | Packed (ms) | Bare integrals (ms) | Packed / v0 | Packed / v1 |
|---:|---:|---:|---:|---:|
| 1 | 121.86 | 49.65 | 1.045 | 1.044 |
| 2 | 108.69 | 40.96 | 1.042 | 1.042 |
| 4 | 55.19 | 21.08 | 1.043 | 1.043 |
| 8 | 27.43 | 10.69 | 0.989 | 1.033 |
| 12 | 21.48 | 7.94 | 1.066 | 1.060 |
| 16 | 22.22 | 8.49 | 1.070 | 1.044 |
| 24 | 21.99 | 8.57 | 1.047 | 1.041 |
| 32 | 22.36 | 9.05 | 1.062 | 1.049 |

The 16-thread regression is visible on this host. It has 12 logical CPUs, so thread counts above 12
oversubscribe it. The largest relative element error versus the two older paths was 1.2e-12 of the
maximum tensor magnitude. In a separate comparison between fitters, every multi-threaded inverse root
differed in the last bits from the one-thread root. The choice of inverse-root thread count affects all
three packed paths.

In the triangular product alone, MKL column tiles of 64, 128, 256 and 512 took
1.11–1.29, 1.12–1.14, 0.99–1.06 and 0.98–1.03 times plain `dtrmm` across the eight
row-count and auxiliary-size cases described below. Each used 11 rotating samples.
There was no consistent winner between plain `dtrmm` and the larger tiles on this host.

The benzene tensor has 558 auxiliary columns and 9 zero rows out of 6555. With plain `dtrmm`
for MKL matrices below 768 columns, the packed/v0 ratios at 1, 2, 4, 8, 12, 16, 24 and 32 threads
were 1.002, 1.007, 0.991, 0.992, 0.989, 1.012, 1.001 and 1.016 in a second 15-sample run.
The maximum relative difference versus v0 was 7.2e-16. A separate local-by-block row compaction
trial was slower for scattered sparse rows at 1 thread and was dropped.

For the explicit Q-range overload, the large MKL Cholesky path now multiplies only the column tiles that
intersect the requested range. On 300 decane/def2-SVP shell pairs with 1,146 fitting functions and four
threads, the nine-run median for the first 64 columns fell from 26.0 ms to 9.3 ms. The last 64 fell
from 26.6 ms to 11.2 ms, and the two columns spanning a tile boundary from 25.6 ms to 12.2 ms.
Requesting all columns took 27.3 ms before and 27.5 ms after. Each slice matched the corresponding
columns of the full-range batched result exactly, and all calls still computed the full three-centre
integral rows.

The eigen transform multiplies only the retained metric columns. For 4,096 synthetic input rows
with four MKL threads, the median of nine paired ratios was 1.002 on benzene/jkfit with 558 modes
retained, and 0.457 on the duplicated fitting basis with 558 of 1,116 modes dropped. The largest
absolute difference from the full-width product was 1.6e-17.

### Matrix multiplication after the B-tensor transform

The local sucrose probe used the DUSK `bench/geom/sucrose.xyz` geometry, def2-SVP/def2-universal-jkfit,
432 orbitals, 2,143 fitting functions, 53 occupied columns and six threads. It timed two representative
direct RI-K batches of about 11,468 rows in one executable. The downstream step used DUSK's
per-orbital row gather, 512-column tiles and single-threaded MKL products inside an OpenMP team.
The occupied coefficients were deterministic synthetic values. The entries are medians of nine
interleaved runs. The caller's MKL maximum thread count was checked before and after each step.

| Batch | B-tensor transform | Build B (ms) | Downstream gather and matrix multiplication (ms) |
|---|---|---:|---:|
| 0 | All rows, plain triangular product | 459.6 | 40.14 |
| 0 | Skip zero rows, plain product | 448.0 | 39.89 |
| 0 | Skip zero rows, tiled product | 476.6 | 41.21 |
| 3 | All rows, plain product | 487.5 | 51.26 |
| 3 | Skip zero rows, plain product | 470.7 | 50.13 |
| 3 | Skip zero rows, tiled product | 481.0 | 52.33 |

With the tiles enabled, the downstream medians were 3.3–4.4% higher than with zero-row skipping alone.
The largest absolute difference in the half-transformed tensor was 3.2e-13. This Windows probe covers
individual batches at six threads. The 23-thread cluster result in the end-to-end DUSK HF run still
needs a retest with the same three transform paths.

### B-tensor time on AKL007

AKL007, shared Xeon Platinum 8160 nodes, 2026-12-10, clang 22, MKL 2026.2 + Intel OpenMP, def2-SVP +
def2-universal-jkfit, `bite_bench --suite scf --filter b_tensor_breakdown` (minimum of 2 runs at 1 thread, 3 otherwise).
"Transform" is `apply_inverse_root` on a copy of the integrals; "copy" is one parallel copy of the tensor (read + write)
as the memory-traffic reference. Before = f3438fc (job `bench/20261210-181528-p2-diag`), after = 128-row blocks for
naux > 2048 (`bench/20261210-195151-p2-breakdown-after`, another node).

| System (naux, nonzero rows) | Threads | B (s) | Integrals (s) | Transform (s), GFLOP/s | Zero scan (s) | Copy (s) |
|---|---:|---:|---:|---:|---:|---:|
| benzene (558, 99.9 %) | 1 / 16 / 24 | 0.110 / 0.0110 / 0.0089 | 0.068 / 0.0069 / 0.0055 | 0.043 / 0.0043 / 0.0032; 48 / 480 / 639 | 0.0002 / 0.0001 / 0.0001 | 0.0058 / 0.0010 / 0.0009 |
| decane (1146, 78.5 %) | 1 / 8 / 16 / 24 | 0.954 / 0.134 / 0.093 / 0.074 | 0.462 / 0.062 / 0.043 / 0.039 | 0.507 / 0.072 / 0.051 / 0.039; 64 / 447 / 640 / 833 | 0.010 / 0.002 / 0.002 / 0.002 | 0.057 / 0.010 / 0.009 / 0.008 |
| eicosane (2256, 48.8 %), before | 1 / 8 / 16 / 24 | 7.07 / 1.146 / 0.677 / 0.557 | 2.18 / 0.300 / 0.196 / 0.161 | 5.08 / 0.857 / 0.486 / 0.381; 59 / 349 / 615 / 785 | 0.130 / 0.018 / 0.015 / 0.014 | 0.426 / 0.065 / 0.054 / 0.056 |
| eicosane, after | 1 / 8 / 16 / 24 | 6.81 / 1.034 / 0.595 / 0.518 | 2.11 / 0.353 / 0.197 / 0.168 | 4.69 / 0.680 / 0.399 / 0.347; 64 / 440 / 749 / 860 | 0.121 / 0.032 / 0.019 / 0.017 | 0.406 / 0.125 / 0.097 / 0.093 |

The transformation is the triangular product, naux (naux + 1) flops per nonzero row against naux integrals, so B /
integrals grows with naux (1.6, 2.1–2.2, 2.9–3.8). It runs at 48–68 GFLOP/s on one core and scales 10–13 times to 16–24
threads. The zero-row scan costs 1–3 % of B, one extra pass over the tensor 6–18 %. The gperftools profile of the decane
A/B case (`bench/20261210-183911-prof-bite-b_tensor_packed_A_B_decane`, 1 thread, B, v0, v1 and the bare integrals) puts
48 % of the samples in "[unknown in bite_bench]": that bucket is the statically linked, unsymbolized MKL, i.e. the product.

Block shape, transformation alone, interleaved rounds (3 at 1 thread, 7 otherwise; `bench/20261210-182729-p2-sweep`),
median of the paired ratios against 64 rows and tile 256:

| naux | Threads | 128 rows | 256 rows | 128 rows, tile 512 |
|---:|---|---|---|---|
| 1146 (decane) | 1 / 8 / 16 / 24 | 0.983 / 1.011 / 1.030 / 1.085 | 1.030 / 1.098 / 1.163 / 1.230 | 1.000 / 1.037 / 1.090 / 1.130 |
| 1590 (C14H30) | 1 / 8 / 16 / 24 | 0.993 / 1.053 / 1.049 / 1.044 | 0.961 / 1.096 / 1.098 / 1.154 | 0.971 / 1.070 / 1.080 / 1.056 |
| 2256 (eicosane) | 1 / 8 / 16 / 24 | 0.981 / 0.955 / 0.947 / 0.991 | 0.989 / 0.925 / 0.960 / 1.064 | 0.992 / 0.966 / 0.955 / 0.999 |
| 3366 (C30H62) | 8 / 16 / 24 | 0.886 / 0.872 / 0.942 | 0.825 / 0.886 / 0.996 | 0.892 / 0.870 / 0.931 |

With 64 rows X (8 naux^2 bytes: 10, 20, 41, 91 MB) is read once per block; above about 32 MiB it no longer stays in
the shared L3 cache, so `apply_inverse_root` now takes 128 rows when naux > 2048 (a rule of naux only: still the same
result for every thread count). Transforming over interior zero rows in place instead of gathering, and a finer zero-row
scan, made no difference. Largest change of B against 64-row blocks: 9.5e-14 of max|B|.

Same-binary A/B of the change, `ab.sh` 10 paired rounds on a shared node (`bench/20261210-184134-p2-ab`), whole call,
new / old with 95 % interval: eicosane packed 1.043 [0.987, 1.102], 1.019 [0.980, 1.059], 0.981 [0.945, 1.018] at 1, 8,
16 threads; eicosane pairs 0.990 [0.943, 1.040], 0.972 [0.933, 1.011], 0.928 [0.908, 0.948]; benzene and decane (code
unchanged) 0.971 to 1.000, of which benzene packed at 8 and 16 threads 0.971 and 0.977 outside the interval (machine
drift: the old binary also runs the v0 / v1 sides). Sucrose packed (naux 2143, 6 rounds, `bench/20261210-184239-p2-ab-sucrose`):
0.999 [0.978, 1.021], 0.957 [0.909, 1.008], 0.959 [0.920, 1.001], 1.003 [0.973, 1.035] at 1, 8, 16, 32 threads.
Benzene against `drv::b_tensor_packed_v0` and the caller's `dgemm` after the B tensor: backlog rows 16 and 15 (Done).

### Four-centre gradient output on Windows

The four-centre kernel can now contract the derivative against the quartet weights while reading its
final block. This removes the driver's intermediate derivative block copies, up to nine doubles per
AO quartet element, and keeps the existing primitive screening and matrix products.
In a Windows clang-cl 22.1.3 comparison of the two output paths in one binary, each case used a core
density, default screening and nine alternating samples. Times below are medians of paired ratios.
All eight pairs of gradients were bit-identical.

| Basis | Operator | New / previous, 1 thread | New / previous, 4 threads |
|---|---|---:|---:|
| Water/cc-pVTZ | Coulomb | 0.978 | 0.911 |
| Water/cc-pVTZ | erfc, omega = −0.5 | 0.983 | 0.922 |
| Benzene/def2-SVP | Coulomb | 0.995 | 0.955 |
| Benzene/def2-SVP | erfc, omega = −0.5 | 0.982 | 1.010 |

### Analytic local Gaussian ECP terms

Local ECPs made entirely of power-2 terms now use the three-centre overlap kernel for the Gaussian
local part. The following Windows clang-cl measurements use the same molecules with spherical
orbitals and default screening. Ratios are medians of seven paired runs in the same executable.

| Molecule | Matrix at 1 / 4 threads | Gradient at 1 / 4 threads |
|---|---:|---:|
| RbH | 0.665 / 0.809 | 0.626 / 0.776 |
| CH3I | 0.706 / 0.828 | 0.670 / 0.697 |

The maximum absolute changes from the previous kernel were 2.1e-14 in matrices and 1.5e-14 in gradients.

## Linux follow-up on Ryzen 5 3600, Ubuntu 24.04 WSL

### Effective core potentials against libecpint

BITE at `f49f70d` and the Ubuntu package of [libecpint 1.0.7](https://github.com/robashaw/libecpint) ran in one GCC
executable at one thread. Both evaluated the same Cartesian def2-SVP/def2 ECP shell pairs, including
the supplied normalised primitive coefficients, and contracted first derivatives against a fixed
density. BITE used `Screening::off()` and libecpint used its default quadrature settings. Timings are
medians from nine interleaved samples of three calls, with basis construction outside the timings.

| Molecule | Matrix BITE / libecpint (ms) | Gradient BITE / libecpint (ms) | Matrix max absolute difference | Gradient max absolute difference |
|---|---:|---:|---:|---:|
| RbH (31 Cartesian functions) | 62.1 / 19.3 | 252.2 / 25.4 | 2.25e-8 | 1.27e-9 |
| CH3I (58 Cartesian functions) | 662.2 / 212.0 | 2691.6 / 382.5 | 1.79e-7 | 1.61e-7 |

These are timing and cross-library comparisons. Numerical accuracy against independent quadrature
and stored PySCF values is reported in [verification.md](verification.md).

### Nested ECP radial trial

A nested [Fejér second-rule](https://dlmf.nist.gov/3.5) trial reused angular evaluations across
31, 63 and 127 nodes with a cache capped at about 2 MiB per thread. The Gauss-Legendre loop was
the fallback. In five alternating GCC runs, the one-thread gradients took 1.07 and 1.08 times
the existing medians on RbH and CH3I, respectively. Their maximum absolute differences were
1.0e-15 and 3.2e-15. The existing radial rule was kept.

A second trial tightened the power-2 screening bounds. It integrated the product of both shell
envelopes with the Gaussian local term and used weighted Cauchy–Schwarz for the semi-local terms.
On RbH and CH3I all four one-thread matrix and gradient medians were within 0.4% of the existing
bound. On four CH3I molecules spaced 6 Å apart, the matrix and gradient took 0.974 and 0.982 times
the previous time in five paired runs. The largest absolute change was 1.6e-15. The existing bound
was kept.

### Four-centre gradient Hermite R share

One-thread J+K gradients used a deterministic symmetric density and default screening. An instrumented
copy of the four-centre kernel timed seed generation and the Hermite R recurrence together at
`lane_r`. The time attributed to derivative calls excludes the Schwarz diagonal setup. Values below
are ratios of medians over five warm runs, using GCC 13.3.0.

| Basis | Operator | Derivative kernel / full gradient | Hermite R / derivative kernel |
|---|---|---:|---:|
| Water/cc-pVTZ | Coulomb | 85% | 21% |
| Water/cc-pVTZ | erfc, omega = −0.5 | 89% | 43% |
| Benzene/def2-SVP | Coulomb | 91% | 19% |
| Benzene/def2-SVP | erfc, omega = −0.5 | 93% | 41% |

### Triangular B-tensor transform with OpenBLAS

For 64 or 256 rows and 425, 922, 1550 or 2500 auxiliary functions, single-threaded plain
`dtrmm` was the fastest of the measured variants. Column tiles of 64, 128, 256 and 512 took
1.00–1.21 times the plain median across the eight cases (11 interleaved samples per case).
The largest absolute difference from plain `dtrmm` was 2.3e-16 on these synthetic inputs.
The installed backend for this probe was Ubuntu's pthread OpenBLAS. The existing MKL tuning used a
different backend and machine.

### GCC and Clang kernel timings

GCC 13.3.0 and Clang 18.1.3 Release builds used `x86-64-v3`, with OpenMP and BLAS disabled.
Five alternating runs of `bite_bench --suite micro,batch` were pinned to WSL CPU 2. The table gives
the median of paired BITE timing ratios, GCC divided by Clang, before changing the GCC Boys path.

| Kernel | GCC / Clang |
|---|---:|
| Three-centre Coulomb, (dd\|f) and (ff\|g), K=1 | 1.18, 1.10 |
| Four-centre Coulomb, (dd\|dd) and (ff\|ff), K=1 | 1.63, 1.68 |
| Batched Hermite R, L=0, 4 and 20 | 2.01, 1.27, 0.95 |
| Batched Boys, mmax=0, 4, 8, 16 and 24 | 4.05, 2.81, 2.87, 2.94, 2.98 |

GCC's optimization report shows packed FMAs in the Taylor expansion. Disassembly shows scalar
rounding and square roots where Clang uses packed instructions. A same-binary GCC test kept the
packed square root and used a one-vector batch for mmax <= 4. For T in [0, 50], the change took
0.74, 0.84, 0.95 and 0.96 times the previous median for mmax 0, 4, 8 and 24, respectively.
For T in [0, 10] the corresponding ratios were 0.81, 0.77, 1.00 and 1.00.
All outputs in these comparisons were bit-identical.

The high-order (ii|ii) cases are omitted from this table because the Clang-built libcint reported
Rys quadrature warnings. The original GCC 11.5 versus Clang 22 cluster timing remains a separate comparison.

## AKL007 cluster, 2026-12-10

### `mo_eri` over the canonical bra pairs (backlog row 17)

`ab.sh` A/B, suite `scf`, filter `scf/mo_eri`, n = 10 paired rounds, shared node (16 cpus, Xeon Platinum 8160),
old = f3438fc plus the new bench cases (`bench/scf_cases_moeri.hpp`), new = the bra-pair-symmetric `mo_eri`.
(ia|jb) uses 21 occupied and 93 virtual columns; "full" all 58 columns in every index.

| Case | 1 thread | 8 threads |
|---|---|---|
| `mo_eri` (ia\|jb) benzene/def2-SVP | 0.508 [0.476, 0.541] (6.74 s -> 3.59 s) | 0.560 [0.518, 0.606] |
| `mo_eri` full water/cc-pVTZ | 0.733 [0.687, 0.781] | 0.829 [0.781, 0.881] |

A first version without the batched update of `out` was slower for the full-MO case (water 1.22 [1.11, 1.35] at
1 thread, 1.34 [1.22, 1.48] at 8): the rank-(shell size) updates stream `out` from memory, twice per shell.

### `ao_values`: angular part compiled per l (AKL007, 2026-12-10)

The bench's `ao_values` cases time the scalar reference `ao_ref_eval` next to `ao_values` (about four times
slower), so it took 57.8 % of their gperftools profile; with `BITE_BENCH_NO_REF` or `CPUPROFILE` set it is now
untimed. Without it (benzene, 1 thread) the `eval<D>` bodies take about 63 % with no source line above 2 %, and
stores about 16 %. Change: polynomial, derivatives and cart->sph compiled per l for l <= 6 (bit-identical to the
old path for l = 0..10, spherical and cartesian, deriv 0..2). New cases benzene cc-pVQZ (g) and water cc-pV6Z
(h, i). `ab.sh`, n = 10, old = f3438fc library with the same bench, shared node, new / old:

| Case | 1 thread | 8 threads |
|---|---|---|
| water cc-pV6Z, d0 / d1 / d2 (all points) | 0.702 / 0.741 / 0.761 | 0.711 / 0.744 / 0.763 |
| benzene cc-pVQZ, d0 / d1 / d2 (all points) | 0.865 / 0.848 / 0.858 | 0.881 / 0.851 / 0.865 |
| benzene def2-SVP, d0 / d1 / d2 (all points) | 0.826 / 0.806 / 0.866 | 0.841 / 0.822 / 0.876 |
| all 40 `ao_values` cases | 0.70 to 0.89, all faster | 0.71 to 0.90, all faster |

Intervals were at most ±0.016 (1 thread) and ±0.019 (8 threads). Raw rounds (AKL007 work area):
`bench/20261210-215345-p5-ao-t1` and `bench/20261210-220923-p5-ao-t8`.

### `ao_values`: one exponential per centre and exponent (AKL007, 2026-12-11)

Profile of the P5 code (`prof.sh`, gperftools, 1 thread, benzene, all points, 70 passes under the profiler; the
`eval<D>` samples without a source line are the inlined vector exp, by disassembly), share of the `ao_values` samples:

| Part | def2-TZVP d2 | cc-pVQZ d2 |
|---|---|---|
| stores (`store_block`) | 39 % | 33 % |
| exponentials | 19 % | 27 % |
| `shell_out` (combination with R0, R1, R2) | 19 % | 16 % |
| rest of the radial sums and the shell loop | 15 % | 14 % |
| cart->sph | 4.5 % | 5.8 % |
| cartesian polynomial and powers | 3.4 % | 4.1 % |

At d0 / d1 (def2-TZVP) the exponentials and radial sums take 84 % / 54 % and the stores 8 % / 32 %. Both items left
open by P5 are below 10 % of the d2 time: cart->sph is about 5 %, and l > 6 occurs in no case but water cc-pV6Z's
single i shell. The Gaussian94 cc-pVQZ file repeats primitives across its segmented shells: 816 exponentials per
point for 216 distinct (centre, exponent) pairs (water cc-pV6Z 127 for 91; def2-SVP / def2-TZVP none).

Change: per call `plan_exp` maps every primitive of the shell list to the first one with the same centre and
exponent (bit for bit); that one computes and keeps exp(-a r^2) of the batch, the later ones load it. Lists without
a repeat run the plain loop (`batch_loop<D, false>`); the reuse loop is a separate function. Bit-identical to the old
path: random bases l = 0..10 and benzene def2-TZVP / cc-pVQZ, water cc-pV6Z, spherical and cartesian, all points and
shuffled shell lists with repeated shells, d0..d2, 7.2 million values, every one equal bit for bit.

`ab.sh`, n = 10, old = integration-w4 6bb4603, shared node AKL008 (Xeon Platinum 8160), new / old:

| Case (all points / shell list) | 1 thread | 8 threads |
|---|---|---|
| benzene cc-pVQZ d0 | 0.560 / 0.566 | 0.569 / 0.570 |
| benzene cc-pVQZ d1 | 0.732 / 0.733 | 0.728 / 0.724 |
| benzene cc-pVQZ d2 | 0.835 / 0.823 | 0.821 / 0.825 |
| water cc-pV6Z d0 / d1 / d2 (all points) | 0.926, 0.973, 1.028 (n.d.) | 0.916, 0.945, 0.962 |
| def2-SVP / def2-TZVP / decane cases (18) | 0.961 to 1.016; 2 slower: decane list d0 1.013 [1.007, 1.019], d2 1.016 [1.011, 1.022] | 0.959 to 1.019; 2 slower: decane list d0 1.011 [1.004, 1.017], d2 1.019 [1.001, 1.038] |
| water18 threads cases (10) | 0.958 to 0.987 | 0.965 to 0.987 |

After these runs `plan_exp` became a single pass over the shells (no counting pass; the hash table grows only when a
list is longer than any before). Rerun of the decane def2-SVP cases (`--filter 'ao_values decane'`, n = 10, AKL008):
1 thread 0.968 to 1.012, none slower; 8 threads 0.964 to 1.014, one slower: d2 shell list 1.014 [1.003, 1.024] (1.009
[0.995, 1.023] at 1 thread). The def2 cases run the plain loop with unchanged arithmetic; their d1 ratios of 0.96 to
0.99 show the size of code-placement effects on this node. Rerun rounds: `bench/20261211-045212-...` (1 thread) and
`bench/20261211-045726-...` (8 threads).

Tried and rejected: storing the batch buffer every 32 columns, so that it is read back from L1 (bit-identical):
same-day `ab.sh` against the change above, benzene cases, 1 thread: d0 0.97 to 1.00, d1 1.05 to 1.10, d2 1.03 to
1.81 (cc-pVQZ d2 all points 1.81); the many short bursts into 40 output rows cost more than the L2 reads saved.
Also measured on the way: compiling both batch loops into `eval<D>` let clang keep `shell_ang<D, L>` out of line
(two call sites each); def2 cases then ran 0.95 to 0.97 at d1 but 1.00 to 1.04 at d0, so `shell_ang` is now always
inlined and the plain loop is compiled as before. Raw rounds:
`bench/20261211-042041-integration-w4-vs-i36-aovalues-d2-scf` (1 thread),
`bench/20261211-042048-integration-w4-vs-i36-aovalues-d2-scf` (8 threads),
`bench/20261211-032052-i36-aovalues-d2-vs-i36-flush-scf` (flush).

## AKL007, 2026-12-10: `build_jk` thread scaling (issue #20)

Shared nodes (Xeon Platinum 8160, 64 cpus = 32 cores with their hyperthreads), def2-SVP, one core density.
Chunk boundaries computed in parallel from prefix costs and chunk costs tapering from 1.6 to 0.4 times the mean.
Agreement with the old chunk order: 2.8e-15 of the J/K maximum (decane, water4, nonsymmetric K).

| Measurement | Before | After |
|---|---|---|
| `scale.sh`, unbound threads, AKL019, efficiency at 8 / 24 / 32 threads | water18 88 / 63 / 54 %, eicosane 87 / 63 / 53 %, decane 87 / 64 / 52 % | water18 88 / 64 / 51 %, eicosane 88 / 64 / 54 %, decane 87 / 64 / 52 % |
| 32 threads bound one per core (instrumented copy), AKL019 | water18 2.207 s, eicosane 2.535 s, decane 0.532 s | 2.097 s, 2.388 s, 0.493 s |
| Serial chunk-boundary scan at 32 threads | 49 / 43 / 18 ms | 0.9 / 0.9 / 0.7 ms |
| `ab.sh` new/old, 8 threads, n = 10, AKL015 | | water18 0.980 [0.892, 1.076], eicosane 1.051 [0.973, 1.135], decane 0.995 [0.933, 1.062]: no difference |
| `ab.sh` new/old, 24 threads, n = 10 | | water18 0.990 [0.917, 1.068], eicosane 0.993 [0.925, 1.065], decane 0.981 [0.917, 1.048]: no difference (AKL019) |

Unbound 32-thread times of the same code ranged from 2.50 to 2.96 s (water18) between runs, so the 5-7 % gain
is visible only with bound threads. Binding alone (old code) gave 2.33 s on AKL016 against 2.79-2.96 s unbound on
AKL015/AKL019 for water18 at 32 threads.

## AKL007, 2026-12-10: `build_jk` density update with fixed ket dims (issue #20, K3)

Choice between a LinK-type (density-weighted) quartet screening and a faster density update. The quartet test
Q_ab Q_cd min(1, w) < threshold with block density maxima w is already the default (`fock.hpp`). Of the quartets
that pass Schwarz at 1e-14 it keeps, for def2-SVP core densities: decane 94 %, water18 84 %, eicosane 91 %,
C30H62 90 %, (H2O)36 81 %, C40H82 89 % (J alone 76-91 %), so a stricter K screening removes no integral when J is
built as well; what LinK would add is only a loop that does not visit screened quartets. The density update is
a fifth of the 1-thread time (P1). It was limited by the loop overhead and mispredicted exits of loops with one
to six iterations, not by memory: the ket dims are now compile-time constants for 1, 3, 5 and 6 functions
(`quartet_update<DK, DL>`, run-time form otherwise). Same operations in the same order: J and K are
bit-identical to 985a322 (decane, water18, eicosane).

| Measurement | Before | After |
|---|---|---|
| Synthetic update, water18-like quartets, head node, 1 thread | 6.6 ns per integral | 3.8 ns (all four dims fixed: 3.7; shell-pair-blocked layout, run-time dims: 6.9) |
| `ab.sh` new/985a322, shell-pair-blocked layout (not kept), 24 threads, n = 10, AKL015 | | water18 1.031 [0.985, 1.079], eicosane 1.015 [0.986, 1.046], decane 1.014 [0.990, 1.038]: no difference |
| `ab.sh` new/985a322 (P1), 8 threads, n = 10, AKL011 | | water18 0.907 [0.898, 0.916], eicosane 0.890 [0.850, 0.931], decane 0.904 [0.854, 0.957]: faster |
| `ab.sh` new/f3438fc, 8 threads, n = 10, AKL011 | | water18 0.898 [0.881, 0.916], eicosane 0.913 [0.900, 0.926], decane 0.903 [0.877, 0.929]: faster |
| `ab.sh` new/985a322 and new/f3438fc, 1 thread, decane only (1-thread water18 / eicosane take about 4 min per run), n = 10, AKL011 | | 0.926 [0.919, 0.933] and 0.924 [0.912, 0.936]: faster |
| `ab.sh` new/985a322, 24 threads, n = 10, AKL015 | | water18 0.899 [0.870, 0.929], eicosane 0.908 [0.882, 0.936], decane 0.910 [0.889, 0.931]: faster |

Deviation from the unscreened f3438fc build (`Screening::off()`), threshold 1e-14, core density, 8 threads;
this branch and f3438fc give the same maxima:

| System | max dJ / max J | max dK / max K | d tr(DJ) | d tr(DK) |
|---|---|---|---|---|
| decane (250 functions) | 2.1e-14 | 1.8e-14 | 6.8e-13 of 1960.6 | 7.4e-13 of 306.9 |
| water18 (432) | 7.0e-15 | 2.2e-14 | 9.1e-13 of 6577.1 | 6.8e-12 of 803.3 |
| eicosane (490) | 2.2e-14 | 2.1e-14 | 0 of 4843.9 | 1.8e-11 of 606.1 |

## AKL007, 2026-12-10: single-use `int3c2e_ip1` blocks (issue #21, backlog K2)

Shared node AKL016 (Xeon Platinum 8160), one thread pinned, `ab.sh` against f3438fc, n = 10 paired rounds,
`deriv` suite (`bench/20261210-201945-p3-k2`). A cold call builds the derivative pair (base pair plus the
derivative block over the L+1 Hermite box) and uses it once: (ff|g) K=1 took 58 us cold against 20 us with a prebuilt
bra (libcint 30.5 us). The profile (`prof.sh`) put the derivative block build (`build_block`, `deriv_fast_bra.cpp`)
first among the BITE functions. Changes: the block is written one Hermite row at a time (plan points and updates
sorted stably by h'; before, every scattered update landed in another row of the 142 KB (ff) block and missed L1),
and the single-use entry with only A or only B selected skips the plain Hermite -> AO block of the base pair, which
`core3` does not read then. Blocks are bit-identical to f3438fc (1008 blocks: all seven centre masks, cold and
prebuilt pairs, l <= 5, K <= 3, general contractions, coincident centres, cartesian and spherical).

| Case | new / old [95 %] | BITE / libcint before -> after |
|---|---|---|
| (ff\|g) K=1 `int3c2e_ip1` | 0.850 [0.822, 0.878] | 1.90 -> 1.64 |
| (ff\|g) K=3 | 0.795 [0.782, 0.808] | 1.21 -> 0.97 |
| (dd\|f) K=1 | 0.919 [0.898, 0.941] | 1.62 -> 1.51 |
| (dd\|f) K=3 | 0.907 [0.893, 0.921] | 0.72 -> 0.67 |
| (dp\|h) K=1 / K=3 | 0.972 [0.962, 0.982] / 0.959 [0.940, 0.979] | 0.40 -> 0.39 / 0.37 -> 0.35 |
| prebuilt bra, warm `DerivEngine` (no pair build timed) | 0.977 to 1.023, except (dd\|f) warm 1.045 [1.026, 1.065] | unchanged code path (layout / shared-node noise) |
| benzene/def2-SVP+jkfit `int3c2e_ip1` (driver) | 1.005 [0.988, 1.022], no difference | 0.55 |
| benzene/def2-SVP+jkfit 3c derivative drivers (`coulomb_3c_deriv_orb`, `_aux`, `coulomb_3c_gradient` RI-J; `bench/20261210-211034-p3-k2-drv3c`, AKL011) | 0.998 [0.977, 1.018], 0.999 [0.989, 1.008], 1.001 [0.975, 1.028]: no difference (pair build amortised over the auxiliary shells) | 0.42, 0.56, 0.12 |

The warm `DerivEngine` (dd|f) row was re-measured on AKL011 with n = 20 (`bench/20261210-211545-p3-warm-ddf`): 1.056
[1.043, 1.068]. Its functions were instruction-identical to f3438fc (normalised `llvm-objdump` per function); only their
placement moved by 16-32 bytes modulo 64 behind the grown cold entry. With the hot (ab|c) derivative functions of
`deriv_fast_coulomb.cpp` aligned to 64 bytes (`BITE_HOT_ALIGN`), the same comparison (`bench/20261210-211745-p3-align64`,
AKL011, n = 20, all `int3c2e_ip1` rows) gave warm (dd|f) 1.013 [1.002, 1.024] and warm (ff|g) 0.999 [0.992, 1.005]; the cold
gains are unchanged ((ff|g) K=1 0.864 [0.854, 0.873], K=3 0.798 [0.793, 0.802], (dd|f) K=1 0.919 [0.913, 0.926]).

Tried and not kept (`bench/20261210-203400-p3-k2-v2`): a single-use path that contracts the cartesian derivative
terms with the ket weights first and applies cart->sph last, so no derivative block is formed. It was slower than the
change above except for (ff|g) K=3 (new / f3438fc: (dd|f) K=1 1.37, (dp|h) 1.24-1.32, (ff|g) K=1 1.04, (ff|g) K=3
0.76); its accumulator over the ket columns lives in memory, one read-modify-write per point and column.

## AKL007: GCC 11.5 against clang 22 (issue #31)

Release `bite_bench`, `x86-64-v3`, MKL + Intel OpenMP, 1 thread, both compilers from the same tree
(f3438fc), suites `3c,4c,micro,batch`, one Slurm job on a shared node (AKL008, 2 cpus, pinned to cpu 0; a
second benchmark job ran on the same node, so the intervals are wide), 5 rounds with the binaries in
rotating order, 2026-12-10. Ratio = GCC / clang of the bite time (geometric mean of the per-round ratios,
95 % t interval). "Before": GCC build of f3438fc; "after": with the GCC paths of this change. The clang
objects are unchanged by the change (identical disassembly of all 54 library objects). The GCC outputs are
bit-identical to the GCC build before the change and to the clang build for water/cc-pVTZ (ab|cd) and
benzene def2-SVP / def2-universal-jkfit (ab|P) (dumped through the C++ API, 1 thread).

| Case | GCC / clang before | GCC / clang after |
|---|---:|---:|
| all 42 cases, geometric mean | 1.494 | 1.032 |
| 4c water/cc-pVTZ (ab\|cd) | 1.780 [1.511, 2.096] | 1.135 [1.103, 1.167] |
| 4c water/def2-SVP (ab\|cd) | 1.504 [1.307, 1.730] | 1.105 [1.053, 1.159] |
| 4c benzene/def2-SVP (ab\|cd) | 1.443 [1.191, 1.748] | 1.019 [0.893, 1.163] |
| 3c water/def2-svp+jkfit (ab\|P) | 1.219 [1.192, 1.247] | 1.077 [1.011, 1.148] |
| 3c benzene/def2-svp+jkfit (ab\|P) | 1.180 [1.156, 1.204] | 1.016 [0.976, 1.057] |
| 3c benzene/def2-tzvp+jkfit (ab\|P) a>=b | 1.149 [1.125, 1.174] | 1.016 [0.985, 1.048] |
| micro (dd\|dd) to (ii\|ii), K=1 and 3 (8 cases) | 2.18–2.55 | 0.95–1.08 (no difference) |
| micro (dd\|f) K=3 / (ss\|s) K=3 | 1.308 / 1.117 | 1.143 [1.010, 1.293] / 1.121 [1.055, 1.191] |
| batch Boys mmax=0 | 2.276 [2.102, 2.464] | 1.219 [1.092, 1.360] |
| batch Boys mmax=4 to 24 | 1.71–2.26 | 1.00–1.09 (no difference) |
| `unit.test_pair_data` (whole test, 1 thread) | 1.806 [1.750, 1.864] | 1.081 [0.928, 1.260] |

Causes found in the GCC objects (GCC 11 has none of clang's `__builtin_elementwise_*`):
- register tiles (`gemm_tile`, `gemm1_tile`, `gemm_block`, the 3c batch and derivative tiles): GCC kept the
  accumulator arrays in memory and stored every accumulator in each iteration of the reduction loop (8 extra
  stores per 8 FMAs). Early full unrolling of the constant-bound loops (`BITE_UNROLL_FULL`) lets it keep them
  in registers;
- `simd::floor` became four `vroundsd` plus shuffles (Boys grid index);
- `load2_transpose` assembled each register from two 16-byte `memcpy` halves through the stack; the 256-bit
  reload stalled on store forwarding (Boys table rows);
- `any` / `all` moved the four lanes into general registers; `set1` of a run-time value was an unpack plus
  permute instead of `vbroadcastsd`;
- the lambdas of the compile-time Hermite recursion (`propagate_t`) stayed out of line, so every
  by-reference capture was reloaded after each store (`BITE_LAMBDA_INLINE`);
- `v4_fma` in `coulomb_2c3c.cpp` was `a * b + c` (two roundings) for GCC, fused for clang; it is fused for GCC
  too now;
- `store_block` in `ao_grid.cpp` used the 4x4 transpose only with clang (not in these suites).

A variant without the GCC-only one-vector Boys path for mmax <= 4 (`boys_simd.cpp`) was no better (geometric
mean 1.043 against 1.032), so that path stays. Still slower with GCC: Boys mmax=0, the four-centre kernel on
water (1.1) and two small three-centre micro cases (backlog row 22).

## AKL007, 2026-12-11: single-use pair block build (issue #21, backlog K1)

Shared node AKL008 (Xeon Platinum 8160), one thread pinned, `ab.sh` integration-w2 (97034d3) against the change,
n = 10 paired rounds (`bench/20261210-235723-p3b-final-micro4c`, suites `micro,4c`; `bench/20261210-235727-p3b-final-drv4c`,
`deriv` filter `water/cc-pVTZ coulomb_4c`). The four-centre single blocks were never slower than libcint: (ll|ll) with
prebuilt pairs 0.26-0.78 at K = 1 and 3 (unchanged). The slow single blocks are the three-centre ones through the
single-use `ShellView` entry, which builds the bra pair block per call: the profile (`prof.sh`) put that build
(`build_block`, `pair_data.cpp`) at about 40 % of a (dd|f) K=1 call, the rest is the same core as with prebuilt pairs.
The build loop loaded four indices per update and three per point. Now the recipe is generated at compile time for
la, lb <= 2 (straight-line code, constant offsets; 54 KB for the 18 classes) and run group by group with the rows of a
group in registers above. Blocks are bit-identical to 97034d3 (raw-byte comparison of pair blocks `E`, `Eu`, one-centre
`E`, (ab|c) through both entries with omega 0 / +-0.3 and (ab|cd) for 392 random shell pairs, l <= 6, K = 1 / 3, two
contractions, coincident centres, cartesian and spherical).

| Case | new / old [95 %] | BITE / libcint before -> after |
|---|---|---|
| (dd\|f) K=1 | 0.825 [0.802, 0.849] | 1.37 -> 1.09 |
| (ff\|g) K=1 | 0.915 [0.890, 0.942] | 1.07 -> 0.95 |
| (gg\|i) K=1 | 0.865 [0.840, 0.892] | 0.75 -> 0.64 |
| (dd\|f) / (ff\|g) / (gg\|i) / (pp\|d) K=3 | 0.847 / 0.922 / 0.840 / 0.927 | 0.52 -> 0.45, 0.40 -> 0.36, 0.51 -> 0.44, 0.51 -> 0.47 |
| (pp\|d) K=1 (no pair data) | 0.959 [0.915, 1.006], no difference | 0.61 -> 0.60 |
| four-centre single blocks (ss\|ss) .. (ii\|ii), K = 1 and 3 (prebuilt pairs) | 0.980 to 1.031, no difference | 0.26-0.78, unchanged |
| `4c` suite (ab\|cd), prebuilt pairs: benzene/def2-SVP, water/cc-pVTZ | 1.003 [0.998, 1.008], 1.002 [0.977, 1.027] | 0.53, 0.41 |
| `4c` suite water/def2-SVP | 1.041 [1.013, 1.069] (n = 10); re-run n = 20 (`bench/20261211-001259-p3b-final-4c-n20`): 0.997 [0.976, 1.018], no difference (benzene 1.001, water/cc-pVTZ 1.005) | 0.49 |
| 4c drivers, water/cc-pVTZ: `coulomb_4c` 8t, `coulomb_4c_deriv` 8t, gradient J+K 1t / 8t | 1.001, 0.998, 0.979, 1.002 | 0.37, 0.38, 0.15, 0.16 |

The four-centre kernels and the md/math helpers keep their placement modulo 64 bytes (`llvm-nm` of both binaries).
Tried and not kept: no block at all for a single primitive pair (the ket step into W[h][col], then per cartesian
component pair t = sum_h Ex Ey Ez W[h] in registers and cart->sph last): (dd|f) K=1 1.36 -> 1.02, (ff|g) 1.05 -> 0.77, but
against the pair-data path it deviates by up to 2e-11 of the block max for ordinary shells with erf (the pair path's own
(ab|c) vs (ba|c) spread: 6e-15) and 4e-3 for a tight (3e5) / diffuse (0.02) pair at la + lb = 4 (spread 2e-9): the
cartesian intermediates are far larger than the spherical block. Remaining (dd|f) gap: the core (seeds, R recursion,
ket gather and dense product), about three quarters of the call; the same core is 0.73 of libcint with a warm `Engine`.

## AKL007, 2026-12-10: `ri_jk_gradient` with range separation (issue #17, S5)

INDICATIVE: head node under load (load average 10-15), best of 5, not an A/B. def2-SVP / def2-universal-jkfit, one
RHF-like term (rank-nocc density, cj 0.5, ck -0.25 for J+K; ck empty for J only). The J-only call is exactly the existing
`coulomb_3c_gradient` + `coulomb_2c_gradient` pair. omega 0.3 runs on the eigen path (168 / 325 dropped columns).

| System (n, naux, nocc) | threads | omega 0: J / J+K | omega -0.3 (erfc): J / J+K | omega 0.3 (erf): J / J+K |
|---|---|---|---|---|
| benzene (114, 558, 21) | 1 | 0.197 / 0.665 s | 0.424 / 1.131 s (1.70) | 0.219 / 0.711 s (1.07) |
| benzene | 8 | 0.029 / 0.108 s | 0.058 / 0.167 s (1.55) | 0.032 / 0.112 s (1.04) |
| decane (250, 1146, 41) | 1 | 1.40 / 5.87 s | 3.19 / 9.58 s (1.63) | 1.65 / 6.43 s (1.09) |
| decane | 8 | 0.200 / 1.005 s | 0.444 / 1.509 s (1.50) | 0.225 / 1.063 s (1.06) |

In brackets: J+K time relative to omega 0. erfc costs about twice the 1/r operator in the J helpers (erfc Boys
function); erf costs 5-10 % more.

## AKL007, 2026-12-11: `nonsymmetric_k` with non-symmetric densities (issue #30, backlog row 3)

Issue #30 asked for a per-density antisymmetric pass; it landed in a17562f (issue closed 2026-12-02): only densities
that are not exactly symmetric get an antisymmetric plane D^a = (D - D^T)/2, and all densities share one integral pass
with the 8-fold quartet symmetry. What a non-symmetric density still costs is four more K updates per integral (those
of D^a) and a second K buffer plane. New bench cases (two non-symmetric densities, J + K, flag on against off):
`build_jk nonsymmetric_k nonsymmetric D x2 benzene/def2-SVP` and `StoredJK contract nonsymmetric_k nonsymmetric D x2`
(benzene def2-SVP, water cc-pVTZ). Tried and not kept: one loop over the block for both parts of such a density
(`quartet_update<DK, DL, AS>`, and the same in `StoredJK::contract`). It was bit-identical to the two calls for
build_jk and StoredJK, J + K and K only, 1-3 densities mixed symmetric / non-symmetric, screening on / off, 1 and 8
threads (ethane def2-SVP, water cc-pVTZ; 192 outputs), but not faster: the extra cost is the updates themselves, not
the loop control. `ab.sh`, AKL008 shared node, n = 10 (`bench/20261211-001215-i30-buildjk`, `-002420-i30-storedjk`):

| Case (two non-symmetric densities unless stated) | flag on / off, old build | one-loop / old, 1 thread | one-loop / old, 8 threads |
|---|---|---|---|
| `build_jk` benzene def2-SVP | 1.14 (1 thread), 1.15 (8) | 0.995 [0.985, 1.006] | 0.991 [0.975, 1.008] |
| `build_jk` benzene def2-SVP, symmetric density | 1.00 | 1.003 [0.997, 1.008] | 0.979 [0.939, 1.022] |
| `StoredJK::contract` benzene def2-SVP | 1.60 (1 thread), 1.59 (8) | 1.028 [1.010, 1.045], slower | 1.032 [1.028, 1.036], slower |
| `StoredJK::contract` water cc-pVTZ | 1.62 (1 thread), 1.60 (8) | 1.005 [0.990, 1.020] | 1.008 [0.991, 1.024] |
| `StoredJK::contract` benzene, symmetric density | 1.00 | 1.023 [1.013, 1.033], slower | 1.035 [1.007, 1.063], slower |

## AKL007, 2026-12-11: `pnucp` contraction (issue #25, backlog row 9)

Profile of the fused kernel (`prof.sh`, benzene def2-TZVP, 1 thread, 400 calls): contraction 25 %, derivative tables 6 %,
E table (la+1, lb+1) 10 %, charge-summed Hermite R up to la+lb+2 with Boys about 35 %, set-up / accumulation / cart->sph 9 %.
The R part is intrinsic (the derivatives raise L by 2). The contraction cost came from loop overhead on the frequent s and p
pairs: factorising it alone (z sums once per (ka, kb), shared by all cartesian pairs) gained only 3 %. With every
(la, lb) <= (3, 3) instantiated separately (E table, derivative tables and contraction with compile-time bounds) the profiled
time fell from 16.0 to 11.1 ms. Results are bit-identical between the two steps; against the old kernel the largest
deviation is 7.8e-14 of sqrt(|W_ii W_jj|) (random shells l = 0..9 on both sides, sph and cart, general contractions, coincident
centres, positive charges; relative to the block maximum up to 1.9e-11 on near-zero off-diagonal blocks, the same size as the
old kernel's own deviation from libcint there); against libcint `int1e_pnucp` the deviations of `tests/ref/test_pnucp.cpp` are
those of the old kernel (largest ratio new / old deviation 2.0, at 1.9e-16).

`ab.sh` integration-w2 (97034d3) -> i25-pnucp, `scf --filter "pnucp A/B"`, n = 10, AKL008 shared node
(`bench/20261211-004151-i25-pnucp`); `pnucp` / `nuclear` from the same binary per round (geometric mean, 95 % interval):

| Case | new / old [95 %] | `pnucp` / `nuclear` before -> after |
|---|---|---|
| benzene def2-SVP, 1 thread | 0.660 [0.585, 0.744] | 2.17 [2.16, 2.18] -> 1.50 [1.50, 1.51] |
| benzene def2-SVP, 8 threads | 0.743 [0.710, 0.777] | 2.01 [1.99, 2.04] -> 1.42 [1.41, 1.44] |
| benzene def2-TZVP, 1 thread | 0.677 [0.638, 0.719] | 2.18 [2.18, 2.19] -> 1.50 [1.50, 1.51] |
| benzene def2-TZVP, 8 threads | 0.691 [0.644, 0.741] | 2.09 [2.08, 2.10] -> 1.49 [1.48, 1.49] |

## AKL007, 2026-12-11: ECP projections in SIMD lanes (issue #27, backlog 11 / 12)

Shared node AKL008 (Xeon Platinum 8160), pinned, `ab.sh` against 97034d3 (`claude/integration-w2` plus the new bench
case only, worktree `i27-ecp-base`), n = 10 paired rounds, `scf` suite, filter `scf/ecp` (`bench/20261211-005057-i27-ecp`).
New case AuCl(PH3) with def2-SVP and the def2 ECP60MWB of gold (`tests/unit/data/def2_svp_ecp_Au.gbs`, copied from
DUSK's `def2-svp.gbs`): a d10 metal with f functions. Profile before (`prof.sh`, 1 thread; CH3I matrix, AuCl(PH3) gradient): 65-85 %
in the semi-local angular projections (gradient: `add_angular_point` 32 %, the point lambda 22 %, `monomials` 20 %), libm 6-12 %
(exp of the w weights and of the radial envelope), the analytic local part and contraction a few per cent. Changes:
`project_points` sums the projections in SIMD lanes over the angular points (weighted monomials of a block of 64
points, then 2 x 2 register blocks of (cartesian component, m)); the angular table is stored as structure of arrays;
the w weights and the radial envelopes use the vector exp (`kernel::exp_neg`, 2 ulp) over all nodes of a level; the
Gauss-Laguerre branch evaluates Y_lm in SIMD lanes; the sum over m runs in lanes over the b components; `ecp_gradient`
skips the derivative side of a function on the ECP atom (exact bookkeeping: it was added to and subtracted from the same atom) and
pairs with both functions there. After the change the profile sits in the projection sums themselves (FMA, monomials,
loads), libm 3 %.

| Case (def2-SVP + def2 ECP) | `ecp` 1 / 8 threads, new / old [95 %] | `ecp_gradient` 1 / 8 threads | ms old -> new (1 thread: matrix, gradient) |
|---|---|---|---|
| RbH (29 functions) | 0.612 [0.566, 0.661] / 0.493 [0.487, 0.498] | 0.254 [0.250, 0.258] / 0.259 [0.239, 0.281] | 38 -> 23, 140 -> 35 |
| CH3I (55) | 0.406 [0.401, 0.412] / 0.400 [0.393, 0.408] | 0.258 [0.254, 0.262] / 0.256 [0.252, 0.259] | 446 -> 180, 1629 -> 418 |
| AuCl(PH3) (83) | 0.407 [0.402, 0.411] / 0.314 [0.311, 0.317] | 0.296 [0.292, 0.300] / 0.245 [0.244, 0.247] | 904 -> 368, 3343 -> 989 |

Accuracy against the old path (same inputs, one thread, screening off and default; RbH, CH3I, AuCl(PH3), I2 3.1 A
apart, each cartesian and spherical, and the made-up potentials of `properties.test_ecp` with powers 0, 1, 2, lmax 1 to
5, basis l <= 6 on three centres, numerical and Gaussian local part; 112 blocks): largest deviation relative to the
block maximum 1.8e-15 in matrices (RbH cartesian; 7.2e-16 or less elsewhere) and 5.7e-14 in gradients (I2 cartesian; the old path formed
the derivative of an on-centre function as gs - gs). libcint has no ECP integrals; `properties.test_ecp` (brute-force
oracle, 1e-12) and the PySCF golden test pass. The radial convergence test still compares the same rules, so the
deviations are rounding.

## AKL007, 2026-12-11: `PointPotentialPlan` for many small point-potential calls (backlog row 7)

Without a plan every `point_potential` / `contract_point_potential` / `contract_point_potential_gradient` call rebuilds
the shell-pair data. Set-up share of one call (head node, same binary, one thread pinned, minimum of 30-300 calls;
set-up timed as the pair list and pair data alone): benzene / def2-SVP 50 % at 1 point, 41 % at 8, 13 % at 64, 2 % at
512; decane / def2-SVP 72 %, 59 %, 21 %, 3 %. `PointPotentialPlan` builds the data once per basis; the overloads
taking it give bit-identical values and gradients (tests: omega 0 / 0.4 / -0.4, screening on / off, 1 and 3 threads,
six threads sharing one plan). Same binary, plan against no plan, one call of k points (head node, one sitting):

| k points | benzene 1 thread | decane 1 thread | benzene 8 threads |
|---|---|---|---|
| 1 | 0.52 | 0.57 | 0.82 |
| 8 | 0.59 | 0.63 | 0.82 |
| 64 | 0.86 | 0.86 | 0.95 |
| 512 | 0.98 | 0.97 | 0.98 |

Plan size and build time: benzene 4 MB / 2.5 ms (with gradient data 33 MB / 13 ms), decane 34 MB / 11 ms (100 MB /
76 ms), one thread. `ab.sh`, new bench cases "pointpot small calls" (512 points per run in calls of k points, plan
built outside the timed run; the old side is integration-w3 plus the same cases without a plan, branch
`claude/i29-pointpot-base`), AKL008 shared node, n = 10 (`bench/20261211-013257-i29-pointpot`), new / old with 95 %
interval:

| case | 1 thread | 8 threads |
|---|---|---|
| contract, calls of 1 point | 0.553 [0.544, 0.561] | 0.654 [0.639, 0.670] |
| contract, calls of 8 points | 0.619 [0.610, 0.629] | 0.659 [0.639, 0.680] |
| contract, calls of 64 points | 0.689 [0.658, 0.721] | 0.755 [0.725, 0.786] |
| contract, one call of 512 points | 0.763 [0.738, 0.789] | 0.893 [0.798, 0.999] |
| gradient, calls of 8 points | 0.262 [0.254, 0.271] | 0.610 [0.592, 0.629] |
| gradient, calls of 64 points | 0.619 [0.603, 0.635] | 0.729 [0.717, 0.741] |

The 0.76 at 512 points on the shared node is far below the 0.98 of the same-binary run on the head node (the
set-up there is 2 % of the call); the no-plan side writes 4 MB of fresh pair data per call, which a shared node with
other jobs on the same L3 seems to penalise more. Treat it as node-specific. With 8 threads the gain is smaller
because the set-up is parallel while one call of up to 128 points is one task. The same change fixes
`contract_point_potential` for bases whose pair data exceed one 256 MiB chunk: each chunk overwrote `G` instead of
adding to it (only the last chunk's pairs survived); no test basis reaches that size.


## AKL007, 2026-12-12: `PointPotentialPlan` memory limit `budget_bytes` (i62)

What dominates the plan: per shell pair the Hermite-to-AO matrix `E` (`nprim_a * nprim_b * nherm(la + lb) * nrows`
doubles) with the primitive-pair arrays and 1-D tables beside it; the gradient data add several times more
(benzene / def2-SVP 4 MB, 33 MB with gradient; decane 34 MB / 100 MB). `budget_bytes` keeps the pair data of the
first shell pairs that fit and builds the others in every call with the same builder as the calls without a plan:
bit-identical to the unlimited plan (tests: `memcmp` at limits 0, 1000, 1/8, 1/2, all but one byte, all and
unlimited, spherical / cartesian / general contractions l <= 8, values, contraction and gradient, omega 0 and 0.4,
screening on and off, 1 and 8 threads, partial plan with many chunks, C API).

Default (unlimited) must not get slower: `ab.sh` old = `claude/i60-capi-gaps` 57276d7, new = 6de9243, cases
"pointpot small calls" (contract in calls of 1 / 8 / 64 / 512 points, gradient in calls of 8 / 64 points; 1 and 8
threads), n = 10, one pinned cpu of an exclusive Xeon 8160 node (`bench/20261212-093333-i62-ppp`): geometric mean
0.999, 1 faster / 0 slower / 11 no difference. A first version that also used per-pair workspaces without a budget
was 1.5 to 3 % slower (`bench/20261212-091402-i62-ppp`) and was changed: without a budget the build still uses one
arena per thread.

Half of the pair data against all of it (new cases "pointpot plan budget", 512 points per run in calls of k points,
benzene / def2-SVP, no gradient data, minimum over 20 runs, `bench/20261212-093646-i62-budget`):

| k points | 1 thread | 8 threads |
|---|---|---|
| 8 | 1.34 | 1.41 |
| 64 | 0.94 | 1.12 |

Rebuilding half of the pairs costs a third more time in calls of 8 points (the set-up is half of such a call); at
64 points the rebuild is hidden by the contraction and the ratios scatter around 1 (the per-pair workspaces of the
budgeted plan are placed differently from the per-thread arenas of the unlimited one).

## AKL007, 2026-12-11: fixed-tile metric factorisation (backlog F2)

`DensityFitter` now factorises the metric (`la::cholesky_fixed_tiles`, 256 tiles) and builds X = L^-T
(`la::inverse_transpose_lower_fixed`, 64-row blocks) with one BLAS thread per tile operation and tiles that depend on
naux only, so X and the B tensor are bit-identical for every thread count (before: threaded MKL `dpotrf` / `dtrtri`,
max |dB| 5e-10 between 1 and 2-16 threads on decane). New case `b_tensor_setup` (construction with the inverse
root: metric, factorisation, condition estimate, X). `ab.sh`, AKL008 shared node (32 cpus), n = 10, old = 801152c
plus the bench case (`bench/20261211-014350-f2-btensor`). Ratio new / old with 95 % interval; times = median of the
per-round minimum:

| Case (def2-SVP + jkfit) | naux | 1 thread | 8 threads | 16 threads |
|---|---|---|---|---|
| `b_tensor_setup` benzene | 558 | 0.942 [0.883, 1.005] (14.3 -> 13.2 ms) | 1.003 [0.974, 1.033] | 1.055 [1.033, 1.077] (5.2 -> 5.4 ms), slower |
| `b_tensor_setup` decane | 1146 | 0.912 [0.885, 0.941] | 0.850 [0.835, 0.865] | 0.951 [0.927, 0.976] |
| `b_tensor_setup` eicosane | 2256 | 0.867 [0.861, 0.872] (324 -> 281 ms) | 0.724 [0.715, 0.733] | 0.726 [0.717, 0.735] (124 -> 90 ms) |

The `b_tensor_packed` / `b_tensor_pairs` rows (X outside the timing, transform code unchanged; 29 summary rows) are
within 0.974-1.023, 26 inside their interval, decane packed 0.979 faster, eicosane `b_tensor_pairs` 16 threads 1.012
[1.001, 1.024] slower (two rows, same time); the sucrose night rows at 32 threads (9) are 1.001-1.014, two of them
outside 1 (1.006, 1.014): shared-node noise, the timed code did not change. Tile sizes from a head-node sweep (eicosane, 64/128 rows, 128/256 tiles: within
10 %); the remaining thread-dependent pieces are the eigen path (`dsyevd`) and the condition estimate (`dpotrs`).

## AKL007, 2026-12-11: `mo_eri` fourth-index transform as gemms (backlog row 18, I35)

`ab.sh`, suite `scf`, filter `scf/mo_eri`, n = 10 paired rounds, AKL008 shared node (16 cpus, Xeon Platinum 8160),
old = integration-w4 6bb4603, new = `transform_fourth` with a per-d-shell slab and two single-threaded gemms per bra
row (`bench/20261211-044406-i35-moeri-gemm`), new / old with 95 % interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| `mo_eri` (ia\|jb) benzene/def2-SVP | 0.797 [0.791, 0.803] | 0.895 [0.891, 0.899] |
| `mo_eri` full water/cc-pVTZ | 0.911 [0.891, 0.931] | 0.961 [0.952, 0.969] |

Rejected variants of the same item (same cases): a register-blocked loop that keeps the old summation order
(bit-identical) 1.47 / 1.44 (benzene) and 1.16 / 1.14 (water), with FMA 1.10 / 1.08 and 1.04 / 1.02: the
per-quartet work is too small (s and p shells) for anything but a long gemm. Deviation of the gemm version from the
old output at most 1.9e-15 of the block maximum; 1 and 8 threads bit-identical.

## AKL007, 2026-12-11: ECP thread scaling (I38, no code change)

`scale.sh` on `claude/i38-ecp-threads-base` 092acbf (integration-w5 + bench cases only), suite `scf`, filter
`ecp threads`, AKL011 exclusive node (Xeon Platinum 8160), best of 3, default screening, random symmetric density
(`bench/20261211-052512-scale-i38-ecp-threads-base`). 1-thread time; efficiency at 2 / 4 / 8 / 16 threads
(relative to the single-core boost clock):

| Case | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `ecp` RbH/def2-SVP+ECP (29 bf) | 0.021 s | 96 % | 76 % | 38 % | 19 % |
| `ecp_gradient` RbH | 0.034 s | 83 % | 63 % | 31 % | 15 % |
| `ecp` CH3I/def2-SVP+ECP (55 bf) | 0.172 s | 99 % | 95 % | 78 % | 49 % |
| `ecp_gradient` CH3I | 0.402 s | 100 % | 97 % | 78 % | 51 % |
| `ecp` AuCl(PH3)/def2-SVP+ECP (83 bf) | 0.350 s | 100 % | 98 % | 88 % | 62 % |
| `ecp_gradient` AuCl(PH3) | 0.957 s | 101 % | 94 % | 85 % | 59 % |
| `ecp` iodobenzene/def2-TZVP+ECP (266 bf) | 1.440 s | 98 % | 95 % | 85 % | 75 % |
| `ecp_gradient` iodobenzene | 4.470 s | 100 % | 96 % | 88 % | 79 % |

The work is already split dynamically by shell row (largest first), so one ECP centre does not leave threads idle;
only the tiny RbH case (14 rows, 7-14 ms) lacks tasks. The 14.7 % share of `ecp_gradient_impl` in the DUSK
end-to-end profile (`audit/E2E_PROFILE.md`) is single-thread kernel cost, not imbalance; no finer split was made.

## AKL007, 2026-12-11: `ecp_gradient`, both sides in one pass (backlog rows 11, 12, I39)

Profile before (`prof.sh`, 1 thread, `ecp_gradient` iodobenzene / def2-TZVP and AuCl(PH3) / def2-SVP, grouped by
source line): projection sums 25 / 17 %, weighted monomials and powers 19 / 16 %, horizontal reduction and output of
the projections 8 / 10 %, projection products 9 / 11 %, w weights and their exp 6 / 6 %, radial weights 1.6 / 1.4 %
(rest unattributed lines of the same functions). Nothing was evaluated twice in the strict sense: the l+1 / l-1
shells of one side already shared one pass (c10518b), and side a (a+-, b) and side b (a, b+-) need different
projections. What the two calls per shell pair repeated: the radial nodes (same terms, same interval for both sides),
the per-pass set-up of every projection (w weights, exp, table lookup, powers of v) and the transposition of the
partner. Changes:

- `ecpk::cart_block_deriv`: one call per shell pair and centre when neither function sits on the ECP centre and the
  local part is Gaussian or empty (otherwise the two old calls). Per primitive pair and channel one radial integral
  over the four blocks [a+ b][a- b][a b+][a b-]; each side keeps its own absolute tolerance, and all four segments
  must converge. Per radial node one projection pass per shell for its degrees l+1, l and l-1 (one rule, that of
  degree l+1 plus channel; rows packed and padded once). The l projection of the partner now runs on the larger rule
  (rounding-level change) and a side may take one more radial level because the other needs it.
- `project_points`: the weighted monomials have the degree as a compile-time constant (the powers stay in registers;
  same operations in the same order), and for an odd number of m (every channel) the padding column is not summed
  (channel l = 0: half the sums). Bit-identical; the `ecp` matrix is bit-identical to the old one.

Accuracy against the old path (RbH, CH3I, AuCl(PH3), iodobenzene; spherical and cartesian; screening off and default;
1 and 8 threads): largest gradient deviation 4.9e-17 of max|g| (CH3I cartesian), RbH cartesian and AuCl(PH3)
spherical bit-identical; 1 and 8 threads bit-identical; `ecp` matrices bit-identical. `properties.test_ecp`
(brute-force oracle) and `golden.test_golden_pyscf_ecp` pass.

`ab.sh`, suite `scf`, filter `ecp_gradient`, n = 10 paired rounds, AKL011 exclusive (Xeon Platinum 8160), old = integration-w5 ffdf112 plus
the bench cases of 092acbf (`bench/20261211-054649-i39-ecp-grad`), new / old with 95 % interval, times = minimum over rounds:

| Case (def2 ECP) | 1 thread | 8 threads | ms old -> new (1 thread) |
|---|---|---|---|
| RbH / def2-SVP (29 functions) | 0.726 [0.720, 0.733] | 0.763 [0.724, 0.804] | 32 -> 24 |
| CH3I / def2-SVP (55) | 0.690 [0.681, 0.700] | 0.698 [0.690, 0.707] | 387 -> 269 |
| AuCl(PH3) / def2-SVP (83) | 0.665 [0.662, 0.668] | 0.696 [0.685, 0.706] | 945 -> 630 |
| iodobenzene / def2-TZVP (266) | 0.709 [0.706, 0.713] | 0.700 [0.694, 0.706] | 4462 -> 3156 |

The night case 12 CH3I / def2-SVP (660 functions, same job): 0.693 [0.688, 0.698] and 0.694 [0.690, 0.698]. After
the change `ecp_gradient` / `ecp` on iodobenzene at 1 thread is about 2.4 (3156 ms here, 1312 ms in the matrix run
below on another node; was 3.1); the remaining factor
is the work itself (each shell projected at three degrees on the rule of the highest, plus four products per node).

`ecp` matrix (only the `project_points` changes, bit-identical), same suite with `--quick`, filter `scf/ecp `, n = 10,
AKL008 shared node (`bench/20261211-060042-i39-ecp-matrix`): iodobenzene 0.835 [0.831, 0.840] / 0.829 [0.819, 0.840]
(1 / 8 threads; 1571 -> 1312 ms), AuCl(PH3) 0.865 [0.856, 0.875] / 0.891 [0.865, 0.917], CH3I 0.875 [0.857, 0.893] /
0.903 [0.888, 0.918], RbH 0.939 [0.813, 1.086] (no difference) / 0.897 [0.860, 0.937].

## AKL007, 2026-12-11: RI three-centre derivative blocks in the consumer pattern (I40)

The end-to-end DUSK profile put `DerivEngine::coulomb` at 11.4 % (n-octane B3LYP/def2-TZVP SCF + gradient) and 9.7 %
(iodobenzene) of all samples. DUSK's RI-K gradient calls it per significant shell pair and auxiliary shell and takes all
nine centre blocks. New `scf` cases reproduce this pattern (`bench/scf_cases_rigrad.hpp`, def2-universal-jkfit):
`rigrad engine loop` (`DerivEngine` per thread, blocks contracted with a separable weight),
`rigrad ri_jk_gradient J+K` (library driver, core density), `ri3c classes` (per-class timing, one thread,
against libcint) and `ri3c libcint check`.

Profile (`prof.sh`, engine loop, water cc-pVTZ, benzene and n-octane def2-TZVP, 1 and 8 threads, 9879 samples), as
shares of `DerivEngine::coulomb`:
- Hermite -> AO products (`gemm_wt_e`): 29 %.
- Seeds (Boys and scaling, `make_seeds`): 14 %.
- Derivative assembly: 20 % in all (shifted copy of W1 for dC 8 %, transposes of the products 10 %, B = -(A + C) 1.5 %).
- Ket gather into W1: 9 %.
- One-centre data of the auxiliary, rebuilt per call: 5 %.
- Pair-key compare: 3 %.
- The rest, R recursion included: below 3 % each.

No screening runs in this path. Per class (`ri3c classes`), no (la lb|lc) class reaches 7 % (n-octane: 80 classes;
largest (ss|d) 6.2 %, (ss|s) 6.1 %, (ss|p) 6.1 %, 0.55-0.85 us per call). Time is spread over small K = 1 calls.

BITE against libcint (`int3c2e_ip1` for both pair orders plus `int3c2e_ip2`, the same triples, each call timed):
- whole loop: 0.31 (benzene, n-octane), 0.25 (water);
- dominant classes: 0.20-0.45;
- exception: (ss|g) at 1.09, driven by a single-primitive s with the six-primitive s of carbon and a g auxiliary
  (Ka Kb Kc = 1 6 1). That case takes 31.6 us against 6.9 us (4.6 times) but is 1.8 % of the benzene time and was
  not investigated.

Change in `core3`:
- The dC product reads W1 through the shift map (`gemm_wt_e_sh`) instead of a shifted copy.
- The products are written to the block with compile-time column counts (1, 3, 5, 6, 7, 9).
- The third centre (B = -(A + C), or A = -(B + C)) is written in the same pass.

Same products in the same order, so the blocks are bit-identical. Checked with FNV hashes of all output bits: 20.6 M
`DerivEngine` values (omega 0 and 0.3) and 7.6 M values of the single-use entry for all seven centre masks;
benzene def2-TZVP and cc-pVTZ with jkfit, spherical and cartesian.

`ab.sh`, n = 10 paired rounds, AKL008 shared node (16 cpus, Xeon Platinum 8160), old = 2c34b7b (integration-w5 plus
the bench cases), `bench/20261211-061809-i40-rigrad`, new / old with 95 % interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| engine loop n-octane/def2-TZVP | 0.907 [0.899, 0.916] | 0.908 [0.903, 0.912] |
| engine loop benzene/def2-TZVP | 0.910 [0.900, 0.920] | 0.914 [0.906, 0.922] |
| engine loop water/cc-pVTZ | 0.971 [0.877, 1.076] | 0.924 [0.916, 0.933] |
| `ri_jk_gradient` J+K n-octane | 0.942 [0.938, 0.946] | 0.945 [0.936, 0.953] |
| `ri_jk_gradient` J+K benzene | 0.944 [0.936, 0.952] | 0.947 [0.930, 0.966] |
| `ri_jk_gradient` J+K water | 0.948 [0.933, 0.963] | 0.977 [0.943, 1.012] |

The engine loop includes the bench's own contraction (about 14 % of its samples), so `DerivEngine::coulomb` alone
gains about 10-11 %.

## AKL007, 2026-12-11: `StoredJK::contract` shape-compiled block kernels (I41, backlog row 13)

The NoSpherA2 end-to-end profile (`audit/E2E_PROFILE_NOS.md`, XCW def2-SVP on tests/P1_test) spends 53.5 % in
`StoredJK::contract`. New bench case `StoredJK contract J+K P1_test/def2-SVP`: that molecule (23 atoms, 280
functions), threshold 1e-12 at storage and contraction as in DUSK, one symmetric density, J + K: 3.22 GB stored,
16.5 M quartets of 24.4 values on average. `prof.sh` (8 threads): the quartet update 62 %, J dot 11 %. Bytes read per
call over time: 1.9 GB/s at 1 thread and 13.6 GB/s at 8 threads (nominal 128 GB/s per socket): compute-bound, 4.3 ns
per stored value at 1 thread; the ket shape changes every 1.4 kets in Schwarz order (so per-quartet overhead counts).
Change: quartets of s, p and spherical d shells run a kernel compiled for the shape (81 instantiations): density
pieces gathered and J / K sums kept in registers per block, one update of the chunk buffer per block, FMA where the
target has it, the value address computed inline. Other shapes keep the general per-element update. Results differ
from the old order by at most 5.9e-15 of the output maximum (water cc-pVTZ, benzene / decane / P1_test def2-SVP,
ethane def2-TZVP; J, K, J + K, screening off, difference density, two non-symmetric densities; 110 outputs);
1 and 8 threads bit-identical; storage and file format unchanged. Steps (n = 3, P1_test 1 thread): register sums for
the ket shape 0.79, all four shapes fixed 0.77, FMA 0.73, inline address 0.71; tried and dropped: kets grouped by
shape in segments of 64 (0.89, locality of consecutive kets lost).

`ab.sh`, AKL008 exclusive node, n = 10, old = 2315884 (bench case only), `bench/20261211-072208-i41-final` and
`-072228-i41-final-sjk`; new / old with 95 % interval, time = median of the per-round minimum:

| Case | 1 thread | 8 threads |
|---|---|---|
| J + K P1_test def2-SVP | 0.708 [0.704, 0.711] (1.720 -> 1.218 s) | 0.725 [0.720, 0.730] (0.236 -> 0.171 s) |
| J + K benzene def2-SVP | 0.710 [0.707, 0.712] (95.8 -> 68.0 ms) | 0.691 [0.678, 0.705] (14.2 -> 9.8 ms) |
| J + K water cc-pVTZ | 0.771 [0.764, 0.779] | 0.852 [0.782, 0.929] |
| J / K only, benzene | 0.662 / 0.737 | 0.725 / 0.761 |
| J / K only, water | 0.698 / 0.811 | 0.910 / 0.896 |
| `nonsymmetric_k`, symmetric D, benzene / water | 0.670 / 0.770 | 0.697 / 0.846 |
| `nonsymmetric_k`, two non-symmetric D, benzene / water | 0.607 / 0.754 | 0.622 / 0.824 |
| `stored_jk contract D` / `dD` benzene | 0.669 / 0.682 | 0.707 / 0.710 |
| `stored_jk contract D` / `dD` water | 0.769 / 0.769 | 0.887 / 0.873 |
| `stored_jk build` benzene / water (unchanged code) | 1.001 / 0.994, no difference | 1.000 / 1.009, no difference |

All 30 contraction rows faster (every interval below 1), the four `build` rows inside their intervals. After the change:
2.6 GB/s at 1 thread and 18.8 GB/s at 8 threads on P1_test, still compute-bound, so float storage was not tried.

## AKL007, 2026-12-11: J-engine bench case resembling the NoSpherA2 RI fit (I42)

New `scf` cases `jdens gamma malbacNi/def2-SVP+jkfit` and `jdens gamma malbacNi/def2-TZVP+jkfit`
(`bench/scf_cases_jengine.hpp`, 1 and 8 threads): `contract_3c_density` with the Coulomb metric (J-engine) on the
malbac geometry of NoSpherA2 `tests/ECP_SF` (52 atoms; Pd replaced by Ni, data/basis ends at Kr), core-Hamiltonian
density, def2-universal-jkfit. TZVP: 1138 functions, 3061 auxiliary functions (the NoSpherA2 run B of
`audit/E2E_PROFILE_NOS.md`: 1133 / 3052). First timing (prof.sh build, AKL008 shared): TZVP 5.90 s (1 thread),
0.81 s (8 threads); SVP 2.14 s / 0.29 s.

### J-engine R tables with branch-sorted Boys lanes (I42, AKL007, 2026-12-11)

old = the bench commit above, new = `md::hermite_r_batch_scaled_sorted` in `lane_tables`, `wq` in the one-centre pair
data, vectorised padding zeroing (bit-identical gamma and J: fingerprints of both builds at 1 and 8 threads equal).
`ab.sh`, n = 10 paired rounds, exclusive nodes, new / old with 95 % interval:

| Case (`bench/20261211-073906-i42-final-scf`, AKL008) | 1 thread | 8 threads |
|---|---|---|
| `jdens gamma` malbacNi/def2-SVP+jkfit | 0.867 [0.858, 0.875] (2.04 -> 1.78 s) | 0.883 [0.873, 0.893] (0.276 -> 0.244 s) |
| `jdens gamma` malbacNi/def2-TZVP+jkfit | 0.891 [0.880, 0.903] (5.51 -> 4.95 s) | 0.899 [0.894, 0.904] (0.776 -> 0.695 s) |

Suite `contracted`, filter `jkfit` (`bench/20261211-073913-i42-final-ctr`, AKL011; bite time of each case, 1 / 8 / 32
threads): gamma decane/def2-SVP 0.919 / 0.915 / 0.937, J(c) decane 0.909 / 0.921 / 0.921, gamma benzene/def2-TZVP
0.966 / 0.945 / 0.946, J(c) benzene 0.963 / 0.963 / 0.928, RI fit decane 0.941 / 0.968 [0.928, 1.009] / 1.020
[0.952, 1.092] (the last two inside the interval; the fit adds the metric and solve). 26 faster, 0 slower, 4 no
difference. Rejected in the same item (quick n = 3 runs against the same old side): gamma accumulation shell-major
instead of group-major (TZVP 0.915 / 0.922 against 0.898 / 0.894 without it) and software prefetch of the auxiliary
pair data in `for_jchunks` (0.908 / 0.917).

### J-engine per-auxiliary-shell tables and gamma scatter (I44, AKL007, 2026-12-11)

Profile of the I42 head (`prof.sh`, malbacNi/def2-TZVP + jkfit, 1 and 8 threads in one job; shares of the samples
under `run_gamma_jengine`): R tables (Boys + recursion) 45 %, `jd_tile` 11 %, bookkeeping per (bra pair,
auxiliary shell) about 30 %: gamma scatter through the ket table about 10 %, classification and chunking in
`for_jchunks` 6 %, slot gather in `lane_tables` (pointer to every auxiliary shell's pair data) about 6 %,
`aux_list` + `compute_block` 4.4 %, lane set-up (one division and one square root per lane) about 4 %.
Change: `kernel::JAuxSet` (`make_jaux_set`; l, kind, slot offsets, exponent / centre / wq per primitive slot, offsets)
is built once per `contract_3c_*` call and the kernels take indices into it (new overloads of `coulomb_3c_jdens` /
`coulomb_3c_jpot`; the list overloads build the same tables in the workspace once per call). A run of consecutive
shells is used in place, other selections are gathered from the compact arrays. With screening, gamma orders each l
group by Q_P descending, so that the shells a pair keeps are a prefix of every group and `aux_sel` stops at the first
failing shell (same decisions as `compute_block`; gamma elements do not depend on the list order); J keeps `xorder`
(Vh accumulates in list order). The gamma scatter runs per group over the ket-table entries with the shells of the
chunk innermost (the same terms in the same order per element; before: per shell 1-3 entries). gamma and J
bit-identical to I42 (fingerprints of both builds at 1 and 8 threads equal; unit test: set overloads equal the list
overloads bit for bit for sorted, unsorted and sparse selections). Profile after (same job layout): R tables 58 %,
`jd_tile` 14 %, gamma scatter about 8 %, `for_jchunks` 4 %, lane set-up about 4 %, `view_chunk` 2 %, `aux_sel` 1 % (about 20 % bookkeeping of a smaller total).
Rejected (quick n = 3 runs, shared node): accumulating gamma function-major in a register (terms in group order,
`fbeg` / `fg` / `fv` tables) against the tables with the group-major loop: geometric mean 1.016, SVP 1 thread 1.021
[1.004, 1.039], the other three cases inside the interval.

`ab.sh` n = 10, old = I42 head (0081c2d), new / old with 95 % interval, shared nodes (exclusive ones were > 1 h away):

| Case (`bench/20261211-084418-i44-final-scf`) | 1 thread | 8 threads |
|---|---|---|
| `jdens gamma` malbacNi/def2-SVP+jkfit | 0.791 [0.778, 0.805] (2.05 -> 1.62 s) | 0.780 [0.648, 0.939] (0.398 -> 0.310 s) |
| `jdens gamma` malbacNi/def2-TZVP+jkfit | 0.785 [0.777, 0.793] (5.80 -> 4.57 s) | 0.689 [0.590, 0.804] (1.30 -> 0.904 s) |

Suite `contracted`, filter `jkfit` (`bench/20261211-084422-i44-final-ctr`, 1 / 8 threads; the 32-thread cases ran on
16 shared cpus and are not used): gamma decane/def2-SVP 0.805 [0.777, 0.834] /
0.823 [0.711, 0.952], gamma benzene/def2-TZVP 0.846 [0.801, 0.892] / 0.895 [0.804, 0.997], J(c) decane 0.849 [0.839, 0.859] /
0.882 [0.729, 1.068], J(c) benzene 0.906 [0.849, 0.967] / 0.938 [0.870, 1.011], RI fit decane 0.841 [0.792, 0.893] /
0.864 [0.795, 0.940]. 18 faster, 0 slower, 12 no difference (all of them 8 or 32 threads on the shared node).
Quick n = 3 run of the second step (shared node): the scatter order against the tables alone 0.941-0.948 (3 faster,
TZVP 8 threads inside the interval).

### J-engine density side: stage-l_c R tables for spherical kets (I45, AKL007, 2026-12-11)

Measured first (rdtsc per chunk in `jdens_chunk`, I44 head, malbacNi/def2-TZVP + jkfit, 1 thread, head node): view /
lane set-up / Boys / recursion are 76 % of the J-engine time; the cost per lane grows with L0 = Lb + lc mainly through the
Boys orders (about 20 + 12 L0 reference cycles per lane up to L0 = 6), not through the recursion itself. Lanes:
lc = 0 37 %, 1 31 %, 2 20 %, 3 6 %, 4 3 %; Lb <= 3 95 %. Ruled out: sharing R across auxiliary shells or bra pairs
(def2-universal-jkfit has no exponent shared between l on one centre; bra pairs have distinct P).
Change: a spherical ket of l = lc has Hermite components of degree lc only and its ket-table row is a solid harmonic, so
by Hobson's theorem and Leibniz's rule gamma needs only the stage-lc table R^{(lc)}_h, |h| <= Lb (Boys orders lc..L0:
new `math::boys_batch_simd_range`, bit-identical to the rows of `boys_batch_simd`; `md::hermite_r_batch_scaled_sorted_m0`)
plus a contraction W[h1] = sum binom(h1+h2, h1) D[h1+h2] R^{(lc)}_{h2}, Qt[a] = sum W[h1] x^(a-h1)/(a-h1)! per lane
(`jdens_hobson`; compile-time tables, all loops unrolled, for Lb <= 3, lc <= 4). lc = 0, cartesian kets, omega != 0 and
the potential side (J) are unchanged. Not bit-identical: max|gamma_new - gamma_old| / max|gamma| = 3.4e-16 (SVP),
1.0e-15 (TZVP) on the same machine (dumped vectors); gamma bit-identical between 1 and 8 threads (bench fingerprints).
Unit tests: Boys range equals the full batch bit for bit; stage-m0 tables against `hermite_r_from_seeds` within 1e-13 per
level; `test_jengine` (J-engine vs AO blocks, l_aux <= 8, 1e-12) unchanged and passing.

`ab.sh` n = 10, old = integration-w7 (4215677), new / old with 95 % interval, exclusive nodes:

| Case (`bench/20261211-102451-integration-w7-vs-i45-jengine-r-scf`, AKL008) | 1 thread | 8 threads |
|---|---|---|
| `jdens gamma` malbacNi/def2-SVP+jkfit | 0.859 [0.855, 0.862] (1.448 -> 1.245 s) | 0.867 [0.861, 0.874] (0.199 -> 0.175 s) |
| `jdens gamma` malbacNi/def2-TZVP+jkfit | 0.847 [0.843, 0.850] (3.964 -> 3.388 s) | 0.859 [0.850, 0.868] (0.557 -> 0.493 s) |

Suite `contracted`, filter `jkfit` (`bench/20261211-102630-integration-w7-vs-i45-jengine-r-contracted`, AKL018, 1 / 8 / 32
threads): gamma benzene/def2-TZVP 0.900 [0.870, 0.931] / 0.910 [0.877, 0.944] / 0.942 [0.899, 0.987], gamma
decane/def2-SVP 0.903 [0.890, 0.916] / 0.912 [0.906, 0.918] / 0.869 [0.713, 1.061], RI fit decane 0.919 [0.903, 0.935] /
0.975 [0.916, 1.038] / 1.013 [0.908, 1.130], J(c) (unchanged code) 0.994-1.031, all inside the interval. 12 faster, 0
slower, 18 no difference. Head-node check of the generic (runtime-table) kernel alone before the compile-time tables:
TZVP 1 thread about 0.93.

## AKL007, 2026-12-11: `StoredJK::contract` per-row kernels (I46, backlog row 13)

J and K were already one pass per stored block (J then K on the same block, the values read from L1 the second
time). Hardware counters (perf_event_open in a scratch build, P1_test J + K, 1 thread, AKL008): IPC 2.06, 570
instructions per quartet, of which about 270 are the kernel arithmetic (static count of the 81 kernels weighted by
the quartet shape histogram: 15.6 M quartets, 69 % of them with at most 15 values); 55 % retiring, 12 % front-end
bound, 7 % bad speculation, 8.5 % of cycles stalled on memory. The other half was per-quartet overhead: the flags,
threshold and row data reloaded through the lambda captures, address set-up of the density loop, and a call of a
per-run kernel every 1.4 kets. Change: with one symmetric density and the values in memory, each bra row of s / p /
d shells runs in one out-of-line function per bra shape (`row_one`, 9 instantiations) that holds the row data in
locals and jumps per quartet into the nine ket-shape kernels inlined there (a precomputed shape byte per ket pair).
The arithmetic is that of the previous kernels: all 110 outputs of the I41 comparison set (water cc-pVTZ, benzene /
decane / P1_test def2-SVP, ethane def2-TZVP; J, K, J + K, screening off, difference density, two non-symmetric
densities; 1 and 8 threads) bit-identical to the old build, 1 and 8 threads bit-identical. Storage and file format
unchanged; several densities, non-symmetric densities and streamed values keep the per-run kernels.

Tried and not kept (quick runs, n = 2-3, P1_test J + K): exchange update as element-wise FMAs over the whole ket
row with the density spread over the lanes (worst deviation 1.8e-16) 1.005 / 0.995, no difference: clang already
SLP-vectorises the old kernels, and the lane form needs more instructions (pppp 813 against 465); software prefetch
of the values 2 KB ahead, every line 1.09 / 1.10 slower, one line per quartet 1.02 / 1.04; values read from an
L2-resident window instead of the 3.2 GB store (diagnostic, wrong results) 0.91, so memory is not the limit; J / K
mode as a template parameter (27 row functions) 0.790 / 0.781 against 0.782 / 0.808 without, no difference.

`ab.sh`, AKL009 / AKL010 shared nodes (load about 65), n = 10, old = integration-w7 4215677,
`bench/20261211-104031-i46-final` and `-104046-i46-final-sjk`; new / old with 95 % interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| J + K P1_test def2-SVP | 0.809 [0.787, 0.831] (1.390 -> 1.111 s) | 0.824 [0.774, 0.878] (0.216 -> 0.172 s) |
| J + K benzene def2-SVP | 0.897 [0.868, 0.928] (77.6 -> 68.3 ms) | 0.857 [0.813, 0.904] |
| J / K only, benzene | 0.780 / 0.785 | 0.853 / 0.800 |
| J + K water cc-pVTZ | 0.929 [0.877, 0.983] | 0.945 [0.898, 0.996] |
| J / K only, water | 1.072 [0.880, 1.307] no difference / 0.938 | 1.037 [0.873, 1.231] no difference / 0.936 |
| `nonsymmetric_k`, symmetric D, benzene / water | 0.810 / 0.940 | 0.800 / 0.944 (no difference) |
| `nonsymmetric_k`, two non-symmetric D, benzene / water (unchanged path) | 1.014 / 1.021, no difference | 1.039 / 1.059, no difference |
| `stored_jk contract D` / `dD` benzene | 0.794 / 0.787 | 0.786 / 0.798 |
| `stored_jk contract D` / `dD` water | 0.917 / 0.914 | 0.957 / 0.924 |

23 of 30 rows faster, none slower. Quick exclusive-node run (AKL008, n = 3): P1_test 0.782 [0.766, 0.799] and
0.808 [0.756, 0.864].
The slab was first allowed the size of the scratch it fills (per-thread scratch up to twice the old
bound); it is now capped at an eighth of that bound (or one maxdim^4 block), which changes neither case's grouping
(cap >= nbf for every ket shell). Re-run benzene (ia\|jb), n = 10, AKL010 shared node at load 24-26
(`bench/20261211-131038-i35-moeri-cap`): 0.872 [0.850, 0.894] at 1 thread, 0.886 [0.855, 0.918] at 8; same code
path for this case, so the 1-thread difference to 0.797 is the busier node.
Follow-up (review): the Q_P sort used `>` on the keys, undefined behaviour in `std::stable_sort` if a Q_P is NaN.
`gamma_aux_before` (`drivers/jaux_screen.hpp`) orders NaN keys last in their l group; the prefix scan stops before
them, so they are skipped as before. Fingerprints unchanged (`bench/20261211-131220-i44-nanfix-fp`, n = 1, 1 and 8
threads); no timing change expected (one comparison per sort step, once per call).

## AKL007, 2026-12-11: `StoredJK::contract` at 8 threads: not bandwidth-bound, fold lock (I48, backlog row 13)

Question (`audit/E2E_W8.md`, "W8 breakdown"): in the NoSpherA2 XCW P1_test run the contraction had efficiency 0.70
at 8 threads (busy-time inflation 1.42, barrier idle 1.1 %); is it bound by the stream of stored integrals? Scratch
probe (not committed): the P1_test molecule (280 functions, 3.2 GB stored, threshold 1e-12), J + K, hardware
counters by perf_event_open inherited by the OpenMP workers (user mode; `KMP_BLOCKTIME=0`, so idle workers sleep and
are not counted), getrusage, exclusive AKL008 / AKL011, minimum of 5 calls. "Cycles" is the user-mode cycle sum over
all threads relative to 1 thread; "L3 miss" the share of cycles stalled on an L3 miss.

| Density, placement | Threads | Time s | Read GB/s | Clock GHz | Cycles | L3 miss | Efficiency |
|---|---|---|---|---|---|---|---|
| core density | 1 | 0.955 | 3.4 | 3.60 | 1 | 3.3 % | - |
| core density | 8 | 0.137 | 23.5 | 3.33 | 1.02 | 6.2 % | 0.87 |
| core density, `OMP_PROC_BIND=close OMP_PLACES=cores` | 8 | 0.131 | 24.6 | 3.30 | 0.97 | 3.6 % | 0.92 |
| core density | 16 | 0.075 | 43.0 | 3.26 | 1.06 | 7.1 % | 0.80 |
| core density, 4 cores + their hyperthreads | 8 | 0.225 | 14.3 | 3.33 | 1.67 | 1.6 % | 0.53 |
| 1e-2 D cos(0.3 (a + b)) | 8 | 0.117 | 27.6 | 3.33 | 1.02 | 6.3 % | 0.89 |
| 1e-4 D cos(0.3 (a + b)) | 8 | 0.101 | 31.9 | 3.33 | 1.05 | 8.4 % | 0.83 |
| 1e-6 D cos(0.3 (a + b)) | 8 | 0.089 | 36.4 | 3.34 | 1.03 | 8.4 % | 0.70 |

A plain parallel sum over an array of the same 3.2 GB reads 6.7 GB/s at 1 thread, 45.6 at 8 and 71.8 at 16. The
contraction reads the store at half that rate and still scales to 16 threads: the stream is not the limit (as the
I46 L2-window diagnostic found at 1 thread), so cache blocking or fewer passes over it cannot pay (J and K already
use each block once, and software prefetch was 1.02-1.10 slower in I46). With the core density the 8-thread loss is
the all-core turbo clock (3.60 -> 3.33 GHz, factor 1.08) plus 2 % more cycles. Placement matters far more: 8 threads on
4 cores with their hyperthread siblings take 1.65 times as long, which is how the unbound run on a shared node
(job 2199861, `-c 16`) can show a busy-time inflation of 1.42.

The difference-like densities, the regime of the incremental Fock builds that make up most of the 98 calls of the
NoSpherA2 run (0.42 s per call at 1 thread there, 0.50 s at 1e-6 here), lost efficiency without more user cycles: at
1e-6, 8 x wall = 0.708 thread-s against 0.548 user thread-s, so threads were blocked. Timers in a scratch build, 8
threads: chunk compute 0.55 thread-s (1 thread 0.52), `OrderedFold::acquire` 0.03-0.04, `submit` 0.09-0.10, of which
the folding itself (timed inside the fold) only 0.008; 5200 page faults per call against about 1000 at 1 thread.
Cause: `acquire` allocated and value-initialised a new 0.94 MB chunk buffer (230 page faults) while holding the
fold mutex. Under this screening the late chunks are short, so many finished buffers wait for in-order folding, new
buffers are allocated in every call (the fold is per call), and every thread handing in or taking a buffer waited.

Change: `OrderedFold::acquire` allocates outside the lock (all users: `build_jk`, `Contract3`, `StoredJK`).
`StoredJK` folds only the parts of a chunk buffer the chunk can write (J of its bra pairs and of its rows' ket
prefixes, the K rows of its bra shells: on P1_test 60 % of J and 47 % of the K rows on average) and the folder clears
them, so buffers need no zeroing pass (`PartFold` in `stored_jk.cpp`). Results bit-identical: the 110 outputs of the
I41 comparison set (water cc-pVTZ, benzene / decane / P1_test def2-SVP, ethane def2-TZVP; J, K, J + K, screening off,
difference density, two non-symmetric densities; 1 and 8 threads) equal those of the old build (a skipped addition
of +0.0 cannot change a sum that starts at +0.0). Probe, 1e-6, 8 threads, two rounds: old 0.0923 / 0.0909 s, lock
change alone 0.0767 / 0.0736, both 0.0725 / 0.0722; core density and 1e-4 unchanged within 3 %, 1 thread unchanged.
New bench case `StoredJK contract J+K dD 1e-6 P1_test/def2-SVP` (the base tree got the same case,
`claude/i48-storedjk-bw-base` e998053).

`ab.sh`, AKL011 shared node (an exclusive one would have started after more than 1 h), n = 10, old = integration-w9
7e810cf plus the bench case, `bench/20261211-161923-i48-sjk`; new / old with 95 % interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| J + K dD 1e-6 P1_test def2-SVP | 0.992 [0.985, 1.000] (0.487 -> 0.481 s) | 0.815 [0.805, 0.826] (0.0833 -> 0.0678 s) |
| J + K P1_test def2-SVP | 0.993 [0.985, 1.001] (0.941 -> 0.935 s) | 0.990 [0.979, 1.002] (0.131 -> 0.130 s) |
| J + K benzene def2-SVP / water cc-pVTZ | 0.988 / 0.989 | 0.984 / 0.958 |
| J only, K only, `nonsymmetric_k` rows (benzene, water) | 0.986-0.994, water J only 1.048 [1.021, 1.076] slower (1.64 -> 1.71 ms) | 0.922-0.992 |

20 of 24 rows faster, 3 no difference, 1 slower (the 1.6 ms water J-only call at 1 thread). Repeat on an
exclusive node (AKL008, n = 10, filter `StoredJK contract J`, `bench/20261211-163251-i48-wj`): water J only 1 thread
1.013 [0.986, 1.041] (1.55 -> 1.57 ms), no difference, so the 1.048 was shared-node noise and the written-range
bookkeeping costs nothing measurable on tiny problems; the other 11 rows 0.800-0.995 (J + K dD 1e-6 P1_test 8 threads
0.800 [0.795, 0.806], water J + K / J 8 threads 0.849 / 0.891, benzene 0.972-0.990, P1_test core density and all 1-thread
P1_test rows no difference).
8-thread efficiency of the difference-density case 0.73 -> 0.89. `build_jk` (shares the `OrderedFold` change), exclusive AKL008, n = 10, `bench/20261211-162516-i48-bjk`: the four
`build_jk nonsymmetric_k` rows (benzene def2-SVP, 1 and 8 threads) 1.001-1.010, three inside the interval, one
1.007 [1.001, 1.014]: no change beyond 1 % (one symmetric core density: few buffers wait, few are allocated).

## AKL007, 2026-12-11: density-weighted screening of the RI 3c derivative contraction (I50, backlog row 26)

Question: does the contraction behind `DerivEngine::coulomb` (11.4 % of the DUSK n-octane SCF + gradient profile, 9.7 % of
iodobenzene, `audit/E2E_PROFILE.md`) skip (pair, P) triples by the density weight? BITE's contractions do
(`coulomb_3c_gradient`, `ri_jk_gradient`: Schwarz x block sum of the weight, default `Screening`); the profiled calls come
from DUSK's own RI-K loop (`src/scf/gradient.cpp` `ri_exchange_gradient`), which calls the engine for every significant pair
and every auxiliary shell. Measured in an instrumented scratch copy of DUSK built against this tree (`audit/i50`, consumers
untouched), n-octane / def2-TZVP B3LYP + def2-universal-jkfit, DUSK's `integral_threshold` 1e-12, converged SCF density:

| skip test | triples skipped | engine time skipped |
|---|---|---|
| ideal: $|w|\max|\partial(ab|P)|\sum|\Gamma| < \tau$ (exact block maximum, not usable in practice) | 21.0 % | 23.9 % |
| rigorous: $|w|\,B_{abP}\sum|\Gamma| < \tau$ with `coulomb_3c_deriv_bounds` | 13.0 % | 13.8 % |
| BITE `ri_jk_gradient` three-index pass (all pairs, same rule family) | 23.9 % of its blocks | 3c pass 0.68 s against 0.86 s unscreened at 8 threads (5.06 / 6.30 s at 1 thread) |

Ideal skip fractions at 1e-10 / 1e-11 / 1e-13 / 1e-14: 35.5 / 27.3 / 16.0 / 12.0 % of the triples.

A/B in that DUSK copy, same binary, test off / on (`I50_SKIP`), n = 10 paired runs alternating the order, shared node
(16 cpus), skip / full with 95 % interval:

| | 1 thread | 8 threads |
|---|---|---|
| `ri_exchange_gradient` wall (incl. the bounds) | 0.893 [0.889, 0.896] (5.75 -> 5.14 s) | 0.901 [0.898, 0.904] (0.952 -> 0.856 s) |
| DerivEngine::coulomb time (thread sum) | 0.863 [0.860, 0.867] | 0.869 [0.866, 0.872] |
| whole dusk_cli run (SCF + gradient) | 0.983 [0.978, 0.989] (41.6 -> 40.9 s) | 0.991 [0.984, 0.997] (7.73 -> 7.64 s) |

Max gradient difference test on / off 9.7e-12 (max |g| 1.8e-2), between two unscreened runs 2.3e-15. The
bounds cost 0.21 s at 1 thread, 0.03 s at 8 threads. Library code paths are unchanged: `ab.sh` (old = integration-w9 7e810cf), rigrad cases:
n-octane engine loop 0.995 [0.992, 0.998] / 0.993 [0.982, 1.005], `ri_jk_gradient` J+K 0.998 [0.994, 1.003] / 0.993 [0.984, 1.001] at 1 / 8 threads; all 12 cases (water, benzene, n-octane): 3 faster (0.985 to 0.995, code layout), 9 no difference, none slower (n = 10, exclusive AKL018, `bench/20261211-170007-i50-rigrad`).

## AKL007, 2026-12-11: ECP radial rounding floor and start level (I52, backlog row 11)

Correctness change (`verification.md`, "ECP radial quadrature at its rounding floor"): the radial rules of a single term
accept, at their last level only, a result whose last two changes lie below the rounding floor. `ab.sh`, suite `scf`,
`--quick`, filter `scf/ecp`, n = 10, AKL008 exclusive, old = integration-w10 7a3498f
(`bench/20261211-195937-i52-ecp3`): geometric mean 0.998, 14 of 16 cases no difference, iodobenzene
`ecp_gradient` 8 threads 0.978 [0.968, 0.987], AuCl(PH3) `ecp_gradient` 1 thread 1.016 [1.010, 1.021]. Two earlier
versions with the floor computed inside `radial()` (in the SIMD node loop, then in a pass after it) measured 1.4 to
3.0 % slower in 3 and 7 of the 16 cases although that code never ran in these molecules; the floor is now an
out-of-line function and `plateau` a template parameter of `radial()`.

Start level (audit item 6, not changed): radial integrals by converged level, 1 thread (the minimum is two levels,
32 and 64 points):

| case | 64 points | 128 points | more |
|---|---:|---:|---:|
| `ecp_gradient` iodobenzene def2-TZVP | 82 % | 18 % | 0 |
| `ecp` iodobenzene def2-TZVP | 84 % | 16 % | 0 |
| `ecp` CH3I def2-SVP | 80 % | 20 % | 0 |
| `ecp` / `ecp_gradient` AuCl(PH3) def2-SVP | 88 % | 12 % | 0 |

An oracle that started the 128-point integrals at 64 points would save 32 of 224 node evaluations for them, 5 % of
all node evaluations (the projections at the nodes are the cost of the kernel). No cheap predictor exists: the
width of the interval in units of the narrowest envelope, (hi - lo) sqrt(2 p_max), is 16 to 64 for the 128-point
integrals and 11 to 91 for the others; every bin (factor sqrt 2) from 16 to 64 holds 9 to 26 % 128-point integrals
(iodobenzene gradient), and starting such a bin at 64 points costs 192 instead of 96 node evaluations for the rest. The need for the third rule comes from the
angular projections v(r), not from the envelope. Not pursued (gain below the 2 % threshold even with an oracle at
the level of a whole SCF or gradient run).

## AKL007, 2026-12-11: ECP radial node offsets without cancellation (I54, backlog row 11)

Correctness change (`verification.md`, "ECP radial rules that agreed by chance"): the offsets of a radial node from
the envelope centre and the shell distances are formed from the rule's midpoint, (mid - c) + h, instead of r - c.
`ab.sh`, suite `scf`, `--quick`, filter `scf/ecp`, n = 10, AKL011 exclusive, old = claude/i52-ecp-radial 49bb35c
(`bench/20261212-000948-i54-ecp2`): geometric mean 0.999, 15 of 16 cases no difference, CH3I `ecp_gradient`
8 threads 1.015 [1.000, 1.031]. The cases of the review: iodobenzene `ecp` 1.006 [0.993, 1.019] (1 thread) /
1.008 [0.992, 1.024] (8), `ecp_gradient` 1.001 [0.976, 1.027] / 1.001 [0.990, 1.012]; AuCl(PH3) `ecp` 1.002
[0.995, 1.010] / 1.003 [0.995, 1.011], `ecp_gradient` 0.999 [0.994, 1.004] / 0.999 [0.990, 1.008]. A first version
that stored the offsets h of all nodes in a stack array next to r (`bench/20261211-235535-i54-ecp`, bit-identical
results) measured iodobenzene `ecp` 1 thread 1.020 [1.010, 1.030] and `ecp_gradient` 8 threads 1.021 [1.006, 1.036]
(geometric mean 1.005); h is now recomputed as half x_i where the node is evaluated (the same product).

## AKL007, 2026-12-12: Engine 2c bra one-centre data cached (I56)

`Engine::coulomb(a, b)` keeps the one-centre data of the last bra shell (value-keyed); the ket side is built per call.
New case `scf/engine2c loop malbacNi/def2-universal-jkfit` (3061 auxiliary functions, the NoSpherA2 `compute2C` loop:
one Engine per thread, j >= i for a fixed bra, both triangles scattered). `ab.sh`, suite `scf`, filter `scf/engine2c`,
n = 10, AKL008 exclusive, old = 432bbe4 (integration-w11 3b5a79f + the bench case), `bench/20261212-003418-i56-engine2c`:

| case | new/old | 95 % interval |
|---|---:|---:|
| engine2c loop, 1 thread | 0.895 | [0.893, 0.897] |
| engine2c loop, 8 threads | 0.931 | [0.923, 0.939] |

(P|Q) fingerprint `3275553f641d1fa5` for old and new at 1 and 8 threads (bit-identical).
End to end, NoSpherA2 run B of `audit/E2E_W10.md` (malbac RI fit + ECP gbw, `-acc 1`, 8 threads; consumer unmodified,
built against 432bbe4 (old) and this change (new), `build/e2e-i56-runs`), 10 rounds alternating order,
AKL008 exclusive: median 0.797 s old, 0.793 s new, paired ratio 0.995 [0.984, 1.006] (no difference resolvable; the 2c
loop is about 5 % of that run).

## AKL007, 2026-12-12: `ao_values` third derivatives (S6-14)

`ao_values(deriv = 3)` (20 components, for a GGA XC Hessian) against `deriv = 2` in the same binary, new cases
`scf/ao_d3 <system> <all|list> @<N>t vs d2` (the 256-point blocks of part 1, OpenMP over the blocks, schedule(dynamic,
1), 4 passes per run, minimum of 7 runs, the two orders interleaved). `ab.sh` with the same tree on both sides (3
rounds each, so 6 runs per case), AKL011 exclusive, `bench/20261212-034019-s614-d3-timing2`; time per point and
function (minimum over the 6 runs) and the range of the per-run ratio:

| case | d3 ns/(pt*bf) | d2 ns/(pt*bf) | d3/d2 |
|---|---:|---:|---|
| benzene def2-TZVP, all functions, 1 thread | 29.1 | 13.4 | 2.17 to 2.33 |
| benzene def2-TZVP, shell lists, 1 thread | 29.9 | 13.1 | 2.26 to 2.32 |
| benzene def2-TZVP, all functions, 8 threads | 4.65 | 1.86 | 2.47 to 2.58 |
| benzene def2-TZVP, shell lists, 8 threads | 4.61 | 1.83 | 2.50 to 2.57 |
| benzene cc-pVQZ, all functions, 1 thread | 29.8 | 13.1 | 1.92 to 2.34 |
| benzene cc-pVQZ, shell lists, 1 thread | 30.6 | 13.4 | 2.25 to 2.34 |
| benzene cc-pVQZ, all functions, 8 threads | 5.15 | 2.06 | 2.45 to 2.55 |
| benzene cc-pVQZ, shell lists, 8 threads | 5.46 | 2.11 | 2.50 to 2.60 |

Order 3 writes twice the output of order 2 (20 against 10 components) and costs about 2.3 times as much at 1 thread,
2.5 to 2.6 times at 8 threads (more store traffic per thread). No speed pass of its own (backlog row 1, `shortcut:` in
`src/core/ao_grid.cpp`). The first ten components of every block at order 3 equal order 2 bit for bit (memcmp in the
bench, all blocks).

Orders 0 to 2 unchanged. `ab.sh`, suite `scf`, filter `ao_values` (the 30 pinned single-thread cases of part 1 and the
10 water18 thread cases), n = 10, exclusive nodes:

| A/B | 1 thread (AKL008) | 8 threads (AKL011) |
|---|---|---|
| first version (d3 inside `ao_grid.cpp`) against 2c29e4f with its own bench | geomean 1.013; 4 faster / 18 slower / 18 no difference, up to 1.03 | geomean 1.006; 3 / 13 / 24 |
| final (d3 in `ao_grid_d3.cpp`) against 2c29e4f with the S6-14 bench | geomean 1.002; 3 / 7 / 30 | geomean 1.001; 4 / 5 / 31 |
| placebo: 2c29e4f with the S6-14 bench against 2c29e4f with its own bench (identical library code) | geomean 1.002; 2 / 10 / 28, up to 1.024 | - |

Every d0-d2 function of the first version had the instructions of 2c29e4f except the dispatcher (its inlined d0/d1
loops changed block layout), but the d3 code sat between them and moved them by 15.7 KB; final: the d0-d2 object code
of `ao_grid.cpp` is the instruction sequence of 2c29e4f (disassembly diff empty for the dispatcher, `eval<2>`,
`plan_exp`, `batch_loop_reuse<0..2>`), at the same addresses modulo 32 bytes in the bench binary. Outside the
intervals in the final runs: water cc-pV6Z 1.009 to 1.026 (all six cases, both thread counts), benzene cc-pVQZ d1/d2
lists 0.980 to 0.986 (faster), water18 `buf @1t` 1.021 [1.007, 1.035] at 1 thread but 0.990 [0.983, 0.997] at 8,
`fresh @8t` 1.031 [1.009, 1.054] (8). The placebo, whose library code is identical, moves cases by the same amounts
(def2-TZVP d2 lists 1.024 [1.018, 1.031]), so these are code placement on Skylake-SP, not the change.
Raw rounds: `bench/20261212-031744-s614-ab2-t1`, `bench/20261212-031745-s614-ab2-t8`,
`bench/20261212-034018-s614-placebo-t1`, first version `bench/20261212-024145-s614-ab-t1`, `-024753-s614-ab-t8`.

## AKL007, 2026-12-12: J-engine potential side, stage-l_c R tables for spherical kets (I61)

Measured first (bench commit a825fc9, new `scf` cases `J(c)` and `RI-J`, AKL008 shared node, 1 / 8 threads): one RI-J
Coulomb build of an SCF iteration (`DensityFitter::coulomb_matrix`, metric factorised outside: gamma + solve + J(c))
on malbacNi + def2-universal-jkfit takes 3.03 / 0.41 s (def2-SVP) and 8.50 / 1.18 s (def2-TZVP); J(c) is 1.70 / 0.23 s
and 4.83 / 0.63 s of it, i.e. 56 / 55 % (SVP) and 57 / 54 % (TZVP); gamma 43-44 %, the solve about 1 %.
Change: the transpose of I45's `jdens_hobson` (`jpot_hobson`): spherical kets with l_c >= 1 at omega = 0 use the
stage-l_c table R^{(l_c)}_h, |h| <= L_b only; per chunk the coefficients are folded into C_a = a! sum_f Int[f][a] c_f,
per lane Y[h1] = sum_a C_a x^(a-h1)/(a-h1)! and Vh[h] += sum_{h1+h2=h} binom(h, h1) Y[h1] R^{(l_c)}_{h2} (the W terms
grouped by box; compile-time kernel `HobPK` for L_b <= 3, l_c <= 4, runtime tables above). The I42 / I44 book-keeping
applies unchanged (branch-sorted Boys lanes via `hermite_r_batch_scaled_sorted_m0`, `JAuxSet` views); the J-mode
screening still tests every shell (per-shell weights, no prefix). Cartesian kets, l_c = 0 and omega != 0 keep the
full-table path. Not bit-identical: max|J_new - J_old| / max|J| = 1.6e-16 (malbacNi SVP), 1.5e-16 (TZVP), 1.1e-16
(decane SVP), dumped vectors of both builds on the same node (`BITE_BENCH_DUMP`); J bit-identical between 1 and 8
threads (fingerprints); gamma unchanged (bit-identical dumps). New unit test: J row by row against the density
side's gamma of unit pair densities (<= 3.3e-15 of sum |terms|) and against AO blocks (<= 3.7e-14 of max|J|),
l_aux 0-6, spherical / cartesian, omega 0 / +-0.4.

`ab.sh` n = 10, old = a825fc9 (bench cases only), new = I61, exclusive node, new / old with 95 % interval
(median of the per-round minimum times):

| Case (`bench/20261212-091427-i61-jc-hobson-scf`, AKL011) | 1 thread | 8 threads |
|---|---|---|
| `J(c)` malbacNi/def2-SVP+jkfit | 0.875 [0.871, 0.879] (1.579 -> 1.385 s) | 0.869 [0.864, 0.875] (0.219 -> 0.190 s) |
| `J(c)` malbacNi/def2-TZVP+jkfit | 0.875 [0.869, 0.882] (4.376 -> 3.829 s) | 0.878 [0.872, 0.884] (0.608 -> 0.533 s) |
| `J(c)` decane/def2-SVP+jkfit | 0.903 [0.898, 0.908] (0.164 -> 0.148 s) | 0.911 [0.905, 0.917] (0.0240 -> 0.0219 s) |

6 faster, 0 slower. With J(c) at about 55 % of the RI-J build, the build itself gains about 7 %.

### J-engine Hobson form capped at bra L <= 6, lc <= 6 (I61b, AKL007, 2026-12-12)

Review finding (rv9, `scratch/rv9`): the Hobson form of both sides (I45 gamma, I61 J) loses accuracy at high l against
the dense (ab|c) kernel: la = lb = 10, lc = 9, auxiliary shell on a bra centre J 2.0e-9 (full table 5.6e-12); la = lb
= 6, lc = 9-10 2e-11 (5e-12); random seed 71 (orbital l <= 10, aux l <= 8) 1.55e-12 (8.6e-14). Probes
(`agents_tmp/i61b`, builds with and without the Hobson path, J and gamma vs dense; every la >= lb <= 10, lc 1-10,
random single primitives with exponents 0.08-25 and the auxiliary shell 0 / 0.7 / 2 bohr from A; exponent grids
0.05-100 for fixed l): the error grows mainly with the bra L = la + lb (more and larger binomial terms
binom(h, h1), |h| <= L, in the Leibniz expansion, which cancel in the harmonic combination) and with a tight
auxiliary shell relative to the bra (aux exponent >= bra exponent, worst on a bra centre; e.g. L = 20, lc = 9: bra 25,
aux 100 4.7e-11 against 4.5e-13); lc adds less. Worst error ratio Hobson / full over the grid: within about 2 for
L <= 6, lc <= 6 (single 2.7 at 1e-14 level), up to 8 for lc >= 7, 3-50 from L = 7 on.
Change: `hobson_ok(Lb, lc)` = 1 <= lc <= 6 and Lb <= 6, one predicate for `jdens_chunk` and `jpot_chunk`. After: the rv9
cases la = lb = 10 and la = lb = 6 (every lc and distance) bit-identical to the full table; seed 71 J vs dense 8.6e-14
(full table 8.6e-14); grid worst ratio capped / full 2.7 (L = 4, lc = 3: 2.7e-14 vs 9.9e-15), 1.0 wherever the cap
applies. Bench systems bit-identical to I61 (gamma and J(c) fingerprints of both builds at 1 and 8 threads equal).
New unit test: drivers against the dense tensor for (10 10 | 9), (6 6 | 9), (6 6 | 6), (4 3 | 4), (3 3 | 6),
(3 3 | 4) with a tight auxiliary shell on a bra centre; the first three fail without the cap.

`ab.sh` n = 10, old = I61 (f33f86d), new = I61b, shared node (`bench/20261212-125026-i61-vs-i61b-scf`, AKL016):
J(c) malbacNi SVP 1.000 [0.991, 1.008] / 0.993 [0.987, 1.000], TZVP 1.002 [0.988, 1.016] / 0.991 [0.978, 1.003];
RI-J 0.986-1.008, all inside the interval; jdens gamma 1.006 [1.000, 1.012] (SVP, 1 thread) and 1.011
[1.004, 1.018] (TZVP, 8 threads) just outside, the other two inside (same code path and bits, shared node).
J(c) decane/def2-SVP (`bench/20261212-132316-i61-vs-i61b-decane`) 0.996 [0.988, 1.004] / 1.002 [0.998, 1.006], fingerprints equal.

## AKL007, 2026-12-12: `StoredJK::contract` row kernels in vector lanes, AVX-512 clones (i63, backlog row 13)

Question (`audit/PROF_W15.md`, candidate 1): the dot kernels of `row_one` take 39 % of the NoSpherA2 XCW P1_test
profile; can they run faster without changing the results? The disassembly of the I46 kernels showed mostly scalar
FMAs and heavy stack traffic (16 vector registers for up to 36 accumulators). A line-level gperftools profile of a
first version with the K updates in lanes (P1_test J + K, 1 thread; `scratch-i63/prof_lines.py`: the leaf pc mapped
to the first non-helper line of `stored_jk.cpp`) put about 20 % of the contraction samples in the per-ket screening
test and ket load, 33 % in J (dot product, its reduction, the `Jb` update), 30 % in the K arithmetic and 13 % in the
K scatter; the J reduction and the screening branch were changed next.

Change (`row_one` only: one symmetric density, values in memory): every accumulator keeps its operations and their
order, but independent accumulators share four-double vectors (GNU vector extension, a plain array elsewhere):
J's four dot-product partial sums with four bra rows reduced at a time (their `(s0 + s1) + (s2 + s3)` in lanes)
and one vector add to `Jb`; the tail of the dot product enters lane 0 with zeros in lanes 1-3 (adds +-0 to sums that
are never -0); J column sums over c d; K[a][d], K[b][d] over d (block rows), K[a][c], K[b][c] over c (block columns
gathered). The screening test runs over all kets of the row first and writes the survivors to a list (no
data-dependent branch per ket). Whole-vector loads at the end of a block read up to 3 doubles past it: the value
store has 3 doubles of zero padding. On x86-64 (clang / GCC) an x86-64-v4 clone of `row_one` (`target` attribute;
clang's x86-64-v4 tuning keeps 256-bit vectors, GCC gets `prefer-vector-width=256`) is chosen once by CPUID + XCR0;
same source and operations, so bit-identical. A first clone with plain `avx512f,...` features used 512-bit FMAs:
1.04 faster at 1 thread but 1.13 slower at 8 threads (clock license). CMake option `BITE_AVX512_DISPATCH` (default
`ON`) removes the clone. GCC 11.5 compiles the file with and without `-march=x86-64-v3` (clones present, no
warnings).

Results: all 110 outputs of the I41 comparison set (water cc-pVTZ, benzene / decane / P1_test def2-SVP, ethane
def2-TZVP; J, K, J + K, screening off, difference density, two non-symmetric densities; 1 and 8 threads) are
bit-identical to integration-w14 (3b7be6d), for the default build (AVX-512 clone on this CPU) and for a build
with `BITE_AVX512_DISPATCH=OFF`; 1 and 8 threads bit-identical. NoSpherA2 P1_test output files (fchk, wfn, tscb,
log) byte-identical to the base build.

Quick runs (AKL008 shared, n = 4-5, P1_test J + K, minimum, against the I46 kernels compiled for x86-64-v3):
AVX-512 clone alone 0.94-0.95 (1 and 8 threads, core and difference density); vector lanes and screening list
alone 0.82-0.87; both 0.80-0.83. Tried and not kept:
J summed per bra row over all kets in four lanes and reduced once per row (not bit-identical, worst 2.0e-15
relative): 0.98 of the kept version, i.e. the bit-identical version has 92 % of its speed-up.

`ab.sh`, AKL011 exclusive node, n = 10, old = integration-w14 3b7be6d, `bench/20261212-104112-i63-sjk`; new / old
with 95 % interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| J + K P1_test def2-SVP | 0.850 [0.847, 0.854] (0.961 -> 0.816 s) | 0.846 [0.839, 0.853] (0.134 -> 0.113 s) |
| J + K dD 1e-6 P1_test def2-SVP | 0.809 [0.806, 0.813] (0.498 -> 0.402 s) | 0.815 [0.811, 0.820] (0.0715 -> 0.0581 s) |
| J + K benzene def2-SVP | 0.855 [0.846, 0.864] | 0.885 [0.881, 0.890] |
| J + K water cc-pVTZ | 0.871 [0.864, 0.878] | 0.935 [0.901, 0.969] |
| K only benzene / water | 0.898 / 0.869 | 0.924 / 0.963 (no difference) |
| J only benzene / water | 0.982 / 0.932 | 0.965 / 1.025 (no difference) |
| `nonsymmetric_k`, symmetric D, benzene / water | 0.881 / 0.871 | 0.917 / 0.936 |
| `nonsymmetric_k`, two non-symmetric D (unchanged path) | 0.992-0.996, no difference | 0.990-0.996, no difference |

18 of 24 rows faster, 6 no difference, none slower.

NoSpherA2 XCW P1_test (def2-SVP, 8 threads, `-cpus 8`), prof recipe of `audit/PROF_W15.md` without the profiler
(Release `-g`, BITE copied into the consumer source), base = integration-w14, one Slurm job on AKL008 (shared, 16
cpus), n = 5 interleaved: wall 12.97 s (12.85-13.16) -> 12.11 s (12.05-12.21), paired ratio 0.934 [0.919, 0.949].

## AKL007, 2026-12-12: ECP projection sums reduced in registers, b side written transposed (i66, backlog row 11)

`ecp_gradient` and `ecp` were 10.2 % and 5.5 % of the DUSK iodobenzene SCF + gradient profile (`audit/PROF_W15.md`).
Profile of the `scf/ecp` cases (`prof.sh`, 1 thread, 20174 samples, by source region): the projection sums of
`project_points` 28 %, weighted monomials 13 %, Gauss-Legendre weights with their exp 7 %, the reduction of the
accumulators and their copy into the projections 10 %, transposing the b-side projections 5 %,
`add_projection_product` 9 %, the hash lookup of the angular table at every radial node about 3.5 %, `radial` itself
2.5 %. Changes (all bit-identical):

- `project_points` (SIMD width 4): the sums of the last block of points are reduced in registers with the operations
  of the former `load4_transpose` reduction and written straight into the projection buffers, without the
  accumulator / sums round trip. Groups can be written in the transposed layout of `add_projection_product`; the
  b side of the matrix, gradient and Hessian kernels uses it, and `transpose_projection` is gone.
- `ang_table`: four per-thread slots (frame axis, l, D) with the tables by number of w points in front of the hash
  map (the a and b sides of one radial node alternate between two keys); reset when the cache is cleared.

Check: `ecp`, `ecp_gradient` and `ecp_hessian` (not for iodobenzene) of RbH, CH3I, AuCl(PH3), I2H and iodobenzene,
spherical and cartesian, one thread, byte-identical to integration-w15 7f706d1.

`ab.sh`, suite `scf`, filter `scf/ecp`, `--quick`, n = 12 paired rounds, AKL023 shared node (Xeon Platinum 8160, load
about 45), old = integration-w15 7f706d1 (`bench/20261212-153924-i66-ecp`), new / old with 95 % interval and the
minimum over rounds:

| Case (def2 ECP) | `ecp` 1 thread | `ecp` 8 threads | `ecp_gradient` 1 thread | `ecp_gradient` 8 threads |
|---|---|---|---|---|
| RbH / def2-SVP (29) | 0.975 [0.854, 1.113] | 0.917 [0.808, 1.040] | 0.954 [0.843, 1.078] | 0.867 [0.809, 0.930] |
| CH3I / def2-SVP (55) | 0.951 [0.890, 1.017] | 0.937 [0.867, 1.013] | 0.901 [0.820, 0.991] | 0.915 [0.849, 0.986] |
| AuCl(PH3) / def2-SVP (83) | 0.919 [0.850, 0.994] | 0.858 [0.755, 0.975] | 0.873 [0.813, 0.938] | 0.877 [0.746, 1.032] |
| iodobenzene / def2-TZVP (266) | 0.925 [0.881, 0.971] (1453 -> 1334 ms) | 0.930 [0.867, 0.998] | 0.892 [0.840, 0.946] (3593 -> 3154 ms) | 0.918 [0.866, 0.974] |

10 of 16 faster, 6 no difference (wide intervals on the loaded node), none slower; geometric mean 0.913.

DUSK iodobenzene PBE0/def2-TZVP ECP RI-JK SCF + gradient, 8 threads, build recipe of `audit/PROF_W15.md` against
both trees, one Slurm job on AKL023 (shared, 16 cpus), n = 12 interleaved rounds (`bench/i66-dusk-e2e`, summarised with
`ab.sh --summary`): wall 5.15 s both, ratio 0.999 [0.978, 1.021], no difference. The expected gain (about 10 % of the
16 % ECP share, 1.5 %) is below the resolution of the shared node. Energies equal; gradients differ by at most
2.9e-15 between the builds, as between repeated runs of one build (2.5e-15, thread order in DUSK).

## AKL007, 2026-12-12: J-engine J(c), coefficients folded once per call (I68, backlog row 25)

Profile first (`prof.sh` on 7f706d1 = integration-w15, `scf` J(c) cases malbacNi def2-SVP / TZVP + jkfit and decane
def2-SVP, 1 thread, shared node, `bench/20261212-165733-prof-i68-jc-fold-J_c_`; line attribution with
`scratch-i68/prof_lines.py`): the per-(bra pair, auxiliary shell) coefficient fold of the potential side takes
12.5 % of all samples (`jpot_hobson` 10.8 %: the ket-table sum 5.5 %, the slot copy 4.0 %, loop 1.1 %;
`jpot_chunk` 1.7 %), against about 14 % bench set-up (`core_density`), i.e. roughly 15 % of J(c). The J-mode
screening scan (`aux_sel`, every shell tested per pair) is 0.9 %, so the prefix screening with a per-shell weight
bound suggested in the backlog was not done (at most 1 % to gain; the screening is unchanged).
Change: `kernel::fold_jcoef` folds the coefficients into the ket-table degree groups of every batched shell of the
`JAuxSet` once per call (sum over the group's entries in table order, through the helper `ket_fold` shared with the
per-chunk fold); a new `coulomb_3c_jpot` overload takes the `JCoefFold`, and `jpot_chunk` / `jpot_hobson` read the
folded values (then times q^j resp. a! and copied to the slots as before). The `contracted_3c` J driver builds the
fold before the pair loop. Same operations in the same order: bit-identical. Fingerprints of old and new equal for
all six cases in every round (1 and 8 threads); unit tests: the fold route equals the list route bit for bit in
the existing J-engine kernel test (sorted, reversed, sparse selections; spherical / cartesian; omega 0 / +-0.4;
l_aux 0-8, contracted and AO-block shells) and in a new test with NaN / +-inf / +-0 / 1e300 / subnormal
coefficients, all-zero coefficients (J == 0) and a fold for two vectors used by a one-vector call.

`ab.sh` n = 12, old = 7f706d1, new = I68 (74b5e7a), shared node (`bench/20261212-170419-i68-jc-fold`, AKL024,
Xeon 8160), new / old with 95 % interval (median of the per-round minimum times):

| Case | 1 thread | 8 threads |
|---|---|---|
| `J(c)` malbacNi/def2-SVP+jkfit | 0.936 [0.928, 0.944] (1.388 -> 1.311 s) | 0.936 [0.923, 0.949] (0.197 -> 0.185 s) |
| `J(c)` malbacNi/def2-TZVP+jkfit | 0.946 [0.936, 0.957] (3.918 -> 3.696 s) | 0.938 [0.930, 0.947] (0.553 -> 0.517 s) |
| `J(c)` decane/def2-SVP+jkfit | 0.927 [0.901, 0.954] (0.150 -> 0.139 s) | 0.940 [0.936, 0.945] (0.0223 -> 0.0209 s) |

6 faster, 0 slower. With J(c) at about 55 % of the RI-J build, the build gains about 3 %. Left: the slot copy and
the `Ca` clear per chunk (about 5 % of J(c)); reading a per-call slot-space array in place would need zero padding
per chunk, so that a neighbouring shell's inf / NaN coefficient cannot reach a pair through the padding lanes.

## AKL007, 2026-12-13: StoredJK::contract, ket records and screening (I70, backlog row 13)

Profile first (`prof.sh` on 5fe3a1c = integration-w16, `StoredJK contract J+K P1_test`, shared nodes; counters with
`perf_event_open` in a probe, `scratch-i70/probe2.cpp`; `bench/20261213-020258-prof-i70-storedjk-contract-...`).
P1_test J + K, one symmetric density, 1 thread: 15.6 M quartets of 24 values per call, 11.3 instructions,
6.8 cycles (IPC 1.66), 5.5 loads and 1.0 stores per stored value; 21 % of the cycles stalled (17 % memory),
ports 0 / 1 about a third busy, 0.75 branch misses per quartet (the ket shape jump), the front end delivers
enough (0.27 empty slots per cycle). So neither FMA throughput nor latency of one chain bounds it but the
per-quartet overhead of small blocks (an s|s ket quartet takes about 45 cycles for one value). J only 0.445 s
(the stream at 7.2 GB/s), K only 0.62 s, J + K 0.77 s. Samples by region: J dot 35 %, K arithmetic 28 %, K
scatter 10 %, ket set-up 10 %, screening 4.6 %. 8 threads: inside the parallel region 0.98-0.99 efficiency (no
partitioning problem); the serial set-up and final steps are about 3.5 % of a difference-density call.
Change (bit-identical for finite inputs, 110 / 110 outputs of the I41 set equal, 1 thread == 8 threads; with NaN in the density only the sign bit of a NaN in the K output may differ, because the K symmetrisation operand order changed): (1) a record per ket pair
(`KetRec`: cum offset, first functions, shape) built once per call; the screening pass copies the records of the
kets that pass and the kernel reads one record after the shape jump instead of pair -> shell offsets -> cum;
(2) a row whose weakest ket passes the test with the bra weight alone (J: every weight is >= wb, ket factors
decrease along the row, products of non-negative doubles round monotonically) skips the test; (3) the test runs
four kets at a time in vector lanes (the same comparisons per lane); (4) the element-wise J unpack and the
symmetrisation of J / K run over the threads. Probe, paired rounds n = 12 against the base (shared node,
`scratch-i70/q5`): P1_test J + K 0.934 [0.919, 0.950] (1 thread), 0.920 [0.880, 0.962] (8 threads); 1e-6
difference density 0.947 [0.926, 0.969] / 0.932 [0.891, 0.974]. Alone, (2) gave 0.94-0.96 and (1) 0.94-1.01.
Tried and not kept: kets sorted by shape (whole row or segments of 16 / 64) 1.35-1.6 times slower although the
branch misses go to ~0 (locality of the J / K / D accesses, as I46 found); `-fno-unroll-loops` for the row
kernels 1.9 times slower; vector read-modify-write for the J axpy and the K scatter of 5-function segments no
gain (0.94 / 0.92 like without); keeping the work arrays and chunk buffers between calls (about 800 page faults
and 10-38 ms system time per 1-thread call) no difference beyond noise (0.917-0.947 with, 0.931-0.955 without,
same job): the faults persisted with it (store pages, not the work arrays), so not kept.

`ab.sh` n = 12, old = 5fe3a1c (integration-w16), new = I70 (1449263), shared node (`bench/20261213-031157-i70-sjk`,
AKL010, Xeon 8160; noisy: other jobs on the node), new / old with 95 % interval: P1_test J + K 0.947 [0.921, 0.974]
(1 thread) and 0.953 [0.897, 1.011] (8 threads); 1e-6 difference density 0.957 [0.924, 0.991] / 0.975 [0.924,
1.030]; benzene nonsymmetric_k with a symmetric density 0.941 [0.904, 0.979] (1 thread); 3 faster, 0 slower, 23 no
difference (all other rows 0.93-1.07 with intervals across 1; the non-symmetric and several-density paths are
unchanged code apart from the parallel final steps).

NoSpherA2 XCW P1_test end to end (8 threads, shared node AKL029, n = 12 alternating old / new,
`build/e2e-i70/runs`): wall 12.72 -> 12.34 s (medians), 0.972 [0.967, 0.978]; all outputs (fchk, wfn, tscb,
logs) byte-identical. Slightly below the 3-5 % estimated in NEXT_W16 item 5: the dot kernels are about a third
of that run and became 5-8 % faster. Left: J is now 44 % of the row time (the full-vector dot madd alone 11 %),
the per-quartet overhead of small blocks remains; a shape-sorted store is still the larger step.

## AKL007, 2026-12-13: RI three-centre derivative blocks, auxiliary data cached and wider product tiles (I71, backlog row 24)

`DerivEngine::coulomb(a, b, P)` is 9.2 % of both DUSK gradient profiles (n-octane and iodobenzene, `audit/PROF_W16.md`).
Profile first (`prof.sh` on ed054e7 = integration-w17, `scf` case `rigrad engine loop n-octane/def2-TZVP+jkfit`, 1 thread,
shared node, `bench/20261213-074250-prof-i71-deriv-coulomb-rigrad_engine_loop_n_octane`; line attribution with
`scratch-i71/lines.py`), as shares of all samples (the engine is 79 %, the bench's own contraction 17 %):
- Hermite -> AO products 28 %: the bra product `gemm_wt_e` 15 % (5.7 % of it the one-column block of an s auxiliary,
  4.1 % the three-column tail of a p auxiliary), the three shifted C products `gemm_wt_e_sh` 13 %.
- `core3` itself 22 % (block transposes `put_block` 4-5 %, ket gather 6 %), seeds 13 % (Boys 6.6 %), R 3 %.
- One-centre data of the auxiliary, rebuilt per call: 5.2 %; pair-key compare 1.5 %.
- Per class (`ri3c classes`, 1 thread): (ss|s) K = 1 1 1 takes 0.36 us, the largest classes are small single-primitive
  ones, so most products are one- or two-vector chains of a few FMAs per call (latency, not throughput).

Change:
- `DerivEngine` keeps the one-centre data of the third shell in a 512-slot table keyed by the address of `c.exps`, each
  slot checked by a value snapshot like the pair key (edits and reused buffers are detected); after 2048 builds the
  table and its arena are cleared. The result buffer only grows (a shrink-then-grow resize zero-filled the regrown part
  whenever a larger block followed a smaller one).
- `gemm_wt_e_sh3`: the three shifts of the C product in one pass (each E row loaded once, three independent
  accumulator sets; column blocks of 4 / 3 / 2 / 1 with 1 / 1 / 2 / 3 row vectors).
- The bra product (and the one-column product of `nuclear_deriv_groups`) takes up to 6 / 4 / 3 / 2 row vectors per
  pass for column blocks of 1 / 2 / 3 / 4 (was 2), so a narrow block runs up to six independent chains.
- Width-4 (AVX2) builds only; other widths keep the old tiles. Per element the same fmadd sequence from a zero
  accumulator, so all blocks are bit-identical.

Bit-identity: FNV-1a hashes of all output bits (`scratch-i71/probe.cpp`, 546 hashes, 4.9e9 values) equal for old and
new: `DerivEngine::coulomb` over all pairs x all auxiliary shells, the single-use entry and the `DerivPair` +
`ShellPairData` entry with each of the seven centre masks; water cc-pVTZ, benzene def2-TZVP, n-octane def2-SVP + jkfit
and random shells (bra l <= 6, auxiliary l <= 8, K <= 3, general contraction); spherical and cartesian; omega 0, 0.3,
-0.4 (0.25 for the random shells). `scratch-i71/probe2.cpp`: `nuclear_deriv_atoms`, `nuclear_gradient` and
`coulomb_3c_gradient` (one thread) equal as well. New unit test (`test_engine.cpp`): in-place edits of the
auxiliary shell (centre, exponent, coefficient, l, primitive count) and 2600 distinct auxiliary shells visited twice
(collisions and table resets) equal the single-use kernel bit for bit.

`ab.sh` n = 10, old = ed054e7, new = I71, shared node AKL009 (16 cpus, Xeon 8160, load about 30),
`bench/20261213-081907-i71-rigrad-v2`, new / old with 95 % interval (median of the per-round minimum times):

| Case | 1 thread | 8 threads |
|---|---|---|
| engine loop n-octane/def2-TZVP | 0.875 [0.861, 0.889] (4.597 -> 4.018 s) | 0.859 [0.828, 0.892] (0.659 -> 0.563 s) |
| engine loop benzene/def2-TZVP | 0.895 [0.877, 0.913] (1.271 -> 1.140 s) | 0.900 [0.860, 0.943] (0.177 -> 0.163 s) |
| engine loop water/cc-pVTZ | 0.794 [0.642, 0.982] (0.036 -> 0.027 s) | 0.859 [0.803, 0.918] (0.0042 -> 0.0036 s) |

6 faster, 0 slower. The loop includes the bench's contraction (17 % of its samples), so `DerivEngine::coulomb` alone
gains about 15 %.

DUSK end to end (unmodified DUSK built against w17 and against I71 as in `audit/E2E_W16.md`, `dusk_cli` 8 threads,
n = 10 paired runs alternating the order, one Slurm job on a shared node, 16 cpus, AKL040; `scratch-i71/e2e`):

| Run | w17 s (median) | I71 s (median) | I71 / w17 |
|---|---|---|---|
| n-octane B3LYP/def2-TZVP RI SCF + gradient | 8.11 | 8.01 | 0.986 [0.981, 0.991] |
| iodobenzene PBE0/def2-TZVP ECP SCF + gradient | 4.66 | 4.64 | 0.996 [0.989, 1.003] |

Gradients of old and new differ by at most 1.9e-15, the same as two runs of one build (DUSK's threaded sums).
Not done: SIMD Boys in the seeds (the vector exp of the large-T branch is not bit-identical to `std::exp`); a
cross-column (transposed W1) product layout (wastes three lanes for the common one-column s auxiliary); a bitwise key
compare (`memcmp`) for the pair / auxiliary keys (about 1 %; it would also change which `-0.0` / `+0.0` inputs share
cached data).

## AKL007, 2026-12-13: RI three-centre derivative blocks, second pass: compile-time ket-gather loops (I76, backlog row 24)

Profile of the I71 code (= integration-w20 for this kernel; `scf` case `rigrad engine loop n-octane/def2-TZVP+jkfit`, 1
thread, gperftools, `scratch-i71/hash2/cpu.prof`, line attribution by the outermost function with `scratch-i76/pr.py`),
as shares of all samples (the bench's own contraction is 17 %):
- `core3` itself 20 %: the ket gather that builds W1 (`dst[h] += val * R[idx[h]]` over the ket groups, h < nhb1 = 4 / 10
  / 20 for bra orders L + 1 = 1 / 2 / 3) about 10 %, the rest set-up and the R calls (`r_stage`, `r_box_fixed` 2-3 %).
- Products: the three C shifts `gemm_wt_e_sh3` 14.8 %, the bra product `gemm_wt_e` 12.4 % (4.7 / 3.9 / 3.8 % for column
  blocks of 4 / 3 / 1); with 12 (C) or 8 (bra) independent chains per pass for the wide blocks they are near the load /
  FMA port limit by instruction count; one-vector chains remain only in the s- and p-auxiliary classes.
- Seeds 13 % (`make_seeds` 6.7 %, scalar Boys 5.6 %, `sqrt`), block transposes `put_block` 4.9 %, auxiliary key compare
  2.7 %.

Change: the ket gather of one bra primitive pair moved into `w_accumulate<NH>`; `core3` calls it with NH = 4, 10, 20
(compile-time loop length, fully unrolled for the short loops) and NH = 0 (runtime length) otherwise. Per W1 element the
same multiplications and additions in the same order from the same zero, so the output is bit-identical. Not done:
splitting a per-element FMA chain into several accumulators (changes the summation order, not bit-identical); a fused
bra + C product for the one-column s auxiliary (more independent chains per pass; untried); a cross-call seed cache (the
pair-dependent part, two divisions and a square root per primitive pair, would repeat across the auxiliary shells of
equal elements, but needs a per-pair cache in `DerivEngine` and a value-checked key; about 3 % of the loop at best).

Bit-identity: `scratch-i76/probe.cpp` (= the I71 probe) on integration-w20 and on I76: 456 of the 546 hash lines equal
(every line the run wrote before the job hit its 40-minute limit on a loaded shared node: all molecular systems, i.e.
`DerivEngine::coulomb` over all pairs x all auxiliary shells and the single-use and `DerivPair` + `ShellPairData`
entries with each of the seven centre masks, water cc-pVTZ, benzene def2-TZVP, n-octane def2-SVP + jkfit, spherical and
cartesian, omega 0 / 0.3 / -0.4; random shells (bra l <= 6, auxiliary l <= 8, K <= 3, general contraction) spherical
reps 0-5 and cartesian reps 0-2; `scratch-i76/hash`). The base lines are also equal to the I71 run's
(`scratch-i71/hash1/base.txt`). The cartesian random reps 3-5 were rerun on their own (`scratch-i76/probe_tail.cpp`,
`scratch-i76/tail`): the remaining 90 lines equal as well (`cmp` rc 0), so all 546 hashes (4.9e9 values, the I71 set)
match.

`ab.sh` n = 12, old = integration-w20 (d22f859), new = I76 (d685d73), shared node (Xeon 8160), new / old with 95 %
interval:

| Case | 1 thread | 8 threads |
|---|---|---|
| engine loop n-octane/def2-TZVP | 0.965 [0.932, 0.999] (4.115 -> 3.915 s) | 1.003 [0.973, 1.035] (0.643 -> 0.646 s) |
| engine loop benzene/def2-TZVP | 0.968 [0.927, 1.010] (1.166 -> 1.106 s) | 0.998 [0.958, 1.041] (0.187 -> 0.182 s) |
| engine loop water/cc-pVTZ | 0.953 [0.940, 0.967] (0.0376 -> 0.0360 s) | 0.968 [0.944, 0.992] (0.0042 -> 0.0041 s) |

n = 12, `--threads 8` (16 cpus, AKL009, load 47-60), `bench/20261213-160751-i76-rigrad-8t`. A first run with `--threads
1` (2 cpus, AKL021, load 44-53, n = 10, `bench/20261213-150732-i76-rigrad-1t`) gave n-octane 0.960 [0.909, 1.014] and
benzene 0.974 [0.933, 1.017] at 1 thread; both runs pooled (n = 22, 1 thread): n-octane 0.963 [0.936, 0.991], benzene
0.971 [0.944, 0.998] (`scratch-i76/pool.py`). So about 3.5 % at 1 thread (about 4 % of `DerivEngine::coulomb` alone, the
loop includes the bench's contraction) and no difference at 8 threads (not analysed).
3 faster, 0 slower, 3 no difference.

DUSK end to end (unmodified DUSK built against w20 and against I76, `dusk_cli` 8 threads, n-octane B3LYP/def2-TZVP RI
SCF + gradient, n = 12 paired runs alternating the order, one Slurm job on a shared node; `scratch-i76/e2e`): w20 median
9.96 s, I76 10.10 s, I76 / w20 1.034 [0.990, 1.080], no difference (AKL009, 16 cpus, loaded; rounds 7 and 8 of I76 at
11.5 / 11.8 s). The expected effect is about 0.3 % (4 % of the 9 % engine share at 1 thread, less at 8), below what n =
12 on a shared node resolves. Energies equal; gradients differ by at most 2.9e-15 (two runs of the w20 build: 1.6e-15,
DUSK's threaded sums).

## AKL007, 2026-12-13: StoredJK::contract per-call cost: fold what was written, bounded window (I73, backlog row 13)

Starting point: the fourth scan (`audit/NEXT_W18.md`, candidate 1) found a contraction with every quartet screened
still costing ~13 ms at 8 threads (6 ms at 1 thread): each call took 40-80 fresh 1 MB chunk buffers (the
`buffer_bytes` window of 4 GiB never bound, so fast chunks ran ahead of the in-order fold) and folded ~5 M doubles
serially, nearly all +0.0 (the per-chunk parts were planned from the stored ket prefixes, not from what ran).
Change (bit-identical: 1008 hashed outputs of `scratch/i73/sjk_dump.cpp` equal to w18 = 7168464, covering TZVP
spherical and SVP Cartesian, 6 density scales incl. zero blocks, ndens 1 / 2, J / K / J + K, nonsymmetric_k,
memory and streaming; 1 / 3 / 8 / 16 threads and streaming equal among themselves): (1) each chunk records what it
wrote (J of the bra pairs of the rows in which a quartet ran and of the ket blocks up to the last one that ran,
K rows of those rows' bra shells) and `PartFold` adds and clears only that; the precomputed per-chunk part lists
are gone; (2) at most the larger of two chunks per thread and 16 MiB of chunk buffers run ahead of the fold (two
per thread alone made water cc-pVTZ J at 8 threads 1.26 times slower: small bases waited on the window); (3) rows
without a possible ket are skipped before their screening set-up, and `row_one`'s ket list is allocated per
chunk only as long as needed, not zero-filled (was np records zeroed per chunk); (4) `JKDensityParts` (also used by
`build_jk`) has the symmetric-only case in its own loop: at -O2 (RelWithDebInfo, e.g. DUSK's build) clang turned
the null-guarded antisymmetric store into `vmaskmovpd` with an all-false mask to address 0, a microcode assist per
vector on Intel: 1.4 ms instead of 0.07 ms per call at nbf 280 (the -O3 Release builds of the benchmarks and of
NoSpherA2 did not have it). Test: `StoredJK: partly screened difference densities fold exactly the parts their
chunks write` (two waters 10 A apart, densities on one fragment; threads 1 / 3 / 4, window of one chunk, repeated
calls, streaming twin, against build_jk).

`ab.sh` n = 20, old = 708ac9b (w18 + the two new bench cases), new = b8eccbf, shared node AKL031 (Xeon 8160,
`bench/20261213-104544-i73-sjk2`), new / old with 95 % interval: P1_test J + K, every quartet screened (dD 1e-16)
0.269 [0.252, 0.286] at 1 thread (5.4 -> 1.5 ms) and 0.210 [0.197, 0.223] at 8 threads (6.5 -> 1.4 ms); dD 1e-10
0.966 [0.942, 0.990] / 0.807 [0.746, 0.872] (8 threads 15.4 -> 12.8 ms); dD 1e-6 0.996 [0.976, 1.015] / 0.987
[0.952, 1.023]; core density 1.013 [0.999, 1.028] / 1.008 [0.975, 1.042]; 4 faster, 0 slower, 24 no difference
(the first run with only the two-per-thread window, `bench/20261213-103637-i73-sjk`, had water cc-pVTZ 8 threads
J 1.257, J + K 1.128 slower; fixed by (2)'s 16 MiB floor).

What NoSpherA2 really contracts (BITE-side env-guarded log in a scratch copy, `scratch/i73/probe-run`, XCW
P1_test, 8 threads): 49 calls on the 280-function molecule, all with ONE symmetric density of max |D| 0.26-1.8
(no small difference densities: 5909-6044 of 6044 bra rows run in every call), ~100 ms each; set-up 0.3-0.7 ms
and final steps 0.2-0.4 ms per call; plus ~190 single-thread calls for 14 / 18-function atoms (ndens 2). So the
scan's estimate (0.5-2 % of the run from near-converged calls) does not apply to this case. NoSpherA2 XCW P1_test
end to end (8 threads, Slurm job 2290892 on a shared node AKL008, n = 12 alternating old / new as in I70, old = w18,
`build/e2e-i73/runs`): wall 14.11 -> 14.04 s (medians), 0.998 [0.991, 1.000] (sign-test interval of the paired
ratios), i.e. at the noise floor: the per-call set-up saved is a few tenths of a ms of ~100 ms calls. All outputs
(fchk, wfn, tscb, logs) byte-identical.
Not done: keeping chunk buffers between calls (I70 found no gain; after (1)-(2) a screened 8-thread call has no
page faults left, a full-density call ~3600 = ~14 MB, a few tenths of a ms spread over the threads); fusing the J
unpack into the symmetrisation (~0.2 ms of a call); caching the density-independent set-up (ket records, shapes,
chunk bounds: ~0.13 ms).
