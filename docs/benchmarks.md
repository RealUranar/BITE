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
writes `bench/results/<name>.json`; `py -3 tools\compare_bench.py new.json old.json` compares two runs.

Linux or a Slurm node, repeated rounds until a deadline (pins the single-thread suites to the first CPU of the
job's allowed set):

    tools/overnight_bench.sh <path to bite_bench> <out dir> "<deadline, date syntax>" [suites]

Summarise either kind of run with `py -3 tools/overnight_summary.py <out dir> --md <file.md>` (needs scipy).

- Suites: `1e`, `2c`, `3c`, `4c`, `micro` (single shell block), `batch` (SIMD helpers vs their scalar
  versions); `--suite all` runs these. `mt` (thread scaling of the tensor drivers), `deriv`, `contracted`,
  `scf` and `eri4c` run only when named. `eri4c` (pinned, one thread) profiles `kernel::coulomb_4c` per class
  (la lb|lc ld): `eri4c classes <system>` samples the Schwarz-surviving quartets of decane, sucrose or gly15
  (def2-SVP / def2-TZVP) and prints per class the share, primitive quartets, ns per quartet and the share of the
  kernel time; `eri4c tiles <system>` draws the ket queues of `build_jk`'s ket batches (converged density), prints their
  length distribution and times `coulomb_4c` against `coulomb_4c_tile` on them; `eri4c highl` times random contracted classes up to l = 5 and some l = 6 ones. With
  `BITE_BENCH_ERI4C_DUMP=<prefix>` every case writes its blocks, and `bench/eri4c_compare.py` compares the dumps of
  two builds (memcmp count, largest deviation relative to the block maximum).
- Pinning: the single-thread suites are pinned to one logical CPU. `mt`, `contracted`, `scf` and the driver
  cases of `deriv` release the pin and set the thread count with `num_threads` only.

## Comparing two builds (`tools/bench_ab.py`)

Every claim "A is faster than B" needs an interleaved comparison; one run of each build says nothing about drift,
neighbours or the frequency governor. `tools/bench_ab.py` (Python >= 3.8, standard library only) does it on any
machine, with no cluster scripts:

    # 1. two trees, two build directories, bench on
    git worktree add ../bite-old <old commit>
    cmake -S ../bite-old -B ../bite-old/build -DCMAKE_BUILD_TYPE=Release -DBITE_BUILD_BENCH=ON && cmake --build ../bite-old/build -j8 --target bite_bench
    (same for the tree under test, `../bite-new`)
    # 2. compare: OLD NEW are bench executables or build directories; the bench options are the bite_bench ones
    tools/bench_ab.py ../bite-old/build ../bite-new/build --suite scf --filter vecfill --n 15 --threads 16 --pin 0 --json ab.json

Rounds run `old new old new ...` with the order swapped every round. Per case the tool takes the bench's own minimum time
of each run, forms the ratio new/old inside each round (paired), and reports the median of the two builds, the median
ratio and a 95 % interval of it. `--ci exact` (default) is the distribution-free order-statistic interval of the median
(needs n >= 6; n = 10 gives the 2nd to the 9th ratio, n = 15 the 4th to the 12th); `--ci bootstrap` resamples the
rounds 10000 times. `--summarize DIR` analyses the `old-rNN.*` / `new-rNN.*` files of a cluster `ab.sh` directory the
same way. Exit status 0: no case slower; 1: at least one case slower; 2: error or no usable data.

Reading the result: the ratio is new/old, **below 1 means the new build is faster**. The verdict is "faster" or "slower"
only when the whole interval lies on one side of 1; an interval that contains 1 is "no difference", and that is the
statement to publish (together with the interval, which says how small a difference could still hide in it). Use
n >= 10 for any claim in the repository; with n < 6 there is no interval. Cases that one build lacks (new cases, a filter
that matches nothing in the old tree) or that failed in some rounds are dropped for those rounds and listed as notes.

Pitfalls
- Turbo and frequency: a single pinned thread on an otherwise idle package boosts higher than 16 busy cores. Compare only
  runs with the same `--threads` and pinning, and never a 1-thread number with a 16-thread number. A warm-up round
  (`--warmup 1`) takes the first-run cold-cache and page-fault cost out of the data; interleaving takes care of slow drift,
  not of a governor that changes its mind inside a run.
- Shared nodes: other jobs move the timings in bursts. On a shared node, pin (`--pin`, single-thread suites) and check the load (uptime, top) before and after;
  an interval much wider than the run-to-run spread of one build means that someone else was on the node.
  Claims about thread scaling need an exclusive node (Slurm `--exclusive`).
- Both builds must be the same kind: Release, same compiler, same architecture option, same BLAS. A pair built
  differently measures the build, not the change. The old tree is rebuilt, not reused from an unknown state.
- Memory-bound and allocation-heavy cases move with the first touch of fresh pages and with the allocator state;
  keep the rounds in separate processes (the tool does) and do not compare a case against itself within one process.
- Do not mine many cases for the one that "wins": with 12 cases an interval of 95 % misses about one in twenty by
  chance. State the number of cases next to the result.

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

### General weights: the RI-K three-index Hessian term in one call (W52 i50, BITE #50, AKL007, 2026-12-23)

(H2O)6 (3 x 2 x 1 grid, O-O 3.0 A) def2-SVP (144 functions) / def2-universal-jkfit (678 functions), nocc = 30:
`Gamma_mn^P = sum_ij C_mi C_nj d_ij^P` from core-guess orbitals and Coulomb-fitted `d_ij` (built by the test, 1.1 s),
default screening. One `coulomb_3c_hessian_general` call (dense tensor, 100 MB; or the callback building each pair
block from `X[mu][j][P] = sum_i C_mi d_ij^P`) against the `nocc (nocc + 1) / 2 = 465` `coulomb_3c_hessian` calls with
`D = C_i C_j^T + C_j C_i^T`, `c = d_ij` that give the same term (results agree to 1.9e-13 relative). One Slurm job on
a shared node (AKL005, 16 cpus = 8 cores with their hyperthreads, OMP_PROC_BIND=close), interleaved rounds with
alternating order; ratio = factorised / general, geometric mean over the rounds with 95 % t-interval; times are
medians. Not an `ab.sh` run: both sides are in one binary (`properties.test_hessian_general_weights`, "measure:" case,
`--no-skip`, BITE_I50_THREADS / BITE_I50_ROUNDS).

| threads | rounds | general, dense (s) | general, callback (s) | 465 factorised calls (s) | speed-up dense | speed-up callback |
|---|---|---|---|---|---|---|
| 8 | 15 | 0.302 | 0.306 | 21.11 | 70.2 [68.4, 72.0] | 69.6 [68.2, 71.1] |
| 1 | 10 | 2.10 | 2.16 | 152.6 | 70.3 [66.8, 73.9] | 69.3 [66.1, 72.7] |

One general call costs about 6.6 factorised calls (per triple the weight block is contracted between the ket and
the pair's uncontracted views, `implementation.md` part 2 section 5.5), so the gain is about
`nocc (nocc + 1) / 2 / 6.6` and grows with nocc; building the blocks through the callback costs about as much as
reading the dense tensor.

### Low-rank weights: the RI-K three-index Hessian term for small nocc (W52 q7, AKL007, 2026-12-24)

`coulomb_3c_hessian_lowrank(a, b, c, rank)` with `rank = nocc (nocc + 1) / 2` (the first nocc core-guess orbitals of the
(H2O)6 def2-SVP / def2-universal-jkfit system above, `c` = Coulomb-fitted pair coefficients, default screening, 8
threads) against the dense `coulomb_3c_hessian_general` call (tensor built outside the timing, 100 MB) and against the factorised loop of `rank` `coulomb_3c_hessian` calls. `ab.sh` (suite scf,
filter "hess3c rik", n = 12, exclusive node AKL005 / AKL006, trees identical except for the route in `bench/scf_cases_hess3c.hpp`),
ratio new / old, geometric mean with 95 % interval:

| nocc | rank | route | vs dense general | vs factorised loop |
|---|---|---|---|---|
| 1 | 1 | one `coulomb_3c_hessian` | 0.197 [0.193, 0.201] | 1.008 [0.993, 1.024] (same code) |
| 2 | 3 | fused | 0.427 [0.416, 0.438] | 0.762 [0.744, 0.780] |
| 3 | 6 | fused | 0.697 [0.684, 0.710] | 0.713 [0.698, 0.729] |
| 5 | 15 | general (callback from factors) | no difference (inside interval) | 0.419 [0.414, 0.423] |
| 10 | 55 | general (callback from factors) | 1.035 [1.022, 1.047] | 0.118 [0.116, 0.119] |

At rank >= 10 the call is the general call plus building the pair blocks from the factors: 1.014 [1.012, 1.015] of the
dense call alone at nocc 10 (n = 15, same-binary rounds), and it needs no `n^2 naux` tensor (the caller's own build of
it costs `n^2 naux rank` multiply-adds, 0.8 G at rank 55 and 6.5 G at the rank 465 of nocc 30). Crossover (same-binary interleaved rounds,
`properties.test_hessian_general_weights` "measure: low-rank ...", `--no-skip`, BITE_LR_NOCC / BITE_LR_RANKS /
BITE_I50_THREADS): fused / general at rank 7, 8, 9, 10, 12 = 0.76, 0.85, 0.94, 1.05, 1.25 of the dense call (fused / factorised
loop 0.69 throughout, 0.72 at rank 3, 0.65 at rank 55), hence the route switches above rank 9. The same ratios at 1
thread (n = 10): nocc 1, 2, 3, 5, 10 vs dense 0.19, 0.40, 0.68, 1.00, 1.025; vs factorised 1.02 [0.97, 1.08], 0.72, 0.70, 0.44, 0.12. The fused
driver shares the seeds and R boxes of the ranks, the factorised loop does not: 0.69 of the loop's time per rank.
Deviation from the dense call (relative to max|H|, screening default): 1.1e-14 (nocc 1), 4.2e-13 (3), 9.6e-15 (5), 1.5e-15 (10);
the factorised loop deviates 1.1e-14 to 6.2e-12 (its screen is looser), so with screening the routes skip different triples
(each changes an element by less than 1e-14); screening off: <= 1e-13 asserted, water jkfit 2.2e-14 at most.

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

### Per-atom contracted RI derivatives against the dense tensors (AKL007, 2026-12-23, BITE #51)

The three forms of BITE #51 with all atoms in one call (`coulomb_3c_deriv_atoms_density` + `_coefficients` +
`coulomb_2c_deriv_atoms`) against the dense route that DUSK used. That route computes `coulomb_3c_deriv_orb`,
`coulomb_3c_deriv_aux` and `coulomb_2c_deriv` one after another and contracts each by OpenMP loops into the same
three outputs. One process per run (peak RSS from `getrusage`), def2-SVP + def2-universal-jkfit, spherical, default
screening, 8 threads (`OMP_PROC_BIND=close`), shared Slurm node AKL006 (16 cpus reserved). The order alternates over 10
paired rounds. Each ratio is the geometric mean of new/old with a 95 % t-interval (program and raw data:
`audit/w52/i51/` under the BITE root, `results-2927082.jsonl`, `summary.py`). The outputs agree to at most 9.0e-15
relative.

| System (n, naux, atoms) | densities = vectors | per-atom route (s) | dense route (s) (tensors alone) | ratio | ratio to the tensors alone | peak memory over set-up: per-atom / dense |
|---|---|---|---|---|---|---|
| alanine (119, 582, 13) | 1 | 0.089 | 0.191 (0.170) | 0.459 [0.442, 0.477] | 0.517 [0.498, 0.538] | 16 / 200 MiB |
| alanine | 4 | 0.133 | 0.251 (0.174) | 0.529 [0.522, 0.536] | 0.764 [0.749, 0.778] | 31 / 214 MiB |
| decane (250, 1146, 32) | 1 | 0.556 | 1.462 (1.289) | 0.377 [0.367, 0.388] | 0.428 [0.415, 0.441] | 67 / 1704 MiB |
| decane | 4 | 0.927 | 1.975 (1.320) | 0.470 [0.464, 0.476] | 0.703 [0.691, 0.715] | 207 / 1850 MiB |

The dense route never holds more than one tensor here; DUSK's assembly held a tensor and its half-transformed copy
together. For the per-atom route, the memory is the output: `3 natom nbf^2` doubles per vector for the coefficient
form (48 MB for decane), less for the others. Decane with one density takes 0.301 s for the density form, 0.245 s
for the coefficient form and 0.009 s for the 2c form. Both 3c forms contract inside the Hermite kernel. The density
form contracts the rows of the pair's Hermite-to-AO matrices with the densities once per pair, and the coefficient
form contracts the ket intermediate with the vectors, so the per-triple products run over `ndens` or `nvec` instead of
`nrows` or the auxiliary functions. A first version that contracted full blocks after the kernel took 1.5 to 1.6
times as long on alanine (head node, 4 threads, indicative). The two 3c forms each evaluate the same R tensors and ket
gathers. A combined call for one density and its fitted coefficients would share them (backlog row 31).

### MO-transformed per-atom RI derivatives against the dense route (AKL007, 2026-12-24, follow-up of BITE #51)

The blocks `b^{pi,x}_P = (pi|P)^x` (p: all MOs, i: occupied; random coefficients) of every atom, in the form DUSK's RI
Hessian consumes them, one atom at a time. New: `coulomb_3c_deriv_atoms_mo` (streamed form, all atoms in one call), at
the default `buffer_bytes` (4 GiB) and at 512 MiB. Dense route, as in DUSK's `hessian/analytic.cpp`:
`coulomb_3c_deriv_orb`, then `O = C^T d3` (MKL dgemm), `coulomb_3c_deriv_aux`, then `Aa = C^T d3 Co`, then the per-atom
assembly of `bx` from `O` and `Aa` (OpenMP loops). One process per run (peak RSS from `getrusage`, minus the RSS after
set-up), def2-SVP + def2-universal-jkfit, spherical, default screening, 8 threads (`OMP_PROC_BIND=close`), shared Slurm
node AKL005 (16 cpus reserved), Slurm job 2927468. The order alternates over 10 paired rounds. Each ratio is the
geometric mean of new/dense with a 95 % t-interval (program and raw data: `audit/w52/i51b/` under the BITE root,
`bench_mo.cpp`, `results-2927468.jsonl`, `summary.py`). The blocks agree to 8.0e-14 relative (decane, check run).

| System (n, naux, nocc, atoms) | dense route (s): tensors / transforms / assembly | new, default cap (s) | ratio | new, 512 MiB (s) | ratio | peak over set-up: dense / new / new 512 MiB |
|---|---|---|---|---|---|---|
| decane (250, 1146, 41, 32) | 3.026: 1.276 / 0.375 / 0.940 | 2.353 | 0.779 [0.776, 0.783] | 2.782 | 0.922 [0.918, 0.925] | 3691 / 4045 / 627 MiB |
| C14H30 (346, 1590, 57, 44) | 9.352: 3.105 / 1.232 / 3.869 | 7.080 | 0.756 [0.753, 0.759] | 8.240 | 0.879 [0.875, 0.883] | 9737 / 2808 / 1396 MiB |

One atom's output block is 282 MB (decane) or 750 MB (C14H30), and the blocks of all atoms total 9.0 GB and 33 GB:
both routes are bounded by writing them. The default cap lets the streamed form hold the blocks of 7 (decane) or 2
(C14H30) atoms per batch, which shares the integrals of pairs that span them; at 512 MiB each batch is one atom, and the
triples of pairs on two atoms and the pair data are computed again per batch. Profile of the decane call at the default
cap (stage timers, 8 threads, indicative): integrals into the rows and the auxiliary part 1.09 s (0.77 s in a single
batch), first products 0.45 s, output terms 0.78 s, zeroing 0.09 s. A first version that zeroed the output blocks
serially and value-initialised its buffers took 4.24 s (0.78 s of zeroing in the stages, 1.5 s for the output blocks).
Backlog row 37.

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

### `coulomb_4c_deriv_jk` against DUSK's `DerivEngine::coulomb` loop and `coulomb_4c_gradient` (#49, AKL007, 2026-12-24)

Bench case `scf/derivjk` (a35acf5): alanine/def2-SVP (13 atoms, 119 functions, 1.37 M unique quartets), core density,
default screening, the derivative matrices `J - K/2` of all 13 atoms (`J` and `K` requested) against (a) DUSK's
`add_jk_deriv_exact` (8ea8a18, ported into the bench: unique quartets, `DerivEngine::coulomb` per quartet, one 3N nbf^2
accumulator per thread; same result to 6.9e-15 relative) and (b) one `coulomb_4c_gradient` call of the RHF term (a contracted
quantity; cost placement only). `ab.sh` with the same tree on both sides, n = 12 rounds x 2 runs, minimum of 3
repetitions per run, shared node (Xeon Platinum 8160); ratio = time of `coulomb_4c_deriv_jk` / time of the
alternative, geometric mean over rounds with 95 % t-interval:

| threads | `coulomb_4c_deriv_jk` | vs DUSK loop | vs `coulomb_4c_gradient` |
|---|---|---|---|
| 1 | 4.96 s | 0.470 [0.469, 0.471] (loop 10.53 s) | 1.489 [1.481, 1.497] (gradient 3.33 s) |
| 8 | 0.709 s | 0.491 [0.486, 0.496] (loop 1.441 s) | 1.546 [1.537, 1.554] (gradient 0.457 s) |

Profile at 1 thread (gperftools, before the last two changes): four-centre kernels on the derivative views about 55 %,
`quartet_update` about 18 %, zeroing and folding the chunk buffers about 11 % (then the chunk cap `kFoldDoubles`
2^28 -> 2^27 and in-place single-centre groups: 5.16 -> 4.88 s). Results bit-identical for every thread count.

K bound doubled for quartets with a shared shell (R12, 77b5c04) against 5a49073: `ab.sh` n = 10, shared node AKL002G,
`RESULT: 0 faster / 0 slower / 4 no difference`; 1 thread 1.001 [0.999, 1.003] (4.44 s), 8 threads 0.997
[0.957, 1.040] (0.67 s). (`bench/20261224-041012-i49-r12fix`)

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

## AKL007, 2026-12-23: `ao_values` fourth derivatives (issue #48)

`ao_values(deriv = 4)` (35 components, for Hessians of Laplacian meta-GGAs) against `deriv = 3` in the same binary,
new cases `scf/ao_d4 <system> <all|list> @<N>t vs d3` (as the `ao_d3` cases: the 256-point blocks of part 1, OpenMP over
the blocks, 4 passes per run, minimum of 7 runs, the two orders interleaved). `ab.sh` old = a442c42 (`w52-base`), new =
this change, suite `scf`, filter `ao_d`, n = 10, AKL005 shared (16 cpus), `bench/20261223-180258-i48-ao-d4`. Time per
point and function (minimum over the 10 rounds of the new build) and the geometric mean of the per-round ratio with
its 95 % interval:

| case | d4 ns/(pt*bf) | d3 ns/(pt*bf) | d4/d3 |
|---|---:|---:|---|
| benzene def2-TZVP, all functions, 1 thread | 56.6 | 30.7 | 1.838 [1.790, 1.887] |
| benzene def2-TZVP, shell lists, 1 thread | 55.2 | 30.1 | 1.881 [1.828, 1.935] |
| benzene def2-TZVP, all functions, 8 threads | 11.0 | 5.75 | 1.890 [1.871, 1.910] |
| benzene def2-TZVP, shell lists, 8 threads | 11.0 | 5.69 | 1.924 [1.909, 1.938] |
| benzene cc-pVQZ, all functions, 1 thread | 63.3 | 30.9 | 2.026 [2.000, 2.053] |
| benzene cc-pVQZ, shell lists, 1 thread | 64.9 | 32.4 | 2.047 [2.007, 2.087] |
| benzene cc-pVQZ, all functions, 8 threads | 10.8 | 5.41 | 1.967 [1.948, 1.987] |
| benzene cc-pVQZ, shell lists, 8 threads | 10.9 | 5.61 | 1.940 [1.925, 1.956] |

Order 4 writes 1.75 times the output of order 3 (35 against 20 components) and costs 1.84 to 2.05 times as much (g
functions on C in cc-pVQZ: more angular terms per function). No speed pass of its own (backlog row 1, `shortcut:` in
`src/core/ao_grid.cpp`). The first twenty components of every block at order 4 equal order 3 bit for bit (memcmp in the
bench, all blocks, every round).

Order 3 unchanged: the `ao_d3` cases of the same job, new against old, 8 of 8 no difference (geometric mean 1.000,
0.989 [0.950, 1.028] to 1.008 [0.995, 1.021]). The d0-d2 object code of `ao_grid.cpp` is that of a442c42 (every
function except `ao_shell_radii` the same instructions at the same offsets; disassembly compared); in `ao_grid_d3.cpp`
only the entry `eval_d3` changed (the deriv-4 dispatch), the `shell_out<3, ...>` and `cart_all<3, ...>` bodies are
the same instructions, 64 bytes further on.

## AKL005, 2026-12-23: built-in blocked Cholesky, L^-T and condition estimate without BLAS (issue #41, backlog F6)

DUSK's config B (BITE built with `BITE_BLAS=NONE`) spent 0.99 s in `ri_fitter` (the `DensityFitter` constructor) on
sucrose against 0.09 s with MKL. Profile of the old no-BLAS constructor (sucrose / def2-universal-jkfit, naux 2143,
4 threads, AKL033): metric 0.031 s, Cholesky 1.40 s (unblocked, one thread: 94 %), condition estimate 0.026 s;
`inverse_root()` (forward substitution + transpose) another 1.13 s. Now `cholesky_fixed_tiles`, `cholesky_condition`
and `inverse_transpose_lower_fixed` of the no-BLAS build are blocked like the MKL path (128 tiles, 6 x 8 register
tiles with `simd::fmadd`, OpenMP over tiles; naux <= 128 unchanged). New case `fitter_setup` (constructor; constructor +
`inverse_root`). `ab.sh` cannot build BLAS-free variants, so the same interleaved scheme by hand
(`scratch-w52-i41/ab_noblas.sh`: BITE_BLAS=NONE bite_bench of both trees, OpenMP IOMP and OFF, one Slurm job, order
alternating per round, summarised with `ab.sh --summary`): AKL005 shared node (16 cpus, Xeon 8160), n = 12, old =
a442c42 + the bench case (`bench/20261223-191704-i41-noblas`). Ratio new / old with 95 % interval, median times:

| Case | OpenMP | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|
| construct | on | 0.301 [0.287, 0.316] (0.797 -> 0.237 s) | 0.124 [0.117, 0.132] (0.735 -> 0.091 s) | 0.093 [0.091, 0.095] (0.709 -> 0.067 s) |
| construct + inverse_root | on | 0.256 [0.252, 0.260] (1.418 -> 0.367 s) | 0.100 [0.099, 0.102] (1.349 -> 0.134 s) | 0.075 [0.071, 0.078] (1.337 -> 0.097 s) |
| construct | off | 0.296 [0.288, 0.305] (0.793 -> 0.232 s) | (serial) 0.285 | (serial) 0.293 |
| construct + inverse_root | off | 0.262 [0.256, 0.269] (1.414 -> 0.367 s) | (serial) 0.270 | (serial) 0.269 |

Config A (MKL) on the same node type, `ab.sh` n = 10 (`bench/20261223-193043-i41-mkl-fitter`): construct 0.163 /
0.075 / 0.060 s at 1 / 4 / 8 threads, unchanged (6 of 6 cases no difference; L, X and the estimate memcmp-equal to
a442c42). No-BLAS / MKL for the constructor: 1.45x / 1.22x / 1.12x (before 4.9x / 9.8x / 11.9x). Rounding: L differs
from the old no-BLAS factor by 4.8e-10 of max|L| (old no-BLAS vs MKL: 4.8e-10), X by 1.9e-8 of max|X| (1.5e-8), the
condition estimate (9.8e9) by 2.2e-8 relative (4.3e-9); L, X and the estimate are bit-identical for 1 and 4 threads.

## AKL007, 2026-12-23: `contract_point_potential_gradient` (pair, point) screening (issue #42, backlog row 30)

Question (DUSK, issue #42): sucrose / def2-SVP HF, 89898 COSX points, 16 threads: gradient 33.6 s, of which
`contract_point_potential_gradient` 26.4 s, one K build 5.4 s; the derivative call evaluated every shell pair at every
point. It now screens by `opt.screening` like `contract_point_potential` (rule and contract in
`bite/point_potential.hpp`): a (pair, point) is skipped when a rigorous bound of every centre derivative of the pair
(Gaussian envelopes of the values and of the first derivatives, `drivers/hessian_bounds.hpp` `point_grad_envelope`)
times max(L_a R_b, L_b R_a) is below the threshold. Threshold 0 / `Screening::off()` give the bits of a442c42
(memcmp of 76392 doubles: ammonia, benzene cartesian, water dimer; omega 0, 0.4, -0.4; 1 and 8 threads; with and
without a plan).

Bound tightness (ammonia / def2-SVP, every shell pair moved to a two-shell basis, 40 points 0.2 to 8 bohr from an
atom, both angular types, 8400 (pair, point)s, true = largest |derivative element| of the pair from one-hot factors):
true / bound min 2.7e-5, p10 0.0035, p25 0.0090, median 0.037, p75 0.075, p90 0.16, max 0.56; no element above the
bound (also the unit test over random shells l <= 4: largest 0.056). Kept share of the bench case below (24000 -> 4000
points of the same distribution, per-point rule at 1e-12): 22.0 % of the (pair, point)s, 21.1 % of the
cost (nprim pairs x Hermite x rows); with the bound scaled by 0.1 / 0.037 / 0.01 it would be 18.6 / 17.5 / 16.1 %, so
a tighter bound gains little here. Largest screened error in the tests: water dimer / def2-SVP, factors X D,
threshold 1e-7 / 1e-10 / 1e-14: max |difference| 1.7e-7 / 1.8e-10 / 6.1e-14 (sums of many dropped terms; at most
0.012 of the per-element contract).

`ab.sh` (old = a442c42 plus the bench case only, branch `claude/w52-i42-ppgrad-screen-base` 2d4dd59; new = this
change), `pointpot` cases of the scf suite, n = 12 paired rounds, exclusive node AKL006 (Xeon Platinum 8160),
`bench/20261223-192159-i42-ppgrad2`, new / old with 95 % interval:

| case | new / old | old -> new (min of 3) |
|---|---|---|
| COSX gradient eicosane / def2-SVP, 24000 points in calls of 2048 with a gradient plan, 16 threads, threshold 1e-12 | 0.287 [0.281, 0.294] | 4.82 s -> 1.39 s |
| same, 4000 points, `Screening::off()` | 0.999 [0.959, 1.041] | 0.81 s -> 0.81 s |
| small-call gradient benzene / def2-SVP 512 points in 8 / 64 points, 1 and 8 threads (default threshold 1e-14, nothing to skip with O(1) factors) | 1.004 to 1.019, all inside their intervals | |
| the other 22 `pointpot` cases (value paths, unchanged) | 0.988 to 1.007; 1 faster, 1 slower (decane contract 8 threads 1.007 [1.000, 1.014]), 20 no difference | |

A first version without the block-keep test (every point tested whenever the block was not skipped) measured the
small-call gradient cases at 1.035 [1.015, 1.056] (shared node, `bench/20261223-180542-i42-ppgrad`; main case 0.280
[0.279, 0.280]); the block-keep test removed that overhead. In DUSK terms the issue's 26.4 s would become about
0.29 x 26.4 = 7.6 s, about 1.4 K builds, if the kept share of its grid and factors is like the bench case's (not
measured on DUSK's data).

## AKL007, 2026-12-23: `pnucp_gradient` and `pnucp_deriv_atoms` against `pnucp` (BITE #45)

`bench/scf_cases_pnucp.hpp`, benzene (nuclei as charges, spherical), `pnucp_gradient` with a fixed non-symmetric
`D` and `pnucp_deriv_atoms` for all 12 atoms in one call, each against `pnucp` of the same basis in the same binary,
interleaved; `ab.sh w52-base w52-i45-pnucp-deriv scf --filter pnucp --n 15 --threads 8`, exclusive node AKL006 (Xeon
Platinum 8160), job 2927029, `bench/20261223-203926-i45-pnucp-deriv`. Ratio = minimum time of the derivative /
minimum time of `pnucp` per round; median over the 15 rounds, 95 % t-interval of the geometric mean:

| basis (nbf) | threads | `pnucp` (ms) | `pnucp_gradient` (ms) | ratio | `pnucp_deriv_atoms` (ms) | ratio |
|---|---|---|---|---|---|---|
| def2-SVP (114) | 1 | 3.93 | 12.55 | 3.21 [3.19, 3.21] | 33.17 | 8.45 [8.43, 8.47] |
| def2-SVP (114) | 8 | 0.60 | 1.68 | 2.79 [2.76, 2.81] | 5.21 | 8.41 [8.35, 8.56] |
| def2-TZVP (222) | 1 | 11.36 | 39.07 | 3.45 [3.44, 3.45] | 109.29 | 10.20 [10.17, 10.27] |
| def2-TZVP (222) | 8 | 1.70 | 5.19 | 3.06 [3.06, 3.08] | 17.60 | 10.47 [10.44, 10.56] |

The gradient evaluates per primitive pair the charge-summed R table one order higher than `pnucp`, two `pnucp`
contractions (shells la + 1 and la - 1), one transposed contraction of the density and three dot products per
charge. The per-atom matrices add three contractions per listed atom with charges and per shell pair (the output
itself is 3 natom times that of `pnucp`): under one `pnucp` call per atom. For comparison, DUSK's finite-difference
X2C term takes 6 natom rebuilds of the whole decoupling (DUSK `docs/x2c.md`). `pnucp` itself (code unchanged) in the
same run, new/old: 5 of 8 cases inside the interval, 0.994 [0.991, 0.997] twice (def2-TZVP, 1 thread) and 1.020
[1.008, 1.033] once (def2-SVP, 8 threads): code-layout noise.

### Issue #52: `BITE_ARCH` default `portable` (2026-12-23)

Suites 3c and 4c (7 cases: 3c water/benzene def2-SVP + jkfit, benzene def2-TZVP + jkfit; 4c water/benzene def2-SVP,
water cc-pVTZ), 1 thread, Release, clang 22.1.8, Xeon Platinum 8160 (AVX-512 node AKL005, shared, pinned), `ab.sh` n = 10
paired rounds, old = a442c42 built as before (`x86-64-v3`). The stock `ab.sh` builds both sides with `x86-64-v3`, so a
copy (`audit/w52/i52/scripts/ab.sh`, new side with `NEW_ARCH` / `NEW_XF` env) built the new side as stated:

- (a) new = `BITE_ARCH=portable`, no extra flags (`bench/20261223-174527-i52-a-portable`): geometric mean new/old
  **1.477**, per case 1.159 [1.154, 1.164] (3c benzene `<abP>`) to 1.832 [1.791, 1.874] (4c water cc-pVTZ); 0 faster,
  7 slower. This is what a standalone build that does not pass `-DBITE_ARCH=x86-64-v3` loses (SSE2 only: 2-wide SIMD, no FMA).
- (b) new = `BITE_ARCH=portable` + `CMAKE_CXX_FLAGS="-mavx2 -mfma"` (`bench/20261223-175038-i52-b-portable-avx2`):
  geometric mean **0.981**, per case 0.970 [0.967, 0.973] to 0.988 [0.984, 0.991]; 5 faster, 0 slower, 2 no difference
  (4c water cc-pVTZ, 4c water def2-SVP). So the parent's `-mavx2 -mfma` recovers the whole speed: 4-wide AVX2 and FMA are what matters. The 2 % in favour of the new side is not explained by missing features (that side has fewer BMI/F16C instructions, not more); it is a small effect, probably code layout or scheduling of a build without the `x86-64-v3` tuning, and was not investigated. `-march=x86-64-v3` is not needed for speed when the parent already sets AVX2/FMA.
- build_jk (scf suite) was not measured. Not measured here: results of the two ISA settings differ in the last digits.

## AKL005, 2026-12-23: condition estimate thread-count independent with every back end (W52 i41c, backlog F2)

The #41 review (`audit/w52/R5_I41.md`) found the MKL build's condition estimate different between thread counts in 22 of
144 test matrices (1, 2, 3, 5, 8, 16 threads), with L and X identical. Cause: the estimator's solves were
`LAPACKE_dpotrs` with one right-hand side and the caller's MKL thread count, and MKL's threaded triangular solves sum in
a different order from 2 threads on: on the sucrose / def2-universal-jkfit factor (naux 2143) the solution differs
from the 1-thread one by 1.3e-12 and 5e-13 of max\|x\| for the two estimator vectors at every count >= 2
(`scratch-w52-i41b/r5/potrs.cpp`). BITE's 1-norm and the Hager / Higham iteration were already serial. Now
`cholesky_condition` uses BITE's blocked solves (`cholesky_solve_blocked`, 256 diagonal blocks, off-diagonal updates in
pieces fixed by n; n <= 128 the per-vector solves) with every back end. The review harness on this tree's MKL build: 144
of 144 matrices thread-identical (before 122), failing columns, L and X unchanged, estimates changed by at most 9.5e-16
relative (sucrose: 9795186966.5384598 at 1 / 4 / 8 threads, before ...5532 at 1 and ...5475 at 4 / 8; the B tensor is
memcmp-equal to a442c42). Cost, `ab.sh` config A, AKL005 exclusive, n = 12
(`bench/20261223-223814-w52-i41b-base-vs-w52-i41b-noblas-btensor-scf`), `fitter_setup construct` (metric, Cholesky,
estimate) against 5b59b65: 0.985 [0.980, 0.990] at 1 thread (0.163 -> 0.161 s), 0.981 [0.969, 0.992] at 4 (0.084 ->
0.081 s), 0.982 [0.971, 0.993] at 8 (0.067 -> 0.064 s): no cost, slightly faster than the MKL solves.

## AKL006, 2026-12-23: built-in blocked B-tensor product without BLAS (W52 i41b, backlog F7)

DUSK issue #41 (config B, BITE built with `BITE_BLAS=NONE`): the B tensor took 18 s before DUSK's own LAPACK / `dtrmm`
path and 1.7 s after. In BITE the no-BLAS `trmm_right_upper*` was `fallback::trmm_right_upper`, one axpy per row of U
and row of B. Profile (gperftools; own harness `scratch-w52-i41b/bt.cpp`: `DensityFitter::b_tensor_packed` on sucrose
def2-SVP + def2-universal-jkfit, nbf 432, naux 2143, 93528 packed rows, X outside the timing; AKL006, Xeon 8160):
without OpenMP 88 % of the samples in `fallback::trmm_right_upper` (B 62.6 s, of it 2.3 s three-index integrals), at 4
threads 78 % (15.7 s). Other BLAS fallbacks on the RI paths without BLAS: `la::gemm` (eigen path of the B tensor, RI-J/K
gradients, `mo_eri`, point potentials) was a plain k-blocked axpy loop; the per-vector solves of `apply_inverse` / `fit`
and the `FitResult` gemv are O(naux^2) per density and stay (the same code as with MKL); `StoredJK` uses no BLAS. Now
`trmm_right_upper*` and `gemm` (m n k > 32^3) of the no-BLAS build share one packed, register-tiled kernel (6 x 8 tiles
of `simd::fmadd` chains, k chunks of 256, 128-row passes; the triangular product stays in place by running the chunks
from the last to the first) with an 8 x 16 AVX-512 clone chosen by CPUID (as `StoredJK`) that runs the same per-element
chains. The parallelism is where it was, in the callers' fixed row blocks (`apply_inverse_root`, the batches of
`b_tensor_pairs`). Profile after (AVX2 kernel, without OpenMP): the tiles 53 % of the samples, packing and copies 8 %,
the three-index integrals most of the rest.

Timing: own interleaved loop (`ab.sh` builds MKL only), one Slurm job on AKL006 (shared, 16 cpus), n = 12 rounds, the
order old / new alternating, one `b_tensor_packed` per process; binaries and rounds in
`bench/20261223-220854-i41b-noblas-btensor` (`summary.txt`, from `scratch-w52-i41b/summ.py`: geometric mean of the paired
ratios with a 95 % t-interval). Old = 5b59b65 (#41), MKL = a442c42 in config A; median times:

| Build | old | new | new / old | MKL | new / MKL (old / MKL) |
|---|---|---|---|---|---|
| OpenMP (IOMP), 4 threads | 15.92 s | 2.60 s | 0.163 [0.148, 0.180] | 2.04 s | 1.27 [1.20, 1.35] (7.8) |
| OpenMP (IOMP), 8 threads | 8.71 s | 1.57 s | 0.180 [0.171, 0.188] | 1.15 s | 1.38 [1.32, 1.44] (7.7) |
| OpenMP off | 67.2 s | 8.66 s | 0.131 [0.126, 0.136] | 7.45 s (1 thread) | 1.17 [1.13, 1.21] (8.9) |

Rounding: new against old no-BLAS max\|dB\| 1.7e-12 (8.0e-13 of max\|B\| 2.18); new against MKL 4.4e-10 (2.0e-10), the
same as old against MKL (from X). Bit-identical: OpenMP at 1 / 4 / 8 threads and the OpenMP-off build (one hash),
the AVX-512 and the AVX2 kernel (`-DBITE_NO_AVX512_DISPATCH`), `b_tensor_pairs` over Q [600, 1600) against the
columns of the full two-pass tensor. The MKL B tensor of this tree is memcmp-equal to a442c42 at 1 / 4 / 8 threads.
The rest of the gap to MKL: its product runs faster per core (AVX-512 `dtrmm` / `dgemm` tiles). Not done: the no-BLAS
eigen decomposition (`fallback::eigh`).
## AKL005 / AKL006, 2026-12-24: B tensor, W52 item 8 (q8): benzene 16 threads, tile, aligned no-BLAS panels (backlog F8)

Benzene 16-thread question (backlog row 16, 1.080 of 2026-11-29): `ab.sh` a442c42 against the W52 integration head
(b7abd01 + bench cases), benzene def2-SVP + jkfit, `b_tensor_packed`, n = 15, exclusive AKL005: MKL 1.002 [0.998, 1.005],
1.002 [0.991, 1.013], 1.004 [0.962, 1.048] at 1 / 8 / 16 threads (no difference; the 16-thread time is 0.61 of the
8-thread one); no-BLAS 0.254 / 0.291 / 0.292 (the i41b kernel). Not reproduced; row 16 stays settled. The `_v0` / `_v1`
B-tensor paths were deleted on 2026-11-30 / 2026-12-10; none is left in `src/`, `bench/`, `tests/` or the consumers.
DUSK's `dgemm` after `b_tensor_pairs` (row 15): not re-measured (not reproduced in isolation on 2026-12-10).

MKL tile (`kTriangularTile` 256): bench case `b_tensor_trmm` (AKL006, 4 repetitions, random T and X), blocks of 64
and 256 rows (`apply_inverse_root` uses 64, 128 for naux > 2048): tile 128 and 512 are within 5 % of 256 at naux
1000 / 2000 / 4000 and 1 / 8 threads (e.g. naux 2000, 64 rows, 8 threads: 576 / 604 / 582 GFLOP/s for 128 / 256 / 512;
the largest gain, naux 4000, 256 rows, 8 threads, tile 512: 1.04); not changed, so the MKL B tensor keeps its bits.

No-BLAS product (row F7 kernel): breakdown (`b_tensor_breakdown`, base) sucrose transform alone 48.9 GFLOP/s at 1
thread against 80.8 with MKL, but 62 GFLOP/s for the same calls (128-row blocks of 76968 x 2143, same U) in a small
harness (`scratch-w52-q8/tk.cpp`). Same library, same data: a harness that also builds a `DensityFitter`
(`scratch-w52-q8/dz.cpp`) ran the identical loop in 6.9-7.1 s against 5.6-5.7 s. Not subnormals (none in the
integrals or the result), not data, not the OpenMP region, not code alignment (`-falign-loops=64`,
`-mbranches-within-32B-boundaries`: no change). The packed panel buffer placed at a 4096-byte boundary plus an offset
(both harnesses, 1 thread): offset 0 or 512 bytes 5.60-5.64 s, offset 16 or 32 bytes 6.88-7.25 s: a panel row is 64
bytes, and off a cache line every vector load from it is split over two lines. The buffers are now 64-byte aligned
(`aligned64` in `linalg.cpp`, the packed operands of `trmm_rn_blocked` and `gemm_blocked`); same instructions, same
bits. Harness after: sucrose transform alone 7.16 -> 5.81 s at 1 thread, 128-row calls at 48 threads 0.288 -> 0.248 s,
benzene-sized calls at 16 threads 0.0036 -> 0.0031 s.

`ab.sh` base (w52-q8-base, the same bench cases) against the branch, n = 10 paired rounds, exclusive AKL005 / AKL006,
ratio new / old of the minimum time with 95 % interval at 1 / 8 / 16 / 48 threads (bench build with `BITE_BLAS=NONE`
from a copy of `ab.sh`, `scratch-w52-q8/ab_blas.sh`):

| Case | no-BLAS | MKL |
|---|---|---|
| benzene packed | 0.933 [0.918, 0.947] / 0.967 [0.931, 1.005] / 0.943 [0.896, 0.993] / 0.968 [0.908, 1.031] | 1.001 [0.998, 1.004] / 0.997 [0.982, 1.013] / 0.964 [0.925, 1.004] / 0.961 [0.892, 1.035] |
| benzene pairs | 0.929 [0.918, 0.940] / 0.963 [0.922, 1.007] / 0.938 [0.900, 0.979] / 0.935 [0.874, 1.000] | 1.000 [0.995, 1.004] / 0.996 [0.989, 1.003] / 0.981 [0.955, 1.008] / 0.949 [0.891, 1.010] |
| decane packed | 0.934 [0.904, 0.965] / 0.937 [0.924, 0.950] / 0.934 [0.919, 0.950] / 0.975 [0.937, 1.015] | 0.998 [0.991, 1.006] / 0.998 [0.979, 1.018] / 1.004 [0.990, 1.019] / 1.019 [0.949, 1.094] |
| decane pairs | 0.912 [0.893, 0.932] / 0.959 [0.945, 0.973] / 0.957 [0.937, 0.977] / 1.067 [0.993, 1.146] | 1.000 [0.993, 1.006] / 0.994 [0.971, 1.018] / 1.002 [0.981, 1.024] / 0.989 [0.929, 1.051] |
| sucrose packed | 0.894 [0.845, 0.946] / 0.936 [0.911, 0.962] / 0.980 [0.963, 0.998] / 0.987 [0.971, 1.004] | 0.993 [0.977, 1.008] / 0.998 [0.985, 1.011] / 1.001 [0.991, 1.011] / 1.014 [0.992, 1.036] |
| sucrose pairs | 0.952 [0.902, 1.004] / 0.979 [0.950, 1.009] / 1.012 [0.989, 1.035] / 1.012 [0.975, 1.049] | 0.999 [0.995, 1.002] / 0.997 [0.977, 1.017] / 1.000 [0.970, 1.031] / 1.013 [0.952, 1.078] |

`b_tensor_setup` (code unchanged): no difference except benzene no-BLAS 48 threads 0.869 [0.808, 0.935] and MKL
benzene 1 thread 1.023, decane 8 / 16 threads 1.018 / 1.012 (identical `linalg.cpp` object code on both sides, so
this is the noise floor of these millisecond cases). Nodes: AKL005 / AKL006 (2 x 24 cores), no-BLAS decane on AKL003G and
MKL sucrose pairs on AKL002G (48 logical CPUs: 48 threads there share cores). The sucrose runs used the branch before
the factorisation helpers were set back to the base (aligned there too in a first version); the timed code is the same.
Directories `bench/20261224-*-q8-*`; per-thread table `scratch-w52-q8/q8sum.py <dir>`.

No-BLAS sucrose `b_tensor_packed` 9.41 -> 8.02 s at 1 thread (MKL 6.89 s). The gain falls with the thread count: the
worker threads' buffers come from other malloc arenas and are often aligned already, and the three-index integrals and
memory traffic weigh more. Bits: no-BLAS sucrose B memcmp-equal to the base at 1 / 8 / 16 / 48 threads (hash
2570e14d22ca7636, as i41b), `b_tensor_pairs` hash and the Q-range check unchanged; MKL B memcmp-equal to the base at
1 / 8 / 16 / 48 threads (b4df0f6599a22236), the MKL object code of `linalg.cpp` is identical. Also tried, bit-preserving,
not kept: A packed in micro-panels (slower), U packed once per chunk for several row passes (slower), the chain of a
chunk carried across steps of 128 / 64 k so that a panel pair stays in L1 (+3 % at 1 thread, none at 48 threads). k
chunks of 128 instead of 256 were 6-8 % faster on sucrose-sized calls but change the rounding of the no-BLAS B tensor.
## AKL005, 2026-12-23: `contract_point_potential` screening per point block (issue #47, backlog row 33)

Question (DUSK, issue #47): sucrose / def2-SVP HF, grid level 1, 97837 points, 16 threads: a full COSX K build takes
7-8 s, an incremental one (max |dD| 1e-2 .. 6e-6) still 7.1 .. 4.1 s; DUSK suspected the per-(pair, point) bound.
Bench case (new): sucrose / def2-SVP (432 functions, 204 shells), 2174 points per atom (97830) at 0.1 .. 8 bohr,
weights 4 pi r^2 dr times a fuzzy partition, sorted into spatial blocks of <= 256 points like DUSK's grid; F = w X D
(density-like D) or w X dD (dD = 1e-5 times another such matrix), calls of 8192 points with a plan, threshold 1e-11
(DUSK's K screening at level 1: 10 x integral_threshold). Base: difference density 1.65 s, full 3.15 s (median of 12,
AKL005): the same "half a build" floor.

Where the incremental build went (gperftools, 16 threads, share of the call; base -> new):
per-(pair, point) screening test 18 % -> 5 %; Hermite R / Boys kernels 30 % -> 35 %; contraction with F (indexed
fma / gathers) 14 % -> 15 %; MKL gemm 11 % -> 13 %; OpenMP wait at the ends of the calls 10 % -> 12 %; memset /
memcpy / libm 7 % -> 9 %. Only 17 % of the (pair, point)s are computed at 1e-11 (3.6e8 of 2.0e9), but at about
twice the cost per (pair, point) of the full build (~110 ns against ~55 ns): a partly kept (pair, block) pays the
gemm call, the gathers and the R set-up for few points.

Change: per block of 128 consecutive points the bounding sphere and, per shell, the largest and smallest per-point
factor maxima; per pair `block_screen` skips the block (bound at the nearest distance times the largest factors
below the threshold), keeps every point (bound at the farthest distance times the smallest factors not below), or
leaves it to the per-point rule. Both outcomes imply the per-point outcome at every point (distances moved
outwards and the comparisons made with a 1e-12 relative margin; only for thresholds >= 1e-100 and blocks of >= 8
points), so the computed (pair, point)s are those of the per-point rule. The per-point rule now computes flags
(vectorised) before the kept indices, and a partly kept block of a pair of two non-s shells is contracted on the
gathered kept points (each G element gets the same products in the same order). Outcomes
(share of (pair, block)s skipped / kept whole / per point), 1e-11: difference density 37 / 1 / 62 %, full density
10 / 51 / 39 %; at 1e-14: 17 / 24 / 59 % and 6 / 74 / 20 %.

Results are bit-identical to the code before (scratch driver on the bench data, memcmp of G, 4.2e7 doubles each:
full and difference density at thresholds 1e-14, 1e-12, 1e-11, 1e-10, 1e-8; and 1, 3, 16 threads identical on two
calls at 1e-11), so the
screening error is unchanged: max |G - G(off)| / (nbf tau) <= 0.027 at every threshold above; the point sum
sum_g X G changes by -5.6e-10 (full, E = 4.50) and 5.7e-9 (difference, E = 5.2e-4) at 1e-11.

`ab.sh` (old = 5848d10, the issue #42 branch plus this bench case, worktree `w52-i47-base`; new = this change),
`pointpot` cases of the scf suite, n = 12 paired rounds, exclusive AKL005 (Xeon Platinum 8160),
`bench/20261223-215105-i47-block2`, new / old with 95 % interval:

| case | new / old | old -> new (median of 12) |
|---|---|---|
| COSX K sucrose / def2-SVP, 97830 points, difference density 1e-5, 1e-11, 16 threads | 0.788 [0.761, 0.816] | 1.65 s -> 1.30 s |
| same, full density | 0.864 [0.819, 0.912] | 3.15 s -> 2.70 s |
| contract benzene / decane 4000 points, 1 and 8 threads (default 1e-14) | 0.913 to 0.957, faster | |
| small-call and plan-budget contract benzene 512 points in 8 / 64 / 512 points | 0.934 to 0.991 faster, one 0.998 no difference | |
| contract 512 points in 1-point calls (no block tests below 8 points) | 1.003 [0.998, 1.008] / [0.997, 1.009], no difference | |
| dense benzene 100 points, 1 / 8 threads | 0.984 [0.966, 1.002] / 0.974 [0.963, 0.986] | |
| gradient cases (code unchanged) | 0.968 to 1.008, all inside their intervals | |

A first run with block tests also on 1-point calls measured those at 1.006 [1.000, 1.011] / [1.000, 1.012]
(`bench/20261223-213548-i47-block`, otherwise the same picture: difference density 0.785 [0.760, 0.812], full 0.849
[0.801, 0.899]); hence the 8-point minimum. In DUSK terms, if its grid and factors behave like the bench case, an
incremental build at 4.1 s would take about 3.2 s and a full one at 7-8 s about 6-7 s (not measured on DUSK's data);
the rest of the floor is integral work on pairs the rule keeps plus per-(pair, block) overhead (backlog row 33).

## AKL005, 2026-12-24: `contract_point_potential` with several densities per call (issue #46, backlog row 36)

Question (DUSK, issue #46): UHF (2 densities), `build_nonsymmetric` (2 factors per density) and batched response
products call `contract_point_potential` once per density, so the pair integrals A of every kept (pair, point) are
evaluated nd times. Change: `contract_point_potential(..., ndens, F, G, ...)` (and the plan overload, C
`bite_contract_point_potential_multi` / `bite_point_potential_plan_contract_multi`) evaluates R and the gemm of a
kept (pair, 128-point block) once and contracts with every density; screening with the factor maxima over the
densities (a (pair, point) is skipped only if every density would skip it). `contract_point_potential_gradient`
got the same form for ndens factor pairs. Bench cases (new, same grid, plan, 8192-point calls, 16 threads and
threshold 1e-11 as the issue #47 cases): UHF (D_alpha, D_beta = D / 2 +- a spin-like pattern / 10; 2 densities)
and a non-symmetric UHF build (D_s + N_s and its transpose per spin; 4 densities); old = one call per density
(d2bc0a8, worktree `w52-i46-base`), new = one call per batch.

`ab.sh` n = 12, exclusive AKL005, `bench/20261224-044919-i46-multi3`, new / old with 95 % interval:

| case | new / old | old -> new (median of 12) |
|---|---|---|
| COSX K sucrose / def2-SVP, 97830 points, UHF (2 densities), 1e-11, 16 threads | 0.591 [0.562, 0.623] | 5.30 s -> 3.22 s |
| same, non-symmetric UHF (4 densities) | 0.377 [0.361, 0.395] | 11.11 s -> 4.15 s |

A multi call costs about 1.2 (2 densities) and 1.5 (4 densities) single-density calls; the rest per density is the
contraction with F_s (about 15 % of a single call in the issue #47 profile) and the transposes of F and G. Rough
timings in the scratch driver (shared AKL005, best of 3, 8 densities incl. D and dD): 2 / 4 / 8 densities 0.58 /
0.39 / 0.32 of the separate calls. (pair, point)s computed at 1e-11: UHF 1.21e9 in one call against 1.20e9 for one
spin alone (2.40e9 for both calls); four densities (D_alpha, D_beta, D_alpha + N and its
transpose) 1.21e9 (4.80e9).

Accuracy (scratch driver on the bench data, 8 densities: UHF, non-symmetric UHF, D, dD; thresholds 1e-14, 1e-11,
1e-8; nd = 1, 2, 4, 8): nd = 1 is bit-identical (memcmp, 4.2e7 doubles) to the single call, and the single call is
bit-identical to the tree before (9 G arrays: D, D_alpha, dD at the three thresholds). For nd > 1 each density's
G differs from its separate call by the terms another density keeps: at most 0.013 / 0.014 / 0.022 nbf tau (nd 2 /
4 / 8, threshold 1e-11; 1e-14 and 1e-8 alike); the error against `Screening::off()` stays within the single-call
bound, max |G - G(off)| / (nbf tau) <= 0.0235 over all densities, nd and thresholds (single calls up to 0.027);
the difference density in the 8-density call drops from 0.022 to 2e-6 (the full densities keep nearly every term).
1, 3 and 16 threads give identical bits for nd 4 and 8.

Single-density calls: the first version looped over the densities with a run-time count also for one density;
`ab.sh` measured 1-point calls at 1.052 [1.043, 1.062] / 1.053 [1.042, 1.065] and 8-point calls at 1.03
(`bench/20261224-042932-i46-small`). The single-density calls now use an instantiation with the count fixed at 1:
all small-call cases no difference (`bench/20261224-044556-i46-small3`, AKL005, n = 12). All `pointpot` cases,
n = 10, exclusive AKL002G (`bench/20261224-044927-i46-all2`): the two multi cases 0.605 [0.581, 0.630] / 0.390
[0.376, 0.404], three gradient cases 0.984 faster, 17 value cases 1.010 to 1.052 slower (small and plan-budget calls
of 8 and 64 points, 4000-point contract, dD 1.020); a rerun of every `contract` case of the scf suite on AKL005
(n = 12, `bench/20261224-051516-i46-contract`) found 39 of 40 no difference, the one flagged an untouched StoredJK
case (1.010 [1.000, 1.020]), so the AKL002G picture is not reproduced. Not measured on DUSK's own grids and
factors.

### Issue #52 follow-up i52b: run-time AVX2 + FMA dispatch in portable builds (2026-12-24)

`BITE_AVX2_DISPATCH` (default `ON`, clang, x86-64, `BITE_ARCH=portable`): twelve kernel sources compiled a second time
as AVX2 + FMA copies, chosen once per process by CPUID / XCR0 (`docs/implementation.md`, build section). Chosen by a
gperftools profile of portable against x86-64-v3 (`bench/20261224-045947-prof-i52b-survey`, samples per compile unit:
coulomb_4c, coulomb_3c_batch, boys_simd, hermite_scaled_batch, overlap_3c, deriv_fast_coulomb, coulomb_2c3c, boys,
one_body_gh, hermite_box hold the gap; boys / hermite_box / coulomb_2c3c also fix the bits through their scalar FMA).

One Slurm job, three builds of the same tree (dacd86b + this change; MKL + Intel OpenMP, clang 22.1.8, Release):
`x86-64-v3` (v3), portable with `BITE_AVX2_DISPATCH=OFF` (pnd), portable with the dispatch (pd). Xeon Platinum 8160
(AVX-512 node AKL005, shared, 16 cpus, pinned), n = 12 interleaved rounds (side order rotating), per round
`--suite 3c,4c` (the issue #52 cases), `--suite scf --filter "build_jk nonsymmetric_k benzene/def2-SVP"` and
`--suite deriv --filter benzene/def2-SVP` (`bench/20261224-052854-i52b-dispatch`, summaries in `v3-vs-pd/` and
`pnd-vs-pd/`). Ratios pd / reference, geometric mean of the paired per-round ratios with 95 % interval:

- pd / v3: all 30 cases 0.995 (13 faster, 5 slower, 12 no difference). Issue #52 cases 0.992 (0.985 [0.984, 0.987]
  4c benzene to 0.998 [0.990, 1.006] 3c water); build_jk 0.988 [0.980, 0.997] / 0.989 [0.979, 0.999] at 1 / 8
  threads; deriv suite 0.997 (0.973 [0.956, 0.991] nuclear @8t to 1.018 [0.973, 1.064] overlap_deriv @8t; slower
  beyond the interval: coulomb_3c @8t and coulomb_3c_gradient @8t 1.010, int1e_ipkin 1.005, int3c2e_ip1 / ip2 1.004 /
  1.003). So a portable build on an AVX2 CPU runs at x86-64-v3 speed (the dispatch costs a flag load and a tail jump
  per kernel call).
- pd / pnd: all 30 cases 0.755 (28 faster, 2 no difference). Issue #52 cases 0.670 (0.536 [0.536, 0.537] 4c water
  cc-pVTZ to 0.839 [0.835, 0.844] 3c benzene `<abP>`), i.e. pnd / v3 about 1.49 as in the issue #52 entry; build_jk
  0.669 [0.663, 0.675] / 0.674 [0.670, 0.677]; coulomb_4c_gradient 0.530 [0.527, 0.533] / 0.540 [0.538, 0.541];
  deriv suite 0.795.
- Bits (`scratch/w52-i52b/bits`, OpenMP off, 1 thread): 14 driver results (coulomb_4c water def2-SVP / cc-pVTZ / erfc,
  coulomb_3c_packed benzene + jkfit with 1/r, erf, erfc, coulomb_2c, overlap_3c, overlap + kinetic, build_jk,
  coulomb_4c_gradient, coulomb_3c_gradient, coulomb_2c_deriv, coulomb_3c_deriv_orb) memcmp-equal between the v3
  build and the portable build with the dispatch on this CPU; the portable build with `BITE_ISA=baseline` differs in
  8 % to 47 % of the values, at most 2.9e-16 of the largest element. On the review's wider set (R14, 53 results)
  Hessians reach 4.6e-15 and the density-fitted results 3.4e-14 (`coulomb_matrix_ri`) and 1.7e-12
  (`ri_jk_gradient`); a one-ulp change of the density moves those two by 2.4e-14 and 6.6e-12 in one build (metric
  condition 2.2e9), so this is the conditioning of the fit (`docs/implementation.md`, "Error").
- Code: `libbite.a` text 6.66 MB (pnd) -> 7.89 MB (pd), +1.22 MB (+18 %); v3 5.90 MB. The x86-64-v3 objects of the
  twelve sources are instruction for instruction those of #52 (no dispatch code in AVX2 builds).

### W52 Q2: AVX2 + FMA copies of ECP, point potentials, StoredJK and the no-BLAS linear algebra (2026-12-24)

Profile first (`bench/20261224-155539-q2-prof1`, `-q2-prof1n`, n = 5, portable with the i52b copies (p0) / x86-64-v3):
build_jk 1.003 / 1.009 (`jk_direct` not copied), `StoredJK` 1.07 to 1.14, point potentials 1.06 to 1.18, ECP 1.40 to
1.70; without BLAS B tensor 2.1 to 2.3, inverse root 1.6 to 2.2. New copies: `integrals/ecp_kernel`, `md/hermite_point_batch`,
`drivers/point_potential`, `drivers/stored_jk`, `drivers/linalg` (`BITE_BLAS=NONE` only; `docs/implementation.md`, build
section). One Slurm job per BLAS setting, three builds each (clang 22.1.8, Release, Intel OpenMP): x86-64-v3 and p0 of
b6ac0b3, portable with the new copies (pd). AKL005 (Xeon Platinum 8160, shared, 16 cpus, pinned), n = 12 interleaved rounds,
geometric mean of the paired ratios with 95 % interval:

- MKL (`bench/20261224-162654-q2-final`), pd / p0: `ecp` AuClPH3 0.682 [0.674, 0.689] / 0.680 [0.672, 0.688] at 1 / 8
  threads, `ecp_gradient` 0.590 [0.585, 0.595] / 0.545 [0.531, 0.559]; point potentials contract benzene 4000 points 0.878
  [0.860, 0.895] / 0.881 [0.820, 0.947], COSX K sucrose (97830 points, 16 threads) 0.837 [0.825, 0.849]; `StoredJK` J+K
  P1_test 0.884 [0.873, 0.895] / 0.898 [0.883, 0.912], benzene 0.879 [0.874, 0.884] / 0.902 [0.894, 0.911]. pd / v3: 0.950
  [0.937, 0.964] (`ecp_gradient` @8t) to 1.003 [0.964, 1.044]; 5 of 11 faster, 6 no difference. p0 / v3 was 1.10 to 1.74.
- `BITE_BLAS=NONE` (`bench/20261224-163328-q2-finaln`), pd / p0: `b_tensor_packed` benzene + jkfit 0.460 [0.459, 0.461],
  `fitter_setup inverse_root` sucrose 0.483 [0.450, 0.519] / 0.586 [0.554, 0.619] / 0.601 [0.554, 0.653] at 1 / 4 / 8
  threads; pd / v3 0.938 [0.925, 0.952] (B tensor) and 0.97 to 1.02 (no difference); p0 / v3 was 1.64 to 2.15.
- Bits (`scratch/w52-q2/bits`): 24 results (ECP CH3I / AuClPH3 with gradients and Hessian; dense, contracted, several
  densities, with plan, gradient, Hessian and contracted Hessian of the point potentials; `StoredJK` J/K, two densities
  non-symmetric; built-in gemm, trmm, tiled Cholesky, inverse transpose, eigh, fallback gemm; B tensor, inverse root,
  `ri_jk_gradient`) memcmp-equal between x86-64-v3 and pd, with BLAS NONE / OpenMP off and with MKL / Intel OpenMP at 1 and
  8 threads; the x86-64-v3 results are those of b6ac0b3 (24 of 24, both settings). pd with `BITE_ISA=baseline` differs by at
  most 1e-15 of the largest element except behind the metric solve (B tensor 1.2e-10, inverse root 2.7e-8,
  `ri_jk_gradient` 3.9e-12; conditioning, as in the i52b entry).
- Code: `libbite.a` text 9.79 MB (p0) -> 11.65 MB (pd) with MKL, 9.81 -> 11.79 MB without BLAS (+1.9 / +2.0 MB, +19 / +20 %);
  x86-64-v3 8.18 / 8.23 MB. `bite_bench` (static) 27.5 -> 29.3 MB.

## AKL002 / AKL006, 2026-12-24: `coulomb_4c_hessian` with one fused, density-contracted kernel call per quartet (W52 Q13, backlog row 29 c)

DUSK-like cases `scf/hess4c dusk coulomb_4c_hessian <system> <n>t` (`bench/scf_cases_hess4c.hpp`: one term, Da = Db =
core-Hamiltonian density, cj = 1/2, ck = -0.05 as DUSK's RKS B3LYP exact-K Hessian, default options), `ab.sh
w52-q13-4c-hess-base w52-q13-4c-hess scf --threads 16 --n 10 --quick`, exclusive nodes AKL002G (heptane) and AKL006 (decane), both Xeon Platinum 8160,
`bench/20261224-193227-q13-heptane`, `bench/20261224-194809-q13-decane`. New / old, minimum time per round, geometric mean with
95 % t-interval; old = b6ac0b3 plus the bench cases.

| system | 1 thread | 16 threads | old time 1 / 16 threads |
|---|---|---|---|
| heptane def2-SVP (178 functions) | 0.920 [0.905, 0.935] | 0.894 [0.888, 0.900] | 46.8 s / 3.52 s |
| decane def2-SVP (250 functions) | 0.900 [0.895, 0.905] | 0.887 [0.883, 0.892] | 130.5 s / 9.82 s |

Profile before (gperftools, heptane, 1 thread, Slurm): the GEMM tiles of the three `coulomb_4c_core` calls per
quartet (`fma_exact` / `set1` inlined there 28 %, `gemm1_tile` 13 % and more, `gemm_tile` 8.5 %), `reduce_deriv_block*`
9.3 %, `coulomb_4c_core` itself 6.8 %; Boys / R about 2 %. 16 threads run 13.3 times faster than 1 (old code, times
above), so the work distribution was left alone. The fused call has about a third of the
flops (estimate over the propane quartets: 8.2 against 24.5 GFMA), but small classes are set-up bound, so the gain
is 8-11 %. Output: largest deviation from the old code 5.6e-13 absolute (1.7e-14 of the largest element, heptane;
decane 4.7e-13, 9.0e-15), identical for 1 and 16 threads (memcmp, one density per process). Screening unchanged.
The 1.7e-14 is specific to these molecules. Review R25 (96 random 3-atom molecules, l <= 6, J / K / J+K, omega 0 and +-0.3,
sph / cart) measured new against old up to 5e-13 of max|H| for well-conditioned cases (exponents 0.25..4) and up to 1.6e-11 for
ill-conditioned ones (exponents 0.08..60); reversing the shell order in the same library changes H by 4e-12..2.8e-11, so the
difference is shell-reordering noise, and the agreement with 5-point finite differences of coulomb_4c_gradient (screening off) is unchanged
(max error / max|H| 5.909e-11 old, 5.908e-11 new).

### W52 Q20: `StoredJK::contract` K block and value prefetch (2026-12-24)

Bound first (`audit/w52/Q20_STOREDJK_CONTRACT.md`): J + K of the core density read the store at 4.3 GB/s (1 thread) and
50-55 GB/s (16 threads) against 10.1 / 111 GB/s of a plain parallel read on the Xeon 8160; with the K arithmetic replaced
by a plain sum of the values K only ran at the read rate, so the K block (D gathers, lane inserts / extracts) and the
per-quartet overhead were the bound. Change: `k_block` (K in lanes over the last ket index with more than one function,
contiguous loads and broadcasts only; row and per-run kernels share it), software prefetch 4 KiB ahead of every block,
J lane updates without extracts (bit-identical). New bench cases: `StoredJK contract J+K Malbac-like/def2-SVP` (52 atoms,
Pd of NoSpherA2's malbac.xyz replaced by Ni without f, 566 functions, 25.6 GB at 1e-12; filter must name `Malbac`) and
P1_test J + K at 16 threads. `ab.sh w52-q20-base w52-q20-storedjk scf`, exclusive nodes (Xeon Platinum 8160), minimum per
round, geometric mean new / old with 95 % t interval:

| case | 1 thread | 8 threads | 16 threads |
|---|---|---|---|
| Malbac-like J + K (AKL006, n = 10, `bench/20261224-235248-q20-malbac-final`) | 0.867 [0.848, 0.886] (6.3 -> 5.4 s) | | 0.791 [0.776, 0.806] (0.49 -> 0.40 s) |
| P1_test J + K (AKL002G, n = 12, `bench/20261224-235322-q20-p1-final`) | 0.804 [0.801, 0.807] (0.74 -> 0.59 s) | 0.832 [0.813, 0.850] | 0.787 [0.762, 0.814] (0.076 -> 0.061 s) |
| P1_test dD 1e-6 / 1e-10 / 1e-16 | 0.842 / 0.861 / 0.990 [0.977, 1.003] | 0.877 / 0.944 / 0.988 [0.952, 1.025] | |
| benzene def2-SVP J + K | 0.796 [0.786, 0.806] | 0.806 [0.798, 0.814] | |
| water cc-pVTZ J + K | 0.954 [0.948, 0.961] | 0.973 [0.933, 1.015] (no difference) | |

10 faster, 0 slower, 3 no difference (P1 run); 2 of 2 faster (Malbac run). Bits: J memcmp-equal to the base; K differs by
8.0e-17 (P1_test) and 3.8e-16 (Malbac-like) of max |K| (largest relative difference over the elements above 1e-6 of the
largest: 1.4e-12 / 1.2e-11), against 1.8e-15 / 2.7e-15 between the base and `build_jk`; identical at 1 and 16 threads.
Memory: + 3 doubles per density array, chunk buffer and streaming window.

## AKL002, 2026-12-24: `multipole_hessian` work distribution (BITE #43 follow-up, backlog row 38)

`bench/scf_cases_mphess.hpp` (new), origin (0.3, -0.2, 0.1), `ab.sh w52-q5-base w52-q5-multipole-par scf --filter mphess
--n 10 --threads 48`, exclusive node AKL002 (Xeon Platinum 8160), `bench/20261224-090143-q5-mphess2`. New / old, minimum
time per round, geometric mean with 95 % t-interval. Orders 1 and 2 have 3 and 6 components.

| system / basis | order | 16 threads | 48 threads |
|---|---|---|---|
| C33H68 (101 atoms) def2-SVP | 2 | 0.873 [0.852, 0.893] | 0.688 [0.675, 0.702] |
| C33H68 | 1 | 0.931 [0.912, 0.949] | 0.849 [0.809, 0.892] |
| C15H32 (47 atoms) def2-SVP | 2 | 0.853 [0.844, 0.862] | 0.757 [0.721, 0.794] |
| C15H32 | 1 | 1.068 [1.043, 1.095] | 1.208 [1.108, 1.316] |
| water def2-TZVP | 2 / 1 | 1.118 [0.912, 1.370] / 1.488 [1.348, 1.641] | 1.392 [1.242, 1.561] / 1.374 [1.305, 1.446] |

Water takes 0.1 to 0.9 ms, so the slower ratios there are about 0.1 to 0.25 ms of planning and a second parallel region.
`multipole_deriv_atoms` (unchanged code): all 12 cases inside the interval. Output: the sums are ordered differently,
largest deviation from the old code 4.3e-7 absolute (1.4e-14 of the largest element, order 4, C33H68); identical across
1/3/16/48 threads (memcmp).

## AKL007, 2026-12-24: `ao_values` speed pass (W52 Q4)

New bench cases `ao_q4 <sys> <sph|cart> d<n> @<N>t` (suite `scf`): `ao_values` on 128-point blocks with shell lists
from `ao_shell_radii(1e-10, deriv)`, benzene def2-TZVP and def2-QZVPPD (g on C), spherical and cartesian, deriv 0 to
4, 1 and 16 threads; each case prints a hash of its output bytes and a memcmp of 16 against 1 thread. Profile of the
code before (gperftools, 1 thread, def2-QZVPPD spherical; shares of the case's samples): d0 exponentials 44 %, stores
11 %, `Basis::shell` 5 %; d1 (def2-TZVP) exponentials 38 %, stores 20 %; d2 stores 36 %, exponentials 16 %,
`shell_out` 20 %; d4 stores 31 %, the Leibniz terms of components 20..34 about 20 %, `d3_out` about 10 %, exponentials 4 %.

Step 1, exact zeros: a primitive whose `a r^2` exceeds `kernel::kExpNegZero` = 746 in all four lanes has an
exponential of exactly +0 and is skipped with its radial-sum updates (bit-identical, see `ao_grid.cpp`); the shell
views are taken once per call. First look (`ab.sh`, n = 3, shared AKL002G, `bench/20261224-125919-q4-try1`): d0 0.905
to 0.92, d1 0.94 to 0.96 where outside the interval, 12 faster / 0 slower / 28 no difference; every output hash equal
to the base and 16 threads equal to 1 thread in all 40 cases.

Step 2, deriv 4 separable form: shells of one primitive with 1 <= l <= 6 take components 20..34 from
d^alpha (x^i y^j z^k e^(-a r^2)) = P_i^(ax)(x) P_j^(ay)(y) P_k^(az)(z) e^(-a r^2) (`shell_ang_d4sep`), so the Leibniz
sum and the 35 radial derivatives per contraction drop out there. Deviation from the Leibniz form, relative to each
component's maximum over the points: 4.7e-15 in `properties.test_ao_grid` in one run, which is not a bound (review R22 measured up to 9.1e-15 of the component maximum against the base; against a long double reference the new code deviates by 6.3e-15, the base by 9.6e-15; one-primitive shell against the
same shell as two half primitives, l = 1..6, points down to 0.2 bohr from the centre; criterion 1e-14) and 3.8e-16 in
a C API dump (benzene def2-TZVP / def2-QZVPPD / cc-pVQZ, water cc-pV6Z, random shells l <= 10, spherical and
cartesian; 2.1e7 of 1.1e8 doubles differ); components 0..19 and orders 0 to 3 bit-identical. First look (n = 3, `bench/20261224-133027-q4-try2`, l >= 2 only): d4 at 1 thread 0.870 to 0.918; p
shells added: a further 0.963 to 0.971 (`bench/20261224-q4-sepL1`, n = 6, d4 cases, 1 thread).

Result, both steps against the base (fd1c7ff library with the same bench), exclusive AKL006 (Xeon Platinum 8160), the
binaries of `ab.sh` (`bench/20261224-143219-q4-final`) run by its job script with OMP_PLACES=cores OMP_PROC_BIND=close
and without `--pin` (the `ao_q4` cases run after the pin is released), n = 10, `ab.sh --summary`
(`bench/20261224-q4-final-excl`): 33 faster / 0 slower / 7 no difference. Ratio new / base, 95 % interval in the full
table:

| case (benzene) | d0 1t | d0 16t | d1 1t | d1 16t | d2 1t | d2 16t | d3 1t | d3 16t | d4 1t | d4 16t |
|---|---|---|---|---|---|---|---|---|---|---|
| def2-TZVP sph | 0.890 | 0.909 | 0.920 | 0.926 | 0.975 | 0.975 | 0.988 = | 0.990 = | 0.867 | 0.948 |
| def2-TZVP cart | 0.897 | 0.905 | 0.921 | 0.920 | 0.972 | 0.969 | 0.991 | 1.001 = | 0.847 | 0.951 |
| def2-QZVPPD sph | 0.927 | 0.921 | 0.945 | 0.938 | 0.976 | 0.991 | 0.996 = | 1.002 = | 0.842 | 0.955 |
| def2-QZVPPD cart | 0.911 | 0.906 | 0.942 | 0.939 | 0.978 | 0.991 | 0.999 = | 0.996 = | 0.828 | 0.948 |

(= no difference.) Orders 0 to 3: output hashes equal to the base in every case and round; order 4 differs (step 2).
16 threads give the bytes of 1 thread in all 40 cases (memcmp per block), and the C API dump at 16 threads equals the
one at 1 thread at every order. The same binaries under plain `ab.sh` on a shared node (AKL003G, n = 12,
`bench/20261224-143219-q4-final`) agree at 1 thread (d0 0.90 to 0.93, d1 0.94 to 0.97, d2 0.97 to 0.98, d4 0.86 to
0.90); its 16-thread cases from d2 on were bimodal in both builds (d3, unchanged code: 42 or 110 ns per point and
function from round to round), so most of them came out "no difference" with wide intervals, and one, def2-TZVP sph
d4 @16t, "slower" at 1.235 [1.006, 1.515] (the exclusive run: 0.948 [0.943, 0.954]). The 16-thread gain is smaller from d2 on because the
stores of the output (35 components at d4) then share the memory bandwidth.

Profile after both steps (1 thread, def2-QZVPPD spherical): d1 exponentials 28 %, stores 29 %; d4 stores 36 %, the rest
spread over the deriv-3 part, cart->sph and the separable products. Not done: non-temporal stores (they would save the
read-for-ownership traffic of the output, but leave the block out of cache for the consumer that reads it next, and
need 32-byte aligned rows, which the [comp][point][function] layout does not give); the separable form for contracted
shells (one table set per primitive); anything that changes the bits of orders 0 to 3.


## AKL005, 2026-12-24: `build_jk` with many densities: density-interleaved update, fold of written rows by slices (W52 Q12, backlog row 40)

Question (W52 Q10 profile): DUSK's exact-K analytic Hessian (n-heptane B3LYP/def2-SVP, 16 threads) spends 74 of 89 s in
the CPHF, mostly in `build_jk` for the response densities. How DUSK calls it (8ea8a18, `scf/response.cpp`
`jk_all`, `hessian/analytic.cpp` `mo_response`): one `build_jk` call per CPHF iteration with every active right-hand
side (batch `cphf_batch` = 827 at memory_mb 8000, so all 3 natom = 69 in one call; iterations 10-12 have 67 / 46 / 33),
symmetric densities (`vo_trial`, `build`, not `build_nonsymmetric`), J and K, omega 0, threshold 1e-12,
`buffer_bytes` = min(0.75 memory_mb, 4 threads buffers). `build_jk` already computed each quartet once for all
densities (screening with the maxima over the densities); what grew with nd was the per-density update (planar, short
compile-time ket loops per density) and the fold: one thread folded whole buffers of 2 nd nbf^2 doubles (35 MB for
heptane, nd 69) up to 512 times per call. Before: nd 69 took 3.6 s at 16 threads and 3.5 s at 48 (34 s at 1 thread).
Change: from 14 density planes on the densities and buffers are density-interleaved and `quartet_update_multi`
applies each integral to all densities in one contiguous loop; `SlicedFold` zeroes and folds only the rows a chunk
wrote, in up to 64 row slices folded by several threads at once; the window now counts buffers folded in every slice
(implementation.md section 10, "Many densities"). Bench cases `build_jk multi|singles @<nt>t <heptane|decane>/def2-SVP
nd=<k>` (bench/scf_cases_jkmulti.hpp: 69 vo trial densities of the converged RHF orbitals, scaled to max|X| = 1 as
DUSK, DUSK's threshold and buffer_bytes).

`ab.sh` n = 10, exclusive AKL005, 16 threads, old = 05ddb01 (`wt/w52-q12-base`, bench only), new / old with 95 %
interval, `bench/20261224-143748-q12-multi16b`:

| one call with nd densities | heptane (178 bf) new / old | old -> new (median) | decane (250 bf) new / old | old -> new (median) |
|---|---|---|---|---|
| nd 1 | 0.995 [0.945, 1.048] | 0.236 -> 0.243 s | 1.004 [0.957, 1.054] | 0.582 -> 0.594 s |
| nd 2 | 0.991 [0.940, 1.045] | 0.265 -> 0.271 s | 0.996 [0.950, 1.044] | 0.663 -> 0.668 s |
| nd 3 | 0.989 [0.937, 1.044] | 0.295 -> 0.299 s | 0.987 [0.945, 1.030] | 0.745 -> 0.736 s |
| nd 9 | 0.950 [0.913, 0.989] | 0.502 -> 0.484 s | 0.956 [0.922, 0.991] | 1.240 -> 1.192 s |
| nd 24 | 0.527 [0.512, 0.542] | 1.128 -> 0.592 s | 0.538 [0.526, 0.550] | 2.694 -> 1.471 s |
| nd 69 | 0.330 [0.325, 0.335] | 3.645 -> 1.199 s | 0.353 [0.347, 0.358] | 8.355 -> 2.952 s |

48 threads (`ab.sh` n = 10, exclusive AKL005, `bench/20261224-151758-q12-multi48`): new / old nd 69 0.204 [0.198, 0.209] heptane
(3.39 -> 0.69 s) and 0.202 [0.197, 0.207] decane (8.84 -> 1.78 s); nd 24 0.347 [0.335, 0.360] / 0.319 [0.311, 0.326];
nd 9 0.607 [0.574, 0.642] / 0.697 [0.653, 0.744]; nd 3 heptane 0.917 [0.864, 0.973], decane no difference; nd 1 and 2
no difference (heptane nd 1 0.999 [0.941, 1.059], decane 1.020 [0.965, 1.077]).

One call against nd single calls of the same densities (new tree; `ab.sh` new vs new, every process one paired
sample: heptane n = 20, exclusive AKL005, `bench/20261224-143921-q12-ms-heptane-b`; decane n = 12, shared AKL node
with 32 cpus, `bench/20261224-143947-q12-ms-decane-b`; ratio multi / singles with 95 % interval; summary script
`audit/w52/q12_ms_summary.py`):

| nd | heptane multi / singles | medians | decane multi / singles | medians |
|---|---|---|---|---|
| 1 | 0.996 [0.992, 1.001] | 0.249 / 0.249 s | 1.000 [0.994, 1.007] | 0.603 / 0.603 s |
| 2 | 0.558 [0.555, 0.562] | 0.278 / 0.497 s | 0.560 [0.557, 0.563] | 0.675 / 1.205 s |
| 3 | 0.412 [0.409, 0.415] | 0.308 / 0.741 s | 0.414 [0.411, 0.418] | 0.749 / 1.805 s |
| 9 | 0.220 [0.218, 0.222] | 0.493 / 2.222 s | 0.221 [0.218, 0.225] | 1.201 / 5.390 s |
| 24 | 0.101 [0.100, 0.102] | 0.609 / 5.973 s | 0.102 [0.101, 0.104] | 1.480 / 14.39 s |
| 69 | 0.071 [0.070, 0.072] | 1.219 / 17.20 s | 0.072 [0.071, 0.074] | 3.005 / 41.32 s |

(Before the change nd 69 was 3.6 / 17.2 s = 0.21 of the single calls for heptane.)

DUSK end to end (8ea8a18 unmodified, built Release in `scratch/w52-q12/dusk-{old,new}` against the two trees;
`dusk_cli xyz=bench/geom/alkane_c7.xyz basis=def2-svp method=b3lyp grid=3 jk=direct task=freq freq_method=analytic`,
16 threads, 4 runs each alternating, shared AKL node with 32 cpus): coupled-perturbed equations 70.0 / 70.5 / 70.1 /
71.9 s old, 45.1 / 45.2 / 45.6 / 47.0 s new (median 70.3 -> 45.4 s, 0.65); `hessian_analytic` total 83.0 / 83.4 / 82.9 /
84.9 s -> 57.9 / 58.1 / 58.4 / 59.7 s (median 83.2 -> 58.3 s, 0.70); peak RSS 3.34-3.38 GB -> 2.90-3.23 GB. The printed
results (energies, Hessian, frequencies, thermochemistry; the output JSON without its timing field) are identical.
The remaining 45 s of the CPHF are mostly the XC response (DUSK, `ao_values`) and BLAS (Q10 profile); `build_jk` is
now about 13 calls x 1.2 s.

Memory (process peak RSS, 48 threads, DUSK's buffer_bytes = min(6000 MB, 4 x 48 buffers), one process per case,
exclusive AKL005, `bench/q12-mem48b`): heptane nd 1 / 9 / 24 / 69: 202 / 1111 / 2384 / 6126 MiB old, 203 / 925 /
2452 / 5782 MiB new; decane nd 1 / 9 / 24 / 69: 295 / 1984 / 4720 / 6272 MiB old, 278 / 1686 / 4799 / 6301 MiB new.
The chunk buffers (2 nd nbf^2 doubles each: 35 MB for heptane, 69 MB for decane at nd 69) times their number dominate:
the number is bounded by buffer_bytes (here 6000 MB; default 4 GiB) and with a buffer per thread or more it grows
linearly with nd until that cap. A first version of the sliced fold counted finished, not folded, chunks in the window
and reached 7.9 GB for decane nd 69 (buffers waiting for their last slice); the window now counts buffers folded in
every slice. No density batching inside `build_jk`: a batch split depending on the cap or the thread count would make
the bits depend on them; with a cap below one buffer per thread some threads wait (as before), and the caller's batch
(DUSK `cphf_batch`) is the place to trade memory for integral recomputation.

Bits: J and K of every timed case are identical old vs new (FNV-1a hashes of all nd matrices, all 12 cases at 16 and
at 48 threads, and the 10 memory cases), hence also for nd 1; 1, 7, 16 and 48 threads give identical bits for nd 69 (heptane,
decane). The interleaved update is bit-identical per density to the planar one (unit test: 16 copies of a density =
its single call at tau 1e-14 / 1e-10, J+K / J / K, symmetric and non-symmetric; 15 different densities with
screening off = their single calls, omega 0 and -0.3; capped buffers with 16 densities = uncapped at 1, 5, 16 threads).
For nd > 1 each density's J, K differ from its single call through the quartets another density keeps and the chunk
cuts (both already so before this change): nd 69, tau 1e-12: max |multi - single| 2.2e-11 (J) / 1.9e-11 (K) heptane,
2.6e-11 / 2.2e-11 decane; error against `Screening::off()` max |X - X_off| / tau: multi 11.8 (J) / 6.7 (K) heptane,
11.6 / 8.3 decane, single calls 25.7 / 18.9 and 24.3 / 22.0 (the multi call keeps more quartets); tau 1e-10: multi
11.9 / 9.7 and 13.1 / 11.7, singles 26.2 / 19.3 and 25.7 / 23.4 (max |J| 0.26 / 0.25, max |K| 0.24 / 0.16).

Interleave threshold (exploratory, one process per point, AKL005 exclusive, planar / interleaved forced by a
temporary switch): interleaved slower for 2-12 planes (heptane 16 threads: 2 planes 1.56x, 9 planes 1.15x, 12 planes
1.10x the planar time), faster from 16 (heptane 0.80, decane 0.93) and at 24 (0.63 / 0.66) and 69 (0.50); hence
`kInterleaveMin` = 14. The sliced fold alone (planar update) took nd 69 from 3.71 to 2.41 s at 16 threads and from 3.55
to 1.27 s at 48; the interleaved update then to 1.21 / 0.71 s.

## AKL002G / AKL005, 2026-12-24: built-in eigen-decomposition without BLAS (W52 q15, backlog F9)

Open point of the i41b audit (R11): without BLAS `la::eigh` was `fallback::eigh` (EISPACK tred2 + tql2, unblocked, one
thread). Where it runs: the `DensityFitter` eigen path (`Solver::Eigen`, or Auto when the Cholesky factorisation fails
or the condition estimate exceeds `max_condition`; n = naux, `metric_threads`) and the K part of `ri_jk_gradient` (one
call per density, n = nbf, one thread). The Auto path of a well-conditioned metric never calls it (sucrose def2-SVP +
def2-universal-jkfit: condition 9.8e9 < 1e12, share 0 %). On the eigen path it was nearly everything: sucrose, naux
2143, 16 threads, set-up + three-index integrals + transformation 39.9 s, of it 38.4 s eigen-decomposition (96 %; own
harness `scratch-w52-q15/eh.cpp`, AKL002G exclusive). Against MKL `dsyevd` (config A, same node, 1 thread): n = 500 /
1000 / 1500 / 3000 took 0.273 / 2.41 / 8.15 / 94.0 s against 0.021 / 0.142 / 0.447 / 3.89 s (13 / 17 / 18 / 24 times).

Now (n > 64) the scheme of `dsyevd` with BITE's own kernels: blocked Householder reduction (32-column panels as
`dlatrd`, one OpenMP team per panel, the symmetric product in fixed 64-row blocks, the rank-2k update through the packed
tile product), Cuppen divide and conquer with `dlaed2` deflation, `dlaed4`-style secular roots and Gu-Eisenstat
eigenvectors, compact-WY back-transformation in blocks of 128 reflectors (`docs/implementation.md`, BLAS/LAPACK use).
Every partition depends on n alone: eigenvalues and eigenvectors are bit-identical for every thread count (memcmp at
1 / 2 / 3 / 16 threads on all matrices below, unit test at 1 / 2 / 3 / 8). `fallback::eigh` (n <= 64 and the tests)
keeps its bits (hash of V and w at n = 50 / 200 equal before and after its QL loop moved into `tridiagonal_ql`).

`ab.sh` (no-BLAS bench build, `AB_BLAS=NONE`; old = base b0da984 = ea00e8d + the bench cases, new = this change), scf
cases `eigh n=...` (random symmetric, `la::eigh`) and `eigen fit` (`Solver::Eigen` set-up + `b_tensor_packed`),
n = 10 rounds, AKL002G exclusive; median times of the rounds, ratio new / old with 95 % interval
(`bench/20261224-202242-q15-eigh-noblas`):

| Case | Threads | old | new | new / old |
|---|---|---|---|---|
| random n = 500 | 1 | 0.251 s | 0.0355 s | 0.138 [0.134, 0.142] |
| random n = 500 | 16 | 0.251 s | 0.0244 s | 0.0956 [0.0932, 0.098] |
| random n = 1500 | 1 | 8.4 s | 0.668 s | 0.0777 [0.0752, 0.0803] |
| random n = 1500 | 16 | 8.4 s | 0.201 s | 0.0234 [0.0226, 0.0243] |
| random n = 3000 | 1 | 94.5 s | 5.4 s | 0.0569 [0.0567, 0.0571] |
| random n = 3000 | 16 | 94.6 s | 0.784 s | 0.00828 [0.00824, 0.00833] |
| eigen-path fit, sucrose (naux 2143) | 1 | 55.7 s | 18.7 s | 0.334 [0.33, 0.338] |
| eigen-path fit, sucrose (naux 2143) | 16 | 40.6 s | 2.0 s | 0.0487 [0.0482, 0.0493] |

The old eigen-decomposition ran on one thread whatever the thread count. Against MKL `dsyevd` (own harness, AKL005
exclusive, best of 3; MKL / new): 1 thread n = 500 0.023 / 0.039 s (1.73), 1000 0.139 / 0.222 s (1.60), 1500 0.436 /
0.676 s (1.55), 3000 3.45 / 4.86 s (1.41); 16 threads 0.017 / 0.026 s (1.58), 0.047 / 0.087 s (1.88), 0.114 / 0.195 s
(1.70), 0.543 / 0.725 s (1.33). Eigen-path fit on sucrose (set-up / total of set-up, integrals and transformation):
16 threads MKL 0.261 / 1.23 s, new 0.425 / 2.00 s; 1 thread MKL 1.30 / 13.5 s, new 1.82 / 18.8 s (the rest of the gap
is the no-BLAS general product of the eigen-path transformation). Parts at n = 3000 (AKL005): reduction 2.64 s,
divide and conquer 0.98 s, back-transformation 1.41 s at 1 thread; 0.31 / 0.15 / 0.13 s at 16 threads. The reduction
is bound by the symmetric products (one pass over the trailing lower triangle per column, as in `dsytrd`). Tried and
not kept: panels of 48 / 64 columns and 128-row product blocks (within 5 % of 32 / 64 at 1 and 16 threads).

Accuracy against MKL `dsyevd` (own harness `scratch-w52-q15/acc.cpp`; residual max\|AV - V diag(w)\| / max\|w\|,
orthogonality max\|V^T V - I\|, eigenvalues max\|w - w_MKL\| / max\|w\|; projectors: sqrt(2) \|V_c - U_c U_c^T V_c\|_F per
cluster of eigenvalues closer than 1e-6 max\|w\|, largest over the clusters, with the cluster's relative gap to the
rest). Matrices: random symmetric; Q diag(w) Q^T with a geometric spectrum 1 .. 1e-12 (condition 1e12), clusters of 10
within 1e-13, three values of multiplicity n/3, half the spectrum at 1 + i 1e-14; the sucrose def2-universal-jkfit
Coulomb metric (condition 1.6e9) and overlap metric (1.8e7):

| Matrix | n | residual new / MKL | orthogonality new / MKL | eigenvalues | projectors (cluster, gap) |
|---|---|---|---|---|---|
| random | 500 / 1500 / 3000 | 8.3e-16 / 3.2e-16, 6.2e-16 / 2.7e-16, 7.7e-16 / 3.2e-16 | 4.0e-15 / 2.4e-15, 9.8e-15 / 3.9e-15, 2.2e-14 / 6.2e-15 | 7.0e-16, 6.4e-16, 7.9e-16 | 4.0e-13, 3.3e-12, 8.0e-12 (single, 1.7e-5) |
| condition 1e12 | 500 / 1500 / 3000 | 4.1e-16 / 6.5e-16, 3.6e-16 / 4.2e-16, 4.1e-16 / 5.6e-16 | 4.8e-15 / 2.7e-15, 5.3e-15 / 4.0e-15, 6.9e-15 / 4.5e-15 | 6.7e-16, 6.7e-16, 3.3e-16 | 1.5e-11, 1.2e-11, 1.0e-11 (2009, 1e-6) |
| clusters 1e-13 | 500 / 1500 / 3000 | 3.7e-16 / 6.0e-16, 4.2e-16 / 3.6e-16, 9.9e-16 / 6.1e-16 | 4.7e-15 / 2.0e-15, 3.8e-15 / 3.9e-15, 8.2e-15 / 4.5e-15 | 1.9e-15, 2.1e-15, 1.1e-14 | 3.8e-13, 8.6e-13, 1.0e-12 (10, 2.5e-3) |
| multiplicity n/3 | 500 / 1500 / 3000 | 9.8e-16 / 1.2e-15, 1.0e-15 / 1.2e-15, 1.2e-15 / 1.7e-15 | 5.3e-15 / 3.3e-15, 4.0e-15 / 3.1e-15, 6.2e-15 / 3.3e-15 | 5.9e-16, 8.9e-16, 1.0e-15 | 7.6e-14, 1.3e-13, 2.0e-13 (1000, 0.33) |
| 1 + i 1e-14 | 500 / 1500 / 3000 | 4.1e-16 / 6.2e-16, 3.3e-16 / 2.7e-16, 3.5e-16 / 2.6e-16 | 3.8e-15 / 2.2e-15, 7.6e-15 / 6.3e-15, 1.5e-14 / 1.2e-14 | 1.4e-15, 1.0e-15, 8.0e-16 | 1.3e-12, 1.5e-12, 2.3e-12 (1500, 4e-4) |
| Coulomb metric | 2143 | 3.4e-16 / 2.2e-16 | 7.8e-15 / 6.6e-15 | 1.8e-16 | 2.0e-12 (1023, 1.1e-6) |
| overlap metric | 2143 | 7.5e-16 / 3.8e-16 | 1.2e-14 / 5.4e-15 | 5.4e-16 | 3.1e-11 (10, 1e-6) |

Residual and orthogonality stay within a factor of about 3.5 of MKL's (n eps = 6.7e-13 at n = 3000); the projectors
differ by about eps max\|w\| / gap, as expected for eigenvectors that are determined only to that level.

Review R26 correction: the projector bound is <= 3.1e-11 typical, up to ~6e-10 for tightly clustered spectra (random, clustered and overlap-metric matrices;
all others measured <= 3.3e-11) and up to about 6e-10 for tightly clustered spectra: glued Wilkinson matrices (W21 blocks,
n = 252, eigenvalue pairs split by 1e-14 relative) gave 5.7e-10, which exceeds the 3.1e-11 stated above (rotated Wilkinson
<= 9e-11). Near-degenerate pairs determine the eigenvectors only to that level, MKL is not better defined there.
Workspace: the peak RSS at n = 3000 (input matrix 72 MB) is 253 MB (1 thread; 316 MB with 16 threads) against 141 MB for the
old code (tred2 / tql2), about 1.8 times.

## AKL007, 2026-12-24: serial fill of vector results; make_buffer (Q21, backlog Done row Q21)

`ab.sh` scf --filter vecfill (`bench/scf_cases_vecfill.hpp`), n = 10, 16 threads, ratio new/old of the minimum time, 95 % interval,
base ea00e8d. The old tree bench file uses a shim `make_buffer` that zeroes serially (what a caller without the helper does).
Pointer overload on `make_buffer` memory, dense `coulomb_4c` alanine / def2-TZVP 16 t: 5.75 s -> 1.54 s, 0.268 [0.266, 0.270];
def2-SVP 16 t 0.297 [0.293, 0.300] (1 t: 1.001, no change); `coulomb_3c` SVP 16 t 0.382 [0.371, 0.393]. The vector overloads are
unchanged (library code identical): `coulomb_4c` TZVP 0.999 [0.990, 1.007], SVP 0.998 [0.996, 1.001], `coulomb_3c` 1.000 [0.977, 1.022].
Vector overloads equal pointer overloads (also on `make_buffer` memory) by memcmp at 1 and 16 threads (tests/ref/test_drivers.cpp).

### Workspace cap for the per-atom derivative drivers, general Hessians and multipole_hessian (W52 Q22)
Uncapped, with `workspace_bytes_max` = 0 the drivers do the same work: `ab.sh` against ea00e8d (exclusive node, n = 10,
Xeon 8160): `scf` suite `derivjk` (`coulomb_4c_deriv_jk`) 4 cases, 0.986 [0.958, 1.015] to 1.000, all inside the
interval; `mphess` (`multipole_hessian`, `multipole_deriv_atoms`) 24 cases, geometric mean 0.962, all inside the interval.
Uncapped results of 13 drivers (decane-sized hexane, def2-SVP, 4 threads) are memcmp-identical to ea00e8d. Capped, decane
def2-SVP + jkfit at 16 threads (peak RSS of the call, outputs included): `coulomb_4c_deriv_jk` 8 atoms 835 -> 207 MB at the
estimate (4.2 -> 30.6 s, results identical), `coulomb_3c_deriv_atoms_mo` 8 atoms x 20 x 20 MOs 1917 -> 103 MB at the
estimate (0.70 -> 11.4 s, rounding-level deviation), `_half` 2824 -> 1073 MB, `coulomb_3c_deriv_atoms_density` retained
scratch 90 -> 16 MB; the others are dominated by their output.
## Head node, 2026-12-25: #51 kernels dispatched in portable builds (W52 q29, XREV_W8 F2)

`coulomb_3c_deriv_atoms_coefficients` (two coefficient vectors, C6H5F def2-SVP / def2-universal-jkfit, 1 thread), harness
`scratch-w52-q29/h/xr.cpp` (case `d3cA_coef`), static IOMP + MKL builds, minimum of 7 interleaved runs on the loaded head
node (indicative only; `ab.sh` builds x86-64-v3 and cannot compare portable builds): portable at beb16c7 0.240 s, portable
with this fix 0.195 s, x86-64-v3 0.183 s. The portable result is now memcmp-equal to x86-64-v3 (before: 102484 of 272322
elements differed, by up to 4.4e-16).
## AKL007, 2026-12-25: COSX point potentials: load balance, FMA-chain product, Boys far shortcut (W52 Q24, backlog row 41)

Question: DUSK's COSX (decane / def2-SVP B3LYP, `cosx_grid=2`, 16 threads) spends half of its samples in the point
potentials, and the calls waited on few, unequal tasks (busy / (16 x call time): 8192-point energy calls 0.90,
3072-point potential 0.75, 3072-point gradient 0.70). Change (`src/drivers/point_potential.cpp`,
`src/math/boys_simd.cpp`): (block, pair segment) tasks in an estimated-cost order (values below 48 blocks: 2
segments; gradient: ceil(96 / blocks), at most 4, segment-major order); `tgemm` (one FMA chain per element)
replaces MKL dgemm for the contracted Hermite-to-AO product; `exp_neg_far` drops the e^-T polynomial for T > 100
without changing a bit. Old = 181f2ec (`claude/w52-integration-w8`), new = `claude/w52-q24-cosx`.

`ab.sh` n = 10, exclusive AKL002G, `bench/20261225-044759-q24-pp-final2`, new / old (geometric mean of the
paired min-time ratios, 95 % t interval), suite scf, filter `pointpot` (each case at its own thread count):

| case | new / old | old -> new |
|---|---|---|
| COSX K sucrose / def2-SVP, 97830 points, D, 1e-11, 16 threads | 0.811 [0.763, 0.862] | 2.85 -> 2.24 s |
| same, dD 1e-5 | 0.826 [0.792, 0.863] | 1.31 -> 1.06 s |
| same, UHF nd 2 | 0.816 [0.762, 0.875] | 3.31 -> 2.61 s |
| same, non-symmetric UHF nd 4 | 0.814 [0.765, 0.867] | 4.26 -> 3.41 s |
| COSX gradient eicosane / def2-SVP, 24000 points, 1e-12, 16 threads | 0.976 [0.953, 0.999] | 1.445 -> 1.409 s |
| same, 4000 points unscreened | 0.988 [0.943, 1.035] | 0.808 -> 0.796 s |
| contract decane 4000 points, 1 / 8 threads | 0.957 [0.943, 0.971] / 0.889 [0.871, 0.907] | |
| contract benzene 4000 points, 1 / 8 threads | 0.998 [0.979, 1.017] / 0.936 [0.913, 0.960] | |
| small calls contract benzene, 512 points in 1 / 8 / 64 / 512, 1 thread | 0.762 / 0.730 / 0.941 / 0.983 | |
| same, 8 threads | 0.761 / 0.729 / 0.935 / 0.541 | |
| small calls gradient benzene, 512 points in 8 / 64, 1 thread | 1.010 [1.000, 1.020] / 0.991 [0.982, 1.000] | |
| same, 8 threads | 0.298 [0.292, 0.305] / 0.278 [0.275, 0.281] | 0.126 -> 0.038 s / 0.076 -> 0.021 s |
| plan budget contract, 8 / 64 points, unlimited and half budget, 1 and 8 threads | 0.726 .. 0.991 | |
| dense benzene 100 points, 1 / 8 threads | 0.990 / 0.993 | |

RESULT: 26 faster, 1 slower (small gradient calls of 8 points at 1 thread, +1.0 %: one block in 4 segments),
5 no difference. An earlier order of the gradient tasks by estimated cost was 1.100 [1.081, 1.119] on the eicosane
case (16 equal blocks of scattered points on 16 threads: the per-segment estimates miss by about 20 %); the
segment-major order fixed it (`bench/20261225-031933-q24-pp16`).

DUSK end to end (unmodified DUSK built against each tree, decane / def2-SVP B3LYP COSX, 16 threads, n = 10 rounds,
interleaved, order alternating per round; geometric mean of the paired ratios, 95 % t interval):

| workload | old (median) | new (median) | new / old |
|---|---|---|---|
| energy (`gradient=0`) | 15.47 s | 12.55 s | 0.810 [0.807, 0.813] |
| energy + gradient (`gradient=1`) | 25.21 s | 20.38 s | 0.807 [0.801, 0.813] |

Peak RSS 3361 / 3557 MB (old) and 3359 / 3558 MB (new). Where it comes from (instrumented copy, one run each):
energy calls 10.9 -> 7.6 s, 3072-point potentials 2.6 -> 1.7 s, gradient calls 4.5 -> 3.4 s (sum of call times);
the MKL nrows = 1 products alone were worth 22.9 -> 20.4 s of the whole run.

Accuracy: scratch checker (decane / def2-SVP, 700 points per atom, 47 output records: potentials 1 to 8192 points
screened and unscreened, nd = 2, gradients 100 to 8192 points, no plan, a NaN factor, dense) memcmp-identical at 1,
4 and 16 threads; against old: dense identical, potentials 2.0e-16 .. 1.0e-15 of max |G|, gradients up to 1.0e-14
of the largest element (basis gradient: atom sums that cancel). DUSK: SCF energy differs by 3.5e-12 Eh (SCF
convergence 4e-11), gradient by 4.1e-14 (max 2.6e-2); every run of one build gives the same bits. Boys:
`boys_batch_simd_range` / `_exact`, 131072 arguments (T 40 .. 2200, all-large and mixed vectors), mmax 0 .. 15:
3.6e7 values memcmp-equal to old.

Follow-up (review R29 D1, same day): one FMA chain per element is less accurate than MKL beyond K = nprim nherm =
256, and the unpacked AVX2 kernel is slow for large products. `$B/scratch/w52-q24/r29d1` (R29's reproducer
`r29.cpp`, mode k: two shells of one l, 640 points, unscreened, G against a long-double contraction of the dense A;
mode t added: the same shells, 2560 points, `contract_point_potential` at 1 thread, best of 7; portable builds,
shared nodes with 2 cpus). Columns: old = w8 (MKL for every shape), Q24 = 251def4 (`tgemm` for every shape), now =
`tgemm` for K <= 256 and nrows K <= 1024 only (every def2-SVP pair of H to Ne), MKL otherwise:

| l, nprim (K) | max err / max: old / Q24 / now | time Q24 / old (one job) | time now / old (one job, min of 2 rounds) |
|---|---|---|---|
| 2, 1 (35) | 3.1e-16 / 3.1e-16 / 3.1e-16 | 1.78 | 1.37 (0.53 -> 0.72 ms; tgemm, 25 x 35) |
| 2, 5 (875) | 2.6e-16 / 5.1e-16 / 2.6e-16 | 3.12 | 0.99 |
| 4, 1 (165) | 4.0e-16 / 4.0e-16 / 4.0e-16 | 2.54 | 1.05 |
| 4, 5 (4125) | 2.5e-16 / 7.8e-16 / 2.5e-16 | 4.79 | 0.95 |
| 6, 3 (4095) | 8.2e-16 / 2.2e-15 / 8.3e-16 | 4.90 | 0.98 |
| 6, 5 (11375) | 3.5e-16 / 3.2e-15 / 3.5e-16 | 4.03 | 1.00 |
| 8, 5 (24225) | 2.0e-15 / 3.1e-15 / 2.0e-15 | 5.17 (3.9 -> 20.3 s) | 0.99 |

Every K: the error is w8's (16 shapes, within 4 %). Variants tried on the way: K blocks of 256 with the partials
added in block order (error halved but up to 2x MKL at K = 4125 .. 11375; time as Q24); MKL above K = 256 only
(error = w8; 1.4-1.7x for K <= 256 with 25 or 81 rows); `tgemm` for s-s pairs only (commit 7c11a49: error = w8,
time 1.00-1.04x except 1.15x at K = 35, but DUSK lost most of the gain, below). The 25 x 35 case stays 1.37x at 1
thread: MKL's AVX-512 kernel beats the AVX2 tile there, while with 16 threads `tgemm` wins (DUSK, sucrose).

Speed after the fixes (D1 rule above, seg_buf bound of D2), old = 181f2ec, new = 3edf997 + the small-product rule:
`ab.sh` n = 10, exclusive AKL002G, `bench/20261225-085457-q24-r29sm`: 27 faster / 2 slower / 3 no difference; COSX K
sucrose 0.812 .. 0.830 (251def4: 0.811 .. 0.826), contract decane 4000 points 1 / 8 threads 0.945 [0.941, 0.949] /
0.921 [0.911, 0.932], eicosane gradient 24000 points 0.990 [0.977, 1.003]; slower: small gradient calls of 8 and 64
points at 1 thread, 1.013 / 1.023 (gradient path unchanged since 251def4, which measured 1.010 / 0.991 there). DUSK
decane / def2-SVP B3LYP COSX, 16 threads, n = 10 interleaved against 181f2ec (one job each, AKL005 / AKL006):

| new build | energy | energy + gradient |
|---|---|---|
| `tgemm` for s-s pairs only (7c11a49) | 0.913 [0.911, 0.916] (16.91 -> 15.43 s) | 0.881 [0.878, 0.884] (27.43 -> 24.12 s) |
| small-product rule (final) | 0.794 [0.791, 0.798] (15.63 -> 12.41 s) | 0.791 [0.787, 0.795] (25.23 -> 19.95 s) |

Peak RSS unchanged (3354 / 3545 MB). Checker: 47 records memcmp-identical at 1 / 4 / 16 threads and memcmp-equal to
251def4 (every product of these H / C / N / O systems takes the same path), so the DUSK energies and gradients are 251def4's.
## AKL005 / AKL003G, 2026-12-25: four-centre kernel, fused small-class steps (W52 Q31, backlog row 42)

Profile before (gperftools, `build_jk conv @1t gly15/def2-SVP K`, 99.9 s per call, base beb16c7 + bench commits):
kernel overhead (batching, call set-up, copies) 21.8 %, inner contraction (`gemm1`, W = R E_Y) 18.4 %, Boys
13.4 %, outer contraction (`gemm_seg`, C += E_X^T W) 12.1 %, R recursion 10.5 %, `jk_direct` driver 10.2 %,
digestion (J/K scatter) 8.6 %, primitive-quartet data 2.0 %, screening 1.6 %, (ss|ss) 1.4 %. There is no separate
HRR or cart -> sph stage: the pair E matrices carry contraction and the spherical transform. Per-class micro bench
(`bite_bench --suite eri4c`, new; `eri4c classes <sys>`: 300000 Schwarz-surviving quartets sampled, up to 3000 per
class; `eri4c highl`: random quartets of every class up to l = 5 plus l = 6 classes; `BITE_BENCH_ERI4C_DUMP` writes
the blocks, `bench/eri4c_compare.py` compares two dumps): (ss|ss) 230 ns, (sp|ss) 495 ns, (pp|pp) 1540 ns per quartet
(gly15 def2-SVP, 1 thread); 70 % of the time is in classes with both pair L <= 2, 90 % with L <= 3.

Change: for quartets whose pairs both have L <= 3 one fused step per outer primitive with compile-time Hermite
counts (W = R E_Y, C += E_X^T W directly in the output layout) and a lean driver when all outer primitives fit one
batch (the same lanes, R and sums as the generic loop). Every element gets the same FMA sequence as before:
bit-identical (memcmp of all blocks: `eri4c highl` 1416 / 1416, `eri4c classes gly15/def2-SVP` 141208 / 141208,
`decane/def2-TZVP` 164871 / 164871; `build_jk` K hashes unchanged).

Same-job old / new (1 thread, pinned, not `ab.sh`): `build_jk conv` K gly15 def2-SVP 127.8 -> 111.3 s (0.87),
decane def2-SVP 9.52 -> 8.46 s (0.89, mean of 2); eri4c classes mean ns per quartet gly15 def2-SVP 0.90, s / p
classes 0.83-0.86 (`bench/q31-t1`, `bench/q31-t2`).

`ab.sh` n = 10, old = 6b6526c (`wt/w52-q31-base`, bench commits only), new = 95bff9e, new / old median with 95 % interval
(shared AKL005 / AKL002G nodes, Xeon Platinum 8160; `bench/20261225-*-q31ab-*`):

| case | new / old |
|---|---|
| build_jk conv @1t gly15/def2-SVP K | 0.900 [0.888, 0.913] (n = 16: two 8-round jobs pooled) |
| build_jk conv @16t gly15/def2-SVP K / J+K / J / dJ+dK | 0.931 [0.881, 0.985] / 0.919 [0.874, 0.965] / 0.912 [0.870, 0.955] / 0.936 [0.884, 0.991] |
| build_jk conv @1t decane/def2-SVP K / J+K / J / dJ+dK | 0.899 [0.886, 0.912] / 0.890 [0.870, 0.910] / 0.888 [0.873, 0.903] / 0.908 [0.893, 0.924] |
| mt (ab\|cd) benzene/def2-SVP dense @1t | 0.930 [0.905, 0.956] |
| mt (ab\|cd) benzene/def2-SVP dense @8t / @32t (32-cpu job) | no difference (0.918 [0.783, 1.076] / 1.041 [0.922, 1.176]) |
| deriv benzene/def2-SVP coulomb_4c_gradient J+K @1t | 0.944 [0.911, 0.979] |
| deriv benzene/def2-SVP coulomb_4c_gradient J+K @8t (32-cpu job) | no difference (0.991 [0.896, 1.097]) |

All `build_jk` J / K hashes are identical old vs new and 1 vs 16 threads. At 16 threads the gain is smaller because
`jk_direct` (driver, digestion) is a larger share (25 %). High-l classes (pair L >= 4, not on the new path;
`eri4c highl`, best of 3, `bench/q31-t4`): geometric mean 1.014 over 215 classes, per-class scatter 0.89-1.39 with
single quartets of up to 50 ms; no `ab.sh` evidence either way.


## AKL005, 2026-12-25: `coulomb_4c_hessian` rigid-shift view for quartets with both pairs on one atom (W52 Q36, accuracy fix)
Accuracy fix (G2: (aa|bb) quartets lost up to eps x the largest exponent, see `implementation.md` part 2, section 5.6); a
pair on one atom now builds only its plain data and the 6-component view r2, and such quartets contract 6 instead of
21 components. `ab.sh w52-int-w9 w52-q36-hess4c-acc scf --filter "hess4c dusk" --threads 16 --n 10 --quick` against
5bcdf1e (shared node AKL005, Xeon Platinum 8160, `bench/20261225-202514-q36-hess4c`), new / old with 95 % interval:
heptane def2-SVP 1 t 0.993 [0.935, 1.055], 16 t 0.996 [0.935, 1.061]; decane def2-SVP 1 t 0.996 [0.942, 1.053], 16 t
0.987 [0.940, 1.036]; propane 1 t 0.986 [0.933, 1.043]: no difference. Result hashes identical over the 10 rounds and for
1 and 16 threads; they differ from the old code by the removed rounding only (largest deviation on synthetic molecules
with exponents up to 2e5: 6.1e-13 of max|H|; with the (aa|bb) quartets left out both codes are memcmp-identical).
## AKL002G / AKL005 / AKL006, 2026-12-25: `build_jk` J-engine for J-only quartets (W52 Q27, backlog row 43)

Question (W52 Q25): in gly15's J + K build 38 % of the thread time went to quartets that only `J` needs (K bound below
the threshold), formed as full AO blocks; a J-only build does that for every quartet. Change: such quartets take the
J-engine path (implementation.md section 10, "J-engine"): Hermite densities of every kept pair built once per call,
`kernel::coulomb_4c_jengine` contracts the R tables of one bra pair with the Hermite densities of its kets (per bra row
and ket L, blocks of 256 ket pairs, lanes of all kets in one R batch), `hermite_apply` gives the J rows. Quartets that
`K` needs keep the full path. Bench cases `build_jk conv @<nt>t <system> <mode>` (bench/scf_cases_buildjk.hpp, modes
J, J+K, dJ+dK and the new K; converged RHF densities, threshold 1e-12, DUSK's buffers).

`ab.sh` n = 10, new / old with 95 % interval, old = 68be10f (`wt/w52-q27-base`: the w8 head beb16c7 plus the bench
commits), medians of the minimum time old -> new:

| case | J | J+K | dJ+dK | K |
|---|---|---|---|---|
| gly15 def2-SVP (1089 bf), 16 t, exclusive AKL005 | 0.593 [0.566, 0.620], 10.84 -> 6.61 s | 0.845 [0.812, 0.881], 12.40 -> 10.48 s | 0.761 [0.734, 0.790] | 0.952 [0.916, 0.989] |
| C33H68 def2-SVP (802 bf), 16 t, shared AKL002G | 0.615 [0.604, 0.627], 7.12 -> 4.32 s | 0.928 [0.905, 0.950], 8.07 -> 7.39 s | 0.858 [0.834, 0.883] | 0.934 [0.903, 0.966] |
| sucrose def2-SVP, 16 t, exclusive AKL006 | 0.616 [0.602, 0.632], 3.33 -> 2.08 s | 0.994 [0.964, 1.025] | 1.011 [0.981, 1.043] | 0.968 [0.941, 0.997] |
| decane def2-SVP (250 bf), 1 t, shared AKL002G | 0.707 [0.690, 0.725], 7.57 -> 5.32 s | 1.031 [1.006, 1.057] | 1.034 [1.025, 1.042] | 0.996 [0.980, 1.011] |

Directories `bench/20261225-062419-q27b-gly15-16t`, `-062427-q27b-c33-16t`, `-062427-q27b-sucrose-16t`,
`-062428-q27b-decane-1t`. K alone runs the unchanged full path (the faster ratios are the cheaper split test; inside
noise on shared nodes). The small 1-thread J + K regression (decane +3 %) is the J-engine's overhead where few quartets
are J-only: there the J-only quartets are cheap on the full path (profile with the J-engine switched off for J + K,
`scratch/w52-q27/p6`: the J-engine took 1.9 % / 4.3 % of the samples of J + K / dJ + dK, the full-path samples fell by
0 / 4 %), and the per-call Hermite densities and the second split test add about 1 %. Larger systems gain because the
share of J-only quartets grows with size (gly15 J + K -15 %).

Accuracy: J against the old build (`BITE_BENCH_DUMP`, every case above): max |J_new - J_old| <= 2.6e-13 (gly15),
relative to max |J| <= 5.7e-15; K alone bit-identical; K of J + K differs by <= 7.7e-12 (quartets whose K bound is below
the threshold are no longer added to K; inside the per-quartet bound). Error against `Screening::off()` (bench
`build_jk conv accuracy`): the J errors of the new build equal the old ones in every printed digit (decane / sucrose, tau 1e-10 and 1e-12, J
alone, J + K and dJ + dK: 23-115 tau, `scratch/w52-q27/acc2`); K of J + K 8.3 -> 10.1 tau (decane, 1e-12), 26.0 -> 23.8 tau
(sucrose, 1e-10), all far inside nfunc^2 tau. Peak RSS (gly15, 16 t): J 857 against 875 MiB, J + K 1171 / 1165 MiB,
dJ + dK 1296 / 1234 MiB (+5 %); the Hermite densities are at most 8 nd sum_pairs nprim nherm bytes (gly15: <= 16 MiB per
density).

Follow-up runs on bda0408 (same old tree): many densities (`build_jk multi @16t decane/def2-SVP nd=<k>`, J + K, `ab.sh`
n = 10, exclusive AKL005, `bench/20261225-072209-q27b-multi-16t`): nd 1, 2, 3, 9, 24 no difference (0.989-1.014),
nd 69 1.024 [1.016, 1.031] (2.945 -> 3.017 s), the small-system J + K overhead above. Sucrose J + K at 1 thread (`ab.sh` n = 10,
shared AKL006, `bench/20261225-074303-q27c-sucrose-1t`): 0.994 [0.921, 1.072], no difference (medians 54.5 -> 56.0 s; two
rounds under node load widen the interval).
DUSK end to end (`scripts/e2e_run.py` workload D6, sucrose B3LYP/def2-SVP exact-K SCF + gradient, 16 threads, shared
AKL006, 2 rounds alternating, DUSK 8ea8a18 against beb16c7 and bda0408, `scratch/w52-q27/e2e`): 60.3 -> 61.1 s (no gain,
as the sucrose J + K bench case); energy deviation 2.1e-11 Eh, gradient 2.6e-11 relative to its largest element.

### Follow-up (W52 Q27 review): J-engine in J + K only above a work share of 0.3

The J + K slowdowns above (decane 1 t +3 %, sucrose 1 t +2.6 %, nd 69 +2.4 %, DUSK sucrose +1.3 %, no gain for
sucrose at 16 t) came from calls with few J-only quartets. J + K now measures the share of the work (sum of
pcost_p pcost_q over the quartets with (p + q) % 32 == 0 from 1024 kept pairs on, per row in q order, rows in row
order) that falls on J-only quartets, and uses the J-engine only if it is at least `kJengMinShare` = 0.3; otherwise
the single screening test of before Q27 decides and every quartet takes the full path (the decision depends on basis,
densities and threshold only, never on the thread count). J alone always uses the J-engine. Shares (def2-SVP,
converged densities, threshold 1e-12; J + K / dJ + dK; full sum, the lattice agrees to 0.001): decane 0.023 / 0.062,
sucrose 0.036 / 0.099, C33H68 0.193 / 0.428, gly15 0.407 / 0.640, nd 69 decane 0.005. The sampled pass takes 7-8 ms
for decane at 1 t (the full cost-model pass 43-64 ms; a full share pass added about 0.4 %, `ab.sh` decane dJ + dK 1 t
1.003 [1.000, 1.006] with identical hashes). With the J-engine the cases at 0.1 and below were 1-3 % slower;
C33H68 J + K (0.193) gained nothing at 16 t (bc25d4e, 0.998 [0.992, 1.003] on AKL005) and was not reliably faster at
1 t (`bench/20261225-092316-q27d-c33-1t-jk`, 8 rounds on a loaded node: 1.042 [0.956, 1.136]; quiet rounds 105.6 vs
105.9 s); gly15 (0.407) and C33H68 dJ + dK (0.428) were faster. Hence 0.3. Below it J and K are bit-identical to the
old build (same hashes).

`ab.sh` n = 10 on bc25d4e (threshold 0.11, full share pass), new / old (old = 68be10f as above), 16 threads; 0.3
decides alike except C33H68 J + K (now the old path):

| case | J | J+K | dJ+dK | K |
|---|---|---|---|---|
| gly15, AKL006 (`bench/20261225-101821-q27f-gly15-16t`) | 0.605 [0.584, 0.627] | 0.865 [0.832, 0.899], 12.15 -> 10.54 s | 0.779 [0.750, 0.808] | 0.954 [0.911, 0.999] |
| C33H68, AKL005 (`-101834-q27f-c33-16t`) | 0.651 [0.648, 0.654] | 0.998 [0.992, 1.003] | 0.924 [0.919, 0.929] | 0.995 [0.990, 1.001] |
| sucrose, AKL005 (`-101835-q27f-sucrose-16t`) | 0.596 [0.593, 0.600] | 0.993 [0.984, 1.002] | 0.996 [0.986, 1.006] | 0.990 [0.980, 1.000] |

Also on bc25d4e: decane nd 69 16 t 0.975 [0.966, 0.983] (`-110105-q27f-multi-16t`); sucrose 1 t J 0.630 [0.628, 0.632],
J + K 1.000 [0.997, 1.002] (`-110912-q27f-sucrose-1t-j`), K 0.995 [0.952, 1.039] (`-111114-q27f-sucrose-1t-k`).

`ab.sh` n = 10 on the final rule (032791c: 0.3, sampled pass), new / old (68be10f):

| case | J | J+K | dJ+dK | K |
|---|---|---|---|---|
| gly15 16 t, AKL006 (`bench/20261225-121414-q27h-gly15-16t`) | 0.598 [0.585, 0.611] | 0.844 [0.824, 0.864], 12.33 -> 10.40 s | 0.756 [0.738, 0.775] | 0.948 [0.925, 0.970] |
| decane 16 t, AKL005 (`-135850-q27h-decane-16t`) | 0.676 [0.665, 0.688] | 0.980 [0.957, 1.004] | 0.987 [0.966, 1.007] | 0.976 [0.957, 0.995] |
| decane 1 t, AKL005 (`-132309-q27h-decane-1t`) | 0.709 [0.698, 0.720] | 0.994 [0.983, 1.006] | 0.992 [0.976, 1.008] | 1.000 [0.989, 1.011] |
| sucrose 1 t, AKL005 (`-143914-q27h-sucrose-1t-djdk`) | | | 1.000 [0.993, 1.007] (31.49 -> 31.53 s) | |

No case is slower. C33H68 and sucrose at 16 t, nd 69 and sucrose 1 t J / J + K / K were measured on bc25d4e only: the
final rule takes the same path for them (C33H68 J + K now the old one) with a cheaper share pass. Not measured at
1 t: gly15 and C33H68 (1 t calls of 2 min). DUSK D6 sucrose exact-K SCF + gradient (16 t, 5 interleaved rounds,
`scratch/w52-q27/e2e3`): beb16c7 59.2 s, 032791c 59.4 s (medians; paired ratios 0.982-1.008, median 1.002, i.e.
no difference; bda0408 was 60.3 -> 61.1 s), energy 6.9e-11 Eh and gradient 2.9e-12 from the base.

### Follow-up (W52 Q27, review R30): the J-engine only for a single density

R30 found the J-engine slower than the AO path from two densities on (reviewer harness `scratch/w52-r30/r30.cpp`,
random def2-SVP-like 30-atom chain, 285 functions, tau 1e-9, 12 threads, new / old): J alone nd 1 0.78, nd 4 1.68,
nd 12 3.1, nd 69 9.7; J + K with the J-engine chosen 0.92, 1.09, 1.32, 2.4; peak RSS J + K nd 12 471 -> 826 MiB.
The R tables were already built once per batch for all densities; what grows is the Hermite contraction,
2 nd nherm_ab nherm_cd per primitive quartet, against one AO block per contracted quartet that the AO path digests
per density. A contraction over the densities as a small GEMM would at best halve that part, while nd 4 needs 2.3
times and nd 69 11 times less to break even, so the rule now takes nd: the J-engine only for ndens = 1
(`kJEngineMaxDensities`, `src/drivers/jk_rule.hpp`). At nd 2 the head node (8 threads, best of 3, new / old) gave
0.91 for the chain (J), 1.00 (J + K), 1.2 for a compact 14-atom molecule (J, 0.5 -> 0.6 s) and above 1.33 for a
heavily contracted basis (J, 75 s -> over 100 s), against 0.81, 0.97, 0.6 and 0.67 at nd 1. The Hermite densities
(8 sum nprim nherm bytes) are bounded by 512 MiB (`kJEngineMaxHermite`, else no J-engine) and counted once in
workspace_bytes(BuildJK) (ThreadNeed::shared, the field of Q22; since the merge with W52 Q22 the budget takes it off
the cap); with ndens > 1 the estimate no longer probes the J-engine path, as in w8.

Reviewer harness again (head node, 8 threads, best of 3, w8 / 62977a3): J nd 1 1.158 -> 0.953 s; nd 4 1.350 / 1.309,
nd 12 1.974 / 1.932, nd 69 3.758 / 3.403 s; J + K nd 1 2.544 / 2.426, nd 4 3.397 / 3.262, nd 12 5.868 / 5.613, nd 69
11.90 / 12.41 s; for nd > 1 the J hashes equal w8's (the AO path), RSS J + K nd 12 336 / 335 MiB, nd 69 2547 / 2548
MiB (was 826 and 4577 MiB with the J-engine).

`ab.sh` (8cfd444 / 68be10f + the same bench commit, decane def2-SVP, the first k of the 69 trial densities of the
`build_jk multi` cases, threshold 1e-12; new / old [95 %]; last column the process peak RSS after the case, old ->
new MiB):

| case | nd 1 | nd 4 | nd 12 | nd 69 | RSS nd 12 / nd 69 |
|---|---|---|---|---|---|
| J 16 t (`bench/20261225-201432-r30-dec-j-16t`, n 10) | 0.645 [0.623, 0.667] | 0.958 [0.906, 1.013] | 0.966 [0.907, 1.029] | 1.000 [0.953, 1.050] | 453 -> 456 / 2294 -> 2199 |
| J + K 16 t (`-213738-r30-dec-jk-16t`, n 10) | 0.943 [0.904, 0.984] | 0.933 [0.893, 0.974] | 0.945 [0.916, 0.975] | 0.981 [0.961, 1.001] | 635 -> 598 / 3405 -> 2996 |
| J 1 t (`-214141-r30-dec-j-1t`, n 10) | 0.712 [0.704, 0.720] | 0.990 [0.958, 1.022] | 0.987 [0.960, 1.015] | 0.986 [0.956, 1.018] | 193 -> 193 / 287 -> 289 |
| J + K 1 t (`-214946-r30-dec-jk-1t`, n 9, 2 h limit) | 0.981 [0.953, 1.009] | 0.983 [0.946, 1.023] | 0.999 [0.970, 1.028] | 0.978 [0.954, 1.002] | 193 -> 196 / 405 -> 407 |

No case is slower. J + K of decane takes the old path at every nd (share below 0.3), and its J and K hashes equal
the old build's, so the 16 t J + K "faster" verdicts (0.93-0.95) come from the shared node, not the code. Nodes AKL005
/ 006, loads 16-70. gly15 was not rerun with the nd scan: its single-density J + K (0.844) is above.


## AKL006 (shared), 2026-12-25: point-potential segments independent of the densities (W52 q38, XREV2_W10 F2 / F3, backlog row 41)

Change: segment count from the block count only (no 64 MiB gate that depended on ndens), segment and chunk boundaries
as cuts in the list of all shell pairs by a shell-structure weight (not the surviving pairs' data), second segments
added after the first under a per-block lock instead of a whole-call seg_buf. `ab.sh` n = 10, old = w10 b82d66f, new =
w52-q38-xrev2, suite scf, filter `pointpot` (contract and small calls at 1 / 8 threads, COSX gradient eicosane and COSX
K sucrose at 16 threads), shared node AKL006 (FALLBACK, load about 70: intervals are wide), `bench/20261225-222126-q38-pp`:
RESULT 0 faster / 0 slower / 32 no difference, geometric mean 0.983; COSX gradient eicosane 24000 points 1.005
[0.928, 1.089], 4000 points unscreened 0.988 [0.947, 1.030]; COSX K sucrose 0.996 .. 1.016; contract decane 4000 points
1 / 8 threads 0.986 [0.960, 1.012] / 0.975 [0.934, 1.019]. The COSX gradient case exists at 16 threads only.

## AKL018 / AKL028 / AKL050, 2026-12-26: one-body accuracy fix (W52 Q34, backlog row 44)

`ab.sh` 1e,deriv, n = 10, 1 thread (deriv drivers 8 threads), shared node, ratio new/old of the minimum time with 95 % interval,
old 5bcdf1e (w52-integration-w9), new claude/w52-q34-accuracy (paired Gauss-Hermite nodes, all side-dependent factors on the
more diffuse function, kinetic_deriv / multipole_deriv one GH pass, pairs ordered by side). Final run (AKL018, 72 cases):
geometric mean 0.990; faster `int1e_ipkin` 0.628 [0.596, 0.662], `kinetic_deriv` @8t 0.602 [0.479, 0.757]; slower `1e` kinetic
benzene/def2-TZVP 1.097 [1.029, 1.170] and `int1e_kin` def2-SVP 1.108 [1.051, 1.168]; overlap, dipole, second moment,
`int1e_ipovlp` and the other one-body cases inside the interval (three unchanged Coulomb cases moved by 4-9 % either way: node
noise). Earlier states of the same change: before the pair ordering and the fixed-size kinetic derivative, `int1e_ipkin` 2.31
and `1e` kinetic 1.10 (AKL028); with run-time side extents (not kept) `1e` kinetic 1.21 (AKL050). Nuclear attraction and all
Coulomb / erf / erfc kernels are unchanged (no source change; nuclear and 2c sweep blocks bit-identical).

## AKL011 (shared), 2026-12-26: COSX potentials kept across SCF iterations, `PointPotentialGrid` (W52 Q42, backlog row 45)

Question (W52 Q42): which part of a COSX call are the R tables, and are they recomputed across densities, between
the value and gradient calls and across SCF iterations? Profile (scratch driver `scratch/w52-q42/cosxprof.cpp`:
decane / def2-SVP, 2800 points per atom = 89600 points as D5, threshold 1e-12, calls of 8192 points with a plan;
gperftools, samples by full stack; AKL005 / AKL046, Xeon 8160):

| call | Boys | Hermite R | Hermite-to-AO product | contraction, screening | MKL | OpenMP |
|---|---|---|---|---|---|---|
| K build (11 calls), 1 thread, 15.4 s | 37 % | 19 % | 19 % | 19 % | - | 5 % |
| K build, 16 threads, 1.34 s | 33 % | 18 % | 18 % | 21 % | - | 4 % |
| gradient step (3072-point batches), 1 thread: value 16.3 s + gradient 54.8 s; gradient call alone | 19 % | 12 % | 5 % | 31 % (derivative contraction) | 25 % | - |
| gradient step, 16 threads: value 1.36 s + gradient 4.15 s | 17 % | 11 % | 4 % | 32 % | 22 % | 10 % |

Within a call nothing is recomputed: one R table and product per kept (pair, 128-point block) for all densities
(#46) and, in the gradient, for all derivative components. The value and gradient calls of a gradient step cannot
share R bit for bit (order L with the value E against order L+1 with the derivative E; the Boys values of another
mmax round differently). Every K build of an SCF evaluates the same R tables and products again; only F changes.
Change: `PointPotentialGrid(plan, npts, points, budget_bytes, factor_hint, opt)` keeps the products (At columns, all
points of a block) of the (pair, block)s a call with the hint keeps; `contract_point_potential(grid, ...)` takes them
instead of evaluating Boys, Hermite and tgemm. Memory decane / def2-SVP at 1e-12: 1.45 GB per 8192 points (93 % of
the stored columns are kept by the hint itself); a budget keeps the entries with the most evaluation work per byte
(20 % of the bytes hold 51 % of the static cost).

New bench case `bench/scf_cases_cosxgrid.hpp`: one K build on decane / def2-SVP, 22400 points (700 per atom) in
8192-point calls, 1e-12; old = plan (A/B reference tree `w52-q42-base` fe9936a, same case with the plan), new = grids
built outside the timed region with hint 10 |F|. `ab.sh` n = 10, shared AKL011 (FALLBACK, load about 70),
`bench/20261226-024243-q42-pp16`:

| case | new / old (95 % interval) | old -> new (median) |
|---|---|---|
| COSX SCF iteration decane 22400 points 1e-12, 1 thread | 0.270 [0.258, 0.283] | 3.92 s -> 1.09 s |
| same, 16 threads | 0.323 [0.296, 0.353] | 0.370 s -> 0.118 s |
| same, UHF (two calls per batch), 16 threads | 0.332 [0.313, 0.351] | 0.715 s -> 0.246 s |

All other `pointpot` cases (32, the plan path with the new defaulted arguments): no difference inside the interval
except COSX K sucrose non-symmetric UHF nd 4, 1.045 [1.006, 1.086]; rerun n = 12 (shared AKL018, `bench/20261226-031601-q42-sucrose16`): 0.972 [0.933, 1.013], the other three sucrose cases 0.996 .. 1.016, all no difference (noise of the loaded shared node; the plan path only gained null-pointer branches).

Scratch driver on D5's 89600 points (interleaved plan / grid, memcmp of every G): 16 threads grid / plan 0.304
[0.296, 0.312] (1.34 s -> 0.41 s per K build, 16.0 GB, build of the 11 grids 2.2 s = 1.7 K builds), UHF 0.302, budget
3 GB 0.674 [0.663, 0.686]; 1 thread 0.297 (15.0 s -> 4.7 s, build 27 s), budget 3 GB 0.652. Break-even (grid build / time saved
per K build): 2.4 iterations at 16 threads (2.2 / (1.34 - 0.41)), 2.7 at 1 thread (27.4 / (15.03 - 4.74)). memcmp mismatches 0 in every run.

Accuracy: every grid call is bit-identical to the plan call (memcmp; unit tests over thresholds 1e-14 / 1e-10 / off,
1 / 3 / 8 threads, ndens 1 / 3 / 12, budgets, omega, NaN in F, hint and coordinates; configurations A-E).

## AKL005 / AKL006, 2026-12-26: small-product tgemm, stride and tile balance (W52 Q44, backlog row 41 (5))

Change: the Hermite rows of a block are `ldv` apart (ldr, plus 8 doubles when ldr is a multiple of 32 and the product
uses `tgemm`), and `tgemm` tiles the rows in ceil(nrows / 6) balanced tiles. Two single-primitive shells of one l, 2560
points, `contract_point_potential` at 1 thread, screening off, best of 60, 10 interleaved rounds (Slurm, 4 cpus,
`scratch/w52-q24/r29d1/q44/s44-*`): d (25 x 35): q38 1.132 x a442c42, now 1.018 [1.016, 1.020] x a442c42, 0.897 [0.894,
0.900] x q38 (0.909 -> 0.817 ms against 0.803 ms for a442c42); p (9 x 10): 0.935 x a442c42, 0.996 [0.994, 0.999] x q38. Output
bits identical to q38 (R29 `acc` dump, 909 MB, `cmp`). The case is `pointpot contract two d shells, 1 primitive` in the bench.

## AKL005 / AKL006 / AKL003G, 2026-12-26 / 29: RI Hessian chunks largest first (W52 Q49, backlog row 46)

`ab.sh` (504beb3 + the same bench commit / new, suite scf, filter hess3c, n 10, shared node AKL005,
`bench/20261226-083909-q49-hess3c`; new / old [95 %]): 8 faster, 0 slower, 8 no difference.

| case | 1 t | 8 t | 16 t |
|---|---|---|---|
| rik loop heptane (DUSK's RI-K Hessian loop; 29 pairs at 1 t, 435 at 16 t) | 0.995 [0.982, 1.008] | - | 0.862 [0.766, 0.970] |
| `coulomb_3c_hessian` decane | 0.994 [0.987, 1.001] | 0.960 [0.935, 0.985] | 0.950 [0.847, 1.066] |
| `coulomb_3c_hessian` eicosane | 0.998 [0.990, 1.007] | 0.988 [0.955, 1.022] | 0.997 [0.899, 1.106] |
| `coulomb_3c_hessian_lowrank` (H2O)6, nocc 1 / 2 / 3 / 5 / 10 | - | 0.920 / 0.922 / 0.928 / 0.907 / 0.899 (all intervals below 1) | - |

Unmodified DUSK, RI-JK analytic Hessian of heptane (B3LYP/def2-SVP, 16 threads, 3 alternating rounds, AKL006): median
74.4 -> 71.7 s, energy and Hessian identical.

## AKL002G (shared), 2026-12-29: Q44 row stride in `grid_fill` (W52 Q42, review XREV3 F5, backlog row 45)

`PointPotentialGrid` construction called the small-product tgemm with Hermite rows 1 KiB apart (full 128-point blocks),
the L1 set conflict that Q44 removed in the call path; the stride is now one cache line longer when the block length is
a multiple of 32. Old = a6e9c6a, x86-64-v3, one pinned core, 12 alternating rounds, best grid build of each round,
screening off; grid contractions memcmp-equal to the plan call in every case. Ratio new / old [95 %]:

| basis, points | old -> new median | new / old |
|---|---|---|
| two d shells, 1 primitive, 2560 | 0.500 -> 0.468 ms | 0.935 [0.933, 0.937] |
| two d shells, 1 primitive, 96 | 0.0182 -> 0.0177 ms | 0.976 [0.974, 0.979] |
| two p shells, 3 primitives, 2560 | 0.876 -> 0.834 ms | 0.951 [0.948, 0.954] |
| decane / def2-SVP, 2560 | 567 -> 561 ms | 0.991 [0.987, 0.995] |

Grid build against plan call at threads 1 / 3 / 16 and 1 / 2 / 12 densities (`scratch/w53-xrev3-fixes/q42.cpp`):
bit-identical. The longer rows made construction exceed a cap equal to the `workspace_bytes` estimate (one s shell
pair of 12 or more primitives, plan without stored pair data); the PointPotential estimate
now has a bound over the shell classes that includes them (R14).

## AKL003G / AKL006 / AKL008, 2026-12-29: ket batches in `build_jk`, `coulomb_4c_tile` (W53 M1, backlog row 47)

Change: the full-path quartets of one bra row and one 32-ket tile whose two pairs have L <= 2 go to one
`kernel::coulomb_4c_tile` call per ket L (SIMD lanes over the primitive pairs of all kets, bra side contracted first).
Kernel alone (`bite_bench --suite eri4c --filter "eri4c tiles"`, K queues, warm, pinned, one run), `coulomb_4c` ->
`coulomb_4c_tile`, ns per quartet: gly15 def2-SVP 525.5 -> 256.4 (0.488; mean queue 6.8 kets), sucrose def2-SVP 527.8 -> 268.1
(0.508; 8.1), decane def2-TZVP 399.7 -> 200.1 (0.501; 8.3).

`build_jk conv`, `ab.sh` rounds on shared nodes, old = 5130ed7, new / old with 95 % interval, n = 10 unless noted:

| case | K | J + K | dJ + dK | J |
|---|---|---|---|---|
| gly15 def2-SVP, 1 thread | 0.706 [0.680, 0.732] | 0.818 [0.790, 0.848] (n = 11) | - | - |
| sucrose def2-SVP, 1 thread | 0.707 [0.675, 0.741] | 0.710 [0.697, 0.723] | - | - |
| decane def2-TZVP, 1 thread | 0.827 [0.815, 0.839] | - | - | - |
| gly15 def2-SVP, 16 threads | 0.687 [0.673, 0.701] | 0.795 [0.785, 0.806] | 0.877 [0.866, 0.889] | 1.007 [1.003, 1.010] |
| sucrose def2-SVP, 16 threads | 0.700 [0.691, 0.708] | 0.717 [0.714, 0.721] | 0.754 [0.751, 0.757] | 1.001 [0.993, 1.009] |
| decane def2-TZVP, 16 threads | 0.834 [0.818, 0.850] | 0.831 [0.823, 0.839] | 0.851 [0.833, 0.870] | 0.999 [0.994, 1.003] |

J alone runs in the J-engine, which this change does not touch. Values: J / K differ from 5130ed7 by at most 4.1e-15 of the
largest element (decane def2-TZVP dJ; not bit-identical); hashes equal at 1 / 3 / 16 / 48 threads (sucrose, all four modes; gly15 and
decane def2-TZVP at 3 / 16 / 48, with the 1-thread K and gly15 J + K hashes from the A/B runs). Compile time of the new source: 4.5 s (clang), 6 s (GCC 11).

## AKL006 / AKL011 (shared), 2026-12-29: J-only quartets after the ket batches (review RM1 F2, backlog rows 43 and 47)

With the ket batches a J-only quartet of two segmented L <= 2 pairs is cheaper through `coulomb_4c_tile` and a J update than
through the J-engine; with the other pairs the J-engine still wins. No threshold on a share separates the two (def2-SVP J alone
was 1.02-1.22 times slower with the engine than without, cc-pVDZ 2.1-2.2 times, def2-TZVP 0.56-0.72, def2-QZVPPD
0.31-0.35). The rule is now per quartet and depends on its two pairs only: both taken by the ket batches -> batch with a J update alone,
else J-engine. Below: this rule against the engine for every J-only quartet ("engine", J alone before) and against no engine
("off"), ratio of times with 95 % interval, `build_jk` with converged densities at threshold 1e-12, variants alternating
inside one process, n = 10 to 12 unless noted. J + K and dJ + dK: "split" = the same rule for the quartets below the K bound, "off" = every quartet
on the full path; share = the J-only share of the work that `kJengMinShare` tests.

| case | threads | J: rule / engine | J: rule / off | J + K: share; split / off | dJ + dK: share; split / off |
|---|---|---|---|---|---|
| gly15/def2-SVP | 1 | 0.748 [0.733, 0.763] | 0.817 [0.807, 0.827] | 0.4070; 0.953 [0.925, 0.981] | 0.6404; 0.892 [0.881, 0.903] |
| gly15/def2-SVP | 16 | 0.775 [0.759, 0.791] | 0.788 [0.770, 0.806] | 0.4070; 0.915 [0.894, 0.937] | 0.6404; 0.864 [0.844, 0.885] |
| sucrose/def2-SVP | 1 | 0.800 [0.792, 0.808] | 0.819 [0.807, 0.832] | 0.0362; 1.058 [0.992, 1.129] | 0.0994; 1.051 [1.038, 1.064] |
| sucrose/def2-SVP | 16 | 0.825 [0.802, 0.848] | 0.836 [0.813, 0.859] | 0.0362; 1.025 [0.997, 1.053] | 0.0994; 1.049 [1.026, 1.071] |
| sucrose/def2-TZVP | 1 | 0.898 [0.851, 0.947] | 0.504 [0.479, 0.530] | 0.0373; 1.006 [0.931, 1.088] | 0.0993; 0.994 [0.962, 1.028] |
| sucrose/def2-TZVP | 16 | 0.898 [0.879, 0.918] | 0.539 [0.530, 0.548] | 0.0373; 1.021 [1.003, 1.040] | 0.0993; 1.007 [1.003, 1.010] |
| decane/def2-SVP | 1 | 0.747 [0.737, 0.758] | 0.891 [0.880, 0.902] | 0.0229; 1.019 [1.003, 1.036] | 0.0614; 1.034 [1.010, 1.059] |
| decane/def2-SVP | 16 | 0.743 [0.723, 0.765] | 0.909 [0.891, 0.928] | 0.0229; 1.032 [1.021, 1.043] | 0.0614; 1.065 [1.029, 1.102] |
| decane/def2-TZVP | 1 | 0.891 [0.889, 0.893] | 0.642 [0.637, 0.648] | 0.0254; 1.011 [1.003, 1.020] | 0.0564; 1.024 [1.022, 1.027] |
| decane/def2-TZVP | 16 | 0.908 [0.876, 0.941] | 0.630 [0.606, 0.656] | 0.0254; 0.994 [0.971, 1.016] | 0.0564; 1.027 [0.995, 1.059] |
| alanine/def2-TZVP | 1 | 0.892 [0.874, 0.910] | 0.580 [0.570, 0.590] | 0.0099; 1.007 [0.999, 1.014] | 0.0268; 1.015 [1.002, 1.028] |
| alanine/def2-TZVP | 16 | 0.890 [0.844, 0.939] | 0.583 [0.562, 0.606] | 0.0099; 1.004 [0.944, 1.069] | 0.0268; 1.011 [0.997, 1.024] |
| alanine/def2-qzvppd | 1 | 0.884 [0.763, 1.023] | 0.311 [0.284, 0.340] | 0.0135; 0.984 [0.969, 0.999] | 0.0495; 0.985 [0.969, 1.002] |
| alanine/def2-qzvppd | 16 | 0.974 [0.955, 0.993] | 0.319 [0.312, 0.326] | 0.0135; 1.011 [0.977, 1.046] | 0.0495; 0.988 [0.981, 0.996] |
| decane/cc-pvdz | 1 | 0.454 [0.444, 0.465] | 0.998 [0.985, 1.012] | 0.0105; 1.002 [0.989, 1.015] | 0.0444; 1.016 [1.004, 1.028] |
| decane/cc-pvdz | 16 | 0.479 [0.457, 0.501] | 1.005 [0.963, 1.048] | 0.0105; 1.035 [0.994, 1.078] | 0.0444; 1.009 [0.989, 1.028] |
| C33H68/def2-SVP | 1 | 0.715 [0.631, 0.810] | 0.847 [0.806, 0.891] | 0.1935; 1.020 [0.994, 1.047] | 0.4276; 0.988 [0.963, 1.013] |
| C33H68/def2-SVP | 16 | 0.729 [0.704, 0.755] | 0.887 [0.845, 0.931] | 0.1935; 1.035 [1.005, 1.066] | 0.4276; 1.007 [0.974, 1.041] |

J alone: the rule is the fastest of the three in every case, or equal within 1 % (cc-pVDZ against off). J + K: up to a share of 0.19 the
split gains nothing or loses up to 7 %, from 0.41 on it gains up to 14 % or is equal, so `kJengMinShare` stays 0.3 and in every case the
choice made is within 2 % of the better one (the mean ratio of the def2-QZVPPD row, 1 thread, has the
other sign by 1.6 %, inside its interval). Hashes of J and K agree between 1 and 16 threads for each variant, and K of the split
equals K with the engine for all J-only quartets.

## AKL006, 2026-12-29: float blocks in `StoredJK` (W53 M5, backlog row 48)

Change: `StoredPrecision::Mixed` (default) keeps the blocks with Q_P Q_Q <= 2^24 tau as float. `ab.sh w53-m5-base
w53-m5-floatstore scf` (base 5130ed7, all doubles), n = 10, shared node, Xeon Platinum 8160, minimum
per round, ratio new / old with 95 % interval (`bench/20261229-070121-m5-malbac`, `bench/20261229-072612-m5-sjk`):

| case | new / old | 95 % interval |
|---|---|---|
| contract J + K, 52 atoms, 1 thread | 0.945 | 0.911 .. 0.980 |
| contract J + K, 52 atoms, 16 threads | 0.920 | 0.838 .. 1.008 |
| contract J + K, 23 atoms, 1 thread | 0.981 | 0.964 .. 0.999 |
| contract J + K, 23 atoms, 8 threads | 0.983 | 0.980 .. 0.986 |
| contract J + K, 23 atoms, 16 threads | 0.974 | 0.967 .. 0.981 |
| create, 23 atoms, 1 thread | 1.009 | 1.005 .. 1.013 |
| create, 23 atoms, 8 threads | 1.012 | 1.006 .. 1.018 |
| contract J, water cc-pVTZ, 1 thread (the worst case) | 1.022 | 1.016 .. 1.027 |

Of the 31 cases of the filter `StoredJK` 8 are faster, 9 slower (all by at most 2.2 %) and 14 inside the interval.

DUSK (scratch build, unmodified sources, Full against Mixed by an environment switch in the library header; AKL006 shared, 16 threads):
9 molecules x HF / B3LYP x default / tight criteria, def2-SVP, one run each. 35 of 36 pairs have equal iteration counts and
energies within 1.5e-10 Eh. The exception is sucrose B3LYP tight: 23 iterations against 18, energies 7.6e-9 Eh apart, wall 16.4
against 15.6 s (median of 3); both runs wander by some 1e-9 Eh from iteration 13 on, i.e. the criterion is at the noise of
the threshold. Repeated with the coordinates scaled by 1 + k 1e-6, k = 0 .. 11: 23 iterations once with Mixed (k = 0) and once
with Full (k = 8), 18 in the other 22 runs, so the longer run is not specific to Mixed.
Review RM5, 670 pairs with displaced geometries (10 small cases, sucrose with HF, B3LYP, wB97X): Mixed needed more iterations in 33,
fewer in 34, the same number in 603; largest energy difference 2.6e-8 Eh (sucrose wB97X, tight). The same job spilled to disk: file 9.40 against 14.54 GB (0.647), wall 60.3 against 74.6 s (single runs).

Memory at 1e-12: 52 atoms (566 functions) 25.61 -> 16.30 GB (0.636), 23 atoms (280 functions) 3.22 -> 2.25 GB (0.698); 23
atoms at 1e-14 3.63 -> 2.77 GB (0.765). Streaming file of the 23-atom case 3.22 -> 2.25 GB, the same factor.

Same binary, Full against Mixed interleaved (`scratch/w53-m5/probe.cpp`, AKL006, 7 to 9 rounds, minimum, no interval):

| case | 1 thread J / K / J + K / non-symmetric | 16 threads |
|---|---|---|
| 52 atoms (573 functions) | 0.920 / 0.949 / 0.985 / 0.993 | 0.908 / 0.947 / 0.982 / 0.998 |
| 23 atoms (280 functions) | 0.961 / 0.957 / 0.984 / 0.996 | 0.743 / 0.804 / 0.911 / 0.984 |

Error (23 atoms, core density, 1e-12): Mixed - Full J 3.1e-11, K 2.0e-11 (6.5e-3 of tau sum|D|, 3.0e-5 of the documented
bound); against a store at 1e-15 J 1.3e-10 for both, K 2.3e-11 (Full) and 2.7e-11 (Mixed); 1/2 tr(D J) + 1/4 tr(D K)
moves by 2.1e-10 Eh, against 0.9e-10 Eh that the threshold itself costs. 52 atoms (573 functions) against a store at 1e-15: J 5.7e-10 for both,
K 2.26e-10 (Full) and 2.28e-10 (Mixed).

## AKL006 / AKL017 / AKL002G / AKL003G, 2026-12-29: ket batches for the 4c gradient, L = 3 and `StoredJK::create` (W53 M1b, backlog rows 47, 49, 50)

Change: `coulomb_4c_gradient` sends its quartets with both pairs L <= 2 through `coulomb_4c_tile_grad` (one call per bra row, 32-ket
tile and ket L); `coulomb_4c_tile` also takes pairs with L = 3; `StoredJK::create` / `create_streaming` use the same calls.
Gradient kernel alone (`eri4c gradtiles`, one thread, one run), ns per quartet: gly15 def2-SVP 1556 -> 598 (0.384), sucrose def2-SVP
1548 -> 567 (0.366), decane def2-TZVP 1183 -> 460 (0.389).

Interleaved rounds on shared nodes (Xeon 8160), new / old with 95 % interval, n = 10 (first entry n = 20):

| `build_jk conv`, L = 3 batches against L <= 2 | 1 thread | 16 threads |
|---|---|---|
| decane def2-TZVP K | 0.916 [0.915, 0.918] | 0.913 [0.897, 0.930] |
| decane def2-TZVP J + K | - | 0.920 [0.918, 0.923] |
| sucrose def2-SVP K | 0.909 [0.908, 0.911] | 0.911 [0.910, 0.912] |

| `jkgrad conv`, batches against one by one | 1 thread | 16 threads |
|---|---|---|
| sucrose def2-SVP K | 0.634 [0.631, 0.637] | 0.599 [0.555, 0.647] |
| sucrose def2-SVP J + K | - | 0.619 [0.617, 0.622] |
| gly15 def2-SVP K | - | 0.655 [0.644, 0.666] |
| decane def2-TZVP K | 0.820 [0.813, 0.826] | 0.802 [0.792, 0.812] |

| `storedjk create`, 1e-12, all values double | 1 thread | 16 threads |
|---|---|---|
| sucrose def2-SVP (15.2 GB) | 0.606 [0.600, 0.612] | 0.646 [0.625, 0.668] |
| decane def2-TZVP (17.8 GB) | 0.707 [0.685, 0.729] | 0.716 [0.697, 0.737] |

J-only quartets with an L = 3 pair stay in the J-engine (`kJOnlyTileMaxL` = 2): as batches J alone at 16 threads was slower, alanine
def2-TZVP 1.087 [1.080, 1.093], sucrose def2-SVP 1.091 [1.083, 1.099] (decane def2-TZVP and gly15: no difference, wide intervals).
Against the tree with the L <= 2 batches and the same J rule (cdd7b16), 16 threads: J decane def2-TZVP 0.993 [0.988, 0.998], gly15 0.995
[0.987, 1.003]; J + K decane def2-TZVP 0.911 [0.903, 0.920], gly15 0.944 [0.938, 0.950], C33H68 def2-SVP 0.921 [0.910, 0.932].

Values at 16 threads against 5130ed7 (max |d| / max |x|, five systems): J and K at most 4.7e-15, gradient at most 5.0e-15; not bit-identical.
Hashes equal at 1 / 3 / 16 / 48 threads: gradient (10 cases), `build_jk` (28), `StoredJK::create` (4). Mixed against Full with the batched
build (alanine def2-SVP / def2-TZVP, decane def2-SVP; 1e-12, 1e-10, 1e-8): at most 2.5e-3 of tau sum|D|; Mixed against a store at tau / 1000
at most 4.7e-4 of the documented bound.
Compile time, clang, best of 3: `coulomb_4c_tile` 5.1 s, `coulomb_4c_tile_grad` 3.9 s, `coulomb_4c_tile_l3` 2.6 s, `jk_gradient` 4.1 -> 4.6 s,
`stored_jk` 46.8 -> 46.1 s (before the float blocks of M5).

## AKL006 (shared), 2026-12-29: RI exchange with LK screening, `RiExchange` (W53 M2, backlog row 51)

New builder `RiExchange` on a stored B tensor (`b_tensor_pairs`) against the K loop of DUSK 8ea8a18 (`RIBuilder::exchange`:
B rows gathered per function, sequential dgemm, dsyrk per column slice into a private K per thread; no screening). Converged
occupied orbitals, 16 threads, Xeon 8160, MKL, one process, builders in turn, best of 5 (`scratch/w53-m2/k6.sh`).
"Work" = floating-point work of the half transform / of the products relative to the unscreened path; "error" = largest
element of |K - K(tau = 0)|, "bound" = tau x occupied orbitals.

| system (def2 basis + universal-jkfit) | nbf / nocc | tau | old -> new, s | ratio | work | error | bound |
|---|---|---|---|---|---|---|---|
| glycine-15 SVP | 1089 / 230 | 0 | 3.40 -> 3.22 | 0.946 | 1 / 1 | 1e-14 (to the old loop) | - |
| | | 4e-12 | 3.40 -> 2.20 | 0.646 | 0.65 / 0.33 | 1.4e-12 | 9.2e-10 |
| | | 1e-10 (default) | 3.40 -> 1.75 | 0.513 | 0.54 / 0.24 | 3.8e-11 | 2.3e-8 |
| | | 4e-10 | 3.40 -> 1.56 | 0.460 | 0.49 / 0.20 | 1.4e-10 | 9.2e-8 |
| tetracontane C40 SVP | 970 / 161 | 1e-10 | 1.68 -> 1.28 | 0.765 | 0.70 / 0.40 | 3.1e-11 | 1.6e-8 |
| glycine-6 SVP (unscreened path chosen) | 450 / 95 | 1e-10 | 0.184 -> 0.150 | 0.817 | 1 / 1 | 0 | - |
| C24 alkane SVP (same) | 586 / 97 | 1e-10 | 0.350 -> 0.284 | 0.813 | 1 / 1 | 0 | - |
| sucrose SVP (same) | 432 / 91 | 1e-10 | 0.214 -> 0.171 | 0.797 | 1 / 1 | 0 | - |
| sucrose TZVP (same) | 845 / 91 | 1e-10 | 0.758 -> 0.629 | 0.830 | 1 / 1 | 0 | - |
| alanine SVP (same) | 119 / 24 | 1e-10 | 2.1 -> 2.0 ms | 0.967 | 1 / 1 | 0 | - |

Single runs of a shared node, no intervals; the end-to-end runs below have them. Where the unscreened path is chosen,
tau = 0 and tau > 0 differ by less than 2 % (sucrose). The norms cost 0.065 s once per geometry (glycine-15), 0.01 s or less for
sucrose. memcmp of K at 1 / 3 / 16 / 48 threads: no difference (glycine-15, sucrose SVP and TZVP, all four tau).

End to end, B3LYP RI-JK SCF in DUSK 8ea8a18 with and without a proposed patch that calls `RiExchange` (both built with this
BITE), 16 threads, alternating order, ratio of the total wall time with 95 % interval:

| system | tau | n | old -> new, s | ratio | ri_k ratio | max. energy difference, Eh |
|---|---|---|---|---|---|---|
| glycine-15 SVP | 1e-10 | 8 | 76.7 -> 51.0 | 0.665 [0.660, 0.669] | 0.582 | 7.6e-10 |
| glycine-15 SVP | 3e-11 (the patch) | 6 | 87.5 -> 63.2 | 0.712 [0.687, 0.738] | 0.642 | 2.2e-10 |
| sucrose TZVP | 1e-10 | 8 | 24.1 -> 22.5 | 0.932 [0.925, 0.939] | 0.880 | 2.3e-11 |
| sucrose SVP | 1e-10 | 8 | 7.07 -> 6.43 | 0.907 [0.898, 0.916] | 0.813 | 5.9e-12 |
| alanine SVP | 1e-10 | 8 | 0.391 -> 0.370 | 0.949 [0.941, 0.956] | 0.729 | 6e-14 |

Same iteration counts in every run; peak working set 0.966 to 0.997 of the old one. Sucrose and alanine take the unscreened path,
where tau has no effect.

**Unscreened path with small passes, 2026-12-30.** The review found the unscreened path slower than DUSK's loops for many functions
and a small buffer (whole SCF: 8 benzenes HF/def2-SVPD 1.51 at 16 threads, sucrose HF/def2-TZVP 1.085 at 48). Cause: DUSK gave the
builder what its memory plan had left, 98 MB for the benzenes. Two half buffers then hold 24 Q each, so a pass had two product tasks
for the whole team and gemm ran on 24 columns; DUSK's loop has one buffer and four tasks per thread. Now a pass is cut into at least
200 products by dividing K into tiles (not below 64 functions), and two buffers are used only if each holds 64 Q. K build alone,
ratio to DUSK's loop in the same process, best of 3 (benzenes, waters) or 5, shared nodes, no intervals (`scratch/w53-m2/n1.sh`, `n2.sh`):

| case | buffer | threads | before | with tiles (96 products) | tiles, one buffer |
|---|---|---|---|---|---|
| 8 benzenes SVPD | 98 MB | 16 | 1.69 | 1.12 | 0.97 |
| 8 benzenes SVPD | 98 MB | 48 | 2.88 | 0.93 | 0.90 |
| sucrose TZVP | 190 MB | 48 | 1.13 | 0.86 | - |

| case, 256 MB | threads | before | tiles, 96 products of 96 | tiles, 200 products of 64 (chosen) |
|---|---|---|---|---|
| 8 benzenes SVPD | 16 / 48 | 0.89 / 0.76 | 0.91 / 0.60 | 0.88 / 0.55 |
| sucrose TZVP | 16 / 48 | 0.80 / 0.74 | 0.81 / 0.72 | 0.78 / 0.69 |
| 27 waters SVPD | 16 / 48 | 0.93 / 0.80 | 0.90 / 0.74 | 0.89 / 0.71 |

**When to screen.** Screened path forced, tau 1e-11, estimated work -> ratio to DUSK's loop at 16 / 48 threads: glycine-15 SVP 0.59 ->
0.58 / 0.41; C40 SVP 0.85 -> 0.89 / 0.56; C40 TZVP 0.91 -> 1.16 / 0.58; C24 SVP 0.93 -> 0.95 / 1.21; 27 waters SVP 0.94 -> 1.09 / 0.75; two
distant waters 0.50 -> 3.9 / 7.2 (0.1 ms). The limit is therefore 0.7 (was 0.8), and systems with nbf^2 R naux < 1e9 are never
screened.

End to end with the revised DUSK patch (screening only in the SCF's Fock builds, tau 1e-11, DUSK's own loops when it does not pay).
AKL003G without other jobs, base / patch / patch with `RiExchange` also for the unscreened builds in turn, wall time, 95 % interval:

| case | threads | n | base, s | patch | with unscreened `RiExchange` |
|---|---|---|---|---|---|
| glycine-15 B3LYP/SVP | 16 | 3 | 78.2 | 0.737 [0.685, 0.793] | - |
| glycine-15 HF/SVP | 16 | 3 | 73.3 | 0.695 [0.652, 0.742] | - |
| sucrose B3LYP/TZVP | 16 | 4 | 25.3 | 1.000 [0.992, 1.009] | 0.893 [0.887, 0.900] |
| sucrose B3LYP/SVP | 16 | 4 | 7.38 | 0.998 [0.990, 1.006] | 0.901 [0.890, 0.911] |
| alanine B3LYP/SVP | 16 | 4 | 0.393 | 1.001 [0.989, 1.013] | 0.961 [0.945, 0.978] |
| 8 benzenes HF/SVPD | 16 | 3 | 106 | 1.017 [0.971, 1.066] | 1.012 [0.970, 1.056] |
| sucrose HF/TZVP | 48 | 4 | 14.7 | 0.997 [0.992, 1.002] | 0.795 [0.785, 0.805] |

Energy differences: patch 5.3e-11 Eh (B3LYP) and 2.6e-10 Eh (HF) for glycine-15, 0 where nothing is screened.

Tried and dropped (unscreened path, sucrose, `scratch/w53-m2/k7.sh`, 3 runs): one Z buffer instead of two half-size ones (slower
in all three cases), three (no clear difference). Bench case: `bench/scf_cases_riexchange.hpp` (`--suite scf --filter ri_exchange`).

## AKL006 (shared), 2026-12-30: memory and time of the ECP functions (W53 Q54, backlog row 52)

W(CO)6, def2-TZVP with the def2 ECP on W (412 functions, one ECP centre), clang 22, x86-64-v3, before and after in turn, medians;
n = 5 pairs at 16 threads, 3 at 1 thread, other jobs on the node. "First": the first call after `release_memory()`, as in an SCF. "Repeat":
the same call again, for which the old code still had its tables.

| function | threads | before, first / repeat, s | after / before, first | after / before, repeat | kept before | kept after | resident after the call, before -> after |
|---|---|---|---|---|---|---|---|
| `ecp` | 16 | 0.382 / 0.368 | 0.959 | 0.994 | 355 MB | < 0.1 MB | +351 -> +5 MB |
| `ecp_gradient` | 16 | 0.963 / 0.959 | 0.963 | 0.976 | 480 MB | < 0.1 MB | +470 -> +4 MB |
| `ecp_hessian` | 16 | 2.306 / 2.277 | 0.948 | 0.960 | 647 MB | < 0.1 MB | +632 -> +6 MB |
| `ecp` | 1 | 4.87 / 4.82 | 0.961 | 0.971 | 23 MB | < 0.1 MB | |
| `ecp_gradient` | 1 | 12.0 / 12.0 | 0.973 | 0.973 | 31 MB | < 0.1 MB | |
| `ecp_hessian` | 1 | 28.4 / 28.3 | 0.979 | 0.984 | 48 MB | < 0.1 MB | |

RbH / def2-SVP at 8 threads (3 to 9 ms per call, n = 3): first call 0.96 to 1.02, repeated call 1.03 to 1.12, since the tables are built again.
Results bit-identical (also iodobenzene and two W(CO)6 at 10 A). DUSK, W(CO)6 PBE0/def2-TZVP energy with `memory_mb=3000`:
peak 3170 / 3165 -> 2828 / 2816 MB at 16 threads, 2865 -> 2683 MB at 8 threads.

## AKL003G (shared), 2026-12-30: RI exchange of response densities, `RiExchange::exchange_response` (W53 M6, backlog row 53)

16 threads, def2-SVP / def2-universal-jkfit, synthetic orbitals, B random at the size and pair density of the molecule; other jobs on the
node; trend only (one sitting, best of 3 for glycine-3, one run for sucrose; the full K was timed in an earlier sitting). ms per perturbation:

| buffer | glycine-3 (nbf 237, naux 1187, nocc 50, 72 pert.) | sucrose (nbf 432, naux 2143, nocc 91, 60 pert.) |
|---|---|---|
| 16 MB | 33.1 | - |
| 32 MB | - | 285 |
| 64 MB | 21.9 | - |
| 128 MB | 20.5 | 223 |
| 256 MB | 18.0 | 196 |
| 512 MB | 19.5 | - |
| 256 MB, prototype that forms the full K | 22.6 | 269 |

In DUSK (analytic Hessian, B3LYP, block solver for the CPHF): wall time glycine-3 57.3 -> 44.5 s (0.78, 3 / 2 runs), sucrose 625.7 -> 486.6 s (0.78, 2 runs each). The
Hessian changes by at most 2.7e-14 hartree/bohr^2. Part of that gain is DUSK's: before, each trial density was diagonalised and both
halves transformed; with DUSK's own loops and the shared half transform the ratios are 0.865 (glycine-3) and 0.87 (sucrose, one run).

Bench case, sucrose, 12 perturbations in one call against one call each (AKL006, shared, --quick): 0.64 at 1 thread, 0.65 at 16 threads.

**Many columns** (2026-12-30, AKL002G, shared, 8 threads, best of 1 to 20). Time of the way through K relative to the one without it, 256 MB:

| case | columns / nbf | through K / without |
|---|---|---|
| alanine def2-TZVP | 24 / 228 | 1.44 |
| alanine def2-SVP | 24 / 119 | 1.07 |
| glycine-3 def2-SVP | 40, 60, 70 / 237 | 1.34, 1.17, 1.07 |
| glycine-3 def2-SVP | **79** / 237 | 1.02 (32 MB: 1.00) |
| glycine-3 def2-SVP | 90, 110, 140 / 237 | 0.91, 0.82, 0.70 |
| sucrose def2-SVP | 91, **144**, 200 / 432 | 1.31, 0.98, 0.88 |
| decane STO-3G | 24, 32, 41 / 72 | 0.76, 0.67, 0.54 |
| alanine STO-3G, 39 and 200 perturbations | 24 / 37 | 0.50, 0.51 |

The operation counts put the limit at nbf / 3, and so do the times. The call decides for each density.

Tried and dropped: forming the full K for few columns (above); `C^T Z` per whole orbital block instead of pieces of up to 1024 columns (sucrose 256 against
196 ms). Bench case: `bench/scf_cases_riexchange.hpp` (`--suite scf --filter ri_exchange`).

## AKL003G (whole node), 2026-12-31: AVX-512 against AVX2 kernels, prototype (W53 M7, backlog row 54)

2x Xeon Platinum 8160 (48 cores, no hyperthreads), clang, `x86-64-v3` build, MKL, threshold 1e-12, converged RHF densities. Only the kernel sources of
`BITE_AVX2_DISPATCH_SOURCES` were compiled differently. Best call per run, n = 3 rounds with rotating order; median of the ratios to the AVX2 build. "512" = 8 lanes, "256" = AVX-512
instructions on 4 lanes. The code is not in the library.

| case | AVX2, s (16 threads) | 512: 1 / 16 / 48 threads | 256: 1 / 16 / 48 threads |
|---|---|---|---|
| J+K sucrose def2-SVP | 2.235 | - / 0.965 / 1.069 | - / 0.946 / 1.020 |
| J+K decane def2-SVP | 0.316 | 0.900 / 0.972 / (1.03) | 0.972 / 0.958 / (0.79) |
| J+K alanine def2-TZVP | 0.416 | 0.946 / 1.013 / (1.30) | 0.977 / 0.968 / (0.88) |
| J+K W(CO)6 def2-TZVP | 2.403 | - / 1.043 / 1.004 | - / 0.976 / 1.021 |
| J+K alanine def2-QZVPPD | 15.06 | - / 1.067 / 1.068 | - / 0.984 / 0.970 |
| J alone sucrose def2-SVP | 1.638 | - / 0.944 / 0.998 | - / 0.961 / 0.986 |
| J alone W(CO)6 def2-TZVP | 0.988 | - / 0.882 / 0.906 | - / 0.987 / 1.007 |
| 4c gradient sucrose def2-SVP | 5.409 | - / 1.044 / 1.075 | - / 0.980 / 0.982 |
| 4c gradient W(CO)6 def2-TZVP | 8.159 | - / 1.078 / 1.098 | - / 0.989 / 0.994 |
| `StoredJK::create` decane def2-SVP | 0.318 | 0.868 / 0.943 / 0.987 | 0.962 / 0.969 / 0.972 |
| `contract_point_potential` alanine def2-TZVP, 2000 points | 0.022 | 0.773 / 0.814 / 0.886 | 0.955 / 0.953 / 0.922 |
| `contract_point_potential` decane def2-SVP, 2000 points | 0.025 | - / 0.843 / 0.926 | - / 0.933 / 0.924 |

In brackets: calls of 0.2 s at 48 threads, where a rebuild of the AVX2 code scatters between 0.41 and 1.19 against itself; no finding. For the longer 48-thread J+K calls that
scatter is 0.96 to 1.11.
