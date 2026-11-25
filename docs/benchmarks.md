# Benchmarks: gtoint kernels vs libcint

Run everything with `tools\run_bench.ps1 -Label <name> [-BuildDir ..] [-Quick] [-Suite 1e,2c,3c,4c,micro]`
(builds `gtoint_bench`, runs it pinned to logical CPU 2, writes `bench/results/<name>.json`, prints the
table against `baseline-prototype`). Compare two stored runs: `py -3.11 tools\compare_bench.py new.json old.json`.

## Method
- Same shell tuples, same order, both sides spherical: gtoint calls `gtoint::kernel::*` with one warm
  `Workspace`; libcint calls the `*_sph` function with its optimizer (`int1e_*_optimizer`,
  `int2c2e_`, `int3c2e_`, `int3c1e_`, `int2e_optimizer`) and a preallocated cache (size from libcint's
  own `out == NULL` query). Nuclear: libcint gets all nuclei as atoms (`int1e_nuc_sph`).
- Timed loop = tuple loop + block sum into a checksum (identical code both sides). Once per case, on
  the timed tuple set, sum, sum|x| and sum x^2 must agree to 1e-8 (micro classes with an i shell: 1e-5, libcint
  loses digits there and prints "lrys_wheeler" warnings, muted); otherwise the case is aborted.
- Each side is repeated, interleaved, until >= 5 reps and >= 0.3 s (stops earlier at 3 reps/2.5 s or
  2 reps/10 s for very slow cases); MIN and median are stored; ratio = gtoint_min / libcint_min.
  Micro cases cycle over 16 (3 for l>=6) random shell sets (seed 20240607, exps 0.08-60, centres in
  a 4 bohr box) in one pass; reported time is per single shell tuple, K = primitives per shell.
- Cases whose estimated pass exceeds 20 s (1 s with `--quick`) time a deterministic hash-subset of
  the tuples and extrapolate (`sampled: true` in JSON, marked `*` in the table); none are sampled
  in the baseline. Sets: 1e/2c all ordered pairs, 3c all (a,b) except TZVP a>=b, 4c unique 8-fold quartets.
- Machine: i9-13900, P-core pinned, `win-clang-release` (RelWithDebInfo, x86-64-v3, -ffp-contract=off).
  Run-to-run noise (two full runs): <= 1% for nearly all cases, up to ~20% on single micro cases
  when other jobs load the machine. `GTOINT_BUILD_BENCH` is OFF by default; `run_bench.ps1` sets it in
  the build dir's cache.

## Baseline (`baseline-prototype`, unoptimised prototype kernels)
```
2026-11-25T20:08:58  pin=2  x86-64-v3  RelWithDebInfo
case                                                gtoint ms libcint ms   ratio
1e: benzene/def2-TZVP overlap                            2.36     0.9556    2.47
1e: benzene/def2-TZVP kinetic                           3.536      1.827    1.94
1e: benzene/def2-TZVP nuclear                            16.8      56.59    0.30
2c: benzene/def2-universal-jkfit (P|Q)                   19.1       4.09    4.67
2c: water/cc-pv6z-rifit (P|Q)                           16.68      4.246    3.93
3c: water/def2-svp+jkfit (ab|P)                         6.166      1.295    4.76
3c: benzene/def2-svp+jkfit (ab|P)                       710.5      146.5    4.85
3c: benzene/def2-tzvp+jkfit (ab|P) a>=b                  1106        215    5.14
3c: benzene/def2-svp+jkfit <abP>                          433      112.4    3.85
4c: water/def2-SVP (ab|cd)                              9.835      1.812    5.43
4c: water/cc-pVTZ (ab|cd)                                2853      60.49   47.17
4c: benzene/def2-SVP (ab|cd)                             4342        672    6.46
micro: (ss|ss) K=1                                   0.000235  5.814e-05    4.04
micro: (pp|pp) K=1                                   0.001632  0.0003541    4.61
micro: (dd|dd) K=1                                    0.01895   0.003377    5.61
micro: (ff|ff) K=1                                     0.1684    0.02942    5.72
micro: (gg|gg) K=1                                      1.146     0.1803    6.36
micro: (ii|ii) K=1                                      24.48      5.013    4.88
micro: (ss|s) K=1                                   0.0001917  5.589e-05    3.43
micro: (pp|d) K=1                                    0.001016  0.0002407    4.22
micro: (dd|f) K=1                                    0.005501  0.0008139    6.76
micro: (ff|g) K=1                                     0.02838   0.005453    5.20
micro: (gg|i) K=1                                      0.1684    0.02994    5.62
micro: (ss|ss) K=3                                   0.006577    0.00124    5.30
micro: (pp|pp) K=3                                    0.07699    0.01657    4.65
micro: (dd|dd) K=3                                      1.248     0.1901    6.57
micro: (ff|ff) K=3                                       12.4      1.817    6.82
micro: (gg|gg) K=3                                      87.76      12.03    7.29
micro: (ii|ii) K=3                                       1860      218.3    8.52
micro: (ss|s) K=3                                    0.002009  0.0004574    4.39
micro: (pp|d) K=3                                     0.01278   0.004127    3.10
micro: (dd|f) K=3                                     0.06329    0.01713    3.70
micro: (ff|g) K=3                                      0.3015     0.1294    2.33
micro: (gg|i) K=3                                       1.718     0.4471    3.84
```

## Observations
- The prototype is 2-7x slower than libcint almost everywhere (1e overlap 2.5x, kinetic 1.9x; 2c 4-5x; 3c 4-5x; 4c 5.5-6.5x).
- Worst case by far: water/cc-pVTZ (ab|cd), 47x. cc-pVTZ is generally contracted (several functions per primitive set) and has f shells: general-contraction handling and high-l work dominate.
- The ratio grows with contraction depth and angular momentum: micro K=1 (ss|ss) 4.0 -> (gg|gg) 6.4; K=3 (dd|dd) 6.6 -> (ii|ii) 8.5, i.e. cost per primitive quartet is the main gap.
- 3c (ab|P) ratios are 4.8-5.1 and the overlap-type <abP> 3.9; triples with a high-l third shell are relatively better (micro (ff|g) K=3: 2.3).
- Nuclear attraction is the one case where gtoint already wins: 0.30 (3.4x faster than libcint's int1e_nuc with 12 nuclei).
- Priorities: general contraction (4c cc-pVTZ), primitive-pair/Hermite setup at K=3 and l>=3, then the ~5x base cost of 2c/3c/4c.

## Drivers, multi-threaded (`-Suite mt`)
`tools\run_bench.ps1 -BuildDir build\t-drv -Label drv-mt -Suite mt` (suite `mt` only runs when named; it
releases the CPU pin and runs at normal priority). Wall time of the public drivers (`gtoint/drivers.hpp`,
default screening: rigorous, 1e-14) vs a PySCF-style libcint OpenMP loop: parallel over shell pairs with
`schedule(dynamic)`, one cache + block buffer per thread, `CINTOpt`, same permutational symmetry, results
scattered into the same dense / packed layout. Output buffers are allocated and touched once outside the
timing. `num_threads` only (no affinity control); on the i9-13900, 8 threads land on the P-cores, 32 = 8 P
(+HT) + 16 E. Each case is cross-checked element-wise (|gt - lc| <= 1e-10 + 1e-8 |lc|; all pass).
Best of two full runs x 3 repetitions; the machine was visibly loaded by other jobs (run-to-run noise
up to ~20 % at 8 threads). Efficiency = t(1) / (N t(N)).

| case | thr | gtoint s | libcint s | ratio | eff gtoint | eff libcint |
|---|---:|---:|---:|---:|---:|---:|
| (ab\|P) benzene/def2-TZVP + jkfit, dense | 1 | 0.188 | 0.248 | 0.76 | 100 % | 100 % |
| | 8 | 0.0267 | 0.0347 | 0.77 | 88 % | 89 % |
| | 32 | 0.0203 | 0.0220 | 0.92 | 29 % (9.3x) | 35 % |
| (ab\|P) decane/def2-SVP + jkfit, packed | 1 | 0.531 | 0.684 | 0.78 | 100 % | 100 % |
| | 8 | 0.0787 | 0.147 | 0.54 | 84 % | 58 % |
| | 32 | 0.0477 | 0.0625 | 0.76 | 35 % (11.1x) | 34 % |
| (ab\|cd) benzene/def2-SVP, dense (1.35 GB) | 1 | 1.039 | 1.057 | 0.98 | 100 % | 100 % |
| | 8 | 0.205 | 0.215 | 0.96 | 63 % | 62 % |
| | 32 | 0.115 | 0.141 | 0.82 | 28 % (9.0x) | 23 % |
| (P\|Q) decane/jkfit | 1 | 0.0126 | 0.0128 | 0.98 | 100 % | 100 % |
| | 8 | 0.0022 | 0.0029 | 0.77 | 72 % | 55 % |
| | 32 | 0.0024 | 0.0049 | 0.49 | 16 % | 8 % |
| <abP> decane/def2-SVP + jkfit, packed | 1 | 0.308 | 0.491 | 0.63 | 100 % | 100 % |
| | 8 | 0.0513 | 0.0887 | 0.58 | 75 % | 69 % |
| | 32 | 0.0321 | 0.0481 | 0.67 | 30 % (9.6x) | 32 % |

Observations
- The drivers add no overhead over the kernels: the single-thread (ab|P) ratios (0.76-0.78) equal the
  kernel ratios of the `3c` suite; screening (exact Schwarz only where the free envelope bound does not
  already decide) and planning cost ~1-3 % at one thread.
- (ab|cd) dense is bound by the 8-fold scatter into a 1.35 GB tensor (kernel time 0.52 s of 1.04 s at one
  thread). Enumerating quartets in natural pair order and writing each symmetric copy as a contiguous
  sub-block made the gtoint driver ~25 % faster at 32 threads than with cost-sorted tasks; both loops
  scale only to ~5x at 8 threads because of memory traffic. The 80 % target at 8 threads is met for (ab|P)
  but not for (ab|cd) dense.
- 32 threads add 1.3-1.8x over 8 for the compute-bound cases (16 E-cores ~ half a P-core each, HT);
  (P|Q) (2.4 ms) is too small to gain beyond 8 threads.
- Decane: rigorous screening at 1e-14 skips ~19 % of the orbital shell pairs (6495/8001 significant) and
  further triples; libcint's own primitive cutoff removes a similar set, so the advantage over libcint at
  one thread is the kernel advantage, and the larger gap at 8 threads comes from better load balance.
  <abP> (envelope bound, 6561/8001 pairs significant) likewise tracks its kernel ratio (0.63).
