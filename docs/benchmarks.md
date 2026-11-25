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
