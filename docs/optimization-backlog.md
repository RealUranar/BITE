# gtoint – unoptimised and unbenchmarked code

Ledger of code that is correct and tested but was written without a speed pass, or was never benchmarked.
Every new feature gets an entry here in the same change that adds it; an entry is removed (or moved to
"Done") only with a benchmark result in `bench/results/` and a line in `docs/benchmarks.md`.
In the source the same places carry a comment starting with `shortcut:`.

Benchmark rules are in `HANDOVER.md` section 9: idle machine, same-sitting A/B, tests never compare wall time.
Numbers in `REPORT.md` are from the first machine and are not comparable with runs on the second one.

## Open

| # | Code | What is unoptimised | Benchmarked | Likely next step | Added |
|---|---|---|---|---|---|
| 1 | `src/core/ao_grid.cpp` `ao_values` | Scalar: one `exp` per primitive and point, point loop outermost, no SIMD, no skip of negligible shells inside the routine (the caller is expected to pass shell lists from `ao_shell_radii`) | No | Vectorise over points per shell (structure-of-arrays, `simd.hpp`), batched `exp` as in `simd_exp.hpp`; add an `ao` suite to `gtoint_bench` | 2026-11-26 |
| 2 | `src/core/ao_grid.cpp` `ao_shell_radii` | Bound is on the value only; derivative cutoffs need a tighter threshold chosen by the caller | Not needed (set-up cost) | Optional bound for first and second derivatives | 2026-11-26 |
| 3 | `src/drivers/jk_direct.cpp` `nonsymmetric_k` | Antisymmetric parts are carried as `ndens` extra K densities: K contraction work and K buffers double, also when a density happens to be symmetric | No | Skip the antisymmetric pass per density when it is zero; measure the overhead against the default path in the `contracted` suite | 2026-11-26 |
| 4 | `src/drivers/density_fit.cpp` `apply_inverse_root` | General `gemm` with the full `X` in fixed 64-row blocks; on the Cholesky path `X` is triangular, so a `trmm`/`trsm` would halve the work; the fallback `gemm` (no MKL) is a plain loop | No | Triangular product on the Cholesky path; benchmark `b_tensor_packed` against the bare `coulomb_3c_packed` | 2026-11-26 |
| 5 | `src/drivers/density_fit.cpp` `Impl::root` | `L^-1` by scalar forward substitution, O(naux^3 / 3), single thread, extra naux^2 temporary | No | LAPACK `dtrtri` when MKL is available | 2026-11-26 |
| 6 | `DensityFitter::b_tensor_packed` / `b_tensor_pairs` | Integrals are computed for the whole request, then transformed in a second pass over the output | No | Transform block-wise while the integral blocks are still in cache | 2026-11-26 |

## Known from the first machine (measured there, see `REPORT.md` and `docs/benchmarks.md`)

| # | Code | Finding | Likely next step |
|---|---|---|---|
| K1 | Engine, single uncontracted high-l blocks | (dd\|f) 1.37 and (ff\|g) 1.03 times libcint | Per-call overhead of the block path |
| K2 | `int3c2e_ip1` single blocks through `DerivEngine` | 1.72 and 1.97 times libcint: derivative pair data is set up per call (drivers unaffected) | Cache the derivative pair data in the engine |
| K3 | `build_jk` at 8 threads | 64–74 % efficiency, loss inside the chunk work, no simple fix found | Profile the accumulation buffers |
| K4 | Three-centre overlap | No batched list entry like the one (ab\|P) has | Port `coulomb_3c_batch.cpp` scheme |
| K5 | (P\|Q) decane, single thread, `mt` suite | 1.18 times libcint (millisecond scale) | Set-up cost of the driver |

## Done

(none yet)
