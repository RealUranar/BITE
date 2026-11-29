# bite – unoptimised and unbenchmarked code

Ledger of code that is correct and tested but was written without a speed pass, or was never benchmarked.
Every new feature gets an entry here in the same change that adds it; an entry is removed (or moved to
"Done") only with a benchmark result in `bench/results/` and a line in `docs/benchmarks.md`.
In the source the same places carry a comment starting with `shortcut:`.

Benchmark rules are in `HANDOVER.md` section 9: idle machine, same-sitting A/B, tests never compare wall time.
Numbers in `REPORT.md` are from the first machine and are not comparable with runs on the second one.

## Where the consumer spends bite time (SCF library profile, 2026-11-26, INDICATIVE: loaded machine, 8 threads, def2-SVP, n = 3)

| Rank | Function | Share reported by the SCF session | Backlog entries |
|---|---|---|---|
| 1 | `build_jk` | 97–100 % of an integral-direct HF: alanine (13 atoms, 119 functions) 0.13 s per Fock build, sucrose (45 atoms) 8.9 s per build | K3; a stored-integral J/K for small molecules (STATUS request 7, X5 below); J through the J-engine and a LinK-type K screening are untried ideas for large molecules |
| 2 | `ao_values` | about 40 % of the XC time (alanine about 1.2 s per XC pass before the vectorised version) | 1 |
| 3 | `DensityFitter::b_tensor_packed` | 4 s for sucrose / def2-universal-jkfit, once per run (17 % of an RI-JK HF run there) | 4, 5, 6 |
| - | ECP matrix | not measured yet | 11, 12 |

Later data point (loaded machine, 24 threads): `b_tensor_pairs` set-up for gly15 (108 atoms) / def2-SVP / def2-universal-jkfit took 53 s, the largest single cost of an RI-JK HF run there after K. The consumer now stores B over significant shell pairs only (22 % of the function pairs).

Wishes from the SCF session for the RI-K path (2026-11-26, low priority, not started):
- W1 `DensityFitter::b_tensor_pairs(orb, pairs, q0, q1, out)`: a Q range of the output, so that a memory-limited direct RI-K passes over the three-index integrals once. Note: every Q needs all P of a row, so this saves output memory, not integral or transformation work.
- W2 `DensityFitter::half_transform_pairs(orb, pairs, nvec, C, Z)`: Z[mu][i][Q] += sum_nu C[nu][i] B[mu nu][Q] for both triangles of the listed shell pairs, so that the direct path needs neither a stored B nor a gather step.

Stored integrals through Engine quartets on the consumer side: sucrose needs 18.5 GB and was slower than direct in one probe, so a stored-integral J/K matters for small molecules only.

## Measured on an idle machine (2026-11-26, commit eb8e903)

These numbers replace every "indicative" remark in the entries below; details, n and intervals are in
`docs/benchmarks.md` (section "Second machine") and `docs/bench-2026-11-26-second-machine.md`.

| Entry | Result | Consequence |
|---|---|---|
| 1 `ao_values` | new / scalar: 0.25 (values), 0.40 (gradients), 0.48–0.52 (second derivatives) | First pass confirmed. Still open: cart->sph at derivative order 2 |
| 3 `nonsymmetric_k` | with a symmetric density the flag now costs nothing (1.02 [0.97, 1.06] and 1.00 [0.96, 1.03] against the flag off); 0.91 of the previous build | Shortcut confirmed. Still open: per-density pass, `StoredJK` |
| 4 `apply_inverse_root` | triangular product: 0.74 (1 thread) and 0.73 (8 threads) of the previous build; `b_tensor_packed` still costs 2.0–2.1 times the bare three-index integrals | Confirmed, but the transformation remains as expensive as the integrals: entry 6 (transform while the blocks are in cache) and the SCF session's wish W2 are the next steps |
| 5 `Impl::root` | `dtrtri` / forward substitution at n = 3000: 0.17 (1 thread), 0.044 (8 threads) | Done as far as it matters (seconds at most) |
| 9 `pnucp` | 4.5–4.8 times `nuclear` at 1 thread, 9–12.6 times at 8 threads (the assembly loop is serial) | Open; cheap first step: thread the combination loop |
| 10 `coulomb_4c_gradient` | 0.53–0.60 of the dense derivative contraction on water cc-pVTZ; 2.2 s (1 thread) and 0.38 s (8 threads) for benzene def2-SVP; no libcint comparison yet | Open |
| 13 `StoredJK` | contraction / `build_jk`: 0.12–0.20 (water cc-pVTZ), 0.14–0.16 (benzene def2-SVP) | Confirmed: 5 to 9 times faster per Fock build once stored |
| K1, K2 | reproduced on this machine: micro (dd\|f) 1.42, (ff\|g) 1.035; `int3c2e_ip1` K=1 1.76 and 1.99; also `int3c2e` K=1 in the `deriv` suite 1.22 and 1.07 | Unchanged, open |
| K5 | (P\|Q) decane at 1 thread 1.11 [1.05, 1.17] | Unchanged, open |

From the DUSK run of the same night (its binaries on eb8e903; sucrose, def2-SVP, def2-universal-jkfit, n = 7): an
RI-JK HF SCF takes 7.1 s at 8 threads and 7.4 s at 24 threads, so nothing is gained beyond the 8 performance
cores; occ needs 7.6 and 7.8 s.

BITE functions inside DUSK, same night (DUSK e85d50d on eb8e903; sucrose, 45 atoms, 432 functions, def2-SVP;
medians of n = 3; background load 6–13 %; source `D:\Claude_SCF\bench\results\2026-11-26_overnight.csv`, group c,
and `D:\Claude_SCF\docs\performance.md`):

| Function | Threads: time | Reading |
|---|---|---|
| `build_jk` (sum over a 10-iteration direct HF) | 4: 113 s; 8: 78.1 s; 12: 71.3 s; 16: 68.9 s; 24: 71.0 s; 32: 70.6 s | Only 1.45 times faster from 4 to 8 threads and nothing beyond 8. Direct `build_jk` is 99 % of an integral-direct HF. This makes K3 (thread efficiency of `build_jk`) the most valuable open item, ahead of everything in the table above |
| `b_tensor_pairs` over significant pairs (def2-universal-jkfit) | 1: 7.3 s; 2: 3.72 s; 4: 1.98 s; 8: 1.25 s; 12: 1.16 s; 16–32: 1.14–1.18 s | 5.8 times at 8 threads, then flat. 11–17 % of an RI SCF on sucrose (def2-SVP and def2-TZVP) |
| `ao_values`, CPU time summed over threads (B3LYP, grid level 3) | 1: 1.25 s; 4: 1.69 s; 8: 2.38 s; 24: 5.73 s; 32: 7.17 s | The CPU time for the same work nearly doubles at 8 threads and grows 4.6 times at 24: the calls slow each other down (memory traffic of the output blocks or the consumer's block layout; not investigated). XC time is now dominated by the consumer's own assembly loops |
| `StoredJK` through DUSK | sucrose: 20.4 s against 70.0 s direct (27 % set-up, 70 % contraction, 14.4 GB); alanine 0.34 s against 1.10 s | Confirms the gain end to end; RI-JK is still faster for both (8.5 s and 0.18 s) |

Not measured by either session: ECP timing; molecules above 108 atoms.

## Measured on a quiet machine (night of 2026-11-28, binary 0f12df1; B tensor on eicosane 2026-11-29)

These numbers replace the "indicative" column of the wave table below; n = 6 rounds, new / old in the same
binary with 95 % intervals, all in `docs/benchmarks.md` (section "Second machine, night of 2026-11-28") and
`docs/bench-2026-11-28-second-machine.md`. The old paths (`drv::*_v0`) are deleted.

| Entry | Result (new / old) | Consequence |
|---|---|---|
| K3 `build_jk` screening hoist | 0.83–0.90 at every thread count from 1 to 32 (water18, eicosane, decane) | Confirmed. Thread scaling itself is unchanged: 4.3–4.4 times at 8 threads, 8.2–8.6 times at 32. Still the largest cost of a direct SCF |
| 1 `ao_values` stores | 0.86–0.87 values, 0.77–0.79 gradients, 0.73–0.74 second derivatives | Confirmed. Called from N threads at once, the time summed over the threads grows 3.7 times from 1 to 24 threads although wall time keeps falling (6.3 times faster at 24), with a reused output buffer too: this is the machine (shared memory traffic, slower cores, lower clock), not an allocation. A fresh output vector per block costs 1.7–2.0 times more at every thread count: that part is the consumer's (DUSK's AO cache) |
| 9 `pnucp` per shell pair | 1 thread 0.91 (def2-SVP), no difference (def2-TZVP); 8 threads 0.42 and 0.32 | Confirmed. Now 3.6–4.5 times `nuclear` at 8 threads (was 9–12.6); at 1 thread 3.8–5.2, the fused l±1 kernel is the next step |
| 11, 12 ECP angular cache | `ecp` 0.67–0.78, `ecp_gradient` 0.61–0.81 (RbH, CH3I; 1 and 8 threads) | Confirmed. Screening changes nothing on molecules of two to five atoms (no difference in 7 of 8 cases); a large molecule was not run |
| 3, 13 `StoredJK::contract` | J only 0.78–0.83 (water cc-pVTZ), no difference (benzene def2-SVP); K only no difference; J + K 0.88–0.91 (water), no difference (benzene); `nonsymmetric_k` with symmetric densities 0.58–0.64, equal to the flag being off | Confirmed where J matters; never slower. K dominates for benzene and is unchanged |
| 4, 6 B tensor in batches | 1 thread 1.04–1.08 (slower) for benzene, decane and eicosane; 8 threads 1.14–1.15 (benzene), 0.80–0.83 (decane), no difference / 1.02 (eicosane); 16 threads 1.24–1.28, 0.95, no difference | NOT a speed-up. `b_tensor_packed` and `b_tensor_pairs(orb, pairs, out)` use the two-pass path again; the batched path serves only the Q-range overload and `half_transform_pairs` (bench side "batched" keeps the comparison). On eicosane B costs 12–13 times the bare integrals (packed) and 7 times (pairs): the transformation is everything for large molecules, so only fewer flops there can help |
| Whole library, eb8e903 against 0f12df1 | suite `all`, 49 cases, 168 pairs: every ratio within 0.979–1.037, 15 cases slower by at most 2.8 % | No regression above 3 % in the kernels the wave did not touch. The final tree of 2026-11-29 (old paths deleted, Linux fixes, memory check in `Engine`) against eb8e903, 18 pairs: 0.976–1.023, 36 of 49 no difference, slowest dipole and second moment at 1.023 [1.021, 1.025] |

## Speed wave of 2026-11-28 (five agents; the timings in this table were taken on a busy machine and are superseded by the section above)

What each change did and what is left. This section is newer than the entries under "Open" for 1, 3, 4, 6, 11,
12 and 13 (entries 9, 10 and K3 are updated in place). The old paths (`drv::<name>_v0`) that each change kept
for the same-binary A/B were deleted on 2026-11-29 after the quiet run.

| Entry | Change | Indicative new/old (N, spread) | Still open |
|---|---|---|---|
| 1 `ao_values` | Profile (sections switched off in turn, pinned): stores 40 / 47 / 50 % at derivative order 0 / 1 / 2 (copy of each shell through a stack array, lane-by-lane stores), exponentials about 10 %, cart->sph about 8 %, polynomial 3–15 %. Values now go straight into a `thread_local` batch buffer and are stored with 4x4 transposes; bit-identical to the old path (`drv::ao_values_v0`) | 0.82–0.86 / 0.71–0.77 / 0.72–0.74 (N = 7, alternating, medians within about 0.1); against the scalar reference 0.21 / 0.32 / 0.37 | cart->sph (8 %), exponentials (10 %). The growth of summed CPU time with the thread count seen in DUSK: nothing in `ao_values` adds to it by code inspection (no allocation per call, no shared tables written, about 3.5 MB output per block); with DUSK's AO cache on, the allocation, zero-fill and page faults of its `ao[k].resize` fall inside its `ao_values` timer. Case `ao_values threads ... buf\|fresh @Nt` separates the two; run it quiet |
| 3, 13 `StoredJK::contract` | J is a dot product plus an axpy per stored block on pair-packed buffers (density gathered per shell pair, unpacked once at the end); `nonsymmetric_k` takes the default path when every density is exactly symmetric, as `build_jk` does. Layout and file format unchanged. Old path `drv::contract_v0`; agreement 7e-15 | J only 0.71–0.95; K only 0.96–1.06 (no difference); J+K 0.86–1.00; `nonsymmetric_k` on with symmetric D 0.56–0.65 (N = 3, minimum, no spread computed) | The K update is scalar and dominates J+K; no blocked multi-density kernel; coarse chunk balance; MKL `gemv` against the hand-written dot not tried |
| 4, 6 `b_tensor_packed` / `b_tensor_pairs` | Batches of about 1 MiB of integrals as tasks, each computed single-threaded and transformed in cache; no second pass. Old paths `drv::b_tensor_*_v0`. NEW: `b_tensor_pairs(orb, pairs, q0, q1, out)` (wish W1) and `half_transform_pairs` (wish W2) | NO DIFFERENCE: 0.86–1.29 (benzene) and 0.88–1.10 (decane) at 1, 8, 16 threads (N = 3, two runs). New / bare integrals 2.0–2.6 (benzene), 3.1–4.7 (decane) | The transformation is compute-bound at 3–4 times the integral cost: only fewer flops help (use screened-zero auxiliary blocks, a blocked metric root). The per-batch set-up of envelopes and Schwarz factors needs a batched entry point in `drivers.cpp`. If the quiet A/B also shows no difference, keep the simpler old path for the two existing functions and the batch path only where the new functions need it. Sucrose and 32 threads not run |
| 11, 12 ECP | Angular tables cached per thread (`ecpk::Scratch::ang`, keyed by frame axis, l, D, n_w), kept across calls and shared by the l+1 / l-1 calls of the gradient; bit-identical to the old kernel (`cart_block_v0`). `ecp` and `ecp_gradient` screen per (shell pair, ECP centre) from `opt.screening` with a rigorous envelope bound (derivation in `src/drivers/ecp.cpp`); measured error 2e-17 at threshold 1e-14. Old drivers `drv::ecp_v0`, `drv::ecp_gradient_v0`. `properties.test_ecp` 50 s alone (92 s before, two more cases) | Cache without screening against old, 1 thread: RbH 67 / 86 ms, RbH gradient 168 / 221 ms, CH3I 0.79 / 1.36 s, CH3I gradient 2.07 / 2.89 s; 8 threads CH3I 0.15 / 0.20 s (one run, N = 3). Screening skips nothing in molecules this small | Projections are recomputed per primitive pair and not shared between l+1 / l-1 (radial nodes differ; radial grids per shell pair would change the convergence rule); Gauss-Laguerre branch evaluates Y_lm at every node; local part rebuilds the angular rule per node; no SIMD; the bound is loose for diffuse iodine functions; screening on a large molecule, the long scan and libecpint in the same binary not run |

Found on the way, open:

| # | Finding | Next step |
|---|---|---|
| F1 | Memory kept between calls that `bite::release_memory()` does not free: the `thread_local ecpk::Scratch` in `src/drivers/ecp.cpp` (its angular cache is capped at 2^23 doubles = 64 MiB per thread, cleared when full, never freed) and the `thread_local` buffers in `src/core/ao_grid.cpp` (small). `docs/conventions.md` promises that `release_memory` frees the per-thread workspaces | ECP part fixed 2026-11-29: the scratch and the gradient vectors live in `ThreadState::ecp` and are freed by `release_memory()` (no test: `retained_bytes()` does not count them). Left: the `thread_local` batch buffers in `src/core/ao_grid.cpp` (small; `src/core` does not include the drivers' thread state) |
| F2 | With MKL the inverse metric root of `DensityFitter` differs between 1 and 4 threads (threaded `dtrtri` / factorisation), so the B tensor is NOT bit-identical across thread counts; `properties.test_b_tensor` compares thread counts to 1e-9 relative for that reason. Predates the wave | Documented as the one exception (2026-11-29: `docs/pitfalls.md` R1 and section 7, `docs/conventions.md`, `docs/guide.md` section 7). Not done: sequential MKL calls for the root, which would make B bit-identical at a set-up cost (`dtrtri` at n = 3000: 0.17 s on 1 thread against 0.045 s on 8) |
| F3 | `ref.test_one_electron_fast` crashed once with SIGSEGV in the OpenMP-off/BLAS-none build of the `StoredJK` agent's worktree (busy machine, code that agent did not touch); alone it passed. Not reproduced: 40 repeats in the coordinator's OpenMP-off build (0f12df1, idle machine) all passed, as did the three full verification runs of the day. The crash happened with five agents building and testing at once, so an allocation that failed unchecked is one candidate; not investigated | 2026-11-29: built with AddressSanitizer (`win-clang-asan`, OpenMP off, BLAS none, `build\f3-asan`) and run 21 times: no report, no crash. A negative result, not a diagnosis. Not done: the run under memory pressure. Closed unless it happens again; if it does, keep the dump |

## Open

| # | Code | What is unoptimised | Benchmarked | Likely next step | Added |
|---|---|---|---|---|---|
| 1 | `src/core/ao_grid.cpp` `ao_values` | First pass done 2026-11-26: point batches of `simd::width` with the vector `exp_neg`, same operations per element otherwise (max deviation from the scalar code 8.4e-16 relative). Remaining: cart->sph is still the generic sparse loop (40–44 % of the scalar code at derivative order 2; the new code was not profiled); no skip of negligible shells inside the routine (the caller passes shell lists from `ao_shell_radii`). Tried and reverted as neutral: skipping primitives whose exponential underflows in every lane; 4x4 register-transposed stores | INDICATIVE ONLY (busy machine, same binary, best of 3, `bite_bench --suite scf`): new/old 0.25 for values, 0.41 with gradients, 0.49 with second derivatives (±0.05 over four runs). Idle-machine A/B still to be run: `tools\run_bench.ps1 -BuildDir build\t-bench -Label scf-idle -Suite scf -Compare ''` | Dedicated cart->sph for low l or solid harmonics evaluated directly; profile the new code first | 2026-11-26 |
| 2 | `src/core/ao_grid.cpp` `ao_shell_radii` | Bound is on the value only; derivative cutoffs need a tighter threshold chosen by the caller | Not needed (set-up cost) | Optional bound for first and second derivatives | 2026-11-26 |
| 3 | `src/drivers/jk_direct.cpp` `nonsymmetric_k` | First pass done 2026-11-26: if every density of the call is exactly symmetric the default path is taken (no extra K densities). Remaining: with at least one non-symmetric density, all densities of the call carry an antisymmetric part (K contraction work and K buffers double); `StoredJK::contract` has its own copy of the logic without this shortcut | INDICATIVE ONLY (busy machine, quick, `scf` suite, benzene def2-SVP, symmetric D): flag on / flag off 0.94–0.95 after the change. Paired A/B against the build before the change runs in the overnight job `ab2` | Per-density antisymmetric pass; same shortcut in `StoredJK` | 2026-11-26 |
| 4 | `src/drivers/density_fit.cpp` `apply_inverse_root` | First pass done 2026-11-26: on the Cholesky path the transformation is a triangular product in place (`la::trmm_right_upper`, MKL `dtrmm` or an axpy fallback), half the multiply-adds and no block copy. NOT yet measured (same-sitting A/B of the commit before and after still to be run on an idle machine). The eigen path still uses the general `gemm` with the full `X` in fixed 64-row blocks; the fallback `gemm` (no MKL) is a plain loop. Before the change: | Indicative only (busy machine, `scf` suite, benzene def2-SVP + jkfit): `b_tensor_packed` takes 3.5–3.9 times the bare `coulomb_3c_packed`, i.e. the transformation dominates | Triangular product on the Cholesky path; benchmark `b_tensor_packed` against the bare `coulomb_3c_packed` | 2026-11-26 |
| 5 | `src/drivers/density_fit.cpp` `Impl::root` | First pass done 2026-11-26: `la::invert_lower` (MKL `dtrtri`, threaded; without MKL the forward substitution as before). Remaining: the transpose into `X` and the naux^2 temporary; the eigen path is unchanged | INDICATIVE ONLY (busy machine, quick, same binary, `scf` suite case `invert_lower`): n = 1000: 0.59 (1 thread), 0.21 (8 threads) of the forward substitution; n = 3000: 0.17 and 0.05 (0.17 s and 0.06 s against about 1.0–1.3 s). The absolute gain is seconds at most for naux of a few thousand, less than first assumed | Nothing further unless a profile shows it | 2026-11-26 |
| 6 | `DensityFitter::b_tensor_packed` / `b_tensor_pairs` | Integrals are computed for the whole request, then transformed in a second pass over the output | No | Transform block-wise while the integral blocks are still in cache | 2026-11-26 |
| 7 | `src/drivers/point_potential.cpp` `run` (`point_potential`, `contract_point_potential`) | Shell-pair data are rebuilt on every call (a COSX build calls it once per SCF iteration with the same basis) | No | Reusable pair-data object, or a cache keyed on the basis | 2026-11-26 |
| 8 | `src/drivers/point_potential.cpp` `run` | `hermite_apply` (Hermite to AO) is a plain loop nest, not a matrix product; the contraction with F is one matrix-vector product per point | No | Batch the points of a block into one `gemm`; fold F into the Hermite expansion first (J-engine style) so that the AO block is never formed | 2026-11-26 |
| 9 | `src/drivers/pnucp.cpp` `pnucp` | First pass done 2026-11-28: per shell pair through the per-thread `Engine`, threaded, no dense auxiliary matrix; bit-identical for 1, 2, 3 and 8 threads; agreement with the old path 1.4e-14 / 4e-14 absolute at max 1.4e3 / 4.5e3 (benzene def2-SVP / def2-TZVP). Remaining: each shell pair runs four separate `Engine` blocks (l±1 on each side) that each repeat the pair set-up and the Boys evaluation, and the blocks are copied into per-thread buffers. | Quiet run of 2026-11-28 (benzene, n = 6): new/old 0.91 [0.89, 0.92] (def2-SVP) and no difference (def2-TZVP, 0.96 [0.84, 1.10]) at 1 thread, 0.42 and 0.32 at 8 threads; 3.6–5.2 times `nuclear`. The old path is deleted | A fused kernel for the l+1 / l-1 pair with the derivative on both sides | 2026-11-26 |
| 10 | `src/drivers/jk_gradient.cpp` `coulomb_4c_gradient` | Every shell pair builds the derivative pair data for A, B and AB (more memory and set-up than needed); the density weight block is formed per quartet and contracted with the full derivative block instead of being folded into the Hermite step; screening has no cheap envelope pre-bound. Tested for l = 4 and 5 since 2026-11-28 (`properties.test_jk_gradient_high_l`, no defect found) | No | Contract the density into the Hermite expansion (as the J-engine does); benchmark against a libcint `int2e_ip1` loop in the `deriv` suite | 2026-11-26 |
| 11 | `src/integrals/ecp_kernel.cpp` `cart_block` | Semi-numerical ECP kernel: the angular rule is rebuilt at every radial node and primitive pair, radial rules are doubled from 32 points until converged; no reuse between contractions or shell pairs, no SIMD. `properties.test_ecp` alone takes about 76 s | No | Cache the angular nodes per (pair, centre); tabulate the radial ECP functions once per centre; then compare cost with libecpint through occ | 2026-11-26 |
| 12 | `src/drivers/ecp.cpp` `ecp`, `ecp_gradient` | No screening at all (`opt.screening` is ignored; only exact underflow gives zeros); the gradient makes four full kernel calls per shell pair and centre | No | Envelope bound per (shell pair, centre) with the usual threshold; share the radial and angular work between the l+1 / l-1 calls | 2026-11-26 |
| 13 | `src/drivers/stored_jk.cpp` `StoredJK::contract` | Contraction chunks are whole bra rows; the per-density scalar update loop is copied from `build_jk` (no matrix-vector form for J); a difference density of 1e-6 D gave no speed-up for compact molecules (the skipping only helps spread-out systems). Storage is about nbf^4 bytes (full blocks of unique shell quartets, no sparsity inside a block) | Indicative only (busy machine, N = 2): water cc-pVTZ build 0.103 s, contraction 0.0128 s, `build_jk` 0.110 s (1 thread); benzene def2-SVP build 1.16 s, contraction 0.25 s, `build_jk` 1.69 s (1 thread), 0.214 / 0.0345 / 0.239 s (8 threads). Break-even after 1–2 Fock builds | J as a packed matrix-vector product (`dspmv`/`gemv` over pair indices); compare with NoSpherA2 `stored_eri` and the SCF library's own `StoredJK` on the same molecule | 2026-11-26 |
| 14 | `src/drivers/stored_jk.cpp` `save` / `load` | Checksum and file write are single-threaded, whole payload in one pass | No | Only if file I/O shows up for large stores | 2026-11-26 |

## Known from the first machine (measured there, see `REPORT.md` and `docs/benchmarks.md`)

| # | Code | Finding | Likely next step |
|---|---|---|---|
| K1 | Engine, single uncontracted high-l blocks | (dd\|f) 1.37 and (ff\|g) 1.03 times libcint | Per-call overhead of the block path |
| K2 | `int3c2e_ip1` single blocks through `DerivEngine` | 1.72 and 1.97 times libcint: derivative pair data is set up per call (drivers unaffected) | Cache the derivative pair data in the engine |
| K3 | `build_jk` thread scaling | Profiled on the second machine 2026-11-28 (water18 def2-SVP, 432 functions, best of 5, load 4–5 %): efficiency 56 % at 8 threads, 32 % at 24. Kernel and contraction time grow by the same factor with the thread count; buffers and the ordered fold are under 1 %. The loss is the CPU: the P-core clock falls from 4.6 to 2.8 GHz about 6 s into a 24-thread load, plus shared physical cores and E-cores (8 threads one per P-core 5.4 s, unrestricted 6.5 s). One software cost found and removed: the screening test ran twice per quartet (bra part now once per bra row, pair data contiguous); same-binary new/old 0.83–0.90 at 1 to 32 threads in the quiet run of 2026-11-28 (n = 6, intervals in `docs/benchmarks.md`), J and K bit-identical; the old path is deleted | Not checked: sucrose, a DUSK end-to-end run. Nothing further in software unless a profile on a machine without the power limit shows it |
| K4 | Three-centre overlap | No batched list entry like the one (ab\|P) has | Port `coulomb_3c_batch.cpp` scheme |
| K5 | (P\|Q) decane, single thread, `mt` suite | 1.18 times libcint (millisecond scale) | Set-up cost of the driver |

## Techniques in NoSpherA2's XCW code (read 2026-11-26, `C:\Users\Lukas\source\repos\NoSpherA2`, master b7b8f450)

Read, not run: no timings were taken, the percentages the code prints were not reproduced.

| # | Where in NoSpherA2 | What it does | Use for bite |
|---|---|---|---|
| X1 | `structure_factors.cpp` `screen_ao_pairs` | Function-pair skip mask `skip[mu][nu]` from an ESTIMATE: sum over primitive pairs of \|c c'\| N N' (2 pi/(a+b))^{3/2} exp(-ab R^2 / 2(a+b)) < 5e-4, with peak factors for the angular part. Applied to the density block in every grid contraction | Not as it is: the bound is a heuristic with a loose fixed threshold, bite's convention is a rigorous bound with threshold 1e-14, and the integral drivers already screen primitive pairs and shell pairs rigorously. The IDEA (one pair mask reused by all grid contractions) is useful to the grid consumer; bite can supply the rigorous version cheaply: the pair envelope max\|chi_mu chi_nu\| <= W that `point_potential.cpp` already computes, exposed per shell pair |
| X2 | `structure_factors.cpp` lines 1360–1420 | Grid points in blocks of about 1024 (Morton order, so a block is spatially compact); each block keeps only the AOs whose largest value on the block exceeds a threshold and stores their values compactly | Same purpose as `ao_values` with a shell list plus `ao_shell_radii`. NoSpherA2 decides a posteriori from the values (tighter, per function); bite decides a priori from a rigorous radius (per shell, no evaluation needed). A helper that turns radii and a block of points into the shell list would save every consumer the same ten lines |
| X3 | `xcw_grid.cpp` `block_trmm` use, lines 550–585 | Density on a block as rho = 2 sum_p (U X) . X with U the upper triangle of the density block (half diagonal): a triangular product instead of a full one | Consumer side (density on the grid). The same trick is backlog entry 4 here (`apply_inverse_root`) |
| X4 | `xcw_grid.cpp` lines 495–530 and 730–770 | Incremental grid work: a block is not re-integrated while a rigorous bound on its change, 2 sum \|dD_mu_nu\| A_mu_nu with A = sum_p \|w chi_mu chi_nu\| (and sum_p \|dV_p\| max chi^2 for the potential), stays inside a tolerance; the skipped changes are tracked as drift and everything is rebuilt every N calls | Consumer side for the XC part. In bite the same principle exists for integrals (density-weighted screening in `build_jk`, F-weighted screening in `contract_point_potential`, so passing a difference density already skips work). Not yet used: drift accounting across calls |
| X5 | `stored_eri.h/.cpp` | (ab\|cd) stored once over the shell pairs that survive the Schwarz screen, packed over the 8-fold symmetry; every Fock build contracts the stored integrals, skipping segments whose Schwarz bound times the density difference is below 1e-12 | The most useful one. XCW runs hundreds of Fock builds on one small molecule, where recomputing integrals in `build_jk` every time is the wrong trade. bite has the pieces (`coulomb_4c` already builds the unique quartets into a packed buffer internally) but no public packed output and no stored-integral J/K. Candidate feature: a stored-ERI object with `build_jk`-like contraction and a memory budget |
| X6 | `xcw_grid.cpp` fp32 paths | Single-precision AO values and products on the grid | Not for bite (results are specified to double precision and bit-identical across threads); a consumer decision |

As a benchmark reference: these are grid and SCF-driver techniques, so they are a baseline for the SCF library's DFT and Fock builds, not for bite's integral kernels. X5 is the exception: a stored-integral J/K in bite should be benchmarked against `build_jk` (and against NoSpherA2's `stored_eri` on the same molecule) once it exists.

## Done

(none yet)
