# BITE – interface-breaking changes

BITE is young, so there is **no backward compatibility**: no deprecated aliases, no transition headers, no
old option names kept alive. When an interface changes, the old form disappears in the same commit.
This file is the one place where every such change is recorded, newest first, with what a consumer has to
change. If you maintain code that builds against BITE, read the entries above the commit you last built
against.

Rules for whoever changes BITE:

- Every commit that changes a public header (`include/bite/`), the C ABI (`bite/bite.h`), the CMake package
  (target, package name, options), a file format, or the meaning of an existing function gets an entry here
  **in the same commit**, with the "what to change on your side" part filled in.
- Additions that cannot break existing code (a new header, a new function) are listed under "Additions" at the
  end of the entry of their commit, briefly, so that a consumer sees what is new.
- A change of numerical results beyond rounding is a breaking change and is listed.

How to find the commit you built against: the commit hash of the BITE checkout you configured
(`git -C <BITE> rev-parse --short HEAD`).

---

**Everything from here down to the line "GitHub main e19d112" is newer than that commit**: pull requests #54, #55 and #57 (main
4546bca), #59 (7cfad3d) and #56 (97a3c03), all merged on 2026-12-31. If you built against e19d112: recompile all C++ code (`ExecOptions`, `FitOptions` and `PointPotentialPlan` grew); C code needs no change.

## Coulomb energy without a matrix (`coulomb_energy`), exchange energy on a grid (`ExecOptions::pp_left`)

- Additions: `coulomb_energy(orb, D, aux, c, opt)` in `bite/density_fitting.hpp`; `ExecOptions::pp_left` (default null) after
  `pp_store`: the struct grows by 8 bytes, `FitOptions` with it.
  **On your side:** recompile C++ code; C: nothing.

---

## Both ranges of a hybrid in one point potential (`ExecOptions::full_part`, `omega_part`)

- Additions: `ExecOptions::full_part` (default 0) and `omega_part` (default 1) after `omega`, for `contract_point_potential`;
  the struct grows by 16 bytes, `FitOptions` with it. `single_below` and `pp_store` now also act with `omega != 0` (before:
  ignored, double precision), so one `PointPotentialStore` used for two values of `omega` now throws: take one store for each.
  Calls without these fields are bit-identical.
  **On your side:** recompile C++ code; C: nothing.

---

## Far field of RI-J (`ExecOptions::far_field`)

- Addition: `ExecOptions::far_field` (default 0: results bit-identical to before), before `stored_precision`; the struct grows by
  8 bytes, `FitOptions` with it. A value of 1 or more or NaN throws `std::invalid_argument`.
  **On your side:** recompile C++ code; C: nothing.

---

## Symmetry-unique shell quartets (`ShellSymmetry`, #56)

- Additions: `bite::ShellSymmetry` and an optional last argument `const ShellSymmetry*` of `build_jk`, `StoredJK::bytes_needed`,
  `create`, `load`, `open_streaming`, `min_stream_buffer_bytes` and both `create_streaming` (C++ only; `bite/fock.hpp`,
  SYMMETRY). Without it results and files are bit-identical to before.
- `StoredJK` files written with a symmetry carry its images in the basis fingerprint and are read only with the same one.
- **On your side:** C++: recompile (the functions above have new mangled names). Code that takes the address of one of
  them needs the new signature. C: nothing.

---

## Pair mask and single-precision point potentials (#54, #55, #59)

- Additions (C++ only): `ExecOptions::pair_mask`, `ExecOptions::single_below`, `ExecOptions::pp_store` and `PointPotentialStore`
  (`docs/guide.md`). The defaults leave results unchanged. `ExecOptions` grew, see "W53 M5" below.
- A `PointPotentialStore` used with other points or another basis than in its first call throws `std::invalid_argument`. Since
  #59 every exponent and coefficient of the basis counts, and |F| above 1e37 is computed in double precision.
- **On your side:** recompile C++ code.

---

## W53 Q54 (memory of the ECP functions)

- `ecp`, `ecp_gradient`, `ecp_hessian` and `ecp_deriv_atoms` free their angular tables when they return. Before, every
  thread kept them until `release_memory()`: 23 to 48 MB per thread for W(CO)6 / def2-TZVP, at most 64 MiB. Results are bit-identical.
- During a call each thread reserves 64 MiB of address space, of which only the used part becomes resident. This matters
  only under a limit on address space (`ulimit -v`) and for the commit charge on Windows. Under a tight limit a call can now
  end with `std::bad_alloc` where it did not before: use fewer threads (numbers in `bite/ecp.hpp`).
- **On your side:** nothing. A `release_memory()` called only because of the ECP functions is no longer needed.

---

## W53 M6 (`RiExchange::exchange_response`)

- Additions only: `RiExchange::exchange_response`, `response_thread_bytes`, `response_buffer_bytes`: exchange of the response densities
  `C Y^T + Y C^T` of many perturbations, times `C` (`docs/guide.md`). C: `bite_ri_exchange_response`,
  `bite_ri_exchange_response_bytes`. `exchange()` is unchanged.
- `V` that overlaps `C`, `Y` or itself is refused with `std::invalid_argument` (first version of the branch: zeros without an error).
- **On your side:** nothing.

---

## W53 Q52 (time limit for the file of `StoredJK::create_streaming`)

- Additions: `bite::StreamWrite` and an overload of `StoredJK::create_streaming` that takes it; C
  `bite_stored_jk_create_streaming_limited`. No limit is set by default; results and files are unchanged.
- `save` and `create_streaming` now throw at the first failed write (disk full) instead of after computing all integrals,
  name the reason of the system, and remove their temporary file after every failure, also when an exception ends the
  computation or the final rename fails.
- The temporary file is a new one for every call, `<path>.<pid>-<n>.tmp` (before: `<path>.tmp`, which two writers of one
  path shared). A file named `<path>.tmp` is no longer touched. A killed process leaves its temporary file behind, and the
  next run does not overwrite it.
- **On your side:** nothing.

---

## W53 M2 (`RiExchange`)

- Additions only: header `bite/ri_exchange.hpp` (included by `bite/bite.hpp`) with `RiExchange`, `RiExchangeOptions` and
  `RiExchangeStats`: RI exchange matrices from a stored B tensor, with screening per orbital (`docs/guide.md`). C:
  `bite_ri_exchange_create`, `bite_ri_exchange_destroy`, `bite_ri_exchange_compute`, `bite_ri_exchange_compute_if_screened`,
  `bite_ri_exchange_thread_bytes`, `bite_ri_exchange_screened`.
- **On your side:** nothing.

---

## W53 Q50 / Q50b, W52 Q47 (Coulomb Hessians), W53 M1 / M1b (ket batches)

- **Three- and four-centre Coulomb Hessians change beyond rounding where the old ones had lost digits** (W53 Q50, Q50b): triples
  and quartets on two atoms with one centre alone on its atom. The second derivative of that lone centre is now used directly instead
  of a sum of large blocks that cancel. RI-J Hessians of molecules: old errors of 1.3e-12 Eh/bohr^2 (Br2 def2-SVP) and up to
  8.5e-12 (ZnCl2, def2-SVP with added diffuse and tight shells); random blocks with wide exponents: up to 2.3e-6 of max|H| (3c).
- **`coulomb_4c_hessian` with a tight and a diffuse function in one pair** (W52 Q47): old error 6.2e-11 of max|H| in the test case,
  now 3.2e-14. Pairs with an exponent ratio up to 16 keep their bits.
- **Bits only** (W53 M1, M1b): J and K of `build_jk`, `coulomb_4c_gradient` and the values of `StoredJK` change by rounding, because
  quartets of segmented spherical shells (L <= 2; J, K and `StoredJK` up to L = 3) are computed in batches. At most 5e-15 relative for
  molecules, 1.3e-14 for random bases with cancelling contractions. The bits still do not depend on the thread count.
- **On your side:** nothing, unless you compare with stored reference values.

---

## W53 M5 (float blocks in `StoredJK`)

- `StoredJK` keeps blocks with `Q_P Q_Q <= 2^24 x threshold` in single precision by default
  (`ExecOptions::stored_precision = StoredPrecision::Mixed`). J and K change within the documented bound
  `nbf^2 tau max(1, max|D|)`, which is unchanged (at 1e-12 on 23 atoms: J by 3.1e-11, K by 2.0e-11, energy terms by
  2e-10 Eh). `bytes_needed`, `bytes()` and `min_stream_buffer_bytes` return the new, smaller sizes (0.64 to 0.76 for
  larger molecules, never more than before).
- File format version 2 (a precision field, float blocks). Files of version 1 are read only with
  `StoredPrecision::Full`; otherwise `load` / `open_streaming` return `nullopt` with a reason that says so, as for any
  file that does not match. A file of the other precision is rejected likewise.
- Additions: `StoredPrecision`, `ExecOptions::stored_precision` (last member), C `bite_set_stored_jk_precision`,
  `bite_get_stored_jk_precision`, `BITE_STORED_FULL`, `BITE_STORED_MIXED` (`bite_exec_options` is unchanged).
- **C++ ABI: `ExecOptions` grew** from 64 to 104 bytes (`single_below`, `pp_store`, `pair_mask` of pull requests 54 and 55, then
  `stored_precision` as the last member), and `FitOptions`, which contains it, from 88 to 128.
  The name of the shared library (`libbite.so.0`) is unchanged, so an old program loads the new library and passes the old layout.
- **On your side:** C++: recompile everything that includes `bite/drivers.hpp`, against the new headers and the new library
  together. Source code needs no change. C: binary-compatible, nothing to do. Nothing else if a rejected integral file is rebuilt
  (DUSK does that). Set `StoredPrecision::Full` for the previous bits or to keep reading old files.

---

## W53 R14 (`workspace_bytes` is an upper bound)

- `workspace_bytes` returns other values (R14; signatures, uncapped results and speed unchanged). It now counts the second
  thread arena, the bounds of kernels that choose their layout, and for the per-atom drivers an upper bound in the listed
  atoms, densities and charges, so a call capped at the estimate runs. The value is usually larger, for some workloads
  smaller: do not store estimates or hard-code caps, ask again. A cap taken from an older version may give fewer threads
  or `workspace_limit_error`. `pnucp_deriv_atoms` / `pnucp_gradient` with more point charges than atoms in `orb`
  (external charges): pass `args.ndens` = number of charges (C: `ndens` of `bite_workspace_bytes_atoms`), 64 bytes per
  charge and thread; otherwise the cap can be too small and the call throws.

---

## W52 Q27, Q33 to Q36, Q42 (W52 integration w10 to W53 integration w13)

Q27 and Q36 are already in GitHub main e19d112 (without this entry); Q33, Q35 and Q42 are newer.

- **`build_jk` with J and K of one density: K changes at screening level** (W52 Q27). When the J-engine is in use
  (`bite/fock.hpp`: one density, the quartets only J needs carry at least 30 % of the estimated work, screening on), K
  receives only the quartets whose K weight passes; before, it also received those kept only for J. The error against
  the unscreened build stays the same size. H2 chain, 200 functions (def2-SVP), by screening threshold:

  | threshold | change of K (relative) | K error against off, before / after (absolute) |
  |---|---|---|
  | 1e-12 | 2.3e-12 | 4.5e-12 / 5.6e-12 |
  | 1e-10 | 3.8e-10 | 5.1e-10 / 5.9e-10 |
  | 1e-8 | 2.2e-8 | 5.7e-8 / 5.7e-8 |
  | 1e-6 | 2.5e-6 | 6.5e-6 / 6.3e-6 |

  `StoredJK` still includes those quartets in K (`bite/stored_jk.hpp`).
- **Accuracy fixes move results where the old ones had lost digits** (W52 Q33, Q35, Q36): overlap, kinetic, multipole
  and three-centre overlap blocks of nearly coincident centres or tight / diffuse primitive pairs (old errors in the
  audit sweeps up to 3.2e-6 of the block), their derivatives and Hessians (up to 3.0e-9 of the block), and the
  (aa|bb) quartets of `coulomb_4c_hessian` with tight pairs (2.7e-10 of max|H|).
- **C++ ABI: `PointPotentialPlan` grew** (W52 Q42): it holds a `shared_ptr` instead of a `unique_ptr`
  (`sizeof` 8 -> 16 bytes). The C ABI is not affected.
- **On your side:** recompile C++ code that uses `bite/point_potential.hpp`. Stored reference values of a J + K build
  or of the integrals above can differ as listed.
- Additions: `PointPotentialGrid` (`bite/point_potential.hpp`) and the six `bite_point_potential_grid_*` C functions.

---

**GitHub main e19d112 (2026-12-29, pull request #53) is here.** Everything below is contained in it.

---

## W52 q29 (cross-review fixes)

Valid finite inputs give the same bits, except the portable clang build of the two per-atom 3c derivative drivers
below.

- `coulomb_3c_hessian`, `coulomb_3c_hessian_general` and `coulomb_3c_hessian_lowrank` (C++) throw
  `std::invalid_argument` for a NaN screening threshold with screening enabled, as every other screening driver and
  their C functions do (`docs/robustness.md` section 2); they ran unscreened.
- `ri_jk_gradient` with a NaN or inf in an exchange density returns an all-NaN gradient; it threw
  `std::invalid_argument` (MKL) or `std::runtime_error` (no BLAS); C status `BITE_OK` instead of
  `BITE_ERR_INVALID_ARGUMENT` / `BITE_ERR_INTERNAL`.
- `coulomb_3c_hessian_lowrank` with a non-finite factor and rank >= 10 returns the NaN as with `Screening::off()`
  (it dropped it).
- Portable clang builds on AVX2 + FMA CPUs: `coulomb_3c_deriv_atoms_density` / `_coefficients` (and their C functions)
  now run the AVX2 copies of their kernels and give the bits of an `x86-64-v3` build (rounding-level change).
- **On your side:** nothing; DUSK passes its finite `integral_threshold`, and neither consumer relies on the exceptions.

---

## W52 q19 (robustness)

Stricter validation only; valid inputs give the same bits.

- `Basis` throws `std::invalid_argument` for an `Angular` or `Normalization` value that is not an enumerator (the C API
  rejected them already).
- `pair_blocks_size` throws `std::invalid_argument` when the two bases have different `Angular` (it returned a size
  that no 3c driver accepts).
- `bite_ao_values`, `bite_ao_values_subset`, `bite_ao_shell_radii` reject `nthreads` > 4096 as every other function
  with options does (they ignored it, being serial).
- Additions: `docs/robustness.md`, `tests/unit/test_robustness.cpp`, `tests/fuzz/fuzz_capi.cpp` (CMake option
  `BITE_BUILD_FUZZ`).
- **On your side:** nothing; DUSK and NoSpherA2 call none of these with the rejected values.

---

## Between 808ff6a and the entries above (December 2026, W51 and W52)

- **`contract_point_potential_gradient` (with and without a `PointPotentialPlan`) now honours
  `ExecOptions::screening`** (issue #42; it was ignored and every shell pair was evaluated at every point). With the
  default threshold (1e-14) results change within the per-term allowance documented in `bite/point_potential.hpp`
  (every dropped term `left[g][mu] right[g][nu] d(mu nu|w_g)` below the threshold): benzene / def2-SVP, 18000
  points, by up to 3.3e-12 at 1e-14 and 1.1e-9 at 1e-12, against a largest gradient component of 24. What to change
  on your side: nothing, unless you need the old bits: pass `Screening::off()` or threshold 0, which give the
  unscreened results (bit for bit within one version; against the code before W52 Q24 equal to rounding, at most
  7.8e-15 relative for hexane / def2-SVP, 512 points). DUSK (`src/cosx/cosx.cpp:477`) already passes its `integral_threshold` in these
  options, which is what issue #42 asked for.

- New (BITE #45): `pnucp_deriv_atoms` and `pnucp_gradient` in `bite/relativistic.hpp` (C: `bite_pnucp_deriv_atoms`,
  `bite_pnucp_gradient`), first derivatives of `pnucp` with the conventions of `nuclear_deriv_atoms` /
  `nuclear_gradient`. Additions only; the code of `pnucp` itself is unchanged. What to change on your side: nothing.

- **`BITE_ARCH` defaults to `portable` on every platform** (issue #52; was `x86-64-v3` on x86-64 except Apple).
  BITE is then compiled with the flags the build or the parent project sets, no longer with a hard `-march=x86-64-v3`
  that overrode a parent's ISA choice (NoSpherA2's SSE4.2 build got AVX2/FMA objects and died with SIGILL).
  `x86-64-v3` and `native` stay available. **What to change on your side:** a parent that relied on the old default
  now gets ITS OWN flags for BITE, which for most parents means SSE2 and a silent slowdown (measured 1.48x the time,
  geometric mean over 3c/4c cases, 1.16x to 1.83x, `docs/benchmarks.md`): DUSK (`add_subdirectory` without `BITE_ARCH`)
  must pass `-DBITE_ARCH=x86-64-v3` or build with `-mavx2 -mfma` (the latter measured 0.98x, i.e. no loss); NoSpherA2
  already forces `portable`; standalone builds, CI scripts and benchmarks that rely on the default pass
  `-DBITE_ARCH=x86-64-v3` (verify and `ab.sh` already do). Results can differ in the last digits between the settings.
  Since the AVX2 dispatch (issue #52 follow-up i52b, `BITE_AVX2_DISPATCH`, default `ON`) a portable build with clang
  on x86-64 runs the hot integral kernels as AVX2 + FMA copies where the CPU has them: measured 0.992 of the
  `x86-64-v3` time on the issue #52 cases (0.67 of a portable build without the copies; build_jk 0.99, derivative
  suite 1.00), with the bits of an `x86-64-v3` build. The advice above still holds for GCC and MSVC builds, which get no copies,
  and the environment variable `BITE_ISA=baseline` or `sse2` (new; an unknown value warns and selects them too)
  selects the SSE2 kernels.
- **New option `BITE_AVX2` (not breaking, W52 q11).** Default `OFF`: the portable default of issue #52 is unchanged. `-DBITE_AVX2=ON` builds for AVX2 + FMA, the same code as `-DBITE_ARCH=x86-64-v3` (which keeps working): `BITE_ARCH` unset or `portable` becomes `x86-64-v3`, `x86-64-v3` / `v4` / `native` are kept, `x86-64` / `x86-64-v2` is a configure error. Only with `ON`, configure checks the compiler flags and the build machine (warning when the machine lacks AVX2 + FMA, error with `BITE_AVX2_STRICT=ON`, skipped when cross-compiling). Default portable; pass `-DBITE_AVX2=ON` for AVX2 speed (recommended for DUSK builds on modern x86); with clang the portable build already selects AVX2 kernels at run time. Nothing changes for installed packages (`biteConfig.cmake` carries no ISA flags, as before).
- **Load-time CPU check.** A library compiled for any ISA extension of `src/core/cpu_isa_table.txt` (SSE3 ... SSE4.2,
  POPCNT, AVX, AVX2, FMA, BMI, F16C, LZCNT, MOVBE, AVX-512 and its sub-extensions, GFNI, VAES, VPCLMULQDQ, ADX, SHA, ...;
  from `BITE_ARCH=x86-64-v2`/`v3`/`v4`/`native` or a parent's `-mavx2`, `-march=...`, `/arch:AVX2`) verifies CPU and OS support when it
  is loaded, before `main`, and on a mismatch prints one line to stderr (missing features, "rebuild with
  `-DBITE_ARCH=portable`") and `abort()`s, instead of dying with SIGILL somewhere later. There is no exception and no
  status code. Every public-header entry point (`Basis`, `Engine`, `parse_gaussian94`, the C API, ...) pulls the guard
  into a static link; internal-namespace functions (`bite::math::boys` ...) do not, so a program that links only
  those without any public entry point is not checked (a shared library is always checked at load). Additions: `bite::cpu_supported()`, C `bite_cpu_supported()`.
  Follow-up (W52 q3): the mask is read from every ISA macro of the compiler through a table, so a `-march=icelake-server` /
  `znver4` / `native` build now also checks AVX512VNNI/VBMI/..., GFNI, VAES, VPCLMULQDQ, SHA, ADX, ... (before: 13 bits),
  and `x86-64-v2` builds check SSE4.2 + POPCNT. `BITE_ARCH` accepts `x86-64-v2` and `x86-64-v4` as well.
  The test hook `BITE_CPU_GUARD_TEST_HIDE` is no longer part of libbite in any configuration.

- `Engine` and `DerivEngine` reject a hand-built `ShellView` (one not taken from a `Basis`) whose exponent is zero,
  negative, NaN or infinite, or whose centre has a non-finite coordinate, when it is a cached shell: `a` and `b` of
  `coulomb(a,b,c)`, `coulomb(a,b,c,d)` and `overlap_3c` (both engines) and `a` of `Engine::coulomb(a,b)`, except `a` and
  `b` of `Engine::coulomb(a,b,c)` when `a`, `b` and `c` are all segmented s shells (`l = 0`, `ncontr = 1`) and omega = 0
  (a direct path without the cache). They throw
  `std::invalid_argument` naming the engine, the shell argument and the value, before any kernel runs (checked on a
  cache miss, also after an in-place edit of the caller's buffer). **Input that was accepted before is now rejected**
  in these positions; before, it was computed (inf / NaN blocks, or with omega < 0 a crash). In every other position
  (the one-electron classes, `DerivEngine::coulomb(a,b)`, `b` of `Engine::coulomb(a,b)`, `c` / `d`, the segmented
  s case above) such a view is still not detected: it now gives NaN / inf (or meaningless finite) blocks where with
  omega < 0 a zero, NaN or infinite exponent or a NaN centre used to crash the process (SIGSEGV in the erfc Boys
  function, now NaN-safe), and where a negative exponent could crash at any omega (a negative Boys argument indexed
  the Boys table out of range; the Boys function now returns NaN for a negative argument). The
  same fix makes a NaN point of `point_potential` / `point_potential_hessian` / `contract_point_potential` with omega
  < 0 give NaN rows, as with omega >= 0, instead of crashing. Views from a `Basis`, the C API (its shells always come
  from a `bite_basis`) and the drivers that take a `Basis` are not affected; results for accepted input are
  bit-identical. What to change on your side: nothing, unless you pass such hand-built views to the engines.
- C ABI status codes: a `std::length_error` (a count or size that cannot be represented, e.g. `npair`, `ncharge`
  or `natoms_list` near 2^62, or a dimension beyond the 32-bit BLAS range) and `std::bad_array_new_length` now give
  `BITE_ERR_INVALID_ARGUMENT` with a message starting `size too large:`; before, `std::length_error` gave
  `BITE_ERR_INTERNAL` and `std::bad_array_new_length` `BITE_ERR_OUT_OF_MEMORY`. A real allocation failure is still
  `BITE_ERR_OUT_OF_MEMORY`. What to change on your side: nothing, unless you test for `BITE_ERR_INTERNAL` on such
  inputs. C++: `ri_jk_gradient` throws `std::length_error` before any work when nbf x naux, nbf^2 or (terms with
  ck != 0) x nbf exceeds INT_MAX (before, a product above 2^32 could wrap to a wrong positive BLAS dimension), and
  the point-potential value paths check a shell pair's primitive pairs x Hermite functions like the gradient
  paths do; results for accepted inputs are bit-identical.
- Thread counts are bounded: `ExecOptions::nthreads` (C: `bite_exec_options::nthreads`), the `nthreads` argument of
  the `fourier.hpp` functions and `DensityFitter`'s `metric_threads` must be `<= bite::max_nthreads = 4096`, else
  `std::invalid_argument` (C API: `BITE_ERR_INVALID_ARGUMENT`), in every build (also `BITE_OPENMP=OFF`). Before,
  4096 started 4096 OS threads and 100000 made libomp abort the process ("OMP: Error #34"). `<= 0` still means the
  OpenMP default; results for accepted values are unchanged (bit-identical for every thread count).
  Also (no interface change): an allocation failure in a driver that uses the pair / one-centre tables (`build_jk`,
  `coulomb_2c/3c/4c`, the J-engine, the contracted 3c drivers, their derivatives, `point_potential`) now
  reaches the caller as `std::bad_alloc` (C API: `BITE_ERR_OUT_OF_MEMORY`); it used to call `std::terminate`
  when it hit the arena pool's bookkeeping during unwinding.
  What to change on your side: pass at most 4096 threads. DUSK and NoSpherA2 forward the user's thread setting
  (DUSK `threads >= 0`, NoSpherA2 `max(0, threads)`) and set no larger value themselves.

- Invalid inputs that gave silent wrong results now throw `std::invalid_argument` (C API: `BITE_ERR_INVALID_ARGUMENT`)
  at the entry point; valid inputs give bit-identical results.
  - `omega` (ExecOptions and the per-call `omega` of `Engine` / `DerivEngine` / the C engines) must be finite with
    `|omega| <= bite::max_abs_omega = 1e100` in every Coulomb-class call. NaN, infinite or larger values returned
    all-zero integrals. Drivers that do not use omega (one-electron, overlap_3c, ecp, the contraction call of
    `StoredJK`) still ignore it.
  - A NaN `Screening::threshold` with screening enabled is rejected by every driver that screens (it used to mean
    "off"). `+inf`, `0` and negative thresholds still mean "off"; the C API keeps rejecting every non-finite
    threshold outside `BITE_SCREEN_OFF`.
  - `Basis` rejects exponents above `bite::max_exponent(l) = 10^(15 - l)` (1e15 for s, 1e5 for l = 10). From
    100 x above it the four-centre Coulomb kernels and their derivatives returned NaN / inf for some shell
    combinations (a p shell at 1e16 with an l = 10 shell at 1e7; a lone l = 10 shell from 1e8; the audit case, s
    and d at 1e56); every pair of shells at 10 x the limit is still finite. Real basis sets are far below (DUSK / NoSpherA2
    libraries: s 6.6e7, p-f 9.9e6, g 2.1e4, h 1.0e3, i 200).
  What to change on your side: nothing for physical input; pass `Screening::off()` instead of a NaN threshold.
  Neither DUSK nor NoSpherA2 can pass a rejected value (omega from the functional, thresholds checked `> 0` by
  DUSK, basis exponents from the libraries above).

- The internal comparison paths `bite::drv::b_tensor_packed_v0` and `bite::drv::b_tensor_packed_v1` (not in a
  public header; declared only by the benchmark and one test) are deleted, with their benchmark sides and test.
  Backlog row 16 is settled: on AKL007 the benzene case shows no difference against `_v0` at 1 to 24 threads.
  Use `DensityFitter::b_tensor_packed`; neither DUSK nor NoSpherA2 calls them. `apply_inverse_root` now uses
  128-row blocks when naux > 2048, so B tensors of such fits change in the last bits (largest relative
  deviation 9.5e-14 of max|B|).
- The C++ shell-block methods `Engine::overlap(a, b, c)` and `DerivEngine::overlap(a, b, c)` are now
  named `overlap_3c(a, b, c)`, matching the tensor driver and C API. Rename three-argument engine calls.
  The two-argument methods keep their names. Both engines mark their returned integral spans
  `[[nodiscard]]`. Use the span or cast the call to `void` if warming a cache intentionally.
- The C API rejects a NaN or infinite threshold in rigorous or estimated screening mode. Use
  `BITE_SCREEN_OFF` to disable screening, or pass a finite cutoff. A zero-initialised options struct
  selects `BITE_SCREEN_OFF`.
- On large MKL Cholesky problems the Q-range `b_tensor_pairs` overload uses tiled multiplication.
  The result may differ from earlier builds in the last bits. Slices still match an explicit
  `[0, naux)` call bit for bit. Callers need no source changes.
- The tuning work of 2026-11-29 did not change results beyond rounding (B tensor,
  `pnucp`, `point_potential`, `coulomb_4c_gradient`, `StoredJK::contract`, `ao_values`; largest difference
  from the previous code 1.1e-13 at max|B| 1.87 in the B tensor, 1e-14 or less elsewhere).
  What to change on your side: nothing.
- REMOVED: `DensityFitter::half_transform_pairs` (added in 808ff6a). On a cluster node it was about 6 times
  slower than `b_tensor_pairs` followed by one `dgemm` in the consumer (DUSK, sucrose, 23 threads: 105.2 s
  against 16.6 s per run), and nobody used it.
  What to change on your side: call `b_tensor_pairs(orb, pairs, out)` for a batch of shell pairs and do the
  half transform yourself with one `dgemm` per batch (what DUSK does).

Additions:
- `bite::max_abs_omega` (`bite/drivers.hpp`) and `bite::max_exponent(l)` (`bite/basis.hpp`) state the accepted
  ranges of omega and of basis exponents.
- `AOShellPairBounds` supplies grid-block bounds for Cartesian or spherical shell pairs.
  `ao_shells_in_block` selects shells from precomputed radii for the subset form of `ao_values`.
- `mo_eri` computes four-centre integrals in an MO basis directly from four sets of AO coefficients.
- `fourier_overlap`, `contract_fourier_overlap` and `contract_fourier_overlap_adjoint` expose the
  Fourier overlap and its density contractions through `bite/fourier.hpp`.
- `point_potential_hessian` and `contract_point_potential_hessian` return six field-gradient components
  in the C++ and C APIs.
- `contract_point_potential_gradient` provides the AO-centre and grid-point contributions to a
  grid-weighted point-potential contraction for COSX.
- The C ABI also exposes AO grid values and radii, `pnucp`, point potentials, ECPs and their gradients,
  four-centre gradients, fitting B tensors and StoredJK.
- `StoredJK::open_streaming` and `StoredJK::create_streaming` (C: `bite_stored_jk_open_streaming`,
  `bite_stored_jk_create_streaming`) keep the stored values in the file and read them back on every
  `contract`, with at most `buffer_bytes` of them in memory; results are bit-identical to the in-memory form.
  `min_stream_buffer_bytes`, `streaming()` and `peak_buffer_bytes()` go with them. Existing calls and the file
  format are unchanged.
- `DensityFitter(aux, opts, metric_threads)` and `bite_fitter_create_with_metric_threads` control metric
  threads separately from integral threads. The existing constructor and C creation function remain available.
- CMake accepts `BITE_BLAS=OPENBLAS` and `BITE_BLAS=ACCELERATE` for density fitting.
- `ao_shell_radii(basis, threshold, deriv = 0)`: with `deriv` 1 or 2 the radius bounds the value and every
  derivative up to that order below the threshold (rigorous, conservative). The default is the old result,
  bit for bit. On your side (DUSK XC): pass the derivative order you evaluate (1 for GGA, 2 for meta-GGA or a
  Laplacian) and use the physical threshold instead of one tightened by hand; the shell lists get somewhat
  longer than with `deriv = 0` at the same threshold.
- C ABI (additive, no existing signature or result changed): `bite_coulomb_3c_deriv_bounds` (the factors of
  `coulomb_3c_deriv_bounds`, bit-identical) and the opaque `bite_point_potential_plan` handle
  (`PointPotentialPlan`: `_create`, `_destroy`, `_nbf`, `_memory_bytes`, `_evaluate`, `_contract`; bit-identical
  to the C++ plan and to `bite_point_potential` / `bite_contract_point_potential`). The plan has no memory cap and
  no gradient data in C.
- Workspace cap extended to the per-atom derivative drivers, the general Hessians and `multipole_hessian` (W52 Q22,
  addition; docs/guide.md section 11.2). `Workload` gained `NuclearDerivAtoms`, `CoulombDerivAtoms`,
  `CoulombDerivAtomsMo`, `Coulomb4cDerivJK`, `HessianGeneral`, `MultipoleHessian` (10..15; 9 stays the C-only Q-slice
  value), `WorkspaceArgs` the members `natoms` and `order` (last: source-compatible, recompile), and the C ABI
  `bite_workspace_bytes_atoms` / `bite_workload_atoms` (new). `workspace_bytes` counts a fixed per-call part once
  (the Hessian chunk accumulators, the multipole slots, one batch unit). With `workspace_bytes_max` = 0 nothing
  changes (bytes and speed); with a cap the listed drivers run on fewer threads or throw `workspace_limit_error`.
- Per-thread scratch: an estimate and a cap (issue #44; docs/guide.md, section 11.2). `ExecOptions::workspace_bytes_max`
  (C: `bite_set_workspace_bytes_max` / `bite_get_workspace_bytes_max`) caps the scratch every thread of a call holds,
  summed over the team; 0, the default, is no cap and changes nothing. With a cap the covered drivers (`build_jk`,
  `coulomb_3c_packed` / `_pairs`, `DensityFitter::b_tensor_*`, `contract_3c_*` with the Coulomb metric,
  `coulomb_4c_hessian`, `point_potential`, `contract_point_potential` (+ `_gradient`), `mo_eri`, `mo_eri_half`) run
  on fewer threads (bit-identical results) and throw `bite::workspace_limit_error` (a `std::bad_alloc`; C:
  `BITE_ERR_OUT_OF_MEMORY` with the message) if one thread does not fit. `bite::workspace_bytes(Workload, orb, opt,
  args)` (C: `bite_workspace_bytes`, `bite_workload`; `WorkspaceArgs::q_slice` / `BITE_WORKLOAD_B_TENSOR_Q_SLICE` for
  the Q-slice `b_tensor_pairs`) estimates that scratch before a call; `bite::retained_bytes()`
  (C: `bite_retained_bytes`) gives what is held between calls; `Engine::workspace_bytes()` /
  `workspace_peak_bytes()` and the `DerivEngine` ones (C: `bite_engine_workspace_bytes`,
  `bite_deriv_engine_workspace_bytes`) what an engine holds.
  **C++: source-compatible, not binary-compatible.** `ExecOptions` gained a member (the last), so its size and
  layout changed (as in 9874f79): recompile everything that includes `bite/drivers.hpp` against the new headers and
  do not mix object files built against the old and the new header; code that fills `ExecOptions` by member name
  or by designated initialisers needs no change. `WorkspaceArgs` is new.
  **C: binary-compatible.** `bite_exec_options` and `bite_fit_options` (which embeds it) keep their layout and size
  (40 and 64 bytes; static_asserts in src/capi/capi.cpp guard it), so old binaries and bindings that declare the
  structs (examples/python_ctypes) work unchanged. The cap is set instead with `bite_set_workspace_bytes_max(bytes)`,
  which applies to the later C calls of the calling thread (thread-local, like `bite_last_error`; 0 = none, the
  default; a `bite_fitter` takes it at creation). A setter was chosen over a size-prefixed `bite_exec_options_ex`
  with `_ex` twins of every entry point because it adds two functions instead of doubling the driver surface, and
  a memory cap is a per-process / per-thread policy rather than a per-call parameter. The `bite_workload` enum is
  new; only additions to the ABI.

---

## 808ff6a (pushed 2026-11-29; changes since 5914ed0)

- **`ecp` and `ecp_gradient` now honour `ExecOptions::screening`** (it was ignored). With the default threshold
  (1e-14) every matrix element changes by less than the threshold and every gradient component by less than
  (number of shell pairs) x threshold. What to change on your side: nothing, unless you relied on unscreened
  values: pass `Screening::off()` for those.
- No other existing function changed its interface or its results beyond rounding. `StoredJK` files written
  before are still read.

Additions:
- `DensityFitter::b_tensor_pairs(orb, pairs, q0, q1, out)`: the columns `[q0, q1)` of the B tensor over a
  shell-pair list. Saves output memory only: every slice pays the integrals again.
- `DensityFitter::half_transform_pairs(orb, pairs, nvec, C, Z)`: `Z[mu][i][Q] += sum_nu C[nu][i] B[mu nu][Q]`
  for both triangles of the listed pairs, without storing B. `Z` is accumulated into: zero it first.

Atom labels use a signed type for the absent-atom sentinel. `ShellPair` uses compact, bounded indexes
for pair lists. `fit_density(orb, aux, D, opt)` follows the basis order used by the other fitting drivers
and by the C API.

---

## eb8e903 (2026-11-26) – no interface change, results in the last bits

- `DensityFitter`: the inverse root `X` (and therefore `b_tensor_packed`, `b_tensor_pairs`,
  `apply_inverse_root`, `inverse_root`) comes from LAPACK `dtrtri`. `X` and `B` can differ from earlier
  builds in the last bits; `B B^T` is unaffected.
  **On your side:** nothing, unless you compare `B` element by element with stored values (compare `B B^T`
  or J/K instead).
- `build_jk` with `ExecOptions::nonsymmetric_k = true` and densities that are all exactly symmetric now
  takes the default path. Results are then bit-identical to the flag being off (before: equal only to
  rounding). **On your side:** nothing.

## eeed330 (2026-11-26) – the library is renamed from gtoint to BITE

Everything that carried the placeholder name changed. Mechanical on the consumer side: replace `gtoint` by
`bite` and `GTOINT` by `BITE`.

| Was | Is |
|---|---|
| `#include <gtoint/...>` | `#include <bite/...>` |
| `gtoint/gtoint.hpp` (umbrella), `gtoint/gtoint.h` (C) | `bite/bite.hpp`, `bite/bite.h` |
| namespace `gtoint` (also `gtoint::la`, `gtoint::math`, ...) | namespace `bite` |
| C functions and types `gtoint_*` | `bite_*` |
| macros and enum constants `GTOINT_*` (`GTOINT_API`, `GTOINT_SCREEN_OFF`, ...) | `BITE_*` |
| `find_package(gtoint)`, target `gtoint::gtoint` | `find_package(bite)`, target `bite::bite` |
| CMake options `GTOINT_OPENMP`, `GTOINT_BLAS`, `GTOINT_ARCH`, `GTOINT_BUILD_SHARED`, `GTOINT_BUILD_TESTS`, `GTOINT_BUILD_BENCH`, `GTOINT_WITH_LIBCINT_REF`, `GTOINT_ENV_PREFIX` | the same with the prefix `BITE_` |
| library `gtoint.lib` / `gtoint.dll` / `libgtoint.*` | `bite.lib` / `bite.dll` / `libbite.*` |
| executables `gtoint_bench`, `gtoint_tests_*`, `gtoint_stress` | `bite_bench`, `bite_tests_*`, `bite_stress` |
| `examples/python_ctypes/gtoint_water.py` | `bite_water.py` |

**On your side:**
- Search and replace as above, including your CMake configure arguments. An old option name such as
  `-DGTOINT_BUILD_TESTS=OFF` is silently ignored by CMake: check the configure output.
- Use a fresh build directory; an old one keeps `GTOINT_*` cache entries and generated headers under the
  old name.
- `StoredJK` files written before this commit are rejected by `StoredJK::load` (the file magic changed);
  let them be rebuilt.

## 9ae8fb1 (2026-11-26) – ECP: negligible integrals are exact zeros

- `ecp` and `ecp_gradient` no longer throw "radial quadrature did not converge" for ordinary geometries.
  Contributions whose rigorous bound is below 1e-17 in the final matrix element are returned as exact zeros;
  the convergence criterion has an absolute part (1e-15 per primitive pair and radial function).
  **On your side:** remove any workaround for that exception. Matrix elements can differ from fede1d9 by up
  to about 1e-15 absolute.

## 27d1df5 (2026-11-26)

Additions only: `bite/stored_jk.hpp` (`StoredJK`: `bytes_needed`, `create`, `contract`, `save`, `load`).

## fede1d9 (2026-11-26) – `parse_gaussian94` skips ECP sections

- `parse_gaussian94` / `load_gaussian94` used to throw on a file that contains an ECP section; they now skip
  it. **On your side:** if you caught that exception to detect ECP files, use `parse_gaussian94_ecp`
  instead.
- Additions: `bite/ecp.hpp` (`EcpTerm`, `EcpPotential`, `EcpCenter`, `ecp`, `ecp_gradient`);
  `parse_gaussian94_ecp`, `load_gaussian94_ecp`, `make_ecp`, `EcpSet` in `bite/basis_io.hpp`.

## 3cfeb0f (2026-11-26)

Additions only: `bite/point_potential.hpp` (`point_potential`, `contract_point_potential`),
`coulomb_4c_gradient` in `bite/derivatives.hpp`, `bite/relativistic.hpp` (`pnucp`).

## 9874f79 (2026-11-26) – `ExecOptions` has a new member

- `ExecOptions` gained `bool nonsymmetric_k = false` as its last member, so the struct has a different size
  and layout. **On your side:** recompile everything that includes `bite/drivers.hpp` against the new
  headers; do not mix object files built against the old and the new header. Code that fills `ExecOptions`
  by member name or by designated initialisers is unaffected. The C struct `bite_exec_options` did not
  change (the C ABI has no such flag).
- Additions: `DensityFitter::inverse_root`, `apply_inverse_root`, `b_tensor_packed`, `b_tensor_pairs`.

## c1e33ca (2026-11-26)

Additions only: `bite/grid.hpp` (`ao_values`, `ao_nbf`, `ao_shell_radii`, `ao_ncomp`).

## Before c1e33ca (tag `speed-4` and the commits up to f6c8b29)

The state described in `docs/history/report-2026-11-26.md` and `docs/guide.md`; no consumer outside the test suite existed.
