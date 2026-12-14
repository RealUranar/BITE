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

## Not yet released (after 808ff6a)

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

The state described in `REPORT.md` and `docs/guide.md`; no consumer outside the test suite existed.
