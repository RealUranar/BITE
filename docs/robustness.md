# Robustness: what bite promises for bad input

Companion of `docs/guide.md` section 10 (error handling) and `docs/pitfalls.md` (A2). It states which inputs are
**errors with a documented type or code** (the library never crashes, hangs or writes out of bounds for them), which
are **accepted and propagate** (NaN in, NaN out), and which are **undefined** (the library cannot see them). The
promises are tested by `tests/unit/test_robustness.cpp` (about 20 000 calls, run under ASan + UBSan by `san.sh`) and by
the libFuzzer harness `tests/fuzz/fuzz_capi.cpp` (`-DBITE_BUILD_FUZZ=ON`, section 6).

## 1. The promise

* A call with an input listed in section 2 returns the error given there and has no other effect: no output element is
  written, no handle is created (`*out = NULL`), the library stays usable. C: a `bite_status` and `bite_last_error()`
  (never empty after a failure); C++: the exception type of the table, the message names the offending argument or
  shell. No C++ exception crosses the C ABI; the process never aborts. One exception to "no output element is
  written": `workspace_limit_error` has two sources. A cap below one thread's estimate is refused before any work and
  writes nothing; a thread that ends a task above its share of the cap (the estimate was too low for this input: a
  bug, none known since W52 q38 fixed the budget ids of XREV2 F1) throws after that task, when the driver has already
  cleared its output and may have added partial results: the output is then unspecified.
* Validation happens **once per call, before any work**, and costs O(size of the input), never O(output). Valid finite
  inputs give the same bits as before (checked by `memcmp` on the drivers of the test suite).
* No input makes a call run longer than valid inputs of the same sizes: no loop count depends on a value the caller
  supplies other than the documented sizes (found by the fuzzing of section 6, none known). Contracted shells with very
  many primitives cost O(nprim^2) in the normalisation, as for any valid input.
* Every `*_destroy` accepts NULL. A call from any thread, also from inside a user's OpenMP region (nested or not), is
  supported: `ExecOptions::nthreads` is honoured within the nesting limits of the OpenMP runtime
  (`omp_set_max_active_levels`), results do not depend on it, and a bad input inside the region throws on that thread
  only. The error channel `bite_last_error()` is per thread.

## 2. Errors

| Input | C++ | C status |
|---|---|---|
| `l` outside 0..10 (derivatives: shells with `l` > 9, Hessians and `pnucp` derivatives: `l` > 8; `pnucp`: `l` > 9) | `std::invalid_argument` | `BITE_ERR_INVALID_ARGUMENT` |
| `nprim` <= 0, `ncontr` <= 0, products or sums that overflow `int`, wrong `nexponents` / `ncoefficients` | `std::invalid_argument` (`Basis`) | `INVALID_ARGUMENT` |
| exponent <= 0, -0, NaN, inf, or above `max_exponent(l)` | `std::invalid_argument` | `INVALID_ARGUMENT` |
| NaN or inf coefficient or **shell centre** | `std::invalid_argument` | `INVALID_ARGUMENT` |
| contraction with zero norm (`Normalization::Unit`) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| `Angular` or `Normalization` value that is not an enumerator | `std::invalid_argument` | `INVALID_ARGUMENT` |
| empty basis (`nshell` = 0, NULL arrays allowed), zero atoms, zero charges, zero points, zero densities | accepted: empty result | `BITE_OK` |
| bases of different `Angular` in one call (including `pair_blocks_size`) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| array length different from the one the call needs (input), `nD`, `nc`, `ngamma` ... | `std::invalid_argument` | `INVALID_ARGUMENT` |
| non-square or wrongly strided density (length is not `ndens * nbf^2`) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| output capacity too small (nothing written; `out = NULL`, `nout = 0` is a size query) | `std::invalid_argument` | `BITE_ERR_BUFFER_TOO_SMALL` |
| NULL pointer where an array or handle is needed (length > 0) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| negative counts (`npts`, `ncharge`, `natom`, `ndens`, `npair`, `nshell` ...) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| shell, atom, pair or charge index out of range (`shell_atom[i]` >= `natom` or < 0, pair `j` > `i`, ...) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| `order` outside 0..4, `deriv` outside 0..4 (grid), unknown workload, metric, solver or screening value | `std::invalid_argument` | `INVALID_ARGUMENT` |
| `omega` NaN, inf or `|omega|` > 1e100 in a Coulomb-class call | `std::invalid_argument` | `INVALID_ARGUMENT` |
| screening threshold NaN while screening is on (C: also +-inf, "finite absolute threshold"); `buffer_bytes` < 0; `nthreads` > 4096 (every function with options, also the serial grid drivers) | `std::invalid_argument` | `INVALID_ARGUMENT` |
| `buffer_bytes` 0 or 1, threshold <= 0 (C++: also +inf) | accepted (at least one chunk is always allowed; screening off) | `BITE_OK` |
| a size that cannot be represented (`nbf` > 65535 for the 4c tensor, `nmo` huge, products beyond 32-bit BLAS) | `std::length_error` | `INVALID_ARGUMENT` ("size too large") |
| a memory budget that is exceeded (`workspace_bytes_max`) | `bite::workspace_limit_error` (`std::bad_alloc`) | `BITE_ERR_OUT_OF_MEMORY` |
| missing or unreadable file, malformed basis / ECP / StoredJK file, element missing, bad atomic number | `std::runtime_error` (`StoredJK::load` ...: empty `optional` and a reason) | `BITE_ERR_IO` |
| auxiliary basis with duplicate shells (singular metric) | solver `Auto` / `Eigen`: pseudo-inverse, `FitInfo::method`; `Cholesky`: `std::runtime_error` | `OK` / `BITE_ERR_INTERNAL` |
| callback of `bite_coulomb_3c_hessian_general_cb` returning non-zero | `std::runtime_error` | `BITE_ERR_INTERNAL`, result unchanged |

## 3. Accepted, and what comes out

* **NaN or inf in value arrays** (densities, coefficients, charges and their positions, grid points, multipole origin):
  accepted, they propagate into the result (NaN or inf), no error, no crash. This is deliberate: the library does not
  scan the arrays (that would cost a pass over them in every call). A grid point on a nucleus is finite.
  `ri_jk_gradient` with a NaN or inf in a density of a term with `ck != 0`: the exchange factorisation of that density
  does not exist, so the whole gradient is NaN (no error, the same in every build; it threw a backend-dependent
  exception before W52 q29).
* **NaN or inf in the columns, weights or B tensor of `RiExchange`**: the call runs unscreened and the value propagates
  into the `K` of its density, no error. In `exchange_response` a value in `Y[p]` reaches the result of `p` only.
* **NaN or inf in a basis** (centres, coefficients, exponents) is an error at construction, so that no integral class
  sees it (section 2). A hand-built `ShellView` given to an `Engine` is checked as described in `engine.hpp`.
* **Duplicate shells** in an orbital basis: accepted, the overlap is singular, the integrals are correct. In an
  auxiliary basis the metric is singular: see the table, use `Solver::Auto`.
* **Many contracted functions in one shell, `ndens` = 0, `nmo` = 0**: valid, empty or small results.

## 4. Undefined (the library cannot detect it)

1. **A destroyed handle used again** (C: any handle after `*_destroy`; C++: a moved-from object other than
   `PointPotentialPlan` and `PointPotentialGrid`, which report it with `std::invalid_argument`). Double destroy is a double free.
2. **Arrays shorter than the call declares.** Every C array has an explicit or implied length; the library trusts that
   the memory is there (NULL and wrong *declared* lengths are errors, section 2). Entity arrays (`shell_atom[nshell]`,
   `charge[ncharge]`, `xyz[3 ncharge]`, `pairs[2 npair]`, `atoms[natoms_list]`) must have the number of entries their
   count says. The raw-pointer C++ overloads (`double* out`, `const double* D`) cannot know any length and trust the
   caller; the `std::span` / `std::vector` overloads check lengths.
3. **`Basis::shell(i)`, `Basis::offset(i)` with `i >= nshell()`**: unchecked in the kernels' hot path (assert only in
   debug builds). The C accessors (`bite_basis_shell_*`) check the index and return `INVALID_ARGUMENT`.
4. **Lifetime in C++.** `RiExchange` (C `bite_ri_exchange`) keeps a pointer to the caller's B tensor, which must stay
   alive and unchanged; it needs neither the basis nor the fitter after its construction. `PointPotentialPlan`, `DensityFitter` and `StoredJK` keep their own copy of the basis: they are
   usable after the `Basis` they were built from is destroyed (tested). In C the same holds for `bite_point_potential_plan`,
   `bite_fitter` and `bite_stored_jk` (tested under ASan). `PointPotentialGrid` (C `bite_point_potential_grid`) shares
   its plan's state: it stays usable after the plan is destroyed or moved (tested, also under ASan). A `ShellView`, the span returned by `Engine`, and an
   `Engine` that is fed views of a destroyed basis are undefined: the view points into its `Basis`. The C engine functions
   take the basis on every call and are safe; the caches of the engines never return the blocks of an earlier basis that
   happened to live at the same address (tested with 400 recycled bases).
5. **One `Engine` / `DerivEngine` from two threads at once.** One per thread; a `Basis` and every other handle may be
   shared.
6. **Callbacks** (`bite_hessian_block_fn`, `bite_hessian_bound_fn`, `MoEri` sinks) that throw, `longjmp` or call back into
   the handles of the same call. A throwing sink of `mo_eri_half` is reported (the exception is rethrown after the
   parallel region); a C callback must not throw.
7. **Changing a `Basis`'s `Shell` input** through `input_shells()` (it is a read-only span; casting it away is undefined).
8. `bite_set_workspace_bytes_max` and `bite_last_error` are per thread. A message read on another thread, or after the
   next bite call, is not the message of the failure.

## 5. What a bad input costs

Nothing measurable: each check is a comparison per scalar argument and, for index arrays, one pass over the list
(`shell_atom`, `atoms`, pairs: O(nshell), O(natoms_list), O(npair)). Value arrays are never scanned. The new checks of
this work (`Angular` / `Normalization` enumerators in the `Basis` constructor, same angular type in `pair_blocks_size`,
`nthreads` in the three grid drivers) run once per call or once per construction.

## 6. Tests and fuzzing

* `tests/unit/test_robustness.cpp`: one row per C function with its arrays, counts, handles and scalars. The harness
  finds every valid output size by bisection and then allocates outputs with exactly that capacity, so an out-of-bounds
  write is an ASan error. Mutations per row: each array one element short / long / doubled / empty / NULL / non-finite,
  a length that lies (-1, INT64_MIN, INT64_MAX, 2^40), outputs one element short / NULL / capacity -1, NULL, empty and
  wrong-angular handles, shell, atom, pair and shell-list entries out of range, negative and huge counts, `order`,
  `deriv`, `omega`, `nthreads`, `screening`, `threshold`, `buffer_bytes`. Beside the table: `bite_basis_create` (60 rows),
  the C++ exception types, empty bases, duplicate auxiliary shells, nested OpenMP regions and concurrent threads,
  400 random mutations of StoredJK files and 1500 of basis / ECP text files, handle lifetimes and recycled addresses,
  bases with `l` = 8, 9, 10 through every driver.
* `tests/fuzz/fuzz_capi.cpp` (libFuzzer; `-DBITE_BUILD_FUZZ=ON`, flags in `CMakeLists.txt`): fuzzed basis arrays,
  options, entity lists, StoredJK bytes, basis and ECP text, engine indices. Every array is allocated to the length
  the call declares.
