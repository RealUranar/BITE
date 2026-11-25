# libcint accuracy notes (independent check, 2026-11-25)

Scope: claims from gtoint's tests that libcint 6.1.3 (fork `D:\NoSpherA2_work\libcint`, PYPZPX=ON,
WITH_RANGE_COULOMB=ON) is inaccurate for `int3c1e_cart` (claim 1) and for `int1e_ovlp/kin_cart` (claim 2).
4-centre ERIs were not checked.

## Method (nothing from gtoint or its adapter is involved in the libcint side)
* `driver.c`: stand-alone C program, atm/bas/env set by hand (as `examples/c_call_spheric.c`), single-primitive
  shells, coefficient 1.0, `dims=NULL, opt=NULL, cache=NULL`, run with env[0]=0 (default cutoff 60) and
  env[PTR_EXPCUTOFF]=100. Linked to the NoSpherA2 build's `cint.lib` (clang-cl, /MD, lld). Re-linked against
  gtoint's own `cint_ref` lib: all outputs bit-identical, so the two builds are the same code.
* `ref.py`: exact reference. 3-centre cartesian overlap factorises into 1-D integrals; each is
  e^-K * poly expanded exactly about the weighted centre W (Fractions) * Gaussian moments, with 60-digit Decimal for
  e^-K and sqrt(pi/s). Inputs are doubles converted exactly to Fractions (ladder uses dyadic values). Kinetic via exact
  d2/dx2 of the ket. libcint conventions found: cartesian shells carry fac_sp (s: sqrt(1/4pi), p: sqrt(3/4pi)),
  component order xx,xy,xz,yy,yz,zz, bra index fastest. Low L agrees to <= 2e-15, so the set-up is correct.
* Error = max|libcint - exact| / max|exact| over the block.
* `scan.py`: random stress scan in the style of gtoint's tests (exponents log-uniform 0.08..60, centres in
  [-2,2]^3, 25 or 250 triples per class). gtoint (`overlap_3c`, Cartesian/Raw, `gt.cpp`) run on the same inputs.

## Claim 1: 3-centre overlap wrong for L = la+lb+lc > 7
Ladder (4 geometries each: 3 random with exponents 0.5..3 and centres within +-1.5, one with exponents 1/16, 8, 1/2;
worst of the four; default and cutoff=100 give identical numbers):

| (la,lb,lc) | L | libcint | gtoint |   | (la,lb,lc) | L | libcint | gtoint |
|---|---|---|---|---|---|---|---|---|
| (2,2,2) | 6 | 2.3e-15 | 1.1e-15 | | (6,6,0) | 12 | 6.1e-13 | 1.6e-14 |
| (3,2,2) | 7 | 2.8e-14 | 6.8e-16 | | (4,4,4) | 12 | 1.3e-11 | 1.4e-15 |
| (3,3,2) | 8 | 1.4e-13 | 1.0e-15 | | (4,0,8) | 12 | 2.0e-10 | 3.0e-15 |
| (3,3,3) | 9 | 6.7e-13 | 1.3e-15 | | (6,1,7) | 14 | 2.0e-09 | 2.7e-15 |
| (4,4,2) | 10 | 1.5e-12 | 1.6e-15 | | (5,5,5) | 15 | 8.4e-11 | 7.1e-15 |
| (0,0,8) | 8 | 1.2e-12 | 8.5e-16 | | (6,6,6) | 18 | 5.9e-09 | 3.3e-15 |

Random scan (worst relative error, blocks with max|exact| > 1e-8; worst absolute error in brackets):
(4,4,4) 2.1e-9 [6e-10]; (5,5,5) 3.8e-9 [4e-11]; (6,6,2) 2.7e-8; (6,6,6) 5.9e-8 [1.8e-6];
(6,1,7) 5.1e-4 [6e-7, 250 samples: 5.3e-4]; (4,0,8) 5.2e-5; (0,0,12) 1.1e-5; (3,3,2) 4.5e-10.
gtoint on the same scan: <= 1e-13 relative everywhere except (7,7,0) 2.6e-10 [abs 3.6e-10] and (6,6,6) 7.9e-13
[abs 2.2e-9]; i.e. gtoint is not perfect either for the most extreme random shells (not investigated).

Verdict: PARTLY CONFIRMED, but the description is wrong.
* There is no cliff at L = 7. Error grows smoothly with L (about x10 per unit L at generic geometry) and with
  geometric/exponent spread (diffuse exponents ~0.1 at 2-4 bohr separation combined with a tight one). Non-negligible
  blocks lose 1e-12 (L=8..10) to 1e-9 (L=14..18) typically, up to 5e-4 for the worst (6,1,7) samples.
* "O(1) on whole blocks" is real but is a different effect: 58 of 58 blocks with relative error > 0.1 have
  eijk = (aiaj rij^2 + ai ak rik^2 + aj ak rjk^2)/aijk > 60 and ALL have max|exact| < 1e-25 (ladder-style classes
  too: (1,1,5), (4,4,0), (3,3,2) all show them; (6,1,7): up to 2e-11 in absolute block max, relative up to 23 for blocks
  below the 1e-8 floor). Primitive is dropped, libcint returns 0. Harmless for absolute accuracy, but a test
  comparing relative to the block max flags it.
* The adapter's `env[PTR_EXPCUTOFF]=100` has no effect on `int3c1e` (identical results with 0 and 100): see below.

## Cause (source, not patched)
1. Screening: `src/cint3c1e.c:164` (and :312) `if (eijk > EXPCUTOFF) continue;` uses the compile-time macro (60,
   `cint_config.h.in:27`), not `envs->expcutoff` (set from env in `g3c1e.c:~61`). Same in upstream v6.1.3
   (checked on GitHub). So the user-set cutoff is ignored for 3c1e.
2. Cancellation in the recurrence, `src/g3c1e.c:124-190` `CINTg3c1e_ovlp`: moments of (x-Rj)^n for n up to
   li+lj+lk are built with `g[j+1]=n/(2s) g[j-1] - (Rj-W) g[j]` (l.166), then shifted to the i and k centres by
   HRR with differences of centres (l.173, l.184). Intermediates scale like |R|^L while results can be much smaller,
   so digits are lost with L and distance; no exact expansion about W. Hypothesis from reading + error pattern, not
   proven by instrumentation.

## Claim 2: 1-electron integrals lose digits for la+lb > 8
`int1e_ovlp_cart`, `int1e_kin_cart`, one primitive pair, 3 geometries (worst; "asym" = |(a,b) - (b,a)^T|/max):

| (la,lb) | ovlp err | ovlp asym | kin err | kin asym |
|---|---|---|---|---|
| (4,4) | 1.3e-14 | 1.5e-14 | 1.6e-13 | 1.5e-13 |
| (5,5) | 1.7e-13 | 1.7e-13 | 3.8e-13 | 3.6e-13 |
| (6,6) | 6.7e-13 | 6.7e-13 | 7.0e-12 | 6.6e-12 |
| (8,8) | 4.6e-12 | 1.1e-11 | 5.8e-11 | 1.4e-10 |
| (4,8) | 2.2e-14 | 5.3e-14 | 5.3e-13 | 8.2e-12 |

Verdict: CONFIRMED in kind (digit loss growing with L, kinetic worse than overlap, asymmetry equal to the error).
Magnitudes here (<= 1.4e-10, moderate exponents 0.5..3) are smaller than the quoted 1e-8 / 1.8e-6, which presumably
need wider exponent spread or larger separations; not reproduced.

## Is the adapter to blame?
No. A hand-written driver with default env, NULL opt/cache/dims, correct shell order gives the same numbers as the
adapter would (cutoff 0 vs 100 identical; two independent library builds bit-identical; low L at 1e-15 proves the
conventions). The only usage-related finding is that PTR_EXPCUTOFF does not control int3c1e screening.

## Reproduce (scratch: `D:\Claude_Integration\build\libcint-check\`, copies in `tools\libcint_check\`)
`py -3.11 ref.py gen` -> cases.txt; `build.bat`; `driver.exe cases.txt out 0` and `... out 100`;
`py -3.11 ref.py compare out` (+ table.py, scratch only). Scan: `py -3.11 scan.py gen; driver.exe scan_cases.txt
out_scan 0; py -3.11 scan.py compare` (env SCAN_CLASSES/SCAN_N/SCAN_SEED/SCAN_DIR, scan_sum.py, scratch only).
gtoint side: `gt.cpp`/`build_gt.bat` (scratch only; links gtoint.lib, includes src/integrals/kernels.hpp).
