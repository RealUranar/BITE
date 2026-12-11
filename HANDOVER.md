# BITE – handover for the next agent

## 0. Resume here (written 2026-11-28 12:40 by the second coordinating session; newer than everything below)

**START HERE (written 2026-11-30 11:25 by the sixth coordinating session). This block is the newest text in
the file; the block of 08:25 below it is DONE (its steps 1–7) and kept as the log.**

*Newest, 2026-12-01: PR 32 (branch `codex/open-issues`, 22 commits by another agent, works on issues #2–#31)
reviewed and updated* (Lukas: "verify the changes, see that they fit into our framework, update the branch and
comment under the open PR"). The branch as received passed `tools\verify3.ps1` (80/81/80, 0 warning lines) except
the excerpt check (`implementation.md` section 13 line numbers). The review commit on top adds: a check for
`ao_shell_radii` threshold <= 0 or NaN (searched outward forever, now reachable through the C ABI), the shell-index
check in `fourier_overlap`, the memory guard for `mo_eri`'s per-thread scratch, an independent k != 0 reference
for `fourier_overlap` (grid quadrature of `ao_values`), the build-time lapacke path in the installed config, and
stale docs (OpenBLAS/Accelerate now used by `linalg.cpp`, `BITE_ERR_IO`, Fortran example, Hessian trace, no
intervals in the new benchmark section). With it, Windows `verify3` 80/81/80, 0 warning lines, excerpts clean;
the new Fourier reference agrees to 3.8e-14 (Cartesian and spherical). Checked and dropped: the claim that Accelerate's `BLASSetThreading` is
process-wide (Apple's `thread_api.h` on AKL_MAC says per thread). Then (Lukas: "Yes, run both") Linux and Mac: the Linux
clang tree failed `install.consumer` because the PR's Fortran example picked the system gfortran 11 next to conda
clang++ 22 (old libstdc++ linked); the Fortran example is now built only when the C++ compiler is GCC or Intel.
Results at 54dcc2c (+ the cached-compiler fix of the next commit for `install.consumer`): AKL007 head node
clang 22 + MKL 80/80 and GCC 11.5 80/80 (Fortran example runs in the GCC tree), run directory
`2026-12-01_pr32-54dcc2c`; Mac Accelerate 80/80 and libomp 80/80, 0 warning lines; Windows 80/81/80. The Mac's old
`src/` held `test_pnucp_fused.cpp` (deleted in 0265d29) and broke the first Mac build: it is now
`~/agent-work/bite/src-5be1657-stale` on the Mac (Florian's machine; delete on Lukas's word). Not done: ARM64; a direct reference for the mixed-density StoredJK K test; the possible MinGW gfortran pick-up by
`install.consumer` on Windows. The PR stays a draft; merging is Lukas's decision.

*Before that, 2026-11-30 late evening: every open item is a GitHub issue* (Lukas: "Please write issues for
remaining Open items"): https://github.com/RealUranar/BITE/issues #1-#31, from `docs/STATUS.md`, section 8 below,
the backlog's Open and K tables, and the DUSK / NoSpherA2 requests. Labels `performance`, `platform` and
`consumer-request` were created for them. Left out: backlog rows marked "nothing further unless a profile shows
it" (1, 2, 5, 7, 14) and local leftovers (old build folders, cluster extracts), which wait for Lukas's word here.

*Before that, 2026-11-30 evening: documentation reworked for readers outside the project (Lukas: "Add instructions
AS If this was a standalone Project with examples and build instructions"), commit d14031a, pushed on Lukas's "Yes".*
`README.md` rewritten (features incl. ECP/grid/COSX/pnucp/StoredJK, platform table, build steps for Windows,
Linux, macOS, consumption, examples), new `examples/README.md`, guide section 1 shortened and option defaults
corrected, new guide section 14 (C++-only classes, snippet compiled and run). Found on the way: a fresh clone on
Windows did not build with the default options (no libcint checkout -> upstream libcint 6.1.3 downloaded, whose
`cint.h` does not compile with clang-cl); `cmake/LibcintRef.cmake` now downloads Lukas's fork
`RealUranar/libcint` at bffd551 instead. Verified by a fresh clone of 65a7ab5 + these files: 77/77, 0 warning
lines, all five C/C++ examples built by hand with the README commands. Not checked: the Linux and macOS
commands as written (they follow what was run there), the Bootstrap on Linux. The fork is public (HTTP 200
without login); the BITE repository itself is private (404), so the README's clone line needs access.

*Before that, 2026-11-30 about 16:20: subproject build, commit 26ed546, PUSHED in the evening on Lukas's word.* The session "NoSpherA2
code cleanup" asked (a message from a session, not Lukas's word) for BITE to build as an `add_subdirectory`
subproject, because NoSpherA2 replaces libcint and occ with BITE and DUSK as git submodules, and for the commit
to pin. Done in `cmake/Options.cmake`, `CMakeLists.txt`, `bench/CMakeLists.txt`, `cmake/LibcintRef.cmake`,
`docs/guide.md` section 2 (what a parent gets and has to do). Verified: Windows 77/78/77 with 0 warning lines,
Linux head node clang 77/77 and GCC 77/77, and a stand-in parent project on Windows (clang-cl, static CRT, with
the parent's MKL and with `BITE_ENV_PREFIX`) and on Linux (GCC, system OpenMP); macOS not run. Lukas: "If you
are ready Push to github"; the NoSpherA2 session was sent 26ed546 as the commit to pin.
The DUSK session answered Lukas's question which integrals it foresees (16:00): new work would be a whole-tensor
`mo_eri` driver for MP2/CC (the shell-quartet blocks of `Engine` are enough for its first round) and a
shell-pair bound per grid block for its XC build; nothing started, nothing decided.

*State (before that).* `origin/main` = 5be1657 (macOS test fixes, pushed 2026-11-30 about 11:50 on Lukas's word "Push the Mac
fixes once all three pass"; before it 0265d29, pushed about 11:10 on "Yes, push", with the one open benzene
case shown to him). Local `main` = `origin/main` plus the commit of this text. Nothing is in progress. Verification of 0265d29: Windows default 77/77, shared 78/78, OpenMP-off/BLAS-none 77/77, 0 warning
lines; Linux on the head node AKL007 (Lukas: "For these quick tests that are not benchmarks simply run on the
headnode itself"; no Slurm job, recipe `Claude-Notes/Cluster/software/bite.md`): clang 22 + MKL 77/77, GCC 11.5
77/77. The DUSK session was told once (11:20, no reply expected).

*Branches.* 28 `worktree-agent-*` worktrees and local branches are removed (junctions first). 19 of them were
locked by the app's own process ("claude agent ..."), no process was working in them, so they were unlocked
and removed. Left: `worktree-agent-a26a3232bd72d66c4` (libecpint reference), `worktree-agent-ad4132eaa4bf9d3c1`
(fused gradient kernel), and the detached `bench-base` worktree (not part of Lukas's word; ask before removing).

*DONE and pushed (the commit after fe0ccf0): the macOS findings M2–M7.* macOS 78/78 in both trees, Linux 77/77
in both, Windows 77/78/77; details in `docs/STATUS.md`, section "macOS: first run". Lukas also had the DUSK
session told (11:45) to build DUSK on the Mac and fix what breaks itself. What was done (was the plan): own distributions in `tests/common/portable_random.hpp` that reproduce libstdc++'s
draws for `mt19937_64` (so Linux cases stay bit for bit, Windows reals move in the last digit, macOS gets the
same cases), a `strtod` reader in `unit.test_boys_erfc`, `OpenMP_ROOT` forwarded to the install test, `nm` as
a fallback for the symbol check. Then: `tools\verify3.ps1`, Linux on the head node, both trees on the Mac
(`ssh AKL_MAC`, `~/agent-work/bite`, notes vault `Setup/AKL-Mac-Access-and-BITE-Build.md`). Lukas, 2026-11-30
about 11:35: **"Push the Mac fixes once all three pass"** (Windows three configurations, both Linux trees, both
Mac trees). If one of them does not pass: do not push, report it.

*Open and not started:* backlog row 16 (`b_tensor_packed` benzene at 16 threads, 1.080; `b_tensor_packed_v0` /
`_v1` stay in the tree for it), row 15 (DUSK's `dgemm`), and the items of the block below under "Open and not
started". Leftovers that wait for Lukas's word: `build\t-cfgcheck`, `build\d-clean`, `build\d-clean-bench`,
`build\t-bench-night`, `build\t-bench-808ff6a` (the night numbers are written down), on the cluster
`~/source/bite-linux/src-27da1a2` and `src-38a2474`.

**Block of 2026-11-30 08:25 (fifth coordinating session; DONE, kept as the log).**
This block names what was open that morning. The paragraphs further down in
this section are the log of how it got here; read them for the details they are referred to.

*State.* `main` = the commit that adds this block, 34 commits ahead of `origin/main` (808ff6a), working tree
clean, NOTHING PUSHED. Last verification of the library code (38a2474, unchanged since): Windows default 78/78,
shared 79/79, OpenMP-off/BLAS-none 78/78, 0 warning lines; Linux clang 22 + MKL 78/78 and GCC 11.5 78/78 (job
1949482). Everything after 38a2474 is documents. Meter 08:20: weekly all models 34 %, Fable 58 % (ledger
`D:\usage_ledger.txt`; the weekend limits ended Monday 09:00, the coordinator still costs mostly Fable, so
give measuring and editing to sonnet agents).

*The night run is FINISHED and NOT EVALUATED.* `bench\results\overnight-2026-11-29`: `DONE` exists, 63 jobs,
0 with a nonzero exit, no non-empty `.err` file; complete jobs: `scf` 15, `ab` 16, `ab2` 15, `deriv` 17. Lock
`D:\bench_running.lock` is RELEASED. The machine may be used again; `build\t-bench-night` and
`build\t-bench-808ff6a` are no longer protected (keep them until the numbers are written down).

*What is to do, in this order* (the push and the clean-up have Lukas's word, see 5 and 6):
1. Summarise the run: `py -3.12 tools\overnight_summary.py` (see its usage line). Answer the five questions of
   the paragraph "What the run has to answer" below. Side names: "old" = `_v0` (code before 2026-11-29),
   "v1" = code after the first wave. Known doubt to settle: the tiled B-tensor product on decane pairs at
   8 threads (indicative 1.18, slower).
2. Write the numbers, with n and 95 % intervals, into `docs/benchmarks.md` (new section), the backlog rows
   (4, 7, 8, 9, 10, 13) and `docs/STATUS.md`. A difference inside the interval is "no difference".
3. Delete every settled `drv::*_v0` / `_v1` path with its bench side and its new-against-old test; keep what
   was not settled and say so. Refresh the line numbers `docs/implementation.md` quotes for the changed files.
4. `tools\verify3.ps1` (expect 78/79/78 minus the deleted new-against-old tests, 0 warning lines), commit, then
   the Linux run of the final tree (recipe: `D:\Scibo\Claude-Notes\Cluster\software\bite.md`; files are deleted
   in step 3, so a FRESH `src/`, not an extract over the old one).
5. PUSH `main` to `origin main` (ordinary push, never `--force`). Lukas's word of 2026-11-29 15:00: "please Push
   after the Timing confirmed all changes". If the run does NOT confirm a change: do not push, report it and ask
   him what to do with that change. `docs/breaking-changes.md` already has the section for this push (addition
   `ao_shell_radii(…, deriv)`, removal `half_transform_pairs`).
6. AFTER the push, clean up branches (Lukas here, 2026-11-29 23:05: "Keep the two"): remove 28 of the 30
   `worktree-agent-*` worktrees and local branches, KEEP `worktree-agent-a26a3232bd72d66c4` (libecpint ECP
   reference) and `worktree-agent-ad4132eaa4bf9d3c1` (fused `coulomb_4c_gradient` kernel) with their
   worktrees. Per worktree: look for uncommitted files first (`git -C <worktree> status --short`; if there are
   any, leave that worktree and report it), then `cmd /c rmdir <worktree>\.mambaenv` (a JUNCTION into the main
   checkout's toolchain: never delete recursively through it), `git worktree remove <worktree>`,
   `git branch -D <branch>`. List: `git worktree list`. Nothing of this exists on GitHub.
7. Tell the DUSK session once that BITE is pushed and at which commit (it builds against 808ff6a and 38a2474
   unchanged; its `main` 04c02e4 is pushed and is its only branch).

*Done on 2026-11-29 after the night run was armed, all in `main`:* `half_transform_pairs` removed (796e26f);
five libcint reference tests for the contracted drivers (4a58824); ECP against PySCF (38a2474, PySCF 2.15.1 in
`~/source/bite-linux/pyscf-venv` on AKL007); the joint end-to-end timing with DUSK on a cluster node (job
1950057: SCF 2.3 to 15.8 % faster with today's BITE, no BITE section slower; `docs/benchmarks.md`, last
section; ee85b46). Coverage table per public function: `docs/verification.md`.

*Open and not started:* backlog row 15 (DUSK's own `dgemm` after `b_tensor_pairs` 2.06 -> 2.31 s, cause
unknown); one AuHCl pair (H s with Cl d) differs from PySCF by 8.6e-11 and was not arbitrated; no second
integral package for `multipole_deriv` order 3-4 and `overlap_3c_deriv_aux`; R4 (F3 under memory pressure) and
F2; `~/source/bite-linux/src-27da1a2` on the cluster can go when Lukas says so.

*Added 2026-11-30 about 10:30 (sixth coordinating session; steps 1–7 above are NOT started).* Lukas asked for
two side tasks first. (a) Florian's NoSpherA2 PR 256 (grid work) was read: nothing for BITE; two findings for
DUSK's grid were sent to the DUSK session once (no reply expected). (b) BITE's first macOS run on the AKL Mac
(`ssh AKL_MAC`, Florian's account, folder `~/agent-work/bite`): 71/77 and 70/77, findings M1–M6 in
`docs/STATUS.md`, section "macOS: first run"; recipe in the notes vault,
`Setup/AKL-Mac-Access-and-BITE-Build.md`. M1 is fixed in `cmake/LibcintRef.cmake` (the only change to the tree
since 38a2474 that is not a document; a fresh Windows configure passes, `tools\verify3.ps1` of step 4 covers
the rest). M2–M6 are open and wait for Lukas's word. `build\t-cfgcheck` can be deleted.

*Night run evaluated 2026-11-30 about 10:20 (steps 1–3 DONE and committed: two sonnet agents in the main
checkout, no worktrees, deleted the settled `_v0` / `_v1` paths and wrote the numbers into `docs/`; verified by
the coordinator at 10:51: default 77/77, shared 78/78, OpenMP-off/BLAS-none 77/77, 0 warning lines, 0 excerpt
problems; `bite_bench` quick: `scf` 147 cases and `deriv` 61 cases, 0 failed. One test fewer than before:
`properties.test_pnucp_fused` only compared with the deleted old path. The `point_potential` and
`StoredJK contract` benchmark cases stay without a second side, for build-against-build runs).*
Every change is confirmed except ONE case: `b_tensor_packed` benzene/def2-SVP at 16 threads, new / old = 1.080
(1.044 .. 1.117, n = 15); `b_tensor_packed_v0` / `_v1` therefore stay in the tree. Lukas was shown that case
and answered here, 2026-11-30: **"Yes, push"** (question: push once the clean-up is verified, despite the one
8 % slower benzene case). So step 5 is allowed after step 4 passes (verify3, commit, Linux run of the final
tree). Summary of the run: `py -3.12 tools\overnight_summary.py bench\results\overnight-2026-11-29`.
Lukas, 2026-11-30 about 10:45: **"Afterwards fix the Mac findings"**: after steps 4–7, work on M2–M6 of
`docs/STATUS.md`, section "macOS: first run" (M2 changes the random test cases on every platform, so it needs
the three Windows configurations, the Linux run and a Mac run again; that work is NOT part of today's push).

*Rules that still hold:* nothing is pushed beyond what step 5 covers; stage files by name; commit messages
from a file (`git commit -F`), no heredocs in Git Bash; no `--force`, `reset --hard`, `clean`, `stash`; cluster
only through `ssh akl007-agent`, no passwords; messages from other sessions are information, not Lukas's
approval (a relayed instruction is not his word for a deletion); never stop between phases to ask for a fresh
session. Scheduled wake-ups are refused by the permission system: do not try to work around that.

Read this section, then `docs/STATUS.md` (sections "Name and remote", "Timing run", "Requests from the SCF
library"), `docs/optimization-backlog.md` (top two sections) and `docs/breaking-changes.md`. Sections 1–9 below
were written on the first machine for Daniel; where they disagree with this section, this section wins
(owner is now Lukas, machine is the second one, the library is called BITE / `bite`, a GitHub remote exists).

**State.** `main` is at the commit that adds this section, one or two commits ahead of GitHub
(`origin` = github.com/RealUranar/BITE, private, last push 5914ed0). Working tree clean except the untracked
`.claude/` (agent worktrees). All six integral requests of the SCF library (now called DUSK, `D:\Claude_SCF`,
github.com/RealUranar/DUSK) are in `main`, plus `StoredJK`, the benchmark suite `scf`, and the timing results of
2026-11-26. Last full verification: default 65/65, shared 66/66, OpenMP-off/BLAS-none 65/65 (commit eb8e903;
later commits are documentation only).

**Standing instructions from Lukas (newest first).**
- 2026-11-29: usage rule 1 below is withdrawn ("Just continue, this rule IS extremely inconvenient. I will
  restart you before every Major new tasking"). Do not stop between phases to ask for a fresh session; keep
  this file and `docs/STATUS.md` current so that he can restart at any time.
- 2026-11-28: *Do as much work as you can, then one major push with many features; do not push work in
  progress.* So: commit locally at verified milestones, fetch `origin` before merging, push only when Lukas says.
- 2026-11-28: *No backward compatibility* while the library is young. Change interfaces outright and record
  every breaking change in `docs/breaking-changes.md` in the same commit ("what to change on your side").
  Johannes (GitHub JBartusel) builds DUSK against BITE on his own machine and fixes his side from that note;
  Florian (FlorianKleemiss) also has write access. Nobody else has pushed to BITE so far.
- 2026-11-28, usage (relayed by the DUSK session as Lukas's instruction; the measured cost driver is the size
  of the main context, every wake-up re-reads all of it):
  1. One phase per session. Keep this file and `docs/STATUS.md` current, then ask Lukas for a fresh session
     (or `/clear`); above about 150k tokens of context propose it before new work, and before a long pause.
  2. No polling. Long jobs run detached, stop themselves and write a result file; at most one scheduled
     wake-up at the expected end.
  3. One wake-up, one tool call: after an agent reports, merge + build + test + commit as one command; stop
     finished agents at once so leftover background work cannot notify again.
  4. With the DUSK session: no acknowledgements and no status chatter; write only when the other side must act
     or is blocked, everything in one message. Standing information goes into files.
  5. Subagents: one deliverable each, exact files instead of reading lists, chained commands, no whole-file
     reads of logs or of files over about 300 lines, no polling loops, background work finished before
     reporting, reports of at most 200 words; haiku for builds/tests/log extraction, sonnet for implementation,
     opus only for a named hard problem; two short agents rather than one long one.
  6. The main thread decides and checks; implementation and measurement go to subagents on cheaper models.
- 2026-11-26: every piece of code that is not optimised or not benchmarked is tracked in
  `docs/optimization-backlog.md`, added in the same change as the code (`shortcut:` comment in the source).
- 2026-11-26: commits were asked for after every verified step ("Commit the changes"); the coordinator runs the
  three configurations itself before a commit that touches library code, stages files by name and writes the
  message to a file (`git commit -F`).

**Commands (names changed with the rename).**
```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-default -Test
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-shared -Test -CMakeArgs "-DBITE_BUILD_SHARED=ON"
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-noomp -Test -CMakeArgs "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE"
py -3.12 tools\report\check_excerpts.py docs\implementation.md docs\pitfalls.md
```
Expected now: 65/65, 66/66, 65/65 (about 7 minutes of tests each; `properties.test_ecp` alone 92 s), 0 warning
lines, 0 excerpt problems. Benchmarks: `tools\run_bench.ps1 -BuildDir build\t-bench -Label x -Suite scf -Compare ''`;
unattended repeated runs with paired A/B of two builds: `tools\overnight_bench.ps1`, summary with 95 % intervals:
`tools\overnight_summary.py`. Python here is `py -3.12` (no 3.11). Timing needs a quiet machine: agree a window
with the DUSK session (session name "Quantum Chemistry SCF library"); the shared lock file
`D:\bench_running.lock` cannot be deleted from the Claude tools, a file whose first word is RELEASED means free.

**Update 2026-11-28 14:25 (third coordinating session).** `main` is at f5cce77 plus the commit of this update,
four commits ahead of GitHub. The "build_jk thread scaling" agent is merged (f5cce77; finding and numbers in
the backlog, K3: the scaling loss is the CPU's power limit; the screening test was hoisted, new/old 0.80–0.90;
`drv::build_jk_v0` is the old path, to be deleted after the quiet timing run has repeated the A/B). Verified
at f5cce77: default 65/65, shared 66/66, OpenMP-off/BLAS-none 65/65, 0 excerpt problems.
`tools\verify3.ps1` runs the three configurations and the excerpt check and writes `build\verify3.txt`
(about 15 minutes; run it in the background).

**Update 15:35: the wave A–E is finished and merged** (one commit per agent after fe72fe5; verified default
68/68, shared 69/69, OpenMP-off/BLAS-none 68/68). Results, open findings F1–F3 and what is left are in the
backlog section "Speed wave of 2026-11-28" and in `docs/STATUS.md`. `bite_bench` builds with the five case files
(`build\t-bench`, built at 0f12df1; quick `scf` run: 127 cases, 0 failed).

**Update 18:30: the test suite ran on Linux for the first time (AKL cluster, requested by Lukas).** clang 22 +
MKL: 59/68, GCC 11.5: 61/68. The five findings L1–L5 were then fixed the same evening on Lukas's word ("Work on
the Open Problems now. Write Test covering all of them"): 71/71 in both Linux trees and on Windows (72/72
shared). Details, limits and the one bound that is not arbitrated (pnucp against libcint, la + lb > 8) are in
`docs/STATUS.md`, section "Linux: BITE's own test suite". How to repeat the Linux run:
`Claude-Notes/Cluster/software/bite.md`. What changed for everyone: the random test cases are now the same on
every compiler (draw order fixed by braces; `tools/check_rng_order.py` is a ctest entry), disagreements with
libcint go to an arbiter (`tests/ref/oracle_arbiter.hpp`), `Engine` refuses blocks larger than the installed
memory, GCC builds use `-O3`.

**Weekend rules (joint plan approved by Lukas 2026-11-28 about 19:00,
`C:\Users\Lukas\.claude\plans\glittery-orbiting-widget.md`):** work unattended until Monday 2026-11-30 09:00;
both sessions stop when "Weekly, all models" reaches 40 %, no new phase above 35 %; read the meter only at
phase boundaries and append one line to `D:\usage_ledger.txt`; no polling; DUSK works on the cluster, the
Windows machine is ours (one 5-minute DUSK test run through the lock on Sunday after 06:30). Nothing is
pushed without Lukas's word. DUSK uses `half_transform_pairs` / the Q range only after a BITE push and drops
that item if the push is not allowed by Sunday 12:00: say so when asking Lukas for the push.

**Update 2026-11-29 morning (fourth coordinating session): phase 2 of the weekend plan is done.** The quiet
timing run ended at 06:28 without a failed job. Its numbers are in `docs/benchmarks.md` (section "Second
machine, night of 2026-11-28") and at the top of the backlog; `docs/STATUS.md`, section "Quiet timing run of
the wave and clean-up", says in ten lines what was confirmed. All `drv::*_v0` paths are deleted. The batched B
tensor was not faster, so `b_tensor_packed` and `b_tensor_pairs(orb, pairs, out)` are two-pass again and the
batched code serves the Q-range overload and `half_transform_pairs` only. F1 is fixed for ECP, F2 is
documented, F3 did not reproduce under AddressSanitizer. Verified by the coordinator on the final tree:
default 71/71, shared 72/72, OpenMP-off/BLAS-none 71/71, 0 warning lines, 0 excerpt problems. All of it was pushed on
2026-11-29 09:50 on Lukas's word (`origin/main` = 808ff6a); only the commit of this paragraph is local. `build\t-bench` holds `bite_bench` of the final tree;
`build\t-bench-eb8e903` is the comparison binary of 2026-11-26 (keep it).
The DUSK session was told once at 09:55 (its phase 4 gate; no reply expected).
NEXT: the list "Today" below, phase A first. One-off scripts of this phase are not tracked. `tools\overnight_summary.py` reads the "vs old"
case names as they are (first side = new). Passing `-Compare ''` to `tools\run_bench.ps1` through
`powershell -File` from another script loses the empty argument: pass `-Compare none`.
Before deleting any agent worktree: each contains a `.mambaenv`
JUNCTION to the main checkout's toolchain; remove the junction itself first (`cmd /c rmdir <worktree>\.mambaenv`),
never delete the worktree directory recursively through it. The paragraphs after "Today" describe the wave of
2026-11-28 as it ran.

**Update 2026-11-29, fifth coordinating session: phase A is done.** A1: 808ff6a gives 71/71 in both Linux
trees (job 1947503). A2: committed as 22aff74, verified 71/72/71 on Windows, not run on Linux, not timed.
Details: `docs/STATUS.md`, section "Phase A of 2026-11-29". `main` is `origin/main` (808ff6a) plus local
commits; nothing pushed. Meter at the start of the session: weekly all models 19 %, Fable 34 %.
**Update 11:20: phase B and R1, R2 are merged** (caba185, 232a8e4, c99a4cf, adc4c05, 2ee94b9; verified
72/73/72; `docs/STATUS.md`, section "Speed wave of 2026-11-29"). Meter 11:18: all models 22 %, Fable 37 %.
`build\t-bench` holds `bite_bench` of the merged tree (quick run: 0 failed); `build\t-bench-808ff6a` is the
binary of the pushed tree (keep it: base of tonight's A/B for `ao_values` and the whole library).
Every `drv::*_v0` path of the wave is still in the tree on purpose. The paragraph below describes the wave
as it was started.
**Second wave started 11:25 from 289545a** (same rules, worktrees `.claude\worktrees\agent-<id>`): R3 ECP
projections `ae05fa66ded4e1596` (opus; `src/integrals/ecp_kernel.*`, `src/drivers/ecp.cpp`,
`bench/scf_cases_ecp.hpp`), R6 `ao_values` cart->sph and `ao_shell_radii(…, deriv)` `acb5b5e5d15711390`
(sonnet; `src/core/ao_grid.cpp`, `include/bite/grid.hpp`, `bench/scf_cases_ao.hpp`; the new argument is an
interface addition for `docs/breaking-changes.md`), N1 night cases `af7b650e49aaea2d1` (sonnet; new
`bench/scf_cases_night.hpp` + two wiring lines: ECP screening on 12 CH3I, B tensor on sucrose and at 32
threads). R4 is not started (needs a job memory limit; the finding is closed unless it recurs).
**Update 11:50: second wave closed.** R6 merged (958c37b, verified 72/73/72); N1 merged (5292bda); R3
NEGATIVE, nothing committed (numbers in the backlog, row 11).
**Third wave started 11:50 from 958c37b** (items the coordinator took from the agents' open points, since
the list of the morning was used up; second steps on functions of the first wave, so each keeps the code
of this morning as `drv::<name>_v1` NEXT TO `_v0`, with bench sides "v1" and "old"): R7 B-tensor
transformation rate for nonzero rows `ae046582b12c788dc` (sonnet; `src/drivers/density_fit.cpp`,
`src/math/linalg.*`, `bench/scf_cases_btensor.hpp`), R8 Hermite R of `point_potential`
`ac52a24889a2c1964` (opus; `src/drivers/point_potential.cpp`, new files in `src/md`,
`bench/scf_cases_pointpot.hpp`), R9 one R evaluation for both derivative calls of `coulomb_4c_gradient`
`ad4132eaa4bf9d3c1` (opus; `src/drivers/jk_gradient.cpp`, new files in `src/integrals`,
`bench/deriv_cases_jkgrad.hpp`). Finished agents that keep re-sending their report have leftover background
work: stop them (TaskStop) once their branch is merged.
**Update 12:30: third wave closed, phase C is armed.** R7 merged (3ae5577), R8 merged (f09b13c), R9
NEGATIVE and not merged (branch `worktree-agent-ad4132eaa4bf9d3c1`, e85b140, keeps the fused kernel).
Verified 72/73/72 on the tree with R7 and R8; `bite_bench` of that tree, quick: `scf` 182 cases and the 8
gradient cases of `deriv`, 0 failed. Meter 12:25: all models 24 %, Fable 40 % (the long coordinating
session is what costs Fable; no fourth wave was started for that reason).
**The night run is started and waits for 22:00** (driver process 32376, hidden PowerShell, started 12:28;
log `bench\results\overnight-2026-11-29\driver.log`; it writes `DONE` there at the end and releases
`D:\bench_running.lock`). Command: `tools\overnight_bench.ps1 -Exe build\t-bench-night\bench\bite_bench.exe
-BaseExe build\t-bench-808ff6a\bench\bite_bench.exe -ABFilter ao_values -BaseExe2 <the same 808ff6a exe>
-ABFilter2 / -ABSuite2 all -StartAt 22:00 -Deadline 06:30 -OutDir bench\results\overnight-2026-11-29
-Only scf,ab,ab2,deriv`. `build\t-bench-night` is a copy of `build\t-bench` at f09b13c: do not touch it or
`build\t-bench-808ff6a` before the run has ended. Do not build or test on this machine between 22:00 and
06:30. A full `scf` round is much longer than last night's 33 minutes (182 cases, sucrose and 12 CH3I
among them), so expect 4 to 5 rounds.
Linux, 12:35: the tree of f09b13c gives 72/72 with clang 22 + MKL and with GCC 11.5 (job 1947945); so the
"Linux run of the final tree" below is only needed again after the `_v0` / `_v1` deletion.
No wake-up is scheduled: creating a scheduled task for 06:40 was refused by the permission system, so the
evaluation starts when Lukas restarts the session ("Read Handover and continue").
**What the run has to answer** (summary: `py -3.12 tools\overnight_summary.py`, see its usage line; side
names as the cases print them: "old" = `_v0`, the code before today; "v1" = the code after the first wave):
1. B tensor: zero-row skip (v1 against old) and the tiled product (new against v1), packed and pairs, benzene /
   decane / eicosane / sucrose, up to 32 threads. R7's indicative run had decane pairs at 8 threads SLOWER
   (1.18): if the quiet run confirms it for any case, make the tile product conditional or take R7 out.
2. `pnucp` fused kernel against old; `point_potential` gemm (v1 against old) and R step (new against v1);
   `StoredJK` screening tables against old; `ao_values` hard-coded cart->sph against old (same binary) and
   the whole of today's `ao_values` changes, lease included, against the 808ff6a binary (job `ab`).
3. `coulomb_4c_gradient` against old and against libcint (job `deriv`).
4. ECP screening on 12 CH3I ("night ecp ..." cases, side "noscreen").
5. Whole library against 808ff6a (job `ab2`, suite `all`): no regression above about 3 %.
**Then:** numbers with n and 95 % intervals into `docs/benchmarks.md` (new section), the backlog rows and
`docs/STATUS.md`; delete every settled `drv::*_v0` / `_v1` path with its bench side and its
new-against-old test (keep what was not settled and say so); refresh the line numbers that
`docs/implementation.md` quotes for the changed files; `tools\verify3.ps1`; a Linux run of the final tree;
then ask Lukas for the push (nothing is pushed without his word; `docs/breaking-changes.md` already has the
section for it: one addition, `ao_shell_radii(…, deriv)`).

**Lukas, 2026-11-29 about 15:00, two decisions** (his words: "Yes deleted the function and please Push after
the Timing confirmed all changes"):
1. `DensityFitter::half_transform_pairs` is REMOVED (DUSK measured it about 6 times slower than
   `b_tensor_pairs` + its own `dgemm` and does not use it; `docs/breaking-changes.md`, STATUS, backlog wish W2).
2. The push to `origin main` is ALLOWED once the night run is evaluated, without asking again. My reading:
   push when every merged change is confirmed by the quiet run, the clean-up of the steps above is done and
   `tools\verify3.ps1` plus the Linux run pass. If the run does NOT confirm a change (for example the tiled
   product on decane pairs at 8 threads), do not push: report it and ask Lukas what to do with that change.
   An ordinary push only, never `--force`.

**Cross-validation tests, 2026-11-29 15:20-16:00 (Lukas's request, tests only):** five new files
`tests/ref/test_ref_{jk,gradients,fitting,point_potential,ao_values}.cpp`, no disagreement with libcint,
Windows now 77/78/77 (`docs/STATUS.md`, `docs/verification.md`). The library is unchanged, so the night
binaries still describe the code. Linux, 16:09: 4a58824 gives 77/77 with clang 22 + MKL and with GCC 11.5,
0 warning lines (job 1948954), so the final Linux run before the push only has to confirm the clean-up. Agent worktrees of this step (remove only with Lukas's word, junction first):
`ab765aa3f956d3d71`, `a478493309d70c5ea`, `a50ba90e8c0f45ab8`, `a5c53a25586aff3cc`, `a9f1e554ce0d4a33a`.
**ECP against PySCF, 2026-11-29 16:20-18:00 (Lukas said yes):** PySCF 2.15.1 is in
`~/source/bite-linux/pyscf-venv` on AKL007; `golden.test_golden_pyscf_ecp` compares with stored values
(`data/pyscf/pyscf_ecp.txt`), no disagreement that is BITE's (38a2474; `docs/verification.md`). Windows now
78/79/78. Linux run of 38a2474 (AKL007 build, 0 warning lines; Slurm job 1949482 on AKL006, one run): clang 22 + MKL 78/78, GCC 11.5 78/78 (two system-tool tests on the login node, as always). One more agent worktree: `ae82a89b80fab8912`. Run directory on the
cluster: `~/agent-work/bite/2026-11-29_pyscf-ecp/`.
**Joint performance test with DUSK, asked by Lukas 2026-11-29 22:25** ("You and the scf Session please do a new
Performance Test using all the new Features from today"). The Windows machine is held by the night run, so the
end-to-end part goes to the cluster: proposal sent 22:35 to the DUSK session (`local_877d8aca-…`): one exclusive
node, interleaved rounds, A = DUSK `portable-build` against BITE 808ff6a (`~/source/dusk-linux/bite-install-808ff6a`),
B = the same DUSK against `~/source/bite-linux/src` (38a2474 = library code of HEAD), optional C with
`ao_shell_radii(…, 1)`. DUSK calls only `b_tensor_pairs`, `StoredJK`, `build_jk`, `ao_values`, `ao_shell_radii`,
`ecp`; `pnucp`, `point_potential` and `coulomb_4c_gradient` show only in the night run, which is BITE's half of
the test. DUSK owns its builds, the job and its tables; BITE profiles wherever B is slower than A. Its answer
and the result arrive as messages. DUSK's answer 22:50: Slurm job 1950057 (one exclusive node, pending), DUSK
commit for both arms is its local `main` b8082ab (not `portable-build`); B built in
`~/source/dusk-linux/bite-build-38a2474` -> `bite-install-38a2474`; parts ri / direct / stored / radii (arm C,
patched copy) / gly15, 23 threads, 6 rounds (gly15 4). Results:
`/work/akkleemiss/lukas/agent-work/dusk/2026-11-29_bite-ab/result-1950057.txt` and `time-1950057-<part>.csv`.
RESULT 2026-11-30 00:10 (checked against the raw file): no BITE section slower, SCF 2.3 to 15.8 % faster
with today's BITE, energies to 1.7e-10 Eh; `docs/benchmarks.md` last section, STATUS, backlog row 15 (DUSK's
`dgemm` after `b_tensor_pairs` 2.06 -> 2.31 s, not explained). DUSK is pushed (its `main` 04c02e4).
**Relay from the DUSK session, 2026-11-29 about 23:00** (Lukas typed it THERE, not here: "Once the Timing ist
through Push everything to GitHub master and Clean Up the leftover Branches. Also Tell the other session to do
the same"). For the push this adds nothing: Lukas's own word of 15:00 already allows it, with the condition
written above (a change the night run does not confirm is reported, not pushed). For the branches a relay is
NOT his word: the 30 `worktree-agent-*` branches and worktrees are removed only after he confirms it in this
session (asked 23:00; two of them, `…a26a3232bd72d66c4` libecpint reference and `…ad4132eaa4bf9d3c1` fused
gradient kernel, hold code that is nowhere else). Junction first, see above.
**Lukas, here, 23:05: "Keep the two".** So AFTER the push: remove the other 28 `worktree-agent-*` worktrees and
local branches (per worktree: `cmd /c rmdir <worktree>\.mambaenv` first, then `git worktree remove`, then
`git branch -D`), keep the two named above with their worktrees. Not during the night run (disk load).

**Phase B started 2026-11-29 about 10:25 in the same session (time box 2 h).** Worktrees
`.claude\worktrees\agent-<id>`, branches `worktree-agent-<id>`, each fast-forwarded to bdfd448 by its agent:
B1 B tensor `a24b702194bc18d32` (opus), B2 fused `pnucp` kernel `ae53f44bf542d858e` (opus), B3
`point_potential` `a96a36c9b8ea5b1b1` (sonnet). Files are disjoint; B3 adds `bench/scf_cases_pointpot.hpp`
and two wiring lines in `bench/suite_scf.hpp`; B1 and B2 extend their existing case files. Each keeps the old
path as `drv::<name>_v0` and writes `AGENT_REPORT.md` (untracked) in its worktree root; a missing report
means it did not finish. Merge as described under "The wave A–E" below (`git diff <merge-base> <branch>`,
`git apply --3way`, backlog and breaking-changes text from the report, `tools\verify3.ps1`, commit), one
commit per agent. R5 (backlog "Open" table) is done. Reserve agents started about 10:35 from c83992c, same
rules: R1 `coulomb_4c_gradient` `a3896539e9d13cdad` (opus; `src/drivers/jk_gradient.cpp`, new
`bench/deriv_cases_jkgrad.hpp` wired in `bench/main.cpp`, `deriv` suite), R2 `StoredJK` K update
`a6ec4ff4a2f445ded` (sonnet; `src/drivers/stored_jk.cpp`, `bench/scf_cases_storedjk.hpp`). R3, R4, R6 are
not started. If this session is gone: check each worktree for the
report and a commit on its branch, merge what is finished, restart what is not.
NEXT after the merges: phase C (read the meter first; no new phase above 35 % all models). For the
`ao_values` case of phase C: A2 changed `src/core/ao_grid.cpp` (one `StateLease` per call), so the night run
should time `ao_values` against `build\t-bench` of 808ff6a (copy that directory before rebuilding it).
On the cluster `~/source/bite-linux/src-27da1a2` is the previous extract (kept, small; delete when Lukas
agrees); a later Linux run of the tree with A2 can send changed files only, as the cluster note says.

**Today, 2026-11-29 (Lukas at 09:45: "add some items you can work on today"; phase A done, B–C and the reserve open).**
Meter at 09:50: weekly all models 18 %, Fable 32 %. Weekend rules above still hold (no new phase above 35 %,
stop at 40 %, plan ends Monday 2026-11-30 09:00); one phase per session; timing counts only at night; nothing
is pushed without Lukas's word.
- Phase A (small; coordinator and one haiku agent):
  - A1. Rerun BITE's test suite on the cluster for the pushed tree (clang 22 + MKL and GCC 11.5, expected
    71/71 each; how: `Claude-Notes/Cluster/software/bite.md`). The clean-up was pushed without a Linux run.
  - A2. Rest of F1: `release_memory()` also frees the `thread_local` batch buffers of `src/core/ao_grid.cpp`;
    `retained_bytes()` counts them and the ECP scratch; one test that the count is 0 after the release.
- Phase B (one wave as on 2026-11-28: three agents in worktrees, disjoint files, each with a same-binary
  old/new case in the `scf` suite and its old path kept as `drv::<name>_v0` until the night run):
  - B1. B-tensor transformation (backlog 4, 6): on eicosane it costs 12–13 times the bare integrals. Profile
    it first, then cut flops (skip auxiliary blocks that are screened to zero; a batched 3c entry point so
    that the batched path loses its per-batch set-up). `src/drivers/density_fit.cpp`. Largest gain for DUSK.
  - B2. Fused `pnucp` kernel (backlog 9): the four l±1 blocks from one pair set-up and one Boys evaluation
    (now 3.8–5.2 times `nuclear` at 1 thread). `src/drivers/pnucp.cpp`.
  - B3. `point_potential` (backlog 7, 8; never benchmarked, COSX calls it once per SCF iteration): a benchmark
    case first, then reusable pair data and one `gemm` per block of points. `src/drivers/point_potential.cpp`.
- Phase C (night, quiet machine, to be evaluated before Monday 09:00): `tools\overnight_bench.ps1` with the
  full `scf` suite of the final tree and the A/B cases of B1–B3, plus what the last run left out (ECP screening
  on a large molecule, B tensor on sucrose and at 32 threads). Then numbers into the docs, settled `_v0` paths
  deleted, `tools\verify3.ps1`, and ask Lukas for the push.
- Reserve (Lukas, 10:05: "add a few items for if you are faster than you think, so you do not idle"). Take
  them in this order whenever a phase ends early or agents of phase B are still running and the coordinator
  has nothing to check; same rules as phase B (own file, same-binary old/new case, `_v0` kept until a night
  run has timed it). What is not merged when phase C starts is timed in a second sitting, not squeezed in.
  - R1. `coulomb_4c_gradient` (backlog 10; never benchmarked): a case in the `deriv` suite against a libcint
    `int2e_ip1` loop first, then fold the density into the Hermite step as the J engine does.
    `src/drivers/jk_gradient.cpp`.
  - R2. K update of `StoredJK::contract` (backlog 13): scalar, and it is the whole cost for benzene (J + K
    showed no difference there). A blocked kernel over the stored quartet blocks. `src/drivers/stored_jk.cpp`.
  - R3. ECP projections (backlog 11): recomputed per primitive pair and not shared between the l+1 / l-1
    calls of the gradient. `src/integrals/ecp_kernel.cpp`. Not together with A2 in one wave if A2 still
    touches `src/drivers/ecp.cpp`.
  - R4. F3 under memory pressure: the ASan build `build\f3-asan` with a job memory limit, 20 repeats of
    `ref.test_one_electron_fast`. By day, no timing involved; haiku.
  - R5. Tidy `docs/optimization-backlog.md`: the "Open" table still carries the pre-wave text of entries 1, 3,
    4, 6, 11, 12 and 13 next to the newer sections. One row per entry, measured numbers only. Docs only.
  - R6. `ao_values` leftovers (backlog 1, 2): cart->sph for low l (8 % of the routine), derivative bounds in
    `ao_shell_radii`. Smallest gain, last.
- Not planned unless Lukas asks: F2 (sequential MKL calls for the metric root: bit-identical B, set-up 0.17 s
  instead of 0.045 s at n = 3000), removing the old worktrees listed under "Left over" (needs his word).

**The wave A–E below, started 14:20, time box 2 h (A and C 2.5 h).** Worktrees
`.claude\worktrees\agent-<id>`, branches `worktree-agent-<id>`: A ECP `af753ed35a013bd50` (opus), B B tensor
`aa4c836104ac9fd93` (sonnet), C `ao_values` `a6f826f30f0ea530a` (opus), D pnucp and high-l tests
`a3151b49e3942cc2e` (sonnet), E `StoredJK` `ab75fdb5c218a3bd8` (sonnet). The harness creates agent worktrees
from `origin/main` (5914ed0), not from the local `main`; each agent was told to fast-forward to f5cce77 first,
so take the diff base from `git merge-base main <branch>`. Each agent adds two wiring lines to
`bench/suite_scf.hpp` (include above `suite_scf`, call at its end): leave that file out of the diff and add
the lines by hand. Each keeps its old path as `drv::<name>_v0` for the same-binary A/B and writes
`AGENT_REPORT.md` (untracked) in its worktree root; a missing report means it did not finish. To merge one:
`git diff <base> <branch> -- . ':!bench/suite_scf.hpp' > p.patch`, `git apply --3way --whitespace=nowarn p.patch`,
wire the benchmark file, add the backlog and breaking-changes text from its report, `tools\verify3.ps1`,
commit. C's thread-count numbers were taken on a busy machine on purpose: its case is to be run in the quiet
timing run.

**The wave.** One wave of agents, each in its own worktree
from the current `main`, disjoint files, each with a same-binary old/new benchmark comparison in a NEW file
`bench\scf_cases_<topic>.hpp` (function `void scf_cases_<topic>(Ctx&)`, wired into the `scf` suite by the
coordinator at merge), each listing interface changes for `docs/breaking-changes.md` in its report:
- A. ECP speed (backlog 11, 12): screening per shell pair and centre from `opt.screening`, reuse of angular and
  radial work, a benchmark case; results unchanged within the stated bound. Files `src/integrals/ecp_kernel.*`,
  `src/drivers/ecp.cpp`. One indicative number: 186 ms against 47 ms for libecpint on RbH (30 functions, 1 thread).
- B. B tensor (backlog 4, 6; DUSK wishes W1, W2): transform integral blocks while they are in cache;
  `DensityFitter::half_transform_pairs`; a Q-range output. Files `src/drivers/density_fit.cpp`,
  `include/bite/density_fitting.hpp`, new test file. Measured: `b_tensor_packed` costs 2.0–2.1 times the bare
  integrals; in DUSK it is flat beyond 8 threads and 11–17 % of an RI SCF on sucrose.
- C. `ao_values` second pass (backlog 1): profile the vectorised code, the cart->sph step, and find why the
  CPU time summed over threads grows with the thread count in DUSK (1.25 s at 1 thread, 5.7 s at 24).
  File `src/core/ao_grid.cpp`.
- D. `pnucp` through shell-pair blocks with threading (backlog 9), tests for l = 7..9, and a
  `coulomb_4c_gradient` test for l >= 4 (backlog 10). Files `src/drivers/pnucp.cpp`, new tests. Sonnet.
- E. `StoredJK` (backlog 13): J as a packed matrix-vector product, the symmetric-input shortcut that `build_jk`
  has. File `src/drivers/stored_jk.cpp`.
While several agents build at once no timing counts. After all merges: one quiet timing run of everything
(overnight driver with the previous `bite_bench.exe` as base), update `docs/benchmarks.md` and the backlog, and
only then ask Lukas for the major push.

**Left over, safe to remove when Lukas agrees.** Worktrees and local branches of finished agents under
`.claude\worktrees\` (`agent-a26a…`, `a441…`, `a6d1…`, `a7cd…`, `a896…`, `ad25…`, `ae01…`, and `bench-base` =
b6bbdf1 with a pre-rename benchmark binary). All are merged except `worktree-agent-a26a3232bd72d66c4`
(libecpint as a test-only reference; kept unmerged on purpose, see STATUS). `build\t-bench-b\` holds a copy of
the benchmark binary of 1ba2e80.

---

## Sections 1–9: the first machine (2026-11-26)

Written 2026-11-26 by the coordinating session that ran the project from the first request to tag
`speed-4`. Results and findings are in `REPORT.md`.

`REPORT.md` is also published as a private artifact: https://claude.ai/artifact/9boo22hJDhbx3hUqqkPeAP
(only Daniel can open it unless he shares it). The page is generated from `REPORT.md`:
`py -3.11 tools\report\build_report.py REPORT.md tools\report\template.html <out.html>` (needs the
`mistune` module, which is installed), then publish `<out.html>` to that artifact URL. The chart
numbers at the top of the page are a list inside `build_report.py`; update them when the
benchmarks change.

## 1. State in one paragraph

`bite` (BITE, Basis-function Integral Engine; called `gtoint` until 2026-11-26) is a C++20 library for molecular integrals over contracted Gaussian
basis functions, in `D:\Claude_Integration`. All five steps of the approved plan are finished:
NoSpherA2 compiled, literature review, prototype checked against libcint, speed work, second
test/fix round. The repository is local only (`main`, 29 commits, tags `prototype-v0`, `speed-2`,
`speed-3`, `speed-4`; HEAD is one status commit after `speed-4`), the working tree is clean, no
agents or builds are running. Last full verification by the coordinator, on commit `8632ad7`:
default build 57/57 tests, shared build 58/58, OpenMP off + BLAS none 57/57, 0 warning lines.
Nothing is owed to the project owner right now. Wait for a request before starting new work.

## 2. Who you work for and how

The project owner is Daniel. His standing instructions (first message of the project, still valid):

- **You are coordinator and checker.** Subagents do the implementation and the grunt work. You
  write briefs, run the acceptance command yourself, and commit.
- **Use the cheapest model that fits the task.** Used so far: haiku for mechanical work (builds,
  log extraction, data conversion); sonnet for build system, I/O, tests, drivers, documentation;
  opus for numerics (Boys, recursions, SIMD kernels, screening, derivatives).
- **Do not read long output yourself.** Extract with scripts or `Select-String`. `tools\build.ps1`
  and `tools\run_bench.ps1` already print compact summaries and write full logs to files.
- **Budget:** at most 70 % of the weekly usage. Check usage before each wave of agents; start no
  new wave above 65 % of either weekly limit (all models, Fable). At the last check: 29 % all
  models, 16 % Fable (week resets 2026-11-29).
- **5-hour limit:** if it is nearly reached, create a one-time scheduled task at the reset time
  that resumes from `docs/STATUS.md`.
- **Ask as few questions as possible.** Blockers only Daniel can resolve go into `docs/STATUS.md`
  under "Open issues for Daniel"; continue with everything else.
- **Git:** local commits at verified milestones, nothing pushed, no remote. Commit messages end
  with the co-author line your session's instructions give.
- **NoSpherA2** (`D:\NoSpherA2_work`) may be edited freely, but the bite interface must not be
  tailored to it. libcint is a test and benchmark dependency only; it must never be linked into
  the shipped library (a ctest entry checks the symbols).
- **Platforms:** Windows first. Linux and macOS come "at a later time". On 2026-11-26 Daniel was
  offered a Linux build in WSL and answered "Not now". Do not start it unasked.

Decisions Daniel made during planning: scope extras are first derivatives, range-separated
Coulomb, and contracted drivers (no relativistic or spinor integrals); toolchain is an own
micromamba environment inside the project; interface is C++ plus a C ABI; MKL and Intel OpenMP
are allowed but must stay optional. The approved plan is at
`C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`. Its download approval covered:
micromamba and conda-forge packages, NoSpherA2 configure-time downloads, the doctest header, basis
sets from Basis Set Exchange, literature search. Anything else that downloads or installs needs a
new approval (this includes a newer CMake, Ninja or clang inside WSL).

What worked well in practice:

- One brief per agent with: goal, files it owns, files it must not touch, its own build directory
  (`-BuildDir build\<letter>-<name>`), one acceptance command, a report limit of 150–200 words.
- Agents in one wave own disjoint files. Two agents that edited the same header in parallel
  produced a temporarily broken tree once; let one finish, or give the shared file to one of them.
- Agent reports are claims. Re-run the acceptance command on the final tree before committing.
  One agent reported failures that came from another agent's half-edited tree.
- Agents sometimes send duplicate or late "finished" notifications. Check `git status` and running
  processes; if nothing changed, ignore them.
- Benchmarks are only comparable on an idle machine. Never benchmark while another agent builds.

## 3. Machine and toolchain

- Windows 11, i9-13900 (8 P-cores = logical CPUs 0–15, 16 E-cores = 16–31; AVX2, no AVX-512),
  128 GB RAM.
- Compiler: clang-cl 22.1.8 + lld in `.mambaenv\llvm`; MKL 2026.2 and intel-openmp in
  `.mambaenv\env` (both git-ignored; recreate with `cmake -P cmake/Bootstrap.cmake`, which
  downloads micromamba and installs `environment.yaml` and `environment-llvm-win.yaml`).
- Visual Studio 2022 Community supplies the SDK and linker environment. `tools\build.ps1` calls
  `vcvars64.bat` itself; a plain shell without it fails at `mt.exe`.
- CMake 3.26 and Ninja; doctest is vendored in `third_party/doctest`.
- `python` on PATH is Python 2.7. Use `py -3.11` (has numpy and scipy; no mpmath, no pyscf — the
  high-precision reference scripts use only the standard `decimal` module).
- The `.mambaenv\llvm` directory is deliberately not on the run-time PATH: its `libomp.dll` must
  never be loaded next to `libiomp5md.dll`.
- Compiler flags of note: `-ffp-contract=off`, no fast-math. Results are bit-identical for any
  thread count; keep it that way.
- WSL Ubuntu 22.04 exists with g++ 11.4 and cmake 3.22 (too old for the presets), no Ninja, no
  clang.
- `vctip.exe` (Visual Studio telemetry, started by the MSVC tools) can outlive a build by minutes.
  `tools\build.ps1` therefore waits only for the cmake/ctest process itself, not for its
  descendants (it used to hang; fixed 2026-11-26). If another script waits on a whole process
  tree and hangs after a build, a leftover `vctip.exe` is the likely cause.
- PowerShell tool quirk: `git commit` sometimes reports exit code 255 although the commit
  succeeded. Confirm with `git log --oneline -1`.

## 4. Commands

Build and test (the only entry point agents should use):

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
```

Options: `-BuildDir <dir>`, `-Target <t>`, `-Label <unit|properties|ref|golden|stress|install>`,
`-Filter <regex>`, `-Clean`, `-CMakeArgs "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE"`. ctest names are
`<kind>.<test file stem>`. A full default run takes about 3 minutes of test time.

The three configurations the coordinator checks before a commit that touches library code:

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-default -Test
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-shared -Test -CMakeArgs "-DBITE_BUILD_SHARED=ON"
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-noomp -Test -CMakeArgs "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE"
```

Expected: 57/57, 58/58 (the shared build adds `examples.python_ctypes`), 57/57.

Benchmarks (the script switches `BITE_BUILD_BENCH` on in the build directory and builds first):

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_bench.ps1 -BuildDir build\t-bench -Label mylabel -Suite all -Compare speed-4-all
```

Suites: `1e 2c 3c 4c micro batch mt deriv contracted all`; `-Pin <cpu>` pins a single-thread run;
`-Quick` shortens it. Results go to `bench/results/<label>.json`; only `baseline-prototype.json`
and `speed-*.json` are tracked. Ratio = bite time / libcint time, below 1 means bite is faster.

Other tools: `tools\regen_golden.ps1` (regenerate `data/golden` from libcint), `tools/boys_ref.py`,
`tests/stress/hp_ref.py`, `tests/stress/erfc_boys_ref.py`, `tools/ecp_nearcentre_ref.cpp` (high-precision
references; the last needs GCC or clang with libquadmath), `tools/gen_cart2sph.py`, `tools/gen_gauss_hermite.py`
(generated tables), `tools/libcint_check` (the independent libcint accuracy scan).

NoSpherA2: `D:\NoSpherA2_work\build_win.cmd configure|build`; 32 libcint tests pass there.

The `build\` directory holds about 65 old per-agent build trees (git-ignored, many GB). They can
be deleted; ask Daniel first if disk space is not a problem he raised.

## 5. Where things are

| Path | Content |
|---|---|
| `include/bite/` | Public API: `basis.hpp`, `basis_io.hpp`, `engine.hpp` (per-thread shell blocks), `drivers.hpp` (whole tensors, `ExecOptions`, `Screening`, `release_memory`), `derivatives.hpp`, `density_fitting.hpp`, `fock.hpp`, `bite.h` (C ABI), `bite.hpp` (umbrella) |
| `src/core` | Basis, shells, normalisation, `portability.hpp` |
| `src/math` | Boys function (scalar, SIMD, erfc variant `boys_erfc.*`), cart→sph, Gauss–Hermite tables, `simd.hpp` (widths 4/2/1), `linalg.*` (MKL or fallback) |
| `src/md` | McMurchie–Davidson pieces: E coefficients, Hermite R integrals, batched/scaled variants |
| `src/integrals` | Kernels per class, `pair_data.*` (shell-pair data), `workspace.hpp`, derivative kernels |
| `src/drivers` | Threaded drivers, `screening.*`, `parallel.hpp` (cost model, task scheduling), contracted 3c (J-engine), `jk_direct.cpp`, derivative drivers |
| `src/capi` | C ABI implementation, `capi_common.hpp` |
| `tests/unit`, `tests/properties` | No libcint needed |
| `tests/ref` | Comparison with libcint through `reference/libcint_adapter.*` |
| `tests/golden`, `data/golden` | Stored libcint results; run without libcint |
| `tests/stress` | `bite_stress`: random cases against a copy of the `prototype-v0` kernels (the oracle) |
| `bench/` | `bite_bench` and tracked results |
| `examples/` | C++, C, density fitting, gradient, Python ctypes; Fortran sketch (never compiled) |
| `data/basis` | Gaussian94 basis files from Basis Set Exchange |
| `docs/` | `STATUS.md` (resume file, keep current), `guide.md`, `conventions.md`, `migrating_from_libcint.md`, `literature.md`, `verification.md`, `benchmarks.md`, `libcint_accuracy_notes.md`, `implementation.md` (how every speed-up and screening works, with formulas and verbatim code), `pitfalls.md` (usage mistakes that give wrong numbers) |
| `tools/report/` | `check_excerpts.py` (verifies that the code excerpts in `implementation.md` and `pitfalls.md` are still verbatim source; run it after changing code those documents quote, and update line numbers), page generator for the report artifact |

Build options: `BITE_OPENMP` (OFF, SYSTEM, LLVM, IOMP), `BITE_BLAS` (NONE, MKL, ACCELERATE,
OPENBLAS), `BITE_ARCH` (portable, x86-64-v3, native), `BITE_BUILD_SHARED`,
`BITE_BUILD_TESTS`, `BITE_BUILD_BENCH`, `BITE_WITH_LIBCINT_REF` (default ON on Windows,
uses `D:/NoSpherA2_work/libcint` with NoSpherA2's clang-cl patch step, see
`cmake/LibcintRef.cmake`). Presets: `win-clang-release`, `win-clang-debug`, `win-clang-asan`;
`linux-clang-release`, `linux-gcc-release`, `macos-clang-release` exist but were never configured.

## 6. Conventions that must not change silently

Full text: `docs/conventions.md`. Golden data, the C ABI and every test depend on these.

- Kernels integrate unnormalised cartesian primitives times an internal coefficient. Spherical
  functions are r^l Y_lm with orthonormal real Y_lm, m = −l … l. Cartesian order is
  lexicographic.
- Output is row-major in argument order, last index fastest; operator and derivative components
  come first; inside a shell, contraction is the slow index and the angular index the fast one.
  (ab|P) is `[mu][nu][P]`.
- Nuclear attraction is −Σ q_C / |r − R_C|.
- `omega`: 0 gives 1/r, positive gives erf(ω r)/r, negative gives erfc(|ω| r)/r (libcint's sign).
- Shell letters are `SPDFGHIKLMN` (no J; K is l = 7, L is l = 8). In a basis file, `L` with three
  columns is an SP shell, with two columns it is l = 8; `SP` is always an sp shell.
- Screening: rigorous Schwarz bound, default threshold 1e-14; `Screening::off()` is exact.
- C ABI: one thread-local `bite_last_error()`; every driver is
  `(handles, parameters, input arrays with exact lengths, double* out, int64_t nout, const bite_exec_options* opts)`;
  `opts = NULL` means defaults; `out = NULL, nout = 0` is a size query; counts, indices and sizes
  are `int64_t`; `int` only for status, l, per-shell counts, Z, threads, enums.
- The library keeps per-thread workspaces (up to 64 MiB each), a pair-data pool (256 MiB) and a
  4c scratch buffer (up to 512 MiB) between calls; `bite::release_memory()` /
  `bite_release_memory()` frees them.

## 7. Results to know (details in `REPORT.md` and `docs/benchmarks.md`)

Single thread, time relative to libcint with its optimiser: one-electron 0.13–0.89, (P|Q)
0.83–0.87, (ab|P) 0.43–0.62, three-centre overlap 0.62, (ab|cd) 0.43–0.56. Density-contracted
three-centre drivers are several times faster than a libcint loop. J+K build 0.66–0.85 of libcint.
Agreement with libcint and the oracle is 1e-10 relative or better for every class
(`docs/verification.md`).

Still slower than libcint: single uncontracted high-l blocks called through the engine,
(dd|f) 1.37 and (ff|g) 1.03; the same blocks for `int3c2e_ip1`, 1.72 and 1.97 (the derivative
pair data is set up per call; the drivers do not have this cost).

## 8. Open items, in the order I would take them if asked

None of these has been requested. Do not start them without a request from Daniel.

1. **Linux.** Install a current CMake, Ninja and clang in WSL (needs approval), configure
   `linux-gcc-release` and `linux-clang-release`, run the whole suite including the libcint
   reference tests (libcint must be built there through the FetchContent fallback in
   `cmake/LibcintRef.cmake`, which has never run). So far only a direct g++ 11 build of
   unit, properties and golden tests ran in WSL (30/30).
2. **macOS, OpenBLAS, Accelerate, ARM64.** Never run. ARM64 passed a syntax-only compile; the
   SIMD code was only executed on x86 at widths 4, 2 and 1. `BITE_BLAS=OPENBLAS` and
   `ACCELERATE` only link the library: `src/drivers/linalg.cpp` calls MKL or the built-in
   routines, so the cblas/LAPACK calls still have to be wired for them.
3. **C options struct.** A zero-initialised `bite_exec_options` is accepted and means screening
   off (`BITE_SCREEN_OFF` is 0); any positive threshold is accepted unchecked. Documented in
   `docs/pitfalls.md` (A1). A size or version field would catch it but changes the ABI; Daniel
   has not been asked.
4. **Speed.** Derivative pair-data set-up for single-block `ip1` calls; `build_jk` 8-thread
   efficiency (64–74 %, the loss is inside the chunk work, no simple fix was found); a batched
   three-centre overlap list entry like the one (ab|P) has.
5. **Numerics.** The full (10,10|10,10) block was not compared (the oracle is too slow; one l = 10
   block per class agrees to 4e-13). erfc with ω² far above the exponents at high angular momentum
   loses digits in the McMurchie–Davidson contraction itself; documented in
   `docs/verification.md`, no fix attempted.
6. **C++ API details left as they are:** `int natom` and atom indices versus `size_t`; Engine
   `overlap(a,b,c)` versus driver `overlap_3c`; argument order of `fit_density`; `ShellPair` as
   `uint32_t`; no `[[nodiscard]]`. Change only if Daniel asks; each one breaks source
   compatibility.
7. **Name.** Settled on 2026-11-26: BITE, namespace `bite`, C prefix `bite_`, CMake `bite::bite` and
   options `BITE_*` (renamed from the placeholder `gtoint` in one commit).
8. **Fortran example** in `examples/fortran_overlap` was never compiled (no Fortran compiler on
   the machine).

For Daniel's information, no action in bite: libcint's `int3c1e_sph`, which NoSpherA2 uses,
loses accuracy with angular momentum (up to about 5e-4 relative on some (6,1,7) blocks), see
`docs/libcint_accuracy_notes.md`.

## 9. Before you change code

- Run the default suite first to confirm the starting point (57/57).
- For every speed change: full tests, then a benchmark with `-Compare speed-4-all` on an idle
  machine. Keep the generic prototype kernels in `tests/stress` as the oracle; do not "optimise"
  them.
- For every numerics change: `-Label stress`, `-Label ref`, `-Label golden`. If golden data
  changes, find out why before regenerating it.
- Update `docs/STATUS.md` at every milestone: it is what a restarted session reads. Tag states
  that have a complete benchmark set (`speed-N`).
- Persistent notes of the previous coordinator are in
  `C:\Users\Daniel\.claude\projects\D--Claude-Integration\memory\` (`coordinator-workflow.md`,
  `gtoint-project.md`); the full transcript is
  `C:\Users\Daniel\.claude\projects\D--Claude-Integration\1e41a972-48b1-46e0-9f3a-306e85d6e1e7.jsonl`
  (very large; search it, do not read it).
