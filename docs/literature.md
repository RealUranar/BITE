# Molecular integrals over contracted Gaussians: literature review for library design

Scope: CPU (x86 AVX2, ARM NEON, OpenMP) evaluation of 1e integrals (overlap, kinetic, nuclear attraction, multipoles), 2c (P|Q) and 3c (ab|P) Coulomb integrals for density fitting (DF/RI), 3c overlap, 4c ERIs, first derivatives, erf/erfc range-separated kernels, and density-contracted drivers (J builds, RI fitting vectors). Angular momentum goes up to l = 6 on orbital shells and l = 8 on auxiliary shells. Every reference was checked against a publisher, Crossref, arXiv or repository record in November 2026; references that could not be checked were left out.

Notation: L is the total angular momentum of an integral class, K the contraction degree per shell, and n_R = ⌊L/2⌋+1 the number of Rys roots. At the target limits, (ii|ii) has L = 24 (13 roots, Boys order m ≤ 24, or 25 for gradients), and (ii|l) with an l = 8 auxiliary has L = 20 (11 roots, m ≤ 21 for gradients).

---

## 1. Established recurrence schemes

**McMurchie–Davidson (MD)** [2] expands each Gaussian product overlap distribution in Hermite Gaussians using expansion coefficients E^{ab}_t, and evaluates the Coulomb kernel through Hermite integrals R_{tuv}. Those integrals come from a simple recursion seeded by Boys functions F_m(T) [1]. One-electron integrals (overlap, kinetic, multipole) fall out of the E coefficients alone. Nuclear attraction, (P|Q), (ab|P) and (ab|cd) all share the R_{tuv} machinery. The Hermite form has three properties that matter for this library. First, the bra and ket only interact through R, so either side can be contracted with coefficients, or with a density matrix, before the R step. Second, differentiating with respect to a pair centre only increments a Hermite index [39]. Third, solid-harmonic combinations map directly onto Hermite functions [39, 40]. The weakness is the Hermite→Cartesian back-transformation. Done naively per primitive quartet it costs about O(L^8), because a (ll|ll) class has ((l+1)(l+2)/2)^4 Cartesian components.

**Obara–Saika (OS)** [3, 4] gives vertical recurrence relations (VRR) that build angular momentum on primitive integrals from auxiliary integrals [0]^(m), together with an electron-transfer relation. Ahlrichs re-derived the scheme algebraically for a general two-electron operator g(r12) [36], which matters for erf/erfc kernels.

**Head-Gordon–Pople (HGP)** [5] observed that the horizontal recurrence relation (HRR), which moves angular momentum from centre A to centre B, does not depend on exponents. It can therefore run after contraction. The VRR builds (e0|f0) classes at primitive level, and the O(L^8)-sized HRR runs once per contracted quartet. This "contraction-level transfer" is why HGP-type schemes (the libint family [20]) are so strong for low-L, highly contracted shells. Gill, Head-Gordon and Pople extended the approach to n-th derivatives [6]. **PRISM** [7] generalises the idea. It treats the MD-like and HGP-like paths as a family of routes that differ in where contraction happens, and picks a route per class from K and L. Its key lesson is that the best algorithm depends on (K, L), so no single path is optimal everywhere. Gill, Johnson and Pople [8] gave the efficient [0]^(m) generation that these schemes rely on.

**Rys quadrature** [9–11] writes each primitive ERI exactly as an n_R-point Gauss quadrature of products of 1D integrals I_x I_y I_z. Each Cartesian integral then costs about 3n_R multiply-adds per primitive quartet, and memory use is minimal. Lindh, Ryu and Liu [12] reduced the multiplication count and combined Rys with contraction-level transfer. Dupuis and Marquez [13] added HGP-style transfer and Gill–Head-Gordon–Pople scaling for highly contracted sets. Rys scales well with L and is the native method for derivatives and arbitrary kernels, but every primitive quartet needs n_R roots and weights.

**Pople–Hehre axis switch** [14] rotates each quartet into a local frame where many coordinates vanish. It suits sp shells with large K but not vectorised high-L code.

Cost summary: for low L and large K (for example, contracted s/p shells in def2 or cc-pVXZ), the work that grows with K⁴ dominates, so schemes that minimise primitive-level work and move transfer and transformation to contracted level win (HGP, or MD with early Hermite contraction). For high L and small K (polarisation shells, uncontracted auxiliaries), the per-integral cost and the memory traffic of intermediates dominate. In that regime Rys and matrix-form MD [24, 26] do well, and OS/HGP intermediate arrays grow large [23].

**Consequence for this library:** Structure every algorithm explicitly as primitive stage → contraction → transfer/transformation, so that the contraction point can be moved per class (the PRISM insight). The generic prototype can use MD everywhere. It must, however, contract E coefficients (bra/ket Hermite densities) at shell-pair level, not after the Cartesian back-transformation, or it will be badly slow for contracted s/p shells.

---

## 2. Boys function and Rys roots/weights

The standard CPU recipe is to compute F_{m_max}(T) by a 6-term Taylor expansion around tabulated grid points (spacing about 0.1), get the lower orders by downward recursion F_{m−1} = (2T F_m + e^{−T})/(2m−1), and switch to the asymptotic form F_m(T) ≈ (2m−1)!!/2^{m+1} · √(π/T^{2m+1}) above a threshold that grows with m [8, 15]. Downward recursion is stable for all T. Upward recursion from F_0 = √π erf(√T)/(2√T) is stable only for large T, so it fits the asymptotic branch. Weiss and Ochsenfeld [15] derived rigorous error bounds and optimised grid spacing and expansion order. Their parameters guarantee a stated absolute accuracy with minimal table size, so a Taylor table can be tuned rigorously rather than by trial.

Recent work targets SIMD and GPU hardware, where table lookups are irregular memory accesses:
- Beylkin and Sharma [16] approximate the integrand by sums of exponentials. Their method works for real and complex arguments and is competitive with table methods.
- Laikov [17] gives a single closed-form global approximation, valid for all T, that needs only exp, a few arithmetic operations, divisions and square roots. It is explicitly designed for vectorised computation.
- Vikhamar-Sandberg and Repisky [18] combine rational minimax approximations in two regions with an asymptotic region and with up/down recursion, for F_0 to F_32. They use no tables, aim for 5·10⁻¹⁴ absolute error, and target throughput-bound hardware.
- DiCenso, Laqua and Head-Gordon [49] describe SIMD vectorisation and memory management of the Boys function inside generated 3c-1e kernels on CPUs.

This matters for the library because of gathers. AVX2 has gather instructions, but they are slow relative to arithmetic. NEON has none, so a per-lane table lookup becomes scalar loads.

**Rys roots/weights.** Classic codes use piecewise polynomial or rational fits for small n_R and a general route through the moments, F_m(T), followed by orthogonal-polynomial construction for larger n_R. The libcint source tree has polynomial-fit tables (polyfits.c), a Wheeler-algorithm path (rys_wheeler.c), a generic root finder, and separate tables for short-range (erfc) roots [19]. The libcint README warns that its Rys-root functions "might be numerically unstable for nroots > 10." At the target L that is 11–14 roots, so this limitation is directly relevant. The moment-based approach loses accuracy quickly as n_R grows, so stable high-order roots need extended-precision construction offline, or many fitted intervals.

**Consequence for this library:** For the prototype, use a Weiss–Ochsenfeld-tuned Taylor table for F_{m_max} (m_max ≤ 26), downward recursion, and an asymptotic branch with upward recursion. For the SIMD path, evaluate F_{m_max} without tables and branch-free (Laikov-type closed form or minimax rational per region with lane blends), then run downward recursion with a vectorised exp. Keep the Taylor table as the reference and for scalar fallback. Verify the vector path against it, and against a multiprecision oracle, to about 1e-14 absolute over T ∈ [0, 10³] and all m. Do not make Rys the main 4c engine unless roots for n_R ≤ 14 (more for derivatives) are generated offline in extended precision.

---

## 3. Existing libraries and what makes them fast

- **Libint2** [20] (current release 2.13.1, 2026) generates OS/HGP code for each angular-momentum class at configure time. It precomputes shell-pair data, applies HRR at contracted level and does cart→sph at the end, and has a mature interface for many operators (multipoles, erf/erfc, Yukawa, derivatives). Its main execution model is one shellset at a time, and it is the baseline that most recent papers beat.
- **libcint** [19] uses Rys quadrature for all integral types, with an operator-composition front end that produces arbitrary derivative and relativistic operators from a small set of primitives. It handles **general contraction** natively: one primitive pass feeds every contracted function sharing those exponents. That is much cheaper than treating a generally contracted ANO shell as several segmented shells. The README gives basic ERIs up to l = 7 and lower limits for high-order derivatives. Range-separated Coulomb is built in, with SR integrals computed directly rather than as full minus LR. **qcint**, its GPL branch, adds SSE3/AVX/AVX2/AVX-512 paths for a stated 5–50% gain. It has no NEON path.
- **Simint** [21] generates OS code that vectorises across primitive quartets (horizontal vectorisation) and reports 2–4× gains from AVX over scalar. Huang and Chow [22] showed that batching shell quartets of the same class to fill vectors gives up to 270% more speed. SIMD lanes therefore need batches across shells, not just across the primitives of one quartet, which leave lanes idle when K is 1–3.
- **LibintX** (Asadchev and Valeev) is the most relevant recent precedent:
  - Memory-efficient OS for 3c integrals uses multi-quanta recurrences, register-resident intermediates and compile-time C++ kernel generation, on CPU and CUDA up to L = 6 [23].
  - Matrix-form MD for high-L 4c integrals on GPUs: four l = 6 functions run more than 1000× faster than single-core Libint, at about 50% of V100 peak [24]. This is extended to 3c and 4c MD on GPUs [25].
  - A CPU version [26] uses std::simd over variable-sized batches of shellsets. It reaches up to 50% of FP64 peak on AVX2, AVX-512 and NEON, and is up to 30× faster than Libint's one-shellset-at-a-time OS schemes. It does this without explicit code generation, deliberately trading extra FLOPs for higher instruction throughput.
- **ORCA SHARK** [27] reformulates MD so the work maps onto matrix operations, with per-pair Hermite data. It is benchmarked against Libint on x86 and Apple M1 Max.
- **GPU codes** (TeraChem-style MD strategies [28], QUICK's OS/HGP [29], uncontracted Rys up to g [30], arbitrary-L RI-HF [31], GPU4PySCF [32, 33]) run the CPU lessons at larger scale: sort work by class, put pair data in SoA form, keep intermediates in registers, and contract early.
- **Code generation.** RECURSUM [34] (2026 preprint) generates C++ from recurrence specifications. It reports beating libint2 on 12 of 14 Cartesian 4c classes and a 9.8× gain over hand-written MD Hermite-coefficient code. This shows that compile-time unrolled, class-specialised kernels pay off, whether they come from a generator or from C++ templates. A 2026 pedagogical review [64] covers the standard derivations.

Data layouts that recur across these libraries: precomputed shell-pair lists stored as SoA, holding P, ζ, the prefactor K_ab, extents, and per-primitive-pair E coefficients or OS prefactors; pairs sorted by (la, lb) class and screened before quartet formation; cart→sph applied at the latest contracted point, except for auxiliary shells, which are best handled as solid harmonics from the start (Section 4).

**Consequence for this library:** Use Libint2 as the correctness oracle (and libcint for general contraction and erfc). Follow the LibintX CPU design: class-sorted SoA pair data, batching of many shellsets per kernel call, a width-agnostic SIMD abstraction covering AVX2 (4 lanes) and NEON (2 lanes), and compile-time L specialisation through templates. Support general contraction from day one by contracting at pair level into multiple contracted functions.

---

## 4. Density-fitting-specific integral schemes

Robust DF in the Coulomb metric [43] with standard RI-J auxiliary sets [44] needs (P|Q) and (ab|P). Because the ket is a single centre, the 3c problem is much simpler than the 4c one:
- **Ahlrichs** [35] showed that the VRR building angular momentum on the auxiliary reduces to a two-term relation, and that the electron-transfer step disappears. The 4c machinery therefore collapses to "build (e0|P) by simplified VRR, then bra HRR".
- **Samu and Kállay** [37] benchmarked OS, MD, GHP and Rys variants for 3c ERIs over solid-harmonic Gaussians up to (hh|i). They found Ahlrichs' simplified OS ("OS1") is the most cost-effective in most shell triplets. MD beats it only for (ss|p), and narrowly. GHP or Rys win only in a few special cases. Transforming the auxiliary to solid harmonics before the HRR reduces work. Class-specific code was about 3× faster than their generic OS1. Operation counts favour HRR at contracted level, but doing HRR at primitive level usually ran faster in practice because of better prescreening and memory layout. Their follow-up on first derivatives [38] found that computing all derivatives of a shell triplet together gives close to an order-of-magnitude speedup with prescreening.

**Solid-harmonic/Hermite routes.** Dunlap [42] analysed 3c GTO integrals with solid spherical harmonic angular parts. Reine, Tellgren and Helgaker [39] exploited the equivalence between solid-harmonic Gaussians and Hermite Gaussians, so differentiation simply increments Hermite indices. They report particular efficiency for 2c and 3c integrals. Giese and York [41] derived contracted auxiliary integrals and derivatives as combinations of at most five auxiliary integrals, beating a Cartesian route. Golze et al. [40] evaluate 2c integrals over contracted SHGs, including range-separated operators, up to three orders of magnitude faster than OS for high L and high contraction. LibintX's 3c MD [25] and memory-efficient 3c OS [23] are the modern vectorised and GPU embodiments.

**J-engines and density-contracted drivers.** Ahmadi and Almlöf [45] and White and Head-Gordon [46] contract the density matrix into the bra Hermite expansion, so J is built without forming individual integrals. In MD terms, the bra pair density D_ab E^{ab}_{tuv} is summed into a Hermite density ρ_{tuv}, and only the R tensor contraction remains. The same identity gives the RI fitting vector γ_P = Σ_ab (P|ab) D_ab and the back-transformation J_ab = Σ_P (ab|P) c_P without storing (ab|P). Neese's split-RI-J [47] reorganises RI-J around shell-pair Hermite intermediates and gains most for large basis sets. RIJCOSX [48] combines it with semi-numerical exchange.

Semi-numerical exchange (COSX [48]; vectorised sn-K [49]) replaces 4c exchange integrals with nuclear-attraction-type 3c-1e integrals at grid points, so a fast vectorised (ab|r_g⁻¹) kernel is worth having.

**Consequence for this library:** Provide two 3c paths. (i) To materialise (ab|P) for RI tensors, use Ahlrichs-style simplified VRR on solid-harmonic auxiliaries followed by bra HRR, with class specialisation, as the optimised kernel. MD is acceptable for the prototype, but the literature [37] says it is slower for explicit 3c tensors. (ii) For γ_P and J_ab, use MD/Hermite J-engine contraction: fold the density, or the fitting coefficients, into Hermite pair intermediates and never form (ab|P). Use a direct SHG/Hermite route for (P|Q) [39, 40].

---

## 5. Screening and approximations

- **Cauchy–Schwarz** [50]: |(ab|cd)| ≤ Q_ab Q_cd with Q_ab = (ab|ab)^{1/2}. It is a rigorous upper bound that is cheap and needs only O(N²) diagonal integrals, but it ignores the 1/R decay between bra and ket. Combined with the density (max|D| over shell blocks), it gives density-weighted screening for direct J/K.
- **Primitive-pair and extent screening**: drop primitive pairs whose K_ab·(normalisation) falls below a threshold, and define pair extents from the Gaussian decay. This is non-rigorous but tightly controlled, and it is essential with diffuse functions and large K.
- **MBIE and QQR** (Ochsenfeld group): multipole-based rigorous bounds [51], then QQR [52], which divides the Schwarz product by the distance between charge centres (corrected by extents) when the charge distributions are well separated. QQR is not a rigorous bound. The authors argue that "reliable tightness" matters more than rigour, and it saves up to about 2× on exchange integrals for large systems.
- **Distance-including Schwarz-type bounds and CSAM-type estimates** [53]: rigorous and non-rigorous distance-dependent estimates that do not need well-separated distributions. They also cover short-range and F12 operators, and the non-rigorous version nearly matches exact screening.
- **Integral partition bounds** [54]: rigorous and general bounds for 1e, 2e and many-electron integrals, built by partitioning the integrand. They are tighter than Schwarz and give an explicit error guarantee.
- **3c distance-dependent estimator** (Hollman, Schaefer, Valeev [55]) is piecewise. It uses Schwarz (Q_ab Q_P) when bra and ket extents overlap. Beyond that distance it uses a multipole-like decay ∝ β_{l_P}(ζ_P)/R^{l_P+1}, scaled either by the bra overlap S_ab or by Q_ab, with the switch controlled by a parameter. It is not a rigorous bound: the worst-case underestimate depends on the basis and is controlled by two parameters (well-separatedness ϑ_ws and the S/Q switch ϑ_SQ). In their tests it removed most of the Schwarz overestimation. Valeev and Shiozaki [56] extended it to 2c integrals and corrected it for contracted kets. Ye and Berkelbach [57] derived analogous tight estimators for 2c and 3c erfc-attenuated integrals.
- **Far field**: CFMM [58] replaces well-separated Coulomb interactions with multipole expansions, giving linear-scaling J. Its error is controlled by multipole order and well-separatedness, and it is worth doing only above a few thousand basis functions.
- **Context**: local DF domains [59] (error controlled by domain size), Cholesky [60] (rigorous threshold) and THC [61] sit above the integral layer, but they need fast diagonal (ab|ab) and column (ab|cd) evaluation.

**Consequence for this library:** Screen in three tiers: (1) primitive-pair cutoff when building pair lists; (2) Schwarz Q_ab, Q_P as the rigorous default, multiplied by density blocks in direct drivers; (3) for 3c, the Hollman–Schaefer–Valeev SQV_l estimator with the Valeev–Shiozaki contracted-ket fix (or Ye–Berkelbach for erfc), selectable and off by default for validation. Report the thresholds actually used in the API, and test the worst-case underestimation on standard basis/auxiliary pairs.

---

## 6. Range-separated and other kernels

For erf(ωr)/r, every Coulomb integral keeps its form with an effective exponent: with ρ the reduced exponent of the bra–ket pair and κ = ω²/(ω²+ρ), the auxiliary integrals become κ^{1/2+m} F_m(κT) times the usual prefactor. In MD this is a scaling inside R_{tuv}. In OS/HGP it modifies [0]^(m) [36]. In Rys it rescales roots, or uses roots for the modified weight. Gill and Adamson [62] give a broader family of attenuated operators. erfc is the full integral minus erf, but forming the difference cancels badly for large ω or diffuse pairs. libcint therefore computes SR integrals directly, with dedicated SR Rys-root tables (sr_roots*.dat, sr_rys_polyfits.c) [19], and documents SR errors of about 1e-10 that are an order of magnitude better than subtraction. Short-range integrals decay as a Gaussian rather than as 1/R, so distance-based screening [53, 57] removes far more erfc work than Schwarz does. Golze et al. [40] handle range-separated 2c SHG integrals in the same framework.

**Consequence for this library:** Implement the operator as a "Boys transform" policy (Coulomb, erf(ω), erfc(ω), later Yukawa or Gaussian geminal), applied inside the single [0]^(m)/R_{000}^(m) seed routine, so every kernel inherits it. For erfc, evaluate the SR seed directly as F_m(T) − κ^{m+1/2}F_m(κT), with a series or quadrature fallback when the difference cancels, and test it against high-precision references. Pair it with Ye–Berkelbach 3c screening.

---

## 7. Derivative integrals

Translational invariance removes one centre: Σ_centres ∂/∂X = 0. A 4c gradient therefore needs explicit derivatives on only 3 centres (9 of 12 components), a 3c gradient on 2 centres, and a 2c gradient on 1. In **MD** the bra Hermite functions are derivatives of spherical Gaussians centred on P, so ∂/∂P_x raises t by one. The relative-coordinate derivative goes through derivatives of the E coefficients [39, 63]. Reine et al. show that differentiated and undifferentiated integrals share one scheme [39]. In **OS/HGP/Rys**, raising/lowering ∂φ_a/∂A_x = 2α φ_{a+1_x} − a_x φ_{a−1_x} needs L+1 classes, and the 2α weighting must be applied at primitive level, which pushes part of the HRR inside the contraction loop [6]. Helgaker and Taylor [63] reduce the cost with a change of variables. Samu and Kállay [38] found that computing all centres' derivatives of a 3c shell triplet together, with shared intermediates and prescreening, gives about an order of magnitude over naive per-component evaluation. Expect gradient integrals to cost a small multiple of the energy integrals of the same class, which grows with L. This is an engineering estimate, not a figure from the cited papers. Contracting the gradient directly with density, or with the RI coefficients in J-type drivers (∂J/∂X = Σ D ∂(ab|P) c_P), avoids storing derivative integrals entirely.

**Consequence for this library:** Design the Hermite/E data structures so that a "derivative order" template parameter adds one Hermite index and the E-coefficient derivatives. Apply translational invariance in the drivers, not the kernels. For the optimised OS 3c path, generate derivative kernels that emit all centres at once. Always provide density-contracted gradient drivers (J/RI-J gradients) so that derivative integrals are never stored.

---

## 8. Hardware-oriented practice (2015–2026)

- **SIMD across primitives vs across shell quartets.** Vectorising inside one contracted quartet (simint-style [21]) leaves lanes idle when K is small, which is common for polarisation and auxiliary shells. Batching many shellsets of one class [22, 26] fills lanes at any K, and the batch length becomes a tuning knob. LibintX's CPU MD [26] showed that FLOP-optimal schemes are not throughput-optimal: regular, branch-free, FMA-dense loops reach about 50% of peak on AVX2 and NEON.
- **Batching by angular-momentum class.** Sort shell pairs by (la, lb) and quartets or triplets by class. Run one kernel instantiation per class over SoA batches. This also enables compile-time unrolling [23, 34].
- **Memory layout and alignment.** Use SoA pair data with 64-byte alignment (cache line; AVX2 needs 32 bytes, NEON 16 bytes) and pad batches to a multiple of the vector width. Keep intermediates sized for L1/L2 (see the register and memory discipline in [23]). Avoid gathers: NEON has none, and AVX2 gathers are slow, which affects Boys tables (Section 2).
- **Threading and scheduling.** Use OpenMP over class-sorted task chunks, with an a-priori cost estimate per chunk (K⁴ · class cost · surviving fraction) ordered longest-first, under schedule(dynamic) or explicit tasks. Hybrid P/E-core CPUs (current Intel client parts, Apple M-series, Arm big.LITTLE) make static schedules imbalanced, so prefer dynamic scheduling, small chunks near the end, and thread-private accumulators (J, γ_P, gradients) with a deterministic reduction. Note that AVX-512 is not available on hybrid Intel client chips, which confirms AVX2 as the x86 baseline.
- **FMA and reproducibility.** Contracting to FMA, and differences in vector width between AVX2 and NEON, change rounding at the 1e-16 relative level. Thread-order-dependent reductions change sums at the screening threshold level. Do not use -ffast-math, because reassociation and loss of NaN/Inf semantics break the Boys asymptotics and screening. Fix -ffp-contract policy per build. Make reductions deterministic: a fixed task→buffer mapping and a fixed-order tree reduction. Test with tolerances (about 1e-12 absolute for integrals) rather than bitwise equality across ISAs.

**Consequence for this library:** Build on a width-agnostic SIMD layer (std::simd when C++26 toolchains allow, otherwise a thin wrapper). Make "class × batch of SoA pairs" the unit of work. Use dynamic, cost-ordered OpenMP scheduling with private accumulators and deterministic reduction. Use a strict FP policy (no fast-math, explicit FMA policy) and run cross-ISA tolerance tests in CI.

---

## 9. Synthesis

| Integral class | (a) Correctness-first generic prototype | (b) Optimised version | Justification |
|---|---|---|---|
| Overlap, kinetic, multipoles (1e, 2c) | MD E-coefficients, any L | MD E-tables per SoA pair batch, SIMD across pairs; kinetic and multipoles from shifted E indices | Cheap; MD natural; shares pair data [2, 26] |
| Nuclear attraction / point charges / grid (3c-1e) | MD with R_{tuv} per nucleus | MD with Hermite-contracted pairs, SIMD across pairs × centres, vectorised Boys; also used for COSX/sn-K grids | Bra contraction before R; batched [26, 49] |
| (P\|Q) 2c Coulomb | MD over SHG aux | Direct SHG/Hermite 2c kernel [39, 40]; cost negligible | High L (≤ 8), low K: Hermite/SHG wins |
| (ab\|P) explicit 3c | MD (bra E-contracted, aux in SH form) | Ahlrichs simplified VRR + bra HRR, aux transformed to SH early, class-specialised, SIMD across ab-pair batches [35, 37] | OS1 fastest in most classes [37]; MD only for (ss\|p) |
| Density-contracted 3c (γ_P, J_ab, RI-J gradients) | MD J-engine: fold D or c_P into Hermite pair densities | Same, batched, with SQV_l screening | Never form (ab\|P) [45–47] |
| 3c overlap (abc) | MD/Gaussian product | OS 3-centre overlap recurrence [3] or MD, class-specialised | Trivial cost; pick simplest vectorisable route |
| 4c ERI (ab\|cd) | MD with pair-level Hermite contraction | **Batched SIMD MD** (matrix form, Hermite contraction on both pairs, compile-time L); optional HGP-generated kernels for a few low-L high-K classes if benchmarks show a gain | See below |
| erf/erfc | Boys-transform policy | Same; direct SR seed + SR screening [57] | One seed routine for all kernels [19, 36] |
| First derivatives | MD Hermite index increment + translational invariance | Same; OS 3c path emits all centres at once [38] | [38, 39, 63] |

**Fast 4c path: stay with MD, but batched and pair-contracted.** The only published CPU study on exactly the target ISAs [26] reaches up to 50% of FP64 peak on AVX2 and NEON with MD, up to 30× faster than Libint's generated OS/HGP one-shellset kernels. SHARK [27] also shows that MD is competitive on x86 and Apple silicon. MD shares its data structures, Boys seed, erf/erfc policy and derivative mechanism with the 1e, 2c and J-engine paths, which matters at l = 6 and 8 where code size explodes.

HGP keeps a real operation-count advantage for contracted low-L quartets (s/p shells with K ≥ 3) [5, 7]. That justifies optional generated kernels for perhaps L ≤ 4 classes, but only after the batched MD path exists and benchmarks show the gain. Rys [9–13] is not recommended as the primary engine: it needs 11–14 roots at the target L (more for gradients), where documented root generation becomes unstable [19], and its 3n_R-FMA-per-integral assembly reuses data poorly.

**Ranked optimisations vs a naive MD implementation (largest expected gain first):**
1. **Screening** (primitive-pair cutoff, Schwarz, SQV_l 3c, density weighting): asymptotic reduction from O(N⁴) to roughly O(N²), and from O(N³) toward O(N²) for 3c [50, 55].
2. **Contraction-level transfer**: contract E coefficients and Hermite densities at pair level and do Hermite→Cartesian/SH once per contracted pair or quartet. This saves about K²–K⁴ on contracted shells [5, 7].
3. **Density-contracted drivers** (J-engine, γ_P, J_ab, RI-J gradients): remove the integral back-transformation and storage entirely [45–47].
4. **Class batching + SIMD across shellsets** with SoA pair data: about the vector width (4×/2×) plus ILP. Up to 30× combined with items 5–6 [22, 26].
5. **Compile-time class specialisation** (templates or generator): unrolled recurrences and register-resident intermediates, about 3× [23, 34, 37].
6. **Early spherical transformation** and SH auxiliaries: up to (28/13)^n fewer components per i-index (45/17 per l = 8 aux) [37, 39].
7. **Fast vectorised Boys** (one F_{m_max}, table-free, downward recursion) [16–18]. Boys evaluation becomes a major part of runtime once items 2 and 4 are done.
8. **Load-balanced threading**: cost-ordered dynamic scheduling, private accumulators, NUMA- and P/E-aware chunking. This mostly matters on hybrid CPUs and for strongly skewed class costs. The gain is workload-dependent and not quantified in the cited literature.

**Consequence for this library:** The default plan is mostly confirmed, with three corrections. (i) Explicit (ab|P) should get an Ahlrichs-OS optimised kernel; MD stays for density-contracted 3c drivers and for the prototype. (ii) The Taylor-table Boys function is right for the prototype and scalar path, but the SIMD path should use a table-free evaluation (no NEON gathers). (iii) HGP low-L 4c kernels are an optional, benchmark-gated specialisation; the main 4c speedup comes from batched SIMD MD with pair-level contraction.

---

## 10. References

1. S. F. Boys, Electronic wave functions I. A general method of calculation for the stationary states of any molecular system, *Proc. R. Soc. Lond. A* 200, 542 (1950). doi:10.1098/rspa.1950.0036
2. L. E. McMurchie, E. R. Davidson, One- and two-electron integrals over Cartesian Gaussian functions, *J. Comput. Phys.* 26, 218 (1978). doi:10.1016/0021-9991(78)90092-X
3. S. Obara, A. Saika, Efficient recursive computation of molecular integrals over Cartesian Gaussian functions, *J. Chem. Phys.* 84, 3963 (1986). doi:10.1063/1.450106
4. S. Obara, A. Saika, General recurrence formulas for molecular integrals over Cartesian Gaussian functions, *J. Chem. Phys.* 89, 1540 (1988). doi:10.1063/1.455717
5. M. Head-Gordon, J. A. Pople, A method for two-electron Gaussian integral and integral derivative evaluation using recurrence relations, *J. Chem. Phys.* 89, 5777 (1988). doi:10.1063/1.455553
6. P. M. W. Gill, M. Head-Gordon, J. A. Pople, Efficient computation of two-electron-repulsion integrals and their nth-order derivatives using contracted Gaussian basis sets, *J. Phys. Chem.* 94, 5564 (1990). doi:10.1021/j100377a031
7. P. M. W. Gill, J. A. Pople, The prism algorithm for two-electron integrals, *Int. J. Quantum Chem.* 40, 753 (1991). doi:10.1002/qua.560400605
8. P. M. W. Gill, B. G. Johnson, J. A. Pople, Two-electron repulsion integrals over Gaussian s functions, *Int. J. Quantum Chem.* 40, 745 (1991). doi:10.1002/qua.560400604
9. H. F. King, M. Dupuis, Numerical integration using Rys polynomials, *J. Comput. Phys.* 21, 144 (1976). doi:10.1016/0021-9991(76)90008-5
10. M. Dupuis, J. Rys, H. F. King, Evaluation of molecular integrals over Gaussian basis functions, *J. Chem. Phys.* 65, 111 (1976). doi:10.1063/1.432807
11. J. Rys, M. Dupuis, H. F. King, Computation of electron repulsion integrals using the Rys quadrature method, *J. Comput. Chem.* 4, 154 (1983). doi:10.1002/jcc.540040206
12. R. Lindh, U. Ryu, B. Liu, The reduced multiplication scheme of the Rys quadrature and new recurrence relations for auxiliary function based two-electron integral evaluation, *J. Chem. Phys.* 95, 5889 (1991). doi:10.1063/1.461610
13. M. Dupuis, A. Marquez, The Rys quadrature revisited: a novel formulation for the efficient computation of electron repulsion integrals over Gaussian functions, *J. Chem. Phys.* 114, 2067 (2001). doi:10.1063/1.1336541
14. J. A. Pople, W. J. Hehre, Computation of electron repulsion integrals involving contracted Gaussian basis functions, *J. Comput. Phys.* 27, 161 (1978). doi:10.1016/0021-9991(78)90001-3
15. A. K. H. Weiss, C. Ochsenfeld, A rigorous and optimized strategy for the evaluation of the Boys function kernel in molecular electronic structure theory, *J. Comput. Chem.* 36, 1390 (2015). doi:10.1002/jcc.23935
16. G. Beylkin, S. Sharma, A fast algorithm for computing the Boys function, *J. Chem. Phys.* 155, 174117 (2021). doi:10.1063/5.0062444
17. D. N. Laikov, Global approximation to the Boys functions for vectorized computation, *J. Chem. Phys.* 163, 024104 (2025). doi:10.1063/5.0275063; arXiv:2504.07637
18. R. Vikhamar-Sandberg, M. Repisky, Efficient Boys function evaluation using minimax approximation, arXiv:2512.10059 (2025).
19. Q. Sun, Libcint: An efficient general integral library for Gaussian basis functions, *J. Comput. Chem.* 36, 1664 (2015). doi:10.1002/jcc.23981; arXiv:1412.0649 (code and README v6.2.1: github.com/sunqm/libcint; qcint: github.com/sunqm/qcint)
20. E. F. Valeev et al., Libint: a library for the evaluation of molecular integrals of many-body operators over Gaussian functions, v2.13.1 (2026). doi:10.5281/zenodo.18463981
21. B. P. Pritchard, E. Chow, Horizontal vectorization of electron repulsion integrals, *J. Comput. Chem.* 37, 2537 (2016). doi:10.1002/jcc.24483
22. H. Huang, E. Chow, Accelerating quantum chemistry with vectorized and batched integrals, *SC18: Int. Conf. High Performance Computing, Networking, Storage and Analysis* (2018). doi:10.1109/SC.2018.00044
23. A. Asadchev, E. F. Valeev, Memory-efficient recursive evaluation of 3-center Gaussian integrals, *J. Chem. Theory Comput.* 19, 1698 (2023). doi:10.1021/acs.jctc.2c00995; arXiv:2210.03192
24. A. Asadchev, E. F. Valeev, High-performance evaluation of high angular momentum 4-center Gaussian integrals on modern accelerated processors, *J. Phys. Chem. A* 127, 10889 (2023). doi:10.1021/acs.jpca.3c04574; arXiv:2307.03452
25. A. Asadchev, E. F. Valeev, 3-center and 4-center 2-particle Gaussian AO integrals on modern accelerated processors, *J. Chem. Phys.* 160, 244109 (2024). doi:10.1063/5.0217001; arXiv:2405.01834
26. A. Asadchev, E. F. Valeev, Implementation of McMurchie–Davidson algorithm for Gaussian AO integrals suited for SIMD processors, *J. Phys. Chem. A* 129, 9788 (2025). doi:10.1021/acs.jpca.5c04136; arXiv:2506.12501
27. F. Neese, The SHARK integral generation and digestion system, *J. Comput. Chem.* 44, 381 (2023). doi:10.1002/jcc.26942
28. I. S. Ufimtsev, T. J. Martínez, Quantum chemistry on graphical processing units. 1. Strategies for two-electron integral evaluation, *J. Chem. Theory Comput.* 4, 222 (2008). doi:10.1021/ct700268q
29. Y. Miao, K. M. Merz, Acceleration of electron repulsion integral evaluation on graphics processing units via use of recurrence relations, *J. Chem. Theory Comput.* 9, 965 (2013). doi:10.1021/ct300754n
30. A. Asadchev, V. Allada, J. Felder, B. M. Bode, M. S. Gordon, T. L. Windus, Uncontracted Rys quadrature implementation of up to G functions on graphical processing units, *J. Chem. Theory Comput.* 6, 696 (2010). doi:10.1021/ct9005079
31. J. Kalinowski, F. Wennmohs, F. Neese, Arbitrary angular momentum electron repulsion integrals with graphical processing units: application to the resolution of identity Hartree–Fock method, *J. Chem. Theory Comput.* 13, 3160 (2017). doi:10.1021/acs.jctc.7b00030
32. R. Li, Q. Sun, X. Zhang, G. K.-L. Chan, Introducing GPU-acceleration into the Python-based Simulations of Chemistry Framework, arXiv:2407.09700 (2024).
33. X. Wu, Q. Sun, Z. Pu, et al., Enhancing GPU-acceleration in the Python-based Simulations of Chemistry Framework, arXiv:2404.09452 (2024).
34. R. D. Guerrero, RECURSUM: automated code generation for recurrence relations exceeds expert optimization via LayeredCodegen, arXiv:2604.18585 (2026).
35. R. Ahlrichs, Efficient evaluation of three-center two-electron integrals over Gaussian functions, *Phys. Chem. Chem. Phys.* 6, 5119 (2004). doi:10.1039/B413539C
36. R. Ahlrichs, A simple algebraic derivation of the Obara–Saika scheme for general two-electron interaction potentials, *Phys. Chem. Chem. Phys.* 8, 3072 (2006). doi:10.1039/B605188J
37. G. Samu, M. Kállay, Efficient evaluation of three-center Coulomb integrals, *J. Chem. Phys.* 146, 204101 (2017). doi:10.1063/1.4983393
38. G. Samu, M. Kállay, Efficient evaluation of the geometrical first derivatives of three-center Coulomb integrals, *J. Chem. Phys.* 149, 124101 (2018). doi:10.1063/1.5049529
39. S. Reine, E. Tellgren, T. Helgaker, A unified scheme for the calculation of differentiated and undifferentiated molecular integrals over solid-harmonic Gaussians, *Phys. Chem. Chem. Phys.* 9, 4771 (2007). doi:10.1039/B705594C
40. D. Golze, N. Benedikter, M. Iannuzzi, J. Wilhelm, J. Hutter, Fast evaluation of solid harmonic Gaussian integrals for local resolution-of-the-identity methods and range-separated hybrid functionals, *J. Chem. Phys.* 146, 034105 (2017). doi:10.1063/1.4973510; arXiv:1701.06588
41. T. J. Giese, D. M. York, Contracted auxiliary Gaussian basis integral and derivative evaluation, *J. Chem. Phys.* 128, 064104 (2008). doi:10.1063/1.2821745
42. B. I. Dunlap, Three-center Gaussian-type-orbital integral evaluation using solid spherical harmonics, *Phys. Rev. A* 42, 1127 (1990). doi:10.1103/PhysRevA.42.1127
43. O. Vahtras, J. Almlöf, M. W. Feyereisen, Integral approximations for LCAO-SCF calculations, *Chem. Phys. Lett.* 213, 514 (1993). doi:10.1016/0009-2614(93)89151-7
44. K. Eichkorn, O. Treutler, H. Öhm, M. Häser, R. Ahlrichs, Auxiliary basis sets to approximate Coulomb potentials, *Chem. Phys. Lett.* 240, 283 (1995). doi:10.1016/0009-2614(95)00621-A
45. G. R. Ahmadi, J. Almlöf, The Coulomb operator in a Gaussian product basis, *Chem. Phys. Lett.* 246, 364 (1995). doi:10.1016/0009-2614(95)01127-4
46. C. A. White, M. Head-Gordon, A J matrix engine for density functional theory calculations, *J. Chem. Phys.* 104, 2620 (1996). doi:10.1063/1.470986
47. F. Neese, An improvement of the resolution of the identity approximation for the formation of the Coulomb matrix, *J. Comput. Chem.* 24, 1740 (2003). doi:10.1002/jcc.10318
48. F. Neese, F. Wennmohs, A. Hansen, U. Becker, Efficient, approximate and parallel Hartree–Fock and hybrid DFT calculations. A 'chain-of-spheres' algorithm for the Hartree–Fock exchange, *Chem. Phys.* 356, 98 (2009). doi:10.1016/j.chemphys.2008.10.036
49. J. DiCenso, H. Laqua, M. Head-Gordon, Vectorized and symbolically optimized seminumerical exchange for large-scale quantum chemistry, arXiv:2610.21075 (2026).
50. M. Häser, R. Ahlrichs, Improvements on the direct SCF method, *J. Comput. Chem.* 10, 104 (1989). doi:10.1002/jcc.540100111
51. D. S. Lambrecht, C. Ochsenfeld, Multipole-based integral estimates for the rigorous description of distance dependence in two-electron integrals, *J. Chem. Phys.* 123, 184101 (2005). doi:10.1063/1.2079967
52. S. A. Maurer, D. S. Lambrecht, D. Flaig, C. Ochsenfeld, Distance-dependent Schwarz-based integral estimates for two-electron integrals: reliable tightness vs. rigorous upper bounds, *J. Chem. Phys.* 136, 144107 (2012). doi:10.1063/1.3693908
53. T. H. Thompson, C. Ochsenfeld, Distance-including rigorous upper bounds and tight estimates for two-electron integrals over long- and short-range operators, *J. Chem. Phys.* 147, 144101 (2017). doi:10.1063/1.4994190
54. T. H. Thompson, C. Ochsenfeld, Integral partition bounds for fast and effective screening of general one-, two-, and many-electron integrals, *J. Chem. Phys.* 150, 044101 (2019). doi:10.1063/1.5048491
55. D. S. Hollman, H. F. Schaefer, E. F. Valeev, A tight distance-dependent estimator for screening three-center Coulomb integrals over Gaussian basis functions, *J. Chem. Phys.* 142, 154106 (2015). doi:10.1063/1.4917519; arXiv:1409.8232
56. E. F. Valeev, T. Shiozaki, Comment on "A tight distance-dependent estimator for screening three-center Coulomb integrals over Gaussian basis functions", *J. Chem. Phys.* 153, 097101 (2020). doi:10.1063/5.0020567; arXiv:2007.00698
57. H.-Z. Ye, T. C. Berkelbach, Tight distance-dependent estimators for screening two-center and three-center short-range Coulomb integrals over Gaussian basis functions, (2021). doi:10.1063/5.0064151; arXiv:2107.09704
58. C. A. White, B. G. Johnson, P. M. W. Gill, M. Head-Gordon, The continuous fast multipole method, *Chem. Phys. Lett.* 230, 8 (1994). doi:10.1016/0009-2614(94)01128-1
59. H.-J. Werner, F. R. Manby, P. J. Knowles, Fast linear scaling second-order Møller–Plesset perturbation theory (MP2) using local and density fitting approximations, *J. Chem. Phys.* 118, 8149 (2003). doi:10.1063/1.1564816
60. N. H. F. Beebe, J. Linderberg, Simplifications in the generation and transformation of two-electron integrals in molecular calculations, *Int. J. Quantum Chem.* 12, 683 (1977). doi:10.1002/qua.560120408
61. E. G. Hohenstein, R. M. Parrish, T. J. Martínez, Tensor hypercontraction density fitting. I. Quartic scaling second- and third-order Møller–Plesset perturbation theory, *J. Chem. Phys.* 137, 044103 (2012). doi:10.1063/1.4732310
62. P. M. W. Gill, R. D. Adamson, A family of attenuated Coulomb operators, *Chem. Phys. Lett.* 261, 105 (1996). doi:10.1016/0009-2614(96)00931-1
63. T. Helgaker, P. R. Taylor, On the evaluation of derivatives of Gaussian integrals, *Theor. Chim. Acta* 83, 177 (1992). doi:10.1007/BF01132826
64. P.-F. Loos, Many electrons, one determinant: Hartree–Fock theory, basis sets, and molecular integrals, arXiv:2611.03680 (2026).
