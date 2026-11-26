// McMurchie-Davidson (MD) building blocks: Hermite expansion coefficients E, Hermite Coulomb
// integrals R, and helpers that combine them. Internal header (not installed).
//
// ============================================================================================
// Notation (Helgaker, Jorgensen, Olsen, "Molecular Electronic-Structure Theory", ch. 9)
// ============================================================================================
//  Primitive cartesian Gaussians (unnormalised):  G_i(x; a, A) = x_A^i exp(-a x_A^2), x_A = x - A.
//  Pair (a, A; b, B):  p = a + b,  mu = a b / p,  P = (a A + b B) / p,  X_AB = A - B,
//                      X_PA = P - A = -(b/p) X_AB,  X_PB = P - B = (a/p) X_AB.
//  Hermite Gaussians:  Lambda_t(x; p, P) = (d/dP)^t exp(-p x_P^2)
//                                        = p^(t/2) H_t(sqrt(p) x_P) exp(-p x_P^2)   (physicists' H_t)
//  Expansion (1-D):    G_i(x; a, A) G_j(x; b, B) = sum_{t=0}^{i+j} E_t^{ij} Lambda_t(x; p, P)
//                      with E_0^{00} = exp(-mu X_AB^2) (the Gaussian-product prefactor is INSIDE E).
//  Recursions:         E_t^{i+1,j} = E_{t-1}^{ij}/(2p) + X_PA E_t^{ij} + (t+1) E_{t+1}^{ij}
//                      E_t^{i,j+1} = E_{t-1}^{ij}/(2p) + X_PB E_t^{ij} + (t+1) E_{t+1}^{ij}
//  One-centre expansion (auxiliary functions, b = 0): p = a, P = A, mu = 0, E_0^{00} = 1 and
//    E_t^{i0} expands x_A^i exp(-a x_A^2) in Lambda_t(x; a, A). (lb > 0 with b = 0 is also valid:
//    it then expands the polynomial factor (x-B)^j without a second Gaussian.)
//  Integral of a Hermite Gaussian: int Lambda_t dx = delta_{t0} sqrt(pi/p).
//
//  Hermite Coulomb integrals (alpha > 0, R_PC = P - C, T = alpha |R_PC|^2):
//    R_{tuv}(alpha, R_PC) = (d/dP_x)^t (d/dP_y)^u (d/dP_z)^v F_0(alpha |P - C|^2)
//    built from auxiliaries R^n_{tuv}:  R^n_{000} = (-2 alpha)^n F_n(T),
//      R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X_PC R^{n+1}_{tuv}   (same for u with Y_PC, v with Z_PC)
//    and R_{tuv} = R^0_{tuv}. Note the recursion coefficients do not depend on alpha, so any linear
//    combination of "seed" sequences s_n (in place of R^n_{000}) is propagated linearly; this is how
//    the range-separated kernels are built (below).
//
//  Range separation. With 1/r = (2/sqrt(pi)) int_0^inf exp(-s^2 r^2) ds and
//  erf(w r)/r = (2/sqrt(pi)) int_0^w exp(-s^2 r^2) ds, the substitution tau^2 = s^2/(alpha + s^2)
//  turns the s-integral over [0, w] into an integral over tau in [0, theta] with
//      theta^2 = w^2 / (alpha + w^2),
//  so the attenuated basic integral is   theta * F_0(alpha' T/alpha) = theta F_0(alpha' |R_PC|^2),
//      alpha' = alpha theta^2 = alpha w^2 / (alpha + w^2).
//  Hence (exactly):
//      R^{erf(w)}_{tuv}(alpha, R_PC)  = theta * R_{tuv}(alpha', R_PC)
//         i.e. seeds s_n = theta (-2 alpha')^n F_n(alpha' |R_PC|^2)
//      R^{erfc(w)}_{tuv}(alpha, R_PC) = R_{tuv}(alpha, R_PC) - R^{erf(w)}_{tuv}(alpha, R_PC)
//         i.e. seeds s_n = (-2 alpha)^n F_n(alpha |R_PC|^2) - theta (-2 alpha')^n F_n(alpha' |R_PC|^2)
//                        = (-2 alpha)^n G_n(alpha |R_PC|^2, theta^2),
//      G_n(T, u) = F_n(T) - u^(n+1/2) F_n(u T) = int_sqrt(u)^1 t^2n e^(-T t^2) dt  (positive integrand),
//      evaluated DIRECTLY by math::boys_erfc (no cancellation of the 1/r and erf parts: the erfc seeds
//      are accurate relative to themselves, also for |w|^2 >> alpha and exponentially small erfc).
//  The class prefactors below are unchanged by range separation.
//
// ============================================================================================
// How to build Coulomb-type integrals from these pieces (prefactors are EXACT)
// ============================================================================================
//  Let Eab_{tuv} = E^{ia ib}_t(x) E^{ja jb}_u(y) E^{ka kb}_v(z) be the 3-D Hermite expansion of the
//  cartesian primitive pair (component ca of shell a, cb of shell b), see hermite_pair_expand().
//  For a single one-centre function (auxiliary), use the expansion with lb = 0, b = 0.
//
//  Nuclear attraction of a point charge Z_C at C (operator -Z_C/|r - C|):
//      V = -Z_C (2 pi / p) sum_{tuv} Eab_{tuv} R_{tuv}(p, P - C)
//  Two-electron, bra pair (p, P) and ket pair (q, Q), alpha = p q / (p + q):
//      (ab|cd) = 2 pi^(5/2) / (p q sqrt(p + q))
//                * sum_{tuv} Eab_{tuv} sum_{t'u'v'} (-1)^(t'+u'+v') Ecd_{t'u'v'} R_{t+t',u+u',v+v'}(alpha, P - Q)
//    (ab|c): ket = one-centre expansion of c (q = c exponent, Q = C, lc with lb=0)
//    (a|b):  bra = one-centre expansion of a (p = a exponent, P = A), ket likewise for b.
//  The (-1)^(t'+u'+v') ket sign arises because R depends on P - Q, so d/dQ = -d/dP; pass
//  ket_sign = true to hermite_pair_expand() to fold it into the ket expansion.
//  Overlaps: int a b = (pi/p)^(3/2) Eab_{000}; three-centre overlap: expand (ab) then multiply by
//  c and expand again, or use int x_C^k Lambda_t dx recursions (see one_electron.cpp).
//
// Indexing conventions
//  * 1-D E table of a pair (la, lb): E[e_index(la, lb, i, j, t)], 0<=i<=la, 0<=j<=lb, 0<=t<=la+lb,
//    = ((i*(lb+1) + j)*(la+lb+1) + t), size e_size(la, lb). Entries with t > i+j are exactly 0.
//  * Hermite triples (t,u,v) with t+u+v <= L: compact "tetrahedral" index
//        h = herm_index(t,u,v) = N(N+1)(N+2)/6 + (N-t)(N-t+1)/2 + v,   N = t+u+v
//    i.e. ordered by level N, then lexicographically like cartesian components (t descending,
//    then u descending). The first nherm(L) = (L+1)(L+2)(L+3)/6 entries cover all N <= L, so a
//    table for L also serves every L' < L.
#pragma once

#include <cstddef>

namespace gtoint::md {

inline constexpr double pi = 3.14159265358979323846;

// ---- indexing -------------------------------------------------------------------------------
constexpr int nherm(int L) noexcept { return (L + 1) * (L + 2) * (L + 3) / 6; }
constexpr int herm_index(int t, int u, int v) noexcept {
  const int n = t + u + v;
  return n * (n + 1) * (n + 2) / 6 + (n - t) * (n - t + 1) / 2 + v;
}
constexpr std::size_t e_size(int la, int lb) noexcept {
  return static_cast<std::size_t>(la + 1) * static_cast<std::size_t>(lb + 1) *
         static_cast<std::size_t>(la + lb + 1);
}
constexpr std::size_t e_index(int la, int lb, int i, int j, int t) noexcept {
  return (static_cast<std::size_t>(i) * static_cast<std::size_t>(lb + 1) + static_cast<std::size_t>(j)) *
             static_cast<std::size_t>(la + lb + 1) +
         static_cast<std::size_t>(t);
}

// ---- Hermite expansion coefficients ---------------------------------------------------------
// 1-D E_t^{ij} for exponents a > 0, b >= 0 and separation XAB = A - B; writes all e_size(la, lb)
// entries of E (zeros included). b = 0 gives the one-centre expansion; XAB = 0 is fine.
void hermite_e_1d(int la, int lb, double a, double b, double XAB, double* E) noexcept;

// All three directions at once: E must hold 3*e_size(la, lb) doubles, laid out as the x table,
// then y, then z (each in the 1-D layout above). A, B: centres (3 each).
void hermite_e_3d(int la, int lb, double a, double b, const double* A, const double* B, double* E) noexcept;

// ---- Hermite Coulomb integrals --------------------------------------------------------------
// Seeds s_n, n = 0..L (L <= 40 = math::boys_max_m) for alpha > 0, R2 = |R_PC|^2, and
// omega = 0 (1/r), omega > 0 (erf(omega r)/r), omega < 0 (erfc(|omega| r)/r); formulas above.
void hermite_r_seeds(int L, double alpha, double R2, double omega, double* seeds) noexcept;

// Propagates seeds (s_0..s_L) to R[herm_index(t,u,v)], t+u+v <= L, for the distance vector
// PC = P - C (3). R and scratch each hold nherm(L) doubles and must not alias.
void hermite_r_from_seeds(int L, const double* seeds, const double* PC, double* R, double* scratch) noexcept;

// Convenience: seeds + propagation. R, scratch: nherm(L) doubles each.
void hermite_r(int L, double alpha, const double* PC, double omega, double* R, double* scratch) noexcept;

// ---- combining E and R ------------------------------------------------------------------------
// Dense 3-D Hermite expansion of every cartesian component pair of shells la, lb:
//   out[(ca*ncart(lb) + cb)*nherm(la+lb) + herm_index(t,u,v)]
//       = s * Ex[ia,ib,t] Ey[ja,jb,u] Ez[ka,kb,v],   s = (ket_sign ? (-1)^(t+u+v) : 1),
// with (ia,ja,ka), (ib,jb,kb) the powers of components ca, cb (lexicographic order) and zeros where
// t > ia+ib etc. E = 3 consecutive 1-D tables as written by hermite_e_3d(la, lb, ...).
// Size: ncart(la)*ncart(lb)*nherm(la+lb) doubles (one-centre expansion: lb = 0).
void hermite_pair_expand(int la, int lb, const double* E, bool ket_sign, double* out) noexcept;

// Contract bra and ket Hermite expansions with R:
//   out[i*nket + k] = sum_{h in bra, h' in ket} Ebra[i*nherm(Lbra) + h] Eket[k*nherm(Lket) + h']
//                                                 R[herm_index(t+t', u+u', v+v')]
// (OVERWRITES out). Eket must already carry the ket sign (hermite_pair_expand(..., true, ...)).
// R covers L = Lbra + Lket. W: scratch of nket*nherm(Lbra) doubles.
void hermite_contract_r(int nbra, int Lbra, const double* Ebra, int nket, int Lket, const double* Eket,
                        const double* R, double* W, double* out) noexcept;

// Direct one-sided contraction without the dense expansion (used by the nuclear attraction):
//   out[ca*ncart(lb) + cb] = sum_{tuv} Ex[ia,ib,t] Ey[ja,jb,u] Ez[ka,kb,v] R[herm_index(t,u,v)]
// (OVERWRITES out), R covers L >= la + lb.
void hermite_contract_e3_r(int la, int lb, const double* E, const double* R, double* out) noexcept;

}  // namespace gtoint::md
