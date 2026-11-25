// Integral screening for the whole-tensor drivers (internal header).
//
// ============================================================================================
// Quantities
// ============================================================================================
//  * Schwarz factors (rigorous, per operator 1/r, erf, erfc -- all three kernels are positive
//    (semi)definite, tests/properties/test_bounds.cpp):
//        Q_ab = sqrt(max_{rows} (ab|ab)[row][row])     orbital shell pair (a, b)
//        Q_P  = sqrt(max_{rows} (P|P)[row][row])       auxiliary shell P
//    and |(mu nu|P)| <= Q_ab Q_P, |(mu nu|la si)| <= Q_ab Q_cd, |(P|Q)| <= Q_P Q_Q for every element.
//    The diagonal blocks are computed by the production kernels from the SAME pair data the integrals
//    use (and coulomb_4c without primitive-quartet screening), so the inequality holds for the
//    computed integrals themselves (up to rounding of the bound, ~1e-16 relative).
//  * Gaussian envelopes (rigorous): for every function f of a shell (any contraction / component)
//        |f(r)| <= M exp(-alpha |r - C|^2)      for all r,
//    from |angular part| <= c_l r^l (spherical: c_l = sqrt((2l+1)/4pi), orthonormal real Y_lm;
//    cartesian: 1), r^l e^{-a r^2} <= (l / (2 e delta a))^{l/2} e^{-(1-delta) a r^2} (delta = 0.2 for
//    l > 0, 0 for l = 0), and sum_p |c_kp| e_p(r) <= (sum_p |c_kp| m_p) e^{-alpha_min r^2}. Products of
//    envelopes are single Gaussians, so
//        int |a||b|     <= S_ab = M_a M_b exp(-mu R_AB^2) (pi/p)^{3/2}
//        |int a b c|    <= M_a M_b M_c exp(-mu R_AB^2) (pi/(p+g))^{3/2} exp(-p g/(p+g) |P-C|^2)
//    (p = alpha_a + alpha_b, P the envelope product centre, g = alpha_c): the overlap-type bound used
//    for int a b P.
//  * Distance-dependent ESTIMATE for (ab|P) (NOT rigorous; SQV_l-like, Hollman/Schaefer/Valeev with
//    the Valeev/Shiozaki sum-of-|primitive moments| fix for contracted kets): if the bra envelope
//    (radius r_ab) and the ket envelope (radius r_P; for erf/erfc the radius of the attenuated
//    Gaussian, exponent g w^2/(g + w^2)) are separated, R - r_ab > r_P with R = |P_ab - C|,
//        (ab|P) ~ S_ab * m_P / (R - r_ab)^{l_P + 1}          (1/r and erf)
//        (ab|P) ~ 0                                          (erfc: the short-range potential of P
//                                                             has decayed beyond its radius)
//    m_P = sqrt(4 pi/(2l+1)) sum_p |c_p| Gamma(l+3/2)/(2 a_p^{l+3/2}) bounds the 2^l-pole far field of a
//    spherical shell (cartesian shells: lowest multipole l mod 2 with the moment of r^l |.|). The radii
//    are those where the envelope tail drops below threshold / (Q_ab Q_P):
//        r = sqrt(ln(Q_ab Q_P / threshold) / exponent),
//    so the neglected tails are themselves at the threshold scale. The estimate is min(Schwarz, est).
#pragma once

#include <cstddef>
#include <vector>

#include "gtoint/basis.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace gtoint::drv {

/// |f(r)| <= M exp(-alpha |r - C|^2) for every function f of the shell.
struct Envelope {
  double M = 0.0;
  double alpha = 1.0;
  double C[3] = {0, 0, 0};
  int l = 0;
  // multipole data for the (ab|P) estimate (auxiliary shells)
  int l_eff = 0;          ///< lowest multipole order of the far field (spherical: l, cartesian: l % 2)
  double moment = 0.0;    ///< far-field size: |V(r)| ~ moment / |r - C|^{l_eff + 1}
};
Envelope shell_envelope(const ShellView& s, Angular ang);

/// Envelope of the product of two shells: |a(r) b(r)| <= W exp(-p |r - P|^2).
struct PairEnvelope {
  double W = 0.0;
  double p = 1.0;
  double P[3] = {0, 0, 0};
  double S = 0.0;  ///< W (pi/p)^{3/2} >= int |a||b| for every function pair
};
PairEnvelope pair_envelope(const Envelope& a, const Envelope& b);

/// Rigorous upper bound of |int a b c| over all functions of the shell triple.
double overlap3_bound(const PairEnvelope& ab, const Envelope& c);

/// Rigorous upper bound of the Schwarz factor of a pair from its envelope (every operator with
/// 0 <= kernel <= 1/r, i.e. 1/r, erf, erfc):
///   (ab|ab) <= int int |ab|(1) |ab|(2) / r12 <= W^2 2 pi^{5/2} / (p^2 sqrt(2p)).
double schwarz_envelope(const PairEnvelope& ab);

/// Schwarz factor of a two-centre pair built by make_shell_pair_data.
double schwarz_pair(const kernel::ShellPairData& ab, double omega, kernel::Workspace& ws);
/// Schwarz factor of a one-centre (auxiliary) shell built by make_one_centre_data.
double schwarz_aux(const kernel::ShellPairData& p, double omega, kernel::Workspace& ws);

/// Non-rigorous estimate of max |(ab|P)| (see header); always <= qab * qp.
double estimate_3c(const PairEnvelope& ab, double qab, const Envelope& p, double qp, double omega,
                   double threshold);

}  // namespace gtoint::drv
