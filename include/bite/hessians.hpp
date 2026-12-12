// bite - second derivatives with respect to nuclear (atom) coordinates: contracted nuclear Hessians, and the
// per-atom first-derivative matrices that CPHF right-hand sides need (own conventions, at the end).
// The ECP analogues, ecp_hessian and ecp_deriv_atoms, follow the same conventions and live in bite/ecp.hpp.
//
// ================================================================================================
// Conventions (shared by every Hessian helper; the first-derivative rules of derivatives.hpp, one order higher)
// ================================================================================================
// * TOTAL derivative w.r.t. ATOM positions: every function centre on atom A (Shell::atom) moves with A.
//   std::invalid_argument if a shell has atom < 0 or atom >= natom. Centre derivatives (NOT libcint's
//   electron-coordinate "ip"), bohr.
// * Weights (densities, coefficient vectors) are held fixed; they need not be symmetric: a weight matrix
//   enters as (W + W^T)/2 (the density convention of the corresponding gradient helper).
// * Result: out[(3 A + x) * 3 natom + (3 B + y)] = sum weights * d^2 X / dR_{A,x} dR_{B,y},
//   a 3 natom x 3 natom row-major matrix, OVERWRITTEN. It is exactly symmetric (every element and its
//   mirror image are the same double). Rows of atoms without centres are zero.
// * Bit-identical for every thread count (accumulation schemes: src/drivers/hessian_accum.hpp).
// * Translational invariance: sum_B out[(3 A + x) * 3 natom + 3 B + y] = 0 (to rounding) whenever every
//   centre belongs to an atom. It is also used to save work (centres on one atom cancel and are skipped).
// * Differentiated shells must have l <= 8 (max_angular_momentum - 2); std::invalid_argument otherwise.
// * Execution: ExecOptions (drivers.hpp). opt.omega selects the operator of the Coulomb classes as everywhere
//   (0: 1/r, > 0: erf, < 0: erfc) and is validated there as everywhere (finite, |omega| <= max_abs_omega, else
//   std::invalid_argument); the one-electron classes ignore it and do not check it. opt.screening is used by
//   coulomb_3c_hessian and coulomb_4c_hessian only (see there); the other helpers compute every contribution.
// * Exponents: every exponent Basis accepts (<= max_exponent(l), bite/basis.hpp) gives finite Hessians; the
//   l + 2 of the second derivatives needs no lower limit (every pair l1, l2 <= 8 and every Hessian class was
//   finite up to 1e5 x max_exponent(l)).
// * Vector overloads: natom = 1 + the largest Shell::atom over all bases passed (nuclear_hessian: or charge
//   atom, as nuclear_gradient); std::invalid_argument for a shell with atom < 0; result 9 natom^2 doubles.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

// ---- one-electron classes ----------------------------------------------------------------------------------

/// sum_mn W_mn d^2 S_mn / dR_{A,x} dR_{B,y} (W: energy-weighted density, nbf x nbf row-major).
/// S depends on the centre difference only: per shell pair on atoms a != b one Gauss-Hermite pass over the
/// twice-differentiated 1-D factors gives h = d^2/dA dA (6 components, weights contracted at once), placed as
/// H_aa += h, H_bb += h, H_ab = H_ba -= h; pairs on one atom contribute nothing.
void overlap_hessian(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> overlap_hessian(const Basis& basis, std::span<const double> W, const ExecOptions& opt = {});

/// sum_mn D_mn d^2 T_mn / dR_{A,x} dR_{B,y}; method as overlap_hessian.
void kinetic_hessian(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> kinetic_hessian(const Basis& basis, std::span<const double> D, const ExecOptions& opt = {});

/// sum_mn D_mn d^2 V_mn / dR_{A,x} dR_{B,y},  V = -sum_k q_k / |r - C_k|  (point charges, no omega): the
/// function-function, function-charge and charge-charge blocks. Charge k moves with atom charge_atom[k] (empty
/// span: atom k; -1: the charge is fixed, its rows and columns are dropped), the conventions of
/// nuclear_gradient; std::invalid_argument for a charge atom outside [-1, natom) or a size mismatch. With every
/// charge on an atom the result is translationally invariant. Per shell pair on two atoms one Hermite pass with
/// R of order la + lb + 2 per (primitive pair, charge) gives AA (all charges), AC_k and CC_k (the charge
/// derivative is a shift of the Hermite index); the B blocks follow from A + B + C_k = 0 per charge. Pairs on
/// one atom need only CC_k.
void nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                     std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges,
                                    std::span<const double> D, std::span<const int> charge_atom = {},
                                    const ExecOptions& opt = {});

// ---- Coulomb classes (RI-J terms) --------------------------------------------------------------------------

/// Hessian of the Coulomb interaction of two frozen fitted densities:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_PQ c_P c2_Q d^2 (P|Q) / dR_{A,x} dR_{B,y}      (c, c2: aux.nbf())
/// One kernel call per shell pair on two different atoms (d^2/dP dP; the PQ and QQ blocks follow from
/// translational invariance). With c2 = c it is c^T M^xy c, which enters the RI-J Hessian as -1/2 c^T M^xy c.
void coulomb_2c_hessian(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_2c_hessian(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                       const ExecOptions& opt = {});

/// RI-J three-index term with the density and the fit coefficients held fixed:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_{mn P} D_mn c_P d^2 (mn|P) / dR_{A,x} dR_{B,y}
/// D: orb.nbf() x orb.nbf() row-major, c: aux.nbf(); the density convention of coulomb_3c_gradient (D need not be
/// symmetric: every ordered pair m, n contributes D_mn (mn|P)^xy). orb and aux must have the same Angular type.
/// Per orbital shell pair the density is contracted into the second-derivative bra, per auxiliary shell the
/// coefficients into the ket (R of order l_m + l_n + l_P + 2); the centre pairs AA, AC, CC are computed, AB, BB,
/// BC follow from translational invariance. With c = M^-1 gamma[D] it is the term sum D c (mn|P)^xy of the RI-J
/// Hessian. Shells of both bases l <= 8; memory: per thread the contracted bra of one pair (workspace).
/// Screening (opt.screening, as coulomb_3c_gradient; Estimate is treated as Rigorous): a (pair, auxiliary shell)
/// triple is skipped when a rigorous Schwarz x density bound of its contribution is below the threshold, so each
/// skipped triple changes each element by less than the threshold (docs/implementation.md part 2, section 5.5).
/// Measured at the default 1e-14 (core-Hamiltonian density, fitted c): 19.8 % of the triples skipped on decane,
/// 49.5 % on eicosane def2-SVP / def2-universal-jkfit, max|H - H_unscreened| 1.4e-14 / 4.1e-13 (max|H| 73 / 97;
/// for eicosane the changed summation order alone gives 4.2e-13).
/// Screening::off(), enabled = false or a threshold <= 0 (or not finite) computes every triple.
void coulomb_3c_hessian(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, std::span<const double> D,
                                       std::span<const double> c, const ExecOptions& opt = {});

// ---- Coulomb classes (exact four-centre J/K terms) -----------------------------------------------------------

/// Second derivative of the J- and K-type four-centre energies of coulomb_4c_gradient (bite/derivatives.hpp) at
/// fixed densities:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_t sum_{mu nu la si} d^2 (mu nu|la si) / dR_{A,x} dR_{B,y}
///                          ( cj[t] Da[t][mu][nu] Db[t][la][si] + ck[t] Da[t][mu][la] Db[t][nu][si] )
/// Arguments and density conventions exactly as coulomb_4c_gradient: Da, Db nterm x nbf x nbf row-major, both
/// symmetrised ((D + D^T)/2); cj, ck nterm weights (nullptr = all zero); e.g. the RHF two-electron term is one term
/// Da = Db = D, cj = 1/2, ck = -1/4; a range-separated exchange part is a second call with opt.omega. Hessian
/// conventions as above (shells l <= 8, atoms in [0, natom)).
/// Method: unique shell quartets (8-fold symmetry) with the image-averaged weights of the gradient; per quartet the
/// energy kernel on second-derivative pair views (AA, AB, BB; AC, BC; CC: 45 of the 78 components), the fourth
/// centre by translational invariance, one kernel call when the bra or the ket pair sits on one atom, none when all
/// four shells do. Memory: the derivative views of every shell pair (about 27 nherm(L + 2) + 9 nherm(L + 1) doubles
/// per primitive pair and function pair, against 12 nherm(L + 1) of the gradient's views), held for the call if they
/// fit in opt.buffer_bytes (default 4 GiB); otherwise built within that cap in phases over blocks of ket pairs, the
/// bra views once per phase (slower; at least one tile of 32 ket pairs and one bra pair are always held). The result
/// is bit-identical for every buffer_bytes and thread count.
/// Screening (opt.screening, as coulomb_4c_gradient; Estimate is treated as Rigorous): a quartet is skipped when a
/// rigorous bound of its contribution to any element, 4 f max(Qdd_ab Q_cd, Qd_ab Qd_cd, Q_ab Qdd_cd) sum |Wavg| (Q:
/// exact Schwarz factor of the pair; Qd, Qdd: Gaussian-envelope bounds of its first / second derivatives), is below
/// the threshold, so each skipped quartet changes each element by less than the threshold (docs/implementation.md
/// part 2, section 5.6). Screening::off(), enabled = false or a threshold <= 0 or infinite computes every quartet; a
/// NaN threshold throws std::invalid_argument.
void coulomb_4c_hessian(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                        const double* ck, int natom, double* out, const ExecOptions& opt = {});
/// nterm = Da.size() / nbf^2; Db the same size; cj, ck empty (all zero) or nterm entries; natom as the other vector
/// overloads (1 + the largest Shell::atom).
std::vector<double> coulomb_4c_hessian(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                       std::span<const double> cj, std::span<const double> ck,
                                       const ExecOptions& opt = {});

// ---- per-atom first-derivative MATRICES for CPHF right-hand sides --------------------------------------------
// No weights, no natom; one matrix per listed atom and direction. The Hessian conventions above do not apply
// (first derivatives: shells l <= 9, max_angular_momentum - 1).

/// out[k][x][mu][nu] = d V_mn / dR_{atoms[k], x},  V = -sum_c q_c / |r - C_c|  (point charges, no omega),
/// total derivative: the functions on the atom (Shell::atom) AND the charges on it (charge_atom[c], empty span:
/// atom c, -1: fixed) move, i.e. the operator-centre term is included. Result 3 atoms.size() nbf^2 doubles,
/// [atoms.size()][3][nbf][nbf] row-major, OVERWRITTEN, exactly symmetric in mu, nu. atoms: any non-negative atom
/// indices, any order, repeats allowed (an atom with neither shells nor charges gives zero matrices); the caller
/// batches atoms to bound memory. sum_mn D_mn out[k][x] = nuclear_gradient(b, q, D, charge_atom)[3 atoms[k] + x];
/// sum over every atom of out[.][x] = -(sum over the fixed charges of dV/dC_x), zero when every charge is on an
/// atom. std::invalid_argument for a shell with atom < 0 or l > 9, a negative entry of atoms, a charge atom below
/// -1, a charge_atom size mismatch or a null out (with atoms and nbf > 0).
/// Method: per shell pair one Hermite pass (R of order la + lb + 1 per primitive pair and charge) gives dV/dA over
/// all charges and, by a shift of the Hermite index, the summed charge derivative of the charges on each listed
/// atom; dV/dB follows from A + B + sum_c C_c = 0. Each output element is written by exactly one shell pair (no
/// reduction): bit-identical for every thread count, and independent of which other atoms are listed.
void nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges, std::span<const int> charge_atom,
                         std::span<const int> atoms, double* out, const ExecOptions& opt = {});
std::vector<double> nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges,
                                        std::span<const int> charge_atom, std::span<const int> atoms,
                                        const ExecOptions& opt = {});

}  // namespace bite
