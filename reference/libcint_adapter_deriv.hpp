// libcint gradient-integral references in gtoint layout (TEST ONLY).
//
// libcint's "ip" integrals apply the ELECTRON-coordinate gradient nabla_r to the first function:
//     int1e_ipovlp = <nabla a|b>,  int2e_ip1 = (nabla a b|c d),  int3c2e_ip2 = (a b|nabla c), ...
// and nabla_r of a function centred at A equals -d/dA. Everything returned here is converted to the
// gtoint convention d/d(centre) (sign flipped) and to gtoint's layout: row-major, last index fastest,
// derivative components first ([3][a][b]..., or [centre][3][a][b]... for the *_all blocks).
// Derivatives with respect to centres libcint has no integral for are obtained from libcint integrals by
// permutation (e.g. d/dB (ab|c) = d/dA' of (b a|c) transposed) or, where no permutation helps (three-centre
// overlap aux centre, point-charge positions), by translational invariance of libcint's own results.
// omega < 0 (erfc) references are libcint(0) - libcint(erf, |omega|).
#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include "gtoint/basis.hpp"
#include "libcint_adapter.hpp"

namespace gtoint::ref {

using ShellRef = std::pair<int, std::size_t>;  ///< (basis number in the CintEnv, shell index)

// ---- shell blocks (all centres), gtoint layout --------------------------------------------------------
std::vector<double> overlap_deriv_block(CintEnv& env, ShellRef a, ShellRef b);            ///< [2][3][a][b]
std::vector<double> kinetic_deriv_block(CintEnv& env, ShellRef a, ShellRef b);            ///< [2][3][a][b]
/// -sum q <a|1/|r-C||b>: A, B, then every charge position     [2+nq][3][a][b]
std::vector<double> nuclear_deriv_block(CintEnv& env, ShellRef a, ShellRef b, std::span<const PointCharge> q);
std::vector<double> coulomb_2c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, double omega);  ///< [2][3][a][b]
std::vector<double> coulomb_3c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c,
                                           double omega);                                  ///< [3][3][a][b][c]
std::vector<double> overlap_3c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c);  ///< [3][3][a][b][c]
std::vector<double> coulomb_4c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, ShellRef d,
                                           double omega);                                  ///< [4][3][a][b][c][d]

// ---- whole tensors, ip1 form (d/d centre of the first index unless stated) -------------------------------
std::vector<double> overlap_deriv(const Basis& b);                                    ///< [3][mu][nu]
std::vector<double> kinetic_deriv(const Basis& b);                                    ///< [3][mu][nu]
std::vector<double> nuclear_deriv(const Basis& b, std::span<const PointCharge> q);    ///< [3][mu][nu]
/// d V / d C_k (operator part, from int1e_iprinv + translational invariance)  [nq][3][mu][nu]
std::vector<double> nuclear_charge_deriv(const Basis& b, std::span<const PointCharge> q);
std::vector<double> coulomb_2c_deriv(const Basis& aux, double omega = 0.0);           ///< [3][P][Q]
std::vector<double> coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, double omega = 0.0);  ///< [3][mu][nu][P]
std::vector<double> coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, double omega = 0.0);  ///< [3][mu][nu][P]
std::vector<double> overlap_3c_deriv_orb(const Basis& orb, const Basis& aux);         ///< [3][mu][nu][P]
/// Memory 3 nbf^4; nshell^4 libcint calls.
std::vector<double> coulomb_4c_deriv(const Basis& orb, double omega = 0.0);           ///< [3][mu][nu][lam][sig]

}  // namespace gtoint::ref
