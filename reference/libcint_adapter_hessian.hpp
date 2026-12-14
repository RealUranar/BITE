// libcint second-derivative references in bite layout (TEST ONLY; S6 Hessian pieces).
//
// libcint's "ipip" / "ip1ip2" integrals apply two ELECTRON-coordinate gradients; each is minus the centre
// derivative, so the signs cancel:  int2c2e_ipip1 = d^2/dA dA (a|b),  int2c2e_ip1ip2 = d^2/dA dB (a|b).
// Blocks are returned as [9][a][b] (component 3 x + y, x: first operator, y: second), row-major functions.
// omega < 0 (erfc) references are libcint(0) - libcint(erf, |omega|), as in libcint_adapter_deriv.hpp.
// Every block is a direct libcint call (no translational invariance on the reference side).
#pragma once

#include <vector>

#include "bite/basis.hpp"
#include "libcint_adapter.hpp"
#include "libcint_adapter_deriv.hpp"

namespace bite::ref {

std::vector<double> coulomb_2c_ipip1_block(CintEnv& env, ShellRef a, ShellRef b, double omega);   ///< [9][a][b]
std::vector<double> coulomb_2c_ip1ip2_block(CintEnv& env, ShellRef a, ShellRef b, double omega);  ///< [9][a][b]

/// out[(3A+x) 3natom + 3B+y] = sum_PQ c_P c2_Q d^2 (P|Q) / dR_{A,x} dR_{B,y}, assembled from int2c2e_ipip1 (both
/// centres, the second one from the swapped shell pair) and int2c2e_ip1ip2 for EVERY ordered shell pair, the
/// diagonal pairs and pairs on one atom included. Shell::atom must be set (natom = 1 + max atom).
std::vector<double> coulomb_2c_hessian(const Basis& aux, const std::vector<double>& c, const std::vector<double>& c2,
                                       double omega = 0.0);

/// d^2 (ab|c) in the layout of the internal kernel::coulomb_3c_hess: [45][a][b][c], centre pairs AA (6: xx xy xz yy
/// yz zz), AB (9: 3 x + y, x on a, y on b), AC (9), BB (6), BC (9), CC (6). Every block is a direct libcint call:
/// int3c2e_ipip1 (AA; BB from (b a|c)), int3c2e_ipvip1 (AB), int3c2e_ip1ip2 (AC; BC from (b a|c)), int3c2e_ipip2 (CC).
std::vector<double> coulomb_3c_hess_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, double omega);

/// d^2 (ab|cd) in the layout of the internal kernel::coulomb_4c_hess: [78][a][b][c][d], centre pairs AA (6: xx xy xz
/// yy yz zz), AB, AC, AD (9 each: 3 x + y, x on the first centre), BB (6), BC, BD (9), CC (6), CD (9), DD (6). Every
/// block is a direct libcint call with permuted shells: int2e_ipip1 (AA; BB from (ba|cd), CC from (cd|ab), DD from
/// (dc|ab)), int2e_ipvip1 (AB; CD from (cd|ab)), int2e_ip1ip2 (AC; AD from (ab|dc), BC from (ba|cd), BD from (ba|dc)).
std::vector<double> coulomb_4c_hess_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, ShellRef d, double omega);

/// out[(3A+x) 3natom + 3B+y] = sum_{mn P} D_mn c_P d^2 (mn|P) / dR_{A,x} dR_{B,y}, assembled from
/// coulomb_3c_hess_block for EVERY ordered orbital shell pair and every auxiliary shell (no symmetry, no
/// translational invariance). Shell::atom must be set on both bases (natom = 1 + max atom).
std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, const std::vector<double>& D,
                                       const std::vector<double>& c, double omega = 0.0);

}  // namespace bite::ref
