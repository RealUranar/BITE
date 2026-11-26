// libcint reference adapter (TEST/BENCH ONLY). Turns gtoint::Basis objects into libcint
// atm/bas/env arrays, calls libcint and returns the integrals in gtoint's layout:
//   row-major in argument order (LAST index fastest), multi-component operators put the
//   component first: [comp][mu][nu], [mu][nu][P], [mu][nu][lam][sig].
//
// Coefficient mapping (verified in tests/ref/test_adapter.cpp):
//   Spherical: env_coef = ShellView::coefs
//   Cartesian: env_coef = ShellView::coefs / fac_sp(l),  fac_sp = sqrt(1/4pi) (l=0),
//              sqrt(3/4pi) (l=1), 1 otherwise (libcint multiplies it back internally).
// int1e_rr component order (libcint): xx xy xz yx yy yz zx zy zz.
#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

#include "gtoint/basis.hpp"

namespace gtoint::ref {

enum class RefOp {
  Overlap,       ///< <a|b>
  Kinetic,       ///< <a|-1/2 nabla^2|b>
  Rinv,          ///< <a|1/|r-R||b>, R = rinv origin (positive sign, as libcint)
  Dipole,        ///< <a|r - O|b>, 3 comps x,y,z, O = common origin
  SecondMoment,  ///< <a|(r-O)_i (r-O)_j|b>, 9 comps xx,xy,xz,yx,yy,yz,zx,zy,zz
  Coulomb2c,     ///< (a|b)
  Coulomb3c,     ///< (ab|P)
  Overlap3c,     ///< <a b P> three-centre overlap
  Coulomb4c      ///< (ab|cd)
};

int ncomp(RefOp op);   ///< number of operator components
int arity(RefOp op);   ///< number of shell indices (2, 3 or 4)
/// libcint's cartesian-shell prefactor: sqrt(1/4pi) for l=0, sqrt(3/4pi) for l=1, else 1.
double cart_fac_sp(int l);

class CintEnv {
 public:
  /// 1 to 4 bases, concatenated in order; all must have the same Angular.
  /// The Basis objects must outlive the CintEnv. One libcint atom (charge 0) per shell.
  CintEnv(std::initializer_list<const Basis*> bases);

  /// Global libcint shell index of shell `ishell` of basis number `basis_no`.
  int shell_index(int basis_no, std::size_t ishell) const;
  const Basis& basis(int basis_no) const { return *bases_.at(static_cast<std::size_t>(basis_no)); }
  Angular angular() const noexcept { return angular_; }

  void set_omega(double omega);                           ///< env[PTR_RANGE_OMEGA]
  void set_common_origin(const std::array<double, 3>& o); ///< env[PTR_COMMON_ORIG..]
  void set_rinv_origin(const std::array<double, 3>& o);   ///< env[PTR_RINV_ORIG..]

  /// Raw libcint arrays (copy them if you want to extend them, e.g. with extra atoms).
  const std::vector<int>& atm() const noexcept { return atm_; }
  const std::vector<int>& bas() const noexcept { return bas_; }
  const std::vector<double>& env() const noexcept { return env_; }
  int natm() const noexcept { return static_cast<int>(atm_.size() / 6); }
  int nbas() const noexcept { return static_cast<int>(bas_.size() / 8); }

  /// Shell block in gtoint layout [comp][a][b](...); `shells` = (basis_no, shell) pairs,
  /// count must equal arity(op).
  std::vector<double> block(RefOp op,
                            std::initializer_list<std::pair<int, std::size_t>> shells) const;
  std::vector<double> block_n(RefOp op, const std::pair<int, std::size_t>* shells,
                              std::size_t n) const;
  /// -sum_C q_C <a|1/|r-R_C||b>, layout [a][b]; temporarily changes (and restores) rinv origin.
  std::vector<double> nuclear_block(std::pair<int, std::size_t> a, std::pair<int, std::size_t> b,
                                    std::span<const PointCharge> charges) const;

 private:
  std::vector<const Basis*> bases_;
  std::vector<std::size_t> first_shell_;
  std::vector<int> atm_, bas_;
  mutable std::vector<double> env_;  // libcint takes a non-const pointer
  Angular angular_;
};

// ---- whole tensors, gtoint layout --------------------------------------------------------
std::vector<double> overlap(const Basis& b);                       // [mu][nu]
std::vector<double> overlap(const Basis& b1, const Basis& b2);     // [mu in b1][nu in b2]
std::vector<double> kinetic(const Basis& b);                       // [mu][nu]
std::vector<double> nuclear(const Basis& b, std::span<const PointCharge> charges);  // [mu][nu]
/// int1e_pnucp (<p mu| V_nuc dot p |nu>); libcint reads INTEGER charges from atm, so every charge must be an
/// integer (std::invalid_argument otherwise). Layout [mu][nu].
std::vector<double> pnucp(const Basis& b, std::span<const PointCharge> charges);
std::vector<double> dipole(const Basis& b, const std::array<double, 3>& origin);        // [3][mu][nu]
std::vector<double> second_moment(const Basis& b, const std::array<double, 3>& origin); // [9][mu][nu]
std::vector<double> coulomb_2c(const Basis& aux, double omega = 0.0);                   // [P][Q]
std::vector<double> coulomb_3c(const Basis& orb, const Basis& aux, double omega = 0.0); // [mu][nu][P]
std::vector<double> overlap_3c(const Basis& orb, const Basis& aux);                     // [mu][nu][P]
/// Memory: nbf^4 doubles (and nshell^4 libcint calls). Keep bases tiny.
std::vector<double> coulomb_4c(const Basis& orb, double omega = 0.0);                   // [mu][nu][lam][sig]

}  // namespace gtoint::ref
