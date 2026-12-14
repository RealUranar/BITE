// bite - basis-set types. This header is the single source of truth for the
// basis-function conventions used by every integral kernel.
//
// ============================================================================
// CONVENTIONS (binding)
// ============================================================================
// Units: lengths in bohr, exponents in bohr^-2.
//
// Order of basis functions
//   * Shells are numbered in the order given to Basis; shell i starts at
//     basis-function index offset(i); offsets are the running sum of nfunc.
//   * Inside a shell: contraction index k is the SLOWEST index, the angular
//     component the FASTEST: function index = offset + k*nfunc_per_contr + c.
//
// Cartesian component order (lexicographic, x^i y^j z^k with i+j+k = l)
//   i runs from l down to 0, then j from l-i down to 0, k = l-i-j.
//   l=1: x y z;  l=2: xx xy xz yy yz zz;  l=3: xxx xxy xxz xyy xyz xzz yyy ...
//   cart_index(i,j,k) / cart_powers(l,idx,i,j,k) implement this order.
//   Number of components: ncart(l) = (l+1)(l+2)/2.
//
// Spherical component order: m = -l ... +l of REAL solid harmonics
//   (p shell: y, z, x).  nsph(l) = 2l+1.
//
// INTERNAL coefficient convention (ShellView::coefs)
//   Integral kernels ALWAYS integrate over UNNORMALISED cartesian primitives
//       x^i y^j z^k exp(-a |r-C|^2)
//   multiplied by the internal coefficient. For spherical bases a cart->sph
//   matrix is applied afterwards which maps cartesian monomials onto
//   r^l Y_lm with ORTHONORMAL real spherical harmonics (int |Y_lm|^2 dOmega = 1).
//   The internal coefficient for contraction k, primitive p is
//       coefs[k*nprim + p] = d[k*nprim + p] * N_prim(l, a_p) * N_contr,k
//   with d the user coefficient and
//     Spherical: N_prim = N_rad(l,a) = 1/sqrt(int_0^inf r^(2l+2) exp(-2 a r^2) dr)
//                       = sqrt(2 (2a)^(l+3/2) / Gamma(l+3/2))
//                (equals libcint's CINTgto_norm(l,a)).
//     Cartesian: N_prim = N_cart(l,a) = (2a/pi)^(3/4) (4a)^(l/2) / sqrt((2l-1)!!)
//                which normalises the axis-aligned component x^l exp(-a r^2).
//                All components of a cartesian shell share this one constant;
//                mixed components such as xy are therefore NOT unit-normalised
//                (documented convention).
//   Normalization modes:
//     Unit      (default) user coefficients refer to normalised primitives (as in
//               basis-set files). N_contr,k additionally rescales every contracted
//               function to unit self-overlap:
//                 N_contr,k = 1/sqrt( sum_pq d_kp d_kq (2 sqrt(a_p a_q)/(a_p+a_q))^(l+3/2) )
//               (valid for both angular types; for cartesian it refers to x^l).
//     Primitive N_prim applied, N_contr = 1.
//     Raw       coefs = d unchanged (spherical: multiplies r^l Y_lm exp(-a r^2);
//               cartesian: multiplies the bare monomial Gaussian).
// ============================================================================
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace bite {

/// Highest supported angular momentum.
inline constexpr int max_angular_momentum = 10;

/// Largest primitive exponent (bohr^-2) accepted for a shell of angular momentum l: 10^(15 - l), i.e. 1e15 for s
/// down to 1e5 for l = 10. Basis throws std::invalid_argument above it (max_exponent returns 0 for l outside
/// [0, max_angular_momentum]). Above such values the kernels leave the double range and return NaN / inf without
/// an error. The four-centre Coulomb integrals and their derivatives fail first, and for MIXED shells: a tight
/// low-l shell raises the pair exponent that the angular momentum of the other shell multiplies (a p shell at
/// 1e16 with an l = 10 shell at 1e7 overflows; a lone l = 10 shell from 1e8 on). Measured with every pair
/// (l1, l2) of shells on one or two centres, both angular types, all integral classes and omega 0, -0.3, 1e100:
/// all finite at 10 x the limit, first failures at 100 x. Real basis sets stay far below (largest exponents in
/// the DUSK / NoSpherA2 libraries: s 6.6e7, p-f 9.9e6, g 2.1e4, h 1.0e3, i 200, k 53, l = 8 18; Gaussian
/// finite-nucleus models up to ~6e9).
constexpr double max_exponent(int l) noexcept {
  constexpr double table[max_angular_momentum + 1] = {1e15, 1e14, 1e13, 1e12, 1e11, 1e10, 1e9, 1e8, 1e7, 1e6, 1e5};
  return (l >= 0 && l <= max_angular_momentum) ? table[l] : 0.0;
}

enum class Angular : std::uint8_t { Cartesian, Spherical };
enum class Normalization : std::uint8_t { Unit, Primitive, Raw };

/// User input: one (possibly generally contracted) shell.
struct Shell {
  int l = 0;
  std::array<double, 3> center{};     ///< bohr
  std::vector<double> exponents;      ///< nprim
  std::vector<double> coefficients;   ///< ncontr*nprim, coefficients[k*nprim + p]
  int ncontr = 1;                     ///< contracted functions sharing the primitives
  int atom = -1;                      ///< optional owner index, -1 = none
};

struct PointCharge {
  double charge;
  std::array<double, 3> position;  ///< bohr
};

/// Read-only normalised view of a shell, handed to integral kernels.
/// Pointers are valid for the lifetime of the Basis that produced the view.
struct ShellView {
  int l;
  int nprim;
  int ncontr;
  int atom;
  const double* center;    ///< 3
  const double* exps;      ///< nprim
  const double* coefs;     ///< ncontr*nprim, coefs[k*nprim+p], INTERNAL convention
  std::size_t offset;      ///< index of the first basis function of this shell
  int nfunc_per_contr;     ///< (2l+1) spherical, (l+1)(l+2)/2 cartesian
  int nfunc;               ///< ncontr * nfunc_per_contr
};

/// Number of cartesian / spherical components of angular momentum l.
constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
constexpr int nsph(int l) { return 2 * l + 1; }

/// Position of x^i y^j z^k within its cartesian shell (l = i+j+k), lexicographic order.
int cart_index(int i, int j, int k);
/// Inverse of cart_index: powers of component idx (0 <= idx < ncart(l)).
void cart_powers(int l, int idx, int& i, int& j, int& k);

/// Immutable basis set; safe to share between threads. Copyable and movable
/// (ShellView pointers are rebuilt on demand, so views always point into the
/// object they were requested from).
class Basis {
 public:
  /// Throws std::invalid_argument (message names the shell index) on invalid input.
  Basis(std::vector<Shell> shells, Angular angular,
        Normalization norm = Normalization::Unit);

  Angular angular() const noexcept { return angular_; }
  Normalization normalization() const noexcept { return norm_; }
  std::size_t nshell() const noexcept { return meta_.size(); }
  std::size_t nbf() const noexcept { return nbf_; }
  ShellView shell(std::size_t i) const;
  std::size_t offset(std::size_t i) const;
  int max_l() const noexcept { return max_l_; }
  int max_nprim() const noexcept { return max_nprim_; }
  int max_ncontr() const noexcept { return max_ncontr_; }
  int max_nfunc() const noexcept { return max_nfunc_; }
  /// Shells exactly as given by the user.
  std::span<const Shell> input_shells() const noexcept { return input_; }

 private:
  struct Meta {
    int l, nprim, ncontr, atom, nfunc_per_contr;
    std::size_t bf_offset, exp_offset, coef_offset;
  };
  std::vector<Shell> input_;
  std::vector<Meta> meta_;
  std::vector<double> centers_;  // 3 per shell
  std::vector<double> exps_;
  std::vector<double> coefs_;
  Angular angular_;
  Normalization norm_;
  std::size_t nbf_ = 0;
  int max_l_ = 0, max_nprim_ = 0, max_ncontr_ = 0, max_nfunc_ = 0;
};

}  // namespace bite
