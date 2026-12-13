// bite - per-thread shell-block engine.
//
// An Engine computes the integrals of ONE shell tuple (a "block") at a time. It owns the scratch
// memory and the result buffer, so repeated calls do not allocate once warm. Use it when you drive
// the loop over shells yourself (direct SCF, screening of your own, GPU feeding, ...). For whole
// tensors use the OpenMP drivers in bite/drivers.hpp.
//
// Thread safety: an Engine is NOT thread-safe. Create one per thread (they are cheap); all engines
// may read the same immutable Basis objects concurrently.
//
// Result lifetime: every method returns a std::span<const double> into the engine's internal
// buffer. It stays valid until the next call of ANY computing method on the same engine (or until
// the engine is destroyed). Moving an Engine keeps spans valid (the buffer moves with it).
//
// Block shapes. With dim(s) = ncontr * (2l+1)  (Spherical)  or  ncontr * (l+1)(l+2)/2  (Cartesian)
// (contraction index slowest, angular component fastest, see bite/basis.hpp), and the output
// layout "row-major in argument order, last index fastest, operator components first":
//
//   overlap(a,b), kinetic(a,b), nuclear(a,b,q), coulomb(a,b)   -> [dim a][dim b]
//   multipole(a,b,O,order)                                     -> [ncomp][dim a][dim b],
//                                       ncomp = (order+1)(order+2)/2, components x^i y^j z^k with
//                                       i+j+k = order in lexicographic order (xx xy xz yy yz zz)
//   coulomb(a,b,c) = (ab|c), overlap_3c(a,b,c) = <a b c>        -> [dim a][dim b][dim c]
//   coulomb(a,b,c,d) = (ab|cd)                                 -> [dim a][dim b][dim c][dim d]
//
// Conventions of the integrals: kinetic = <a|-1/2 nabla^2|b>; nuclear = <a| -sum_C q_C/|r-R_C| |b>
// (q_C = +Z_C gives the usual attractive potential; an empty charge list gives zeros); multipole
// = <a|(x-Ox)^i (y-Oy)^j (z-Oz)^k|b>, 0 <= order <= 4; coulomb is 1/r12 for omega = 0,
// erf(omega r12)/r12 for omega > 0 and erfc(|omega| r12)/r12 for omega < 0; omega must be finite with
// |omega| <= max_abs_omega (bite/drivers.hpp), else std::invalid_argument.
//
// The ShellViews must come from Basis objects whose Angular equals the one given to the Engine
// (their coefficients carry the matching normalisation). All methods throw std::invalid_argument
// on malformed shells / arguments and std::bad_alloc on allocation failure. Exponents and centres of a
// hand-built ShellView (Basis rejects exponents <= 0 / not finite and non-finite centres) are checked
// only where it costs nothing per call: a and b of coulomb(a,b,c[,d]) and overlap_3c and a of
// coulomb(a,b) (cached; checked on a cache miss) throw std::invalid_argument, except a and b of
// coulomb(a,b,c) when a, b and c are all segmented s shells (l = 0, ncontr = 1) and omega = 0 (direct
// path, no cache); in the other positions such a value is not detected and gives NaN / inf (or
// meaningless finite) blocks, no crash.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>

#include "bite/basis.hpp"

namespace bite {

class Engine {
 public:
  /// Engine producing cartesian or real-spherical blocks (for ALL shell indices).
  explicit Engine(Angular angular);
  ~Engine();
  Engine(Engine&&) noexcept;
  Engine& operator=(Engine&&) noexcept;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  Angular angular() const noexcept;

  /// Extent of one shell index of a block: ncontr * (2l+1) or ncontr * (l+1)(l+2)/2.
  int dim(const ShellView& s) const noexcept;

  [[nodiscard]] std::span<const double> overlap(const ShellView& a, const ShellView& b);
  [[nodiscard]] std::span<const double> kinetic(const ShellView& a, const ShellView& b);
  [[nodiscard]] std::span<const double> nuclear(const ShellView& a, const ShellView& b,
                                                 std::span<const PointCharge> charges);
  [[nodiscard]] std::span<const double> multipole(const ShellView& a, const ShellView& b,
                                                   const std::array<double, 3>& origin, int order);

  /// (a|b)
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, double omega = 0.0);
  /// (ab|c)
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 double omega = 0.0);
  /// (ab|cd)
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 const ShellView& d, double omega = 0.0);
  /// three-centre overlap <a b c>
  [[nodiscard]] std::span<const double> overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bite
