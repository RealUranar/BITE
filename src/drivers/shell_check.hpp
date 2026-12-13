// Validation of the exponents and centre of a caller's ShellView in the shell-block engines (internal header).
//
// Basis validates every shell once, at construction (exponents finite, > 0 and <= max_exponent(l), coefficients
// and centre finite; bite/basis.hpp). Engine and DerivEngine take a ShellView per call and the view can be built by
// hand. They repeat the part of that rule the kernels need (every exponent finite and > 0, the centre finite, else
// std::invalid_argument naming the engine, the shell argument and the value) only where it costs nothing per call:
// in the cache-miss paths of the cached shells (a, b of coulomb(a,b,c[,d]) and overlap_3c, a of coulomb(a,b)).
// A hit means the shell equals, value by value, one checked before. The other shells (the one-electron classes,
// the derivative two-centre classes, c / d, b of coulomb(a,b), the Engine's segmented (ss|s) path at omega = 0)
// are not checked: a per-call check measured 1-4 % on the cheapest blocks (i72). An invalid value there gives
// NaN / inf blocks (or meaningless finite numbers, e.g. a zero exponent in the one-electron classes); it no longer
// crashes: math::erfcx, where a NaN argument from such a view (omega < 0) used to index its table out of range, is
// NaN-safe, and the Boys function, where a negative argument (negative exponent) used to give a negative table row,
// returns NaN for it. Not repeated here either: max_exponent(l) and the coefficients.
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "bite/basis.hpp"
#include "core/portability.hpp"

namespace bite::drv {

[[noreturn]] inline void throw_bad_shell_value(const char* who, const char* name, bool exponent, int i, double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%.17g", v);
  throw std::invalid_argument(std::string(who) + ": shell " + name + ": " +
                              (exponent ? "exponent " : "centre coordinate ") + std::to_string(i) + " = " + s +
                              (exponent ? " is invalid; exponents must be finite and > 0"
                                        : " is invalid; the centre must be finite"));
}

// out of line: the inlined check stays a few instructions and one branch
[[noreturn]] BITE_NOINLINE inline void throw_first_bad_shell_value(const ShellView& s, const char* who,
                                                                   const char* name) {
  for (int p = 0; p < s.nprim; ++p)
    if (!(s.exps[p] > 0.0 && s.exps[p] <= DBL_MAX)) throw_bad_shell_value(who, name, true, p, s.exps[p]);
  int x = 0;
  while (x < 2 && std::fabs(s.center[x]) <= DBL_MAX) ++x;
  throw_bad_shell_value(who, name, false, x, s.center[x]);
}

/// Every exponent of s finite and > 0, the centre finite (NaN fails every compare).
inline void check_shell_values(const ShellView& s, const char* who, const char* name) {
  for (int p = 0; p < s.nprim; ++p)
    if (!(s.exps[p] > 0.0 && s.exps[p] <= DBL_MAX)) [[unlikely]]
      throw_first_bad_shell_value(s, who, name);
  const bool centre_ok =
      std::fabs(s.center[0]) <= DBL_MAX && std::fabs(s.center[1]) <= DBL_MAX && std::fabs(s.center[2]) <= DBL_MAX;
  if (!centre_ok) [[unlikely]]
    throw_first_bad_shell_value(s, who, name);
}

}  // namespace bite::drv
