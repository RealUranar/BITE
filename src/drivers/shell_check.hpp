// Validation of the exponents and centre of a caller's ShellView in the shell-block engines (internal header).
//
// Basis validates every shell once, at construction (exponents finite, > 0 and <= max_exponent(l), coefficients
// and centre finite; bite/basis.hpp). Engine and DerivEngine take a ShellView per call and the view can be built by
// hand, so they repeat the part of that rule the kernels need: every exponent finite and > 0 and the centre finite,
// else std::invalid_argument naming the engine, the shell argument and the value. Such a view used to reach the
// kernels: with omega < 0 a zero, NaN or infinite exponent or a NaN centre could crash in the erfc Boys function
// (math::erfcx, NaN table index; erfcx itself is NaN-safe now), and zero, negative or non-finite values gave
// inf / NaN blocks. Not repeated here: the upper limit max_exponent(l) (above it results degrade to NaN, nothing
// crashes) and the coefficients (a NaN propagates).
//
// Cost: an engine checks a shell where it sets up the shell's data. For shells whose pair / one-centre data are
// cached across calls (a, b of coulomb(a,b,c[,d]) and overlap_3c, a of coulomb(a,b)) that is the cache-miss path:
// a hit means the shell equals, value by value, one checked before. The other shells are set up on every call and
// are checked on every call: nprim + 3 compares, measured at 1-4 % of the cheapest blocks (an s-s overlap of
// about 200 ns, an (ss|ss) block) and not measurable for the others (i72).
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

// out of line, so the check inlined at every engine call stays a few instructions and one branch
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
