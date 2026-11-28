// Second opinion for the comparisons with libcint. libcint loses digits at high angular momentum, and how many
// depends on the random shells drawn; a fixed "libcint-limited" tolerance therefore fails on some draws
// (found 2026-11-28, when the draws became the same on every compiler). When ours and libcint disagree beyond
// the tolerance, the frozen prototype kernels (tests/stress/oracle: an independent generic McMurchie-Davidson
// implementation, bite::oracle) decide whose deviation it is.
#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <sstream>
#include <string>

namespace bite::testing {

/// True if the disagreement between `ours` and `cint` is libcint's: ours agrees with the oracle block at least
/// ten times better than with libcint, and to 1e-12 + 1e-11 max|oracle| (the tolerance of the stress campaign).
inline bool libcint_is_off(std::span<const double> ours, std::span<const double> cint,
                           std::span<const double> oracle, std::string& why) {
  if (ours.size() != cint.size() || ours.size() != oracle.size()) {
    why = "arbiter: block sizes differ";
    return false;
  }
  double d_oracle = 0.0, d_cint = 0.0, scale = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    finite = finite && std::isfinite(ours[i]) && std::isfinite(oracle[i]);
    d_oracle = std::max(d_oracle, std::abs(ours[i] - oracle[i]));
    d_cint = std::max(d_cint, std::abs(ours[i] - cint[i]));
    scale = std::max(scale, std::abs(oracle[i]));
  }
  std::ostringstream s;
  s << "arbiter (prototype kernels): max|ours - oracle| = " << d_oracle << ", max|ours - libcint| = " << d_cint
    << ", max|oracle| = " << scale;
  why = s.str();
  return finite && d_oracle <= 0.1 * d_cint && d_oracle <= 1e-12 + 1e-11 * scale;
}

}  // namespace bite::testing
