// Tolerance comparison of two tensors (header-only).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <sstream>
#include <string>

namespace gtoint::testing {

struct CompareResult {
  double max_abs = 0.0;     ///< max |ours - ref|
  double max_rel = 0.0;     ///< max |ours - ref| / max(|ref|, tiny)
  std::size_t worst = 0;    ///< index with the largest |d| / (abs_tol + rel_tol |ref|)
  bool ok = true;           ///< all |d| <= abs_tol + rel_tol |ref| (and finite, equal sizes)
  bool size_mismatch = false;
};

inline CompareResult compare(std::span<const double> ours, std::span<const double> ref,
                             double abs_tol = 1e-12, double rel_tol = 1e-10) {
  CompareResult r;
  if (ours.size() != ref.size()) {
    r.ok = false;
    r.size_mismatch = true;
    return r;
  }
  double worst_ratio = -1.0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    if (!std::isfinite(ours[i]) || !std::isfinite(ref[i])) {
      r.ok = false;
      r.worst = i;
      r.max_abs = std::numeric_limits<double>::infinity();
      return r;
    }
    const double d = std::abs(ours[i] - ref[i]);
    const double tol = abs_tol + rel_tol * std::abs(ref[i]);
    r.max_abs = std::max(r.max_abs, d);
    r.max_rel = std::max(r.max_rel, d / std::max(std::abs(ref[i]), 1e-300));
    const double ratio = d / tol;
    if (ratio > worst_ratio) { worst_ratio = ratio; r.worst = i; }
    if (d > tol) r.ok = false;
  }
  return r;
}

inline std::string describe(const CompareResult& r, std::span<const double> ours,
                            std::span<const double> ref) {
  std::ostringstream os;
  os.precision(17);
  if (r.size_mismatch) {
    os << "size mismatch: ours " << ours.size() << " vs ref " << ref.size();
    return os.str();
  }
  os << "max_abs=" << r.max_abs << " max_rel=" << r.max_rel << " (n=" << ours.size() << ")";
  if (!ours.empty())
    os << "; worst index " << r.worst << ": ours=" << ours[r.worst] << " ref=" << ref[r.worst];
  return os.str();
}

}  // namespace gtoint::testing
