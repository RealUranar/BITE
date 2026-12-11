#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "bite/basis.hpp"

namespace bite::drv {

// Keep a value snapshot so an Engine can reuse pairs across different ShellView buffers
// and still detect edits to a caller's reused buffer.
class ShellPairKey {
 public:
  bool matches(const ShellView& a, const ShellView& b) const noexcept {
    const double* key = values_.data();
    return !values_.empty() && consume(key, a) && consume(key, b);
  }

  /// One-shell form (the one-centre data of Engine::coulomb(a, b)); a key holds either one shell or a pair,
  /// never both kinds (each Engine cache uses one form only).
  bool matches(const ShellView& a) const noexcept {
    const double* key = values_.data();
    return !values_.empty() && consume(key, a);
  }

  void clear() noexcept { values_.clear(); }

  void save(const ShellView& a) {
    values_.clear();
    values_.reserve(6 + exponent_count(a) + coefficient_count(a));
    append(a);
  }

  void save(const ShellView& a, const ShellView& b) {
    values_.clear();
    values_.reserve(12 + exponent_count(a) + coefficient_count(a) + exponent_count(b) + coefficient_count(b));
    append(a);
    append(b);
  }

 private:
  static std::size_t exponent_count(const ShellView& s) noexcept { return static_cast<std::size_t>(s.nprim); }
  static std::size_t coefficient_count(const ShellView& s) noexcept {
    return exponent_count(s) * static_cast<std::size_t>(s.ncontr);
  }

  static bool consume(const double*& key, const ShellView& s) noexcept {
    if (key[0] != s.l || key[1] != s.nprim || key[2] != s.ncontr) return false;
    key += 3;
    if (!std::equal(s.center, s.center + 3, key)) return false;
    key += 3;
    if (!std::equal(s.exps, s.exps + exponent_count(s), key)) return false;
    key += exponent_count(s);
    if (!std::equal(s.coefs, s.coefs + coefficient_count(s), key)) return false;
    key += coefficient_count(s);
    return true;
  }

  void append(const ShellView& s) {
    values_.push_back(static_cast<double>(s.l));
    values_.push_back(static_cast<double>(s.nprim));
    values_.push_back(static_cast<double>(s.ncontr));
    values_.insert(values_.end(), s.center, s.center + 3);
    values_.insert(values_.end(), s.exps, s.exps + exponent_count(s));
    values_.insert(values_.end(), s.coefs, s.coefs + coefficient_count(s));
  }

  std::vector<double> values_;
};

}  // namespace bite::drv
