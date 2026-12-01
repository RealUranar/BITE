#pragma once

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <new>
#include <vector>

#include "core/portability.hpp"

namespace bite::detail {

inline std::size_t result_size(std::initializer_list<std::size_t> dimensions) {
  if (std::find(dimensions.begin(), dimensions.end(), 0) != dimensions.end()) return 0;
  std::size_t n = 1;
  for (std::size_t dim : dimensions) {
    if (n > std::numeric_limits<std::size_t>::max() / dim) throw std::bad_alloc();
    n *= dim;
  }
  return n;
}

inline std::size_t triangle_size(std::size_t n) {
  if (n == std::numeric_limits<std::size_t>::max()) throw std::bad_alloc();
  return n % 2 == 0 ? result_size({n / 2, n + 1}) : result_size({n, (n + 1) / 2});
}

inline std::vector<double> result_buffer(std::initializer_list<std::size_t> dimensions) {
  const auto n = result_size(dimensions);
  if (n != 0) guard_double_allocation(n);
  return std::vector<double>(n);
}

}  // namespace bite::detail
