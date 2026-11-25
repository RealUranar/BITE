// Shared body of the golden test files: check every manifest data set selected by a predicate.
#pragma once

#include <doctest.h>

#include <chrono>
#include <cstdio>
#include <functional>

#include "common/golden_io.hpp"

namespace gtoint::testing::golden {

inline void run_group(const char* what, const std::function<bool(const Dataset&)>& select, std::size_t min_count) {
  const fs::path dir = golden_dir();
  const std::vector<Dataset> all = read_manifest(dir);
  std::size_t n = 0;
  for (const Dataset& d : all) {
    if (!select(d)) continue;
    ++n;
    const auto t0 = std::chrono::steady_clock::now();
    Verdict v;
    try {
      v = check_dataset(dir, d);
    } catch (const std::exception& e) {
      v.ok = false;
      v.message = d.name + ": exception: " + e.what();
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  golden %-44s worst/tol=%-9.3g %.2fs\n", d.name.c_str(), v.worst_ratio, sec);
    CHECK_MESSAGE(v.ok, v.message);
  }
  INFO(what << ": expected at least " << min_count << " data sets, found " << n);
  CHECK(n >= min_count);
}

}  // namespace gtoint::testing::golden
