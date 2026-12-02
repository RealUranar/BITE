// core/portability.hpp: aligned allocation and macros compile and behave on every platform.
#include <doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <random>
#include <sstream>

#include "bite/drivers.hpp"
#include "core/cgroup_memory.hpp"
#include "core/portability.hpp"
#include "core/result_buffer.hpp"

namespace {
double sum_restrict(const double* BITE_RESTRICT a, const double* BITE_RESTRICT b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
}  // namespace

TEST_CASE("aligned_malloc returns aligned, writable memory") {
  for (std::size_t align : {std::size_t{16}, std::size_t{32}, std::size_t{64}, std::size_t{128}}) {
    void* p = bite::detail::aligned_malloc(1000, align);
    REQUIRE(p != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(p) % align == 0);
    static_cast<char*>(p)[999] = 1;
    bite::detail::aligned_free(p);
  }
  void* z = bite::detail::aligned_malloc(0, 64);  // zero bytes: still a valid, freeable pointer
  CHECK(z != nullptr);
  bite::detail::aligned_free(z);
}

TEST_CASE("portability macros") {
  const double a[3] = {1, 2, 3}, b[3] = {4, 5, 6};
  CHECK(sum_restrict(a, b, 3) == 32.0);
  CHECK(BITE_LIKELY(true));
  CHECK_FALSE(BITE_UNLIKELY(false));
}

TEST_CASE("tensor allocations reject unaddressable sizes before touching the result") {
  const std::size_t largest = std::numeric_limits<std::size_t>::max();
  CHECK_THROWS_AS(bite::detail::result_buffer({largest}), std::bad_alloc);
  CHECK_THROWS_AS(bite::detail::result_buffer({largest, 2}), std::bad_alloc);
  CHECK(bite::detail::result_buffer({largest, largest, 0}).empty());

  constexpr int n = 65535;
  const bite::Basis basis({{0, {}, {1.0}, std::vector<double>(n, 1.0), n}},
                          bite::Angular::Cartesian, bite::Normalization::Raw);
  CHECK_THROWS_AS(bite::coulomb_4c(basis), std::bad_alloc);
}

TEST_CASE("cgroup memory limits follow the memory mount and accessible ancestors") {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("bite cgroup " + std::to_string(std::random_device{}()));
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{dir};
  const auto job = dir / "worker" / "job";
  std::filesystem::create_directories(job);
  std::ofstream(dir / "memory.max") << "max\n";
  std::ofstream(dir / "worker" / "memory.max") << "2097152\n";
  std::ofstream(job / "memory.max") << "4194304\n";
  std::ofstream(job / "memory.limit_in_bytes") << "1048576\n";

  std::string mount;
  for (char c : dir.generic_string()) {
    if (c == ' ') mount += "\\040";
    else mount += c;
  }
  std::istringstream v2("0::/slice/worker/job\n");
  std::istringstream v2_mounts("4 1 0:10 /slice " + mount + " rw,nosuid shared:1 - cgroup2 cgroup rw\n");
  CHECK(bite::detail::cgroup_memory_limit(v2, v2_mounts) == 2097152);

  std::istringstream v1("4:cpu:/another\n7:memory,hugetlb:/slice/worker/job\n");
  std::istringstream v1_mounts("5 1 0:11 /slice " + mount + " rw - cgroup cgroup rw,memory\n");
  CHECK(bite::detail::cgroup_memory_limit(v1, v1_mounts) == 1048576);

  std::ofstream(dir / "memory.max") << "3145728\n";
  std::istringstream private_root("0::/\n");
  std::istringstream private_mount("4 1 0:10 /slice " + mount + " rw - cgroup2 cgroup rw\n");
  CHECK(bite::detail::cgroup_memory_limit(private_root, private_mount) == 3145728);
}
