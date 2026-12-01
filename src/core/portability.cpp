#include "core/portability.hpp"

#include <cstdint>

#if defined(__linux__)
#include <algorithm>
#include <fstream>

#include "core/cgroup_memory.hpp"
#endif

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace bite::detail {

namespace {
std::size_t query_physical_memory() noexcept {
#if defined(_WIN32)
  MEMORYSTATUSEX st;
  st.dwLength = sizeof(st);
  if (!::GlobalMemoryStatusEx(&st)) return SIZE_MAX;
  return st.ullTotalPhys > SIZE_MAX ? SIZE_MAX : static_cast<std::size_t>(st.ullTotalPhys);
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = ::sysconf(_SC_PHYS_PAGES), size = ::sysconf(_SC_PAGESIZE);
  if (pages <= 0 || size <= 0) return SIZE_MAX;
  const std::size_t p = static_cast<std::size_t>(pages), s = static_cast<std::size_t>(size);
  return p > SIZE_MAX / s ? SIZE_MAX : p * s;
#else
  return SIZE_MAX;
#endif
}
}  // namespace

std::size_t physical_memory_bytes() noexcept {
  static const std::size_t bytes = query_physical_memory();   // asked once: the Engine checks it per block
  return bytes;
}

std::size_t allocation_limit_bytes() noexcept {
#if defined(__linux__)
  static const std::size_t limit = []() noexcept {
    const auto physical = physical_memory_bytes();
    try {
      std::ifstream membership("/proc/self/cgroup"), mounts("/proc/self/mountinfo");
      return std::min(physical, cgroup_memory_limit(membership, mounts));
    } catch (...) {
      return physical;
    }
  }();
  return limit;
#else
  return physical_memory_bytes();
#endif
}

}  // namespace bite::detail
