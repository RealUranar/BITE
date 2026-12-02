#pragma once

#include <cstddef>
#include <iosfwd>

namespace bite::detail {

/// Linux cgroup memory limits visible in the process mounts (v1 and v2). SIZE_MAX if none can be read.
std::size_t cgroup_memory_limit(std::istream& membership, std::istream& mounts);

}  // namespace bite::detail
