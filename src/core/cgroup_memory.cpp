#include "core/cgroup_memory.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

namespace bite::detail {
namespace {

constexpr auto no_limit = std::numeric_limits<std::size_t>::max();

bool controller(std::string_view list, std::string_view name) {
  while (!list.empty()) {
    const auto comma = list.find(',');
    if (list.substr(0, comma) == name) return true;
    if (comma == std::string_view::npos) break;
    list.remove_prefix(comma + 1);
  }
  return false;
}

// mountinfo escapes whitespace and backslashes as three octal digits.
std::string unescape_mount(std::string_view path) {
  std::string decoded;
  for (std::size_t i = 0; i < path.size(); ++i) {
    const auto octal = [](char c) { return c >= '0' && c <= '7'; };
    if (path[i] == '\\' && i + 3 < path.size() && octal(path[i + 1]) &&
        octal(path[i + 2]) && octal(path[i + 3])) {
      decoded += static_cast<char>(64 * (path[i + 1] - '0') + 8 * (path[i + 2] - '0') + path[i + 3] - '0');
      i += 3;
    } else {
      decoded += path[i];
    }
  }
  return decoded;
}

std::size_t read_limit(const std::filesystem::path& file) {
  std::ifstream in(file);
  std::string value;
  std::size_t bytes = 0;
  if (!(in >> value)) return no_limit;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), bytes);
  // v2 uses "max" for unlimited; an unrepresentably large limit cannot constrain an allocation here.
  return error == std::errc{} && end == value.data() + value.size() ? bytes : no_limit;
}

}  // namespace

std::size_t cgroup_memory_limit(std::istream& membership, std::istream& mounts) {
  std::string v1, v2, line;
  while (std::getline(membership, line)) {
    const auto first = line.find(':');
    if (first == std::string::npos) continue;
    const auto second = line.find(':', first + 1);
    if (second == std::string::npos || second + 1 == line.size() || line[second + 1] != '/') continue;
    const auto names = std::string_view(line).substr(first + 1, second - first - 1);
    if (names.empty() && line.substr(0, first) == "0") v2 = line.substr(second + 1);
    if (controller(names, "memory")) v1 = line.substr(second + 1);
  }

  std::size_t limit = no_limit;
  while (std::getline(mounts, line)) {
    std::istringstream fields(line);
    std::string field, root, point, type, options;
    if (!(fields >> field >> field >> field >> root >> point)) continue;
    while (fields >> field && field != "-") {}
    if (!(fields >> type >> field >> options)) continue;
    const bool unified = type == "cgroup2";
    if (!unified && (type != "cgroup" || !controller(options, "memory"))) continue;
    const std::string& group = unified ? v2 : v1;
    if (group.empty()) continue;

    root = unescape_mount(root);
    std::string relative;
    if (root == "/") relative = group.substr(1);
    else if (group.starts_with(root + '/')) relative = group.substr(root.size() + 1);
    else if (group != root && group != "/") continue;
    // '/' can also denote the root in a private cgroup namespace.

    const std::filesystem::path mount = unescape_mount(point), subdir = relative;
    if (subdir.has_root_path()) continue;
    if (std::any_of(subdir.begin(), subdir.end(), [](const auto& part) { return part == ".." || part == "."; }))
      continue;
    const char* filename = unified ? "memory.max" : "memory.limit_in_bytes";
    limit = std::min(limit, read_limit(mount / filename));
    for (auto dir = subdir; !dir.empty(); dir = dir.parent_path())
      limit = std::min(limit, read_limit(mount / dir / filename));
  }
  return limit;
}

}  // namespace bite::detail
