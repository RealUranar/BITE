// Golden data whose reference numbers come from libcint (low angular momentum, strict tolerance
// 1e-12 + 1e-10 |ref|). Recomputed with the public gtoint API only; libcint itself is not needed.
#include "golden_common.hpp"

using namespace gtoint::testing::golden;

TEST_CASE("golden: libcint-sourced data sets") {
  run_group("libcint", [](const Dataset& d) { return d.source == "libcint"; }, 27);
}

TEST_CASE("golden: data directory is consistent with the manifest") {
  namespace fs = std::filesystem;
  const fs::path dir = golden_dir();
  const std::vector<Dataset> all = read_manifest(dir);
  std::map<std::string, int> used;
  // every data set is covered by exactly one of the golden test files (libcint / self sampled / blocks)
  for (const Dataset& d : all) {
    const bool lc = d.source == "libcint", blk = d.storage == "blocks", self = d.source == "gtoint-self" && !blk;
    CHECK_MESSAGE((int(lc) + int(blk) + int(self)) == 1, d.name << ": not covered by a golden test group");
    CHECK_MESSAGE((d.source == "libcint" || d.source == "gtoint-self"), d.name << ": unknown source " << d.source);
  }
  for (const Dataset& d : all)
    for (const std::string* f : {&d.file, &d.index_file, &d.scale_file, &d.shells_file})
      if (!f->empty()) {
        CHECK_MESSAGE(fs::exists(dir / *f), d.name << ": missing file " << *f);
        ++used[*f];
      }
  for (const auto& e : fs::directory_iterator(dir)) {
    const std::string n = e.path().filename().string();
    if (n == "manifest.txt" || n[0] == '.') continue;
    CHECK_MESSAGE(used.count(n), "file not referenced by the manifest: " << n);
  }
  std::uintmax_t total = 0;
  for (const auto& e : fs::directory_iterator(dir)) total += e.is_regular_file() ? e.file_size() : 0;
  CHECK(all.size() >= 38);
  CHECK_MESSAGE(total <= 6u * 1024 * 1024, "golden data larger than 6 MB: " << total);
}
