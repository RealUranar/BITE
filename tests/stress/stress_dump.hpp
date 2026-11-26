// gtoint_stress: case dump for the high-precision Python reference (tests/stress/hp_ref.py).
// Format (text, one item per line):
//   class NAME / omega W / order K OX OY OZ / charge Q X Y Z (repeated)
//   shell L NPRIM NCONTR X Y Z / exps ... / coefs ...       (internal coefficients, contraction-major)
//   block NAME N v0 v1 ...                                    (CARTESIAN blocks computed with these coefficients)
//   sphblock NAME N v...  and  c2s L v...                    (spherical blocks and cart->sph matrices)
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "gtoint/basis.hpp"
#include "math/cart2sph.hpp"

namespace stress {

struct Dump {
  std::FILE* f = nullptr;
  explicit Dump(const std::string& path) {
    if (!path.empty()) f = std::fopen(path.c_str(), "w");
  }
  ~Dump() {
    if (f) std::fclose(f);
  }
  Dump(const Dump&) = delete;
  Dump& operator=(const Dump&) = delete;
  explicit operator bool() const { return f != nullptr; }
  void line(const std::string& s) {
    if (f) std::fprintf(f, "%s\n", s.c_str());
  }
  void shell(const gtoint::ShellView& s) {
    if (!f) return;
    std::fprintf(f, "shell %d %d %d %.17g %.17g %.17g\nexps", s.l, s.nprim, s.ncontr, s.center[0], s.center[1],
                 s.center[2]);
    for (int p = 0; p < s.nprim; ++p) std::fprintf(f, " %.17g", s.exps[p]);
    std::fprintf(f, "\ncoefs");
    for (int i = 0; i < s.nprim * s.ncontr; ++i) std::fprintf(f, " %.17g", s.coefs[i]);
    std::fprintf(f, "\n");
  }
  void block(const char* tag, const std::string& name, const double* v, std::size_t n) {
    if (!f) return;
    std::fprintf(f, "%s %s %zu", tag, name.c_str(), n);
    for (std::size_t i = 0; i < n; ++i) std::fprintf(f, " %.17g", v[i]);
    std::fprintf(f, "\n");
  }
  void c2s(int l) {
    if (!f) return;
    const double* m = gtoint::math::cart2sph_matrix(l);
    std::fprintf(f, "c2s %d", l);
    for (int i = 0; i < gtoint::nsph(l) * gtoint::ncart(l); ++i) std::fprintf(f, " %.17g", m[i]);
    std::fprintf(f, "\n");
  }
};

}  // namespace stress
