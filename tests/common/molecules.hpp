// Test molecules (header-only). All positions in bohr; geometries are idealised/literature values.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "gtoint/basis_io.hpp"

namespace gtoint::testing {

namespace detail {
inline Atom atom_ang(int Z, double x, double y, double z) {
  const double f = bohr_per_angstrom;
  return Atom{Z, {x * f, y * f, z * f}};
}
inline std::vector<Atom> shifted(std::vector<Atom> a, double dx_ang) {
  for (auto& at : a) at.position[0] += dx_ang * bohr_per_angstrom;
  return a;
}
}  // namespace detail

inline std::vector<Atom> h2() {  // r = 0.74 A along z
  return {detail::atom_ang(1, 0, 0, -0.37), detail::atom_ang(1, 0, 0, 0.37)};
}

inline std::vector<Atom> water() {  // r(OH) = 0.958 A, HOH = 104.5 deg
  return {detail::atom_ang(8, 0, 0, 0.1173), detail::atom_ang(1, 0, 0.7572, -0.4692),
          detail::atom_ang(1, 0, -0.7572, -0.4692)};
}

inline std::vector<Atom> ammonia() {  // r(NH) = 1.012 A, HNH ~ 106.7 deg, C3v about z
  const double r = 0.9377, zh = -0.2645;
  const double c = -0.5, s = std::sqrt(3.0) / 2;
  return {detail::atom_ang(7, 0, 0, 0.1139), detail::atom_ang(1, r, 0, zh),
          detail::atom_ang(1, r * c, r * s, zh), detail::atom_ang(1, r * c, -r * s, zh)};
}

inline std::vector<Atom> co2() {  // linear along z, r(CO) = 1.16 A
  return {detail::atom_ang(6, 0, 0, 0), detail::atom_ang(8, 0, 0, 1.16),
          detail::atom_ang(8, 0, 0, -1.16)};
}

inline std::vector<Atom> methane() {  // Td, r(CH) = 1.089 A
  const double a = 1.089 / std::sqrt(3.0);
  return {detail::atom_ang(6, 0, 0, 0), detail::atom_ang(1, a, a, a), detail::atom_ang(1, a, -a, -a),
          detail::atom_ang(1, -a, a, -a), detail::atom_ang(1, -a, -a, a)};
}

inline std::vector<Atom> benzene() {  // D6h, xy-plane, r(CC) = 1.397 A, r(CH) = 1.084 A
  std::vector<Atom> v;
  const double rc = 1.397, rh = 1.397 + 1.084;
  for (int k = 0; k < 6; ++k) {
    const double t = k * std::acos(-1.0) / 3.0;
    v.push_back(detail::atom_ang(6, rc * std::cos(t), rc * std::sin(t), 0));
    v.push_back(detail::atom_ang(1, rh * std::cos(t), rh * std::sin(t), 0));
  }
  return v;
}

inline std::vector<Atom> water_dimer_far() {  // two waters 10 A apart along x
  auto a = water();
  const auto b = detail::shifted(water(), 10.0);
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

inline std::vector<Atom> fe_co5() {  // Fe(CO)5, D3h trigonal bipyramid, Fe at origin
  std::vector<Atom> v;
  v.push_back(detail::atom_ang(26, 0, 0, 0));
  const double rax = 1.81, req = 1.83, rco = 1.15;
  for (int s : {1, -1}) {
    v.push_back(detail::atom_ang(6, 0, 0, s * rax));
    v.push_back(detail::atom_ang(8, 0, 0, s * (rax + rco)));
  }
  for (int k = 0; k < 3; ++k) {
    const double t = k * 2.0 * std::acos(-1.0) / 3.0;
    v.push_back(detail::atom_ang(6, req * std::cos(t), req * std::sin(t), 0));
    v.push_back(detail::atom_ang(8, (req + rco) * std::cos(t), (req + rco) * std::sin(t), 0));
  }
  return v;
}

/// n-alkane CnH(2n+2), idealised all-trans zigzag in the xy-plane: r(CC) = 1.54 A, r(CH) = 1.09 A,
/// all angles tetrahedral. Atom order: C0..C(n-1), then the hydrogens carbon by carbon.
inline std::vector<Atom> alkane(int n) {
  const double rcc = 1.54, rch = 1.09;
  const double s = std::sqrt(2.0 / 3.0), c = std::sqrt(1.0 / 3.0);  // sin, cos of half the tetrahedral angle
  std::vector<Atom> v;
  std::vector<std::array<double, 3>> pc;
  for (int k = 0; k < n; ++k) {
    pc.push_back({k * rcc * s, (k % 2) * rcc * c, 0.0});
    v.push_back(detail::atom_ang(6, pc.back()[0], pc.back()[1], pc.back()[2]));
  }
  for (int k = 0; k < n; ++k) {
    const double sy = (k % 2) ? 1.0 : -1.0;  // the two out-of-plane H point away from the chain neighbours
    const std::array<double, 3> h1{0.0, sy * c, s}, h2{0.0, sy * c, -s};
    std::vector<std::array<double, 3>> dirs{h1, h2};
    if (n == 1 || k == 0 || k == n - 1) {
      std::array<double, 3> b{0, 0, 0};  // unit vector to the single neighbour (none for methane-like n = 1)
      if (n > 1) {
        const auto& q = pc[static_cast<std::size_t>(k == 0 ? 1 : n - 2)];
        const auto& p = pc[static_cast<std::size_t>(k)];
        for (int d = 0; d < 3; ++d) b[static_cast<std::size_t>(d)] = (q[static_cast<std::size_t>(d)] - p[static_cast<std::size_t>(d)]) / rcc;
      }
      dirs.push_back({-b[0] - h1[0] - h2[0], -b[1] - h1[1] - h2[1], -b[2] - h1[2] - h2[2]});
    }
    const auto& p = pc[static_cast<std::size_t>(k)];
    for (const auto& d : dirs) v.push_back(detail::atom_ang(1, p[0] + rch * d[0], p[1] + rch * d[1], p[2] + rch * d[2]));
  }
  return v;
}

inline std::vector<Atom> decane() { return alkane(10); }  // C10H22, ~12.5 A long

inline std::vector<Atom> he_single() {  // one atom away from the origin (bohr)
  return {Atom{2, {0.3, -1.2, 2.5}}};
}

}  // namespace gtoint::testing
