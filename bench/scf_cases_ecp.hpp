// ECP integrals (backlog 11 / 12): ecp and ecp_gradient, present path ("new": cached angular tables, default
// screening) against the old path kept in this binary (drv::ecp_v0 / ecp_gradient_v0: no cache, no screening) and
// against the new path with screening off ("noscr"), RbH and CH3I with def2-SVP + def2 ECP, 1 and 8 threads.
// Included by bench/suite_scf.hpp (inside bench/main.cpp's anonymous namespace).
#pragma once

}  // namespace (bench/main.cpp's anonymous namespace)
#include "bite/ecp.hpp"
namespace bite::drv {
// src/drivers/ecp.cpp: the ECP drivers before backlog 11 / 12, kept for the same-binary A/B below
void ecp_v0(const Basis& basis, std::span<const EcpCenter> centers, double* out, const ExecOptions& opt);
void ecp_gradient_v0(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                     const ExecOptions& opt);
}  // namespace bite::drv
namespace {

void scf_cases_ecp(Ctx& c) {
  const std::string root = BITE_SOURCE_DIR;
  const std::string heavy_file = root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs";
  BasisSet set = load_gaussian94(root + "/data/basis/def2-svp.gbs");
  const BasisSet heavy = load_gaussian94(heavy_file);
  for (int z : heavy.elements()) {
    const auto s = heavy.shells(z);
    set.set_element(z, std::vector<ElementShell>(s.begin(), s.end()));
  }
  const EcpSet ecps = load_gaussian94_ecp(heavy_file);
  const double A = bohr_per_angstrom;
  // CH3I: C-I 2.14 A, C-H 1.09 A, H-C-I 108 degrees
  std::vector<Atom> ch3i = {{6, {0, 0, 0}}, {53, {0, 0, 2.14 * A}}};
  for (int k = 0; k < 3; ++k) {
    const double th = 108.0 * 3.14159265358979323846 / 180.0, ph = 2.0 * 3.14159265358979323846 * k / 3.0;
    ch3i.push_back({1, {1.09 * A * std::sin(th) * std::cos(ph), 1.09 * A * std::sin(th) * std::sin(ph), 1.09 * A * std::cos(th)}});
  }
  const std::vector<Atom> rbh = {{37, {0, 0, 0}}, {1, {0, 0, 2.37 * A}}};
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"RbH", rbh},
                                     std::pair<const char*, std::vector<Atom>>{"CH3I", ch3i}}) {
    const Basis b = make_basis(atoms, set, Angular::Spherical);
    const std::vector<EcpCenter> cs = make_ecp(atoms, ecps);
    const std::size_t n = b.nbf(), n2 = n * n;
    const int natom = static_cast<int>(atoms.size());
    std::vector<double> D(n2);
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<double> ud(-1.0, 1.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = ud(rng);
    auto opt = [](int nt, bool screen) {
      ExecOptions o;
      o.nthreads = nt;
      if (!screen) o.screening = Screening::off();
      return o;
    };
    const std::string tag = std::string(label) + "/def2-SVP+ECP (" + std::to_string(n) + " bf)";
    // tolerances: old vs new (screening off) must agree to 1e-15 absolute (they are bit-identical); with default
    // screening every element is within 1e-14 (matrix) and every gradient component within npairs x 1e-14.
    const double npairs = 0.5 * static_cast<double>(b.nshell() * (b.nshell() + 1));
    scf_case(c, "ecp " + tag, n2, static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp(b, cs, out, opt(nt, true)); },
             {{"old", [&](int nt, double* out) { drv::ecp_v0(b, cs, out, opt(nt, false)); }, 1e-14},
              {"noscr", [&](int nt, double* out) { ecp(b, cs, out, opt(nt, false)); }, 1e-14}});
    scf_case(c, "ecp_gradient " + tag, 3 * static_cast<std::size_t>(natom), static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, true)); },
             {{"old", [&](int nt, double* out) { drv::ecp_gradient_v0(b, cs, D.data(), natom, out, opt(nt, false)); }, npairs * 1e-14},
              {"noscr", [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, false)); }, npairs * 1e-14}});
  }
}
