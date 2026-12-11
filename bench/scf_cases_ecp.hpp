// ECP integrals (backlog 11 / 12): ecp and ecp_gradient, present path (cached angular tables, default
// screening) against the same path with screening off ("noscr"), RbH, CH3I and AuCl(PH3) (issue #27: a d10 metal with f
// functions, def2 ECP60MWB) with def2-SVP + def2 ECP, 1 and 8 threads.
// Included by bench/suite_scf.hpp (inside bench/main.cpp's anonymous namespace).
#pragma once

}  // namespace (bench/main.cpp's anonymous namespace)
#include "bite/ecp.hpp"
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
  EcpSet ecps = load_gaussian94_ecp(heavy_file);
  {
    const std::string au_file = root + "/tests/unit/data/def2_svp_ecp_Au.gbs";
    const BasisSet au = load_gaussian94(au_file);
    const auto s = au.shells(79);
    set.set_element(79, std::vector<ElementShell>(s.begin(), s.end()));
    ecps.set_element(79, load_gaussian94_ecp(au_file).potential(79));
  }
  const double A = bohr_per_angstrom;
  // CH3I: C-I 2.14 A, C-H 1.09 A, H-C-I 108 degrees
  std::vector<Atom> ch3i = {{6, {0, 0, 0}}, {53, {0, 0, 2.14 * A}}};
  for (int k = 0; k < 3; ++k) {
    const double th = 108.0 * 3.14159265358979323846 / 180.0, ph = 2.0 * 3.14159265358979323846 * k / 3.0;
    ch3i.push_back({1, {1.09 * A * std::sin(th) * std::cos(ph), 1.09 * A * std::sin(th) * std::sin(ph), 1.09 * A * std::cos(th)}});
  }
  const std::vector<Atom> rbh = {{37, {0, 0, 0}}, {1, {0, 0, 2.37 * A}}};
  // AuCl(PH3): linear Cl-Au-P along z, Au-Cl 2.28 A, Au-P 2.23 A, P-H 1.42 A, Au-P-H 117 degrees
  std::vector<Atom> aucl = {{79, {0, 0, 0}}, {17, {0, 0, -2.28 * A}}, {15, {0, 0, 2.23 * A}}};
  for (int k = 0; k < 3; ++k) {
    const double th = 63.0 * 3.14159265358979323846 / 180.0, ph = 2.0 * 3.14159265358979323846 * k / 3.0 + 0.3;
    aucl.push_back({1, {1.42 * A * std::sin(th) * std::cos(ph), 1.42 * A * std::sin(th) * std::sin(ph),
                        (2.23 + 1.42 * std::cos(th)) * A}});
  }
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"RbH", rbh},
                                     std::pair<const char*, std::vector<Atom>>{"CH3I", ch3i},
                                     std::pair<const char*, std::vector<Atom>>{"AuClPH3", aucl}}) {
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
    // tolerances: with default screening every element is within 1e-14 (matrix) and every gradient component within npairs x 1e-14.
    const double npairs = 0.5 * static_cast<double>(b.nshell() * (b.nshell() + 1));
    scf_case(c, "ecp " + tag, n2, static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp(b, cs, out, opt(nt, true)); },
             {{"noscr", [&](int nt, double* out) { ecp(b, cs, out, opt(nt, false)); }, 1e-14}});
    scf_case(c, "ecp_gradient " + tag, 3 * static_cast<std::size_t>(natom), static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, true)); },
             {{"noscr", [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, false)); }, npairs * 1e-14}});
  }
}
