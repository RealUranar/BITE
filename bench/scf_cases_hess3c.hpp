// scf cases for coulomb_3c_hessian (S6-8 screening): the RI-J three-index Hessian term with the core-Hamiltonian
// density and its Coulomb-metric fit coefficients, default screening, decane (32 atoms) and eicosane (62 atoms)
// def2-SVP + def2-universal-jkfit, 1 and 8 threads; "screening off" (decane) prints a hash of the result bits
// (FNV-1a over the doubles) so that two trees can be compared bit for bit from their logs.
// Included by bench/suite_scf.hpp (helpers of main.cpp visible).
#pragma once

#include <cstdint>
#include <cstring>

#include "bite/hessians.hpp"

void scf_cases_hess3c(Ctx& c) {
  auto wanted = [&](const std::string& n) { return c.opt.filter.empty() || ("scf/" + n).find(c.opt.filter) != std::string::npos; };
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    bool off;
  };
  for (const Sys& s : {Sys{"decane", testing::decane(), false}, Sys{"eicosane", testing::alkane(20), false},
                       Sys{"decane", testing::decane(), true}}) {
    const std::string name = std::string("hess3c coulomb_3c_hessian ") + s.label + "/def2-SVP+jkfit" +
                             (s.off ? " screening off" : "");
    if (!wanted(name)) continue;
    const Basis orb = load_basis(s.atoms, "def2-svp");
    const Basis aux = load_basis(s.atoms, "def2-universal-jkfit");
    const int natom = static_cast<int>(s.atoms.size());
    const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
    const std::vector<double> D = testing::core_density(orb, s.atoms);
    const std::vector<double> cf = fit_density(orb, aux, D);
    const double triples = 0.5 * static_cast<double>(orb.nshell()) * static_cast<double>(orb.nshell() + 1) *
                           static_cast<double>(aux.nshell());
    std::printf("[scf  ] %s: %zu functions, %zu auxiliary\n", name.c_str(), orb.nbf(), aux.nbf());
    bool hashed[2] = {false, false};
    scf_case(c, name, n3 * n3, triples, "triple", {1, 8},
             [&](int nt, double* out) {
               ExecOptions o;
               o.nthreads = nt;
               if (s.off) o.screening = Screening::off();
               coulomb_3c_hessian(orb, aux, D.data(), cf.data(), natom, out, o);
               bool& h = hashed[nt == 1 ? 0 : 1];
               if (s.off && !h) {
                 h = true;
                 std::uint64_t f = 1469598103934665603ull;
                 for (std::size_t i = 0; i < n3 * n3; ++i) {
                   std::uint64_t b;
                   std::memcpy(&b, out + i, sizeof b);
                   for (int k = 0; k < 8; ++k) f = (f ^ ((b >> (8 * k)) & 0xffu)) * 1099511628211ull;
                 }
                 std::printf("[scf  ] %s %d thr: result hash %016llx\n", name.c_str(), nt, static_cast<unsigned long long>(f));
               }
             },
             {});
  }
}
