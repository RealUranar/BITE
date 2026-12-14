// scf cases for coulomb_4c_hessian (S6-15b memory cap): the RHF two-electron term (one term, core-Hamiltonian
// density, cj = 1/2, ck = -1/4), default screening, water/def2-TZVP and decane/def2-SVP, 1 and 8 threads, with the
// default ExecOptions::buffer_bytes and with 32 MiB (water also 4 MiB: its views take 24 MiB). One case per thread count, so that a filtered run of one case
// gives that configuration's peak resident memory (printed as ru_maxrss of the process after the case). Every case
// prints a hash of the result bits (FNV-1a over the doubles) so that two trees can be compared bit for bit.
// Included by bench/suite_scf.hpp (helpers of main.cpp visible).
#pragma once

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

#include <cstdint>
#include <cstring>

#include "bite/hessians.hpp"

void scf_cases_hess4c(Ctx& c) {
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
  };
  for (const char* buf : {"default", "cap32MiB", "cap4MiB"})
    for (const Sys& s : {Sys{"water/def2-TZVP", testing::water(), "def2-tzvp"},
                         Sys{"decane/def2-SVP", testing::decane(), "def2-svp"}})
      for (const int nt : {1, 8}) {
        const std::string name = std::string("hess4c ") + buf + " coulomb_4c_hessian " + s.label + " " +
                                 std::to_string(nt) + "t";
        if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
        const bool cap4 = std::strcmp(buf, "cap4MiB") == 0;
        if (cap4 && std::strcmp(s.basis, "def2-tzvp") != 0) continue;
        const Basis orb = load_basis(s.atoms, s.basis);
        const int natom = static_cast<int>(s.atoms.size());
        const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
        const std::vector<double> D = testing::core_density(orb, s.atoms);
        const double cj = 0.5, ck = -0.25;
        const double np = 0.5 * static_cast<double>(orb.nshell()) * static_cast<double>(orb.nshell() + 1);
        bool hashed = false;
        scf_case(c, name, n3 * n3, 0.5 * np * (np + 1.0), "quartet", {nt},
                 [&](int t, double* out) {
                   ExecOptions o;
                   o.nthreads = t;
                   if (std::strcmp(buf, "default") != 0) o.buffer_bytes = std::size_t{cap4 ? 4u : 32u} << 20;
                   coulomb_4c_hessian(orb, 1, D.data(), D.data(), &cj, &ck, natom, out, o);
                   if (hashed) return;
                   hashed = true;
                   std::uint64_t f = 1469598103934665603ull;
                   for (std::size_t i = 0; i < n3 * n3; ++i) {
                     std::uint64_t b;
                     std::memcpy(&b, out + i, sizeof b);
                     for (int k = 0; k < 8; ++k) f = (f ^ ((b >> (8 * k)) & 0xffu)) * 1099511628211ull;
                   }
                   std::printf("[scf  ] %s: result hash %016llx\n", name.c_str(), static_cast<unsigned long long>(f));
                 },
                 {});
#if !defined(_WIN32)
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        std::printf("[scf  ] %s: process peak RSS %.1f MiB\n", name.c_str(), static_cast<double>(ru.ru_maxrss) / 1024.0);
#endif
      }
}
