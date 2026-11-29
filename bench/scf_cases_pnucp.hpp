// scf cases for pnucp (included by bench/suite_scf.hpp): the fused pnucp (integrals/pnucp_kernel.cpp) against the
// previous path drv::pnucp_v0 ("old", checked to 1e-12) and against nuclear() on the same basis (cost reference),
// same binary, interleaved, 1 and 8 threads. Molecules and bases as the "pnucp benzene" case of suite_scf_threaded.
#pragma once

}  // namespace (bench/main.cpp's anonymous namespace)
namespace bite::drv {
void pnucp_v0(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt);
}
namespace {

void scf_cases_pnucp(Ctx& c) {
  const auto benz = testing::benzene();
  std::vector<PointCharge> q;
  for (const Atom& a : benz) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  for (const char* orb : {"def2-svp", "def2-tzvp"}) {
    const Basis o = load_basis(benz, orb);
    const std::size_t nb2 = o.nbf() * o.nbf();
    scf_case(c, std::string("pnucp A/B benzene/") + orb, nb2, static_cast<double>(nb2), "elem", {1, 8},
             [&](int nt, double* out) { pnucp(o, q, out, opt_nt(nt)); },
             {{"old", [&](int nt, double* out) { drv::pnucp_v0(o, q, out, opt_nt(nt)); }, 1e-12},
              {"nuclear", [&](int nt, double* out) { nuclear(o, q, out, opt_nt(nt)); }, -1.0}});
  }
}
