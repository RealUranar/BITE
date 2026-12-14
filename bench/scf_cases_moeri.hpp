// scf cases for mo_eri (included by bench/suite_scf.hpp): the direct AO-to-MO transform (src/drivers/mo_eri.cpp)
// at 1 and 8 threads against mo_eri_half followed by the first-index gemm per bra shell (the route mo_eri took up
// to f3438fc), same binary, interleaved, results checked. (ia|jb) of benzene/def2-SVP (21 occupied, 93 virtual
// columns) and all 58 columns of water/cc-pVTZ. The coefficients are fixed pseudo-random numbers: the work does
// not depend on them (no MO-side screening).
#pragma once

void scf_cases_moeri(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* orb;
    std::size_t nocc;  ///< 0: all columns in every index
  };
  for (const Sys& s : {Sys{"(ia|jb) benzene/def2-SVP", testing::benzene(), "def2-svp", 21},
                       Sys{"full water/cc-pVTZ", testing::water(), "cc-pvtz", 0}}) {
    const std::string name = std::string("mo_eri ") + s.label;
    if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
    const Basis o = load_basis(s.atoms, s.orb);
    const std::size_t n = o.nbf();
    const std::size_t no = s.nocc ? s.nocc : n, nv = s.nocc ? n - s.nocc : n;
    std::vector<double> occ(n * no), vir(n * nv);
    double phase = 0.3;
    for (auto* m : {&occ, &vir})
      for (double& v : *m) {
        v = 0.4 * std::sin(phase);
        phase += 0.7;
      }
    const MOCoefficients co{no, occ}, cv{nv, s.nocc ? std::span<const double>(vir) : std::span<const double>(occ)};
    const MOCoefficients c1 = co, c2 = s.nocc ? cv : co, c3 = co, c4 = s.nocc ? cv : co;
    const std::size_t n234 = c2.nmo * c3.nmo * c4.nmo, size = c1.nmo * n234;
    scf_case(c, name, size, static_cast<double>(size), "elem", {1, 8},
             [&](int nt, double* out) { mo_eri(o, c1, c2, c3, c4, std::span<double>(out, size), opt_nt(nt)); },
             {{"half+C1",
               [&](int nt, double* out) {
                 std::fill(out, out + size, 0.0);
                 mo_eri_half(o, c2, c3, c4,
                             [&](std::size_t a0, std::size_t na, std::span<const double> block) {
                               la::gemm(true, false, static_cast<int>(c1.nmo), static_cast<int>(n234),
                                        static_cast<int>(na), 1.0, c1.values.data() + a0 * c1.nmo,
                                        static_cast<int>(c1.nmo), block.data(), static_cast<int>(n234), 1.0, out,
                                        static_cast<int>(n234), nt);
                             },
                             opt_nt(nt));
               },
               1e-10}});
  }
}
