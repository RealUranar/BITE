// StoredJK::contract; J only, K only, J+K, water cc-pVTZ and benzene def2-SVP, 1 and 8 threads;
// nonsymmetric_k on / off with a symmetric density (printed "(x)" = time on / time off).
// Included by suite_scf.hpp (inside bench/main.cpp's anonymous namespace).

}  // namespace (reopened below): the old path lives in bite::drv
namespace bite::drv {
void contract_v0(const StoredJK& s, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt);
}
namespace {

void scf_cases_storedjk(Ctx& c) {
  for (const auto& [label, atoms, orb] : {std::tuple{"water/cc-pVTZ", testing::water(), "cc-pvtz"},
                                          std::tuple{"benzene/def2-SVP", testing::benzene(), "def2-svp"}}) {
    if (!c.opt.filter.empty() && std::string("scf/StoredJK").find(c.opt.filter) == std::string::npos &&
        c.opt.filter.find("StoredJK") == std::string::npos)
      continue;
    const Basis o = load_basis(atoms, orb);
    const std::size_t nb2 = o.nbf() * o.nbf();
    const std::vector<double> D = testing::core_density(o, atoms);
    ExecOptions bo;
    bo.nthreads = 8;
    auto st = StoredJK::create(o, bo, std::size_t{1} << 34);
    if (!st) continue;
    const StoredJK& s = *st;
    auto eo = [](int nt, bool nsk) {
      ExecOptions e;
      e.nthreads = nt;
      e.nonsymmetric_k = nsk;
      return e;
    };
    struct Mode {
      const char* name;
      bool j, k;
    };
    for (const Mode m : {Mode{"J", true, false}, Mode{"K", false, true}, Mode{"J+K", true, true}}) {
      const std::size_t sz = (m.j ? nb2 : 0) + (m.k ? nb2 : 0);
      scf_case(c, std::string("StoredJK contract ") + m.name + " " + label, sz, 1.0, "call", {1, 8},
               [&](int nt, double* out) {
                 s.contract(1, D.data(), m.j ? out : nullptr, m.k ? out + (m.j ? nb2 : 0) : nullptr, eo(nt, false));
               },
               // old = drv::contract_v0 (scalar K loop), same binary, interleaved; only K modes differ
               m.k ? std::vector<ScfAlt>{{"old",
                                          [&](int nt, double* out) {
                                            drv::contract_v0(s, 1, D.data(), m.j ? out : nullptr,
                                                             out + (m.j ? nb2 : 0), eo(nt, false));
                                          },
                                          1e-12}}
                   : std::vector<ScfAlt>{});
    }
    // symmetric density with nonsymmetric_k: default path against off (antisymmetric part computed)
    scf_case(c, std::string("StoredJK contract nonsymmetric_k symmetric D ") + label, 2 * nb2, 1.0, "call", {1, 8},
             [&](int nt, double* out) { s.contract(1, D.data(), out, out + nb2, eo(nt, true)); },
             {{"nsk off", [&](int nt, double* out) { s.contract(1, D.data(), out, out + nb2, eo(nt, false)); }, 0.0}});
  }
}
