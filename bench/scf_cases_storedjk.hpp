// StoredJK::contract; J only, K only, J+K (no second side), a symmetric density with nonsymmetric_k on against
// off, and two non-symmetric densities with nonsymmetric_k (J+K) against off; water cc-pVTZ and benzene def2-SVP,
// 1 and 8 threads. J+K on the 23-atom molecule of NoSpherA2's P1_test (def2-SVP), 1 and 8 threads, with the
// core density and with difference-like densities of 1e-6, 1e-10 and 1e-16 relative size (the last: every quartet
// screened, the fixed cost of a call); StoredJK::create on the same molecule.
// Included by suite_scf.hpp (inside bench/main.cpp's anonymous namespace).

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
    // J, K, J+K without a second side (the old path was deleted on 2026-11-30): kept for build-against-build runs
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
               {});
    }
    // symmetric density with nonsymmetric_k: default path against off (antisymmetric part computed)
    scf_case(c, std::string("StoredJK contract nonsymmetric_k symmetric D ") + label, 2 * nb2, 1.0, "call", {1, 8},
             [&](int nt, double* out) { s.contract(1, D.data(), out, out + nb2, eo(nt, true)); },
             {{"nsk off", [&](int nt, double* out) { s.contract(1, D.data(), out, out + nb2, eo(nt, false)); }, 0.0}});
    // two non-symmetric densities (as in the build_jk case of suite_scf.hpp) against the flag off (K of the
    // symmetric parts only: the cost of the antisymmetric part; no comparison)
    const std::size_t nb = o.nbf();
    std::vector<double> Dn(2 * nb2);
    for (std::size_t a = 0; a < nb; ++a)
      for (std::size_t b = 0; b < nb; ++b) {
        Dn[a * nb + b] = D[a * nb + b] * (a > b ? 1.3 : 0.7);
        Dn[nb2 + a * nb + b] = D[a * nb + b] * (a > b ? 0.6 : 1.2);
      }
    scf_case(c, std::string("StoredJK contract nonsymmetric_k nonsymmetric D x2 ") + label, 4 * nb2, 1.0, "call", {1, 8},
             [&](int nt, double* out) { s.contract(2, Dn.data(), out, out + 2 * nb2, eo(nt, true)); },
             {{"nsk off", [&](int nt, double* out) { s.contract(2, Dn.data(), out, out + 2 * nb2, eo(nt, false)); }, -1.0}});
  }
  // The molecule of NoSpherA2's tests/P1_test (XCW, 23 atoms: S2 Cl C7 H6 O4 N3, 280 functions in def2-SVP), the
  // largest StoredJK share of the end-to-end profile (audit/E2E_PROFILE_NOS.md). Cartesian coordinates from the
  // CIF's fractional ones; threshold 1e-12 at storage and contraction as in DUSK; one symmetric density, J + K.
  if (!c.opt.filter.empty() && std::string("scf/StoredJK contract J+K P1_test").find(c.opt.filter) == std::string::npos &&
      std::string("scf/StoredJK contract J+K dD 1e-6 P1_test").find(c.opt.filter) == std::string::npos &&
      std::string("scf/StoredJK contract J+K dD 1e-10 P1_test").find(c.opt.filter) == std::string::npos &&
      std::string("scf/StoredJK contract J+K dD 1e-16 P1_test").find(c.opt.filter) == std::string::npos &&
      std::string("scf/StoredJK create P1_test").find(c.opt.filter) == std::string::npos &&
      c.opt.filter.find("StoredJK") == std::string::npos)
    return;
  using testing::detail::atom_ang;
  const std::vector<Atom> p1 = {
      atom_ang(16, 6.2975, 0.6834, 3.5684),  atom_ang(16, 3.7036, 0.9439, 8.3126),  atom_ang(17, 2.5312, 3.8744, 7.3663),
      atom_ang(6, 4.1129, 1.7150, 6.7682),   atom_ang(6, 4.9774, 1.0416, 5.9204),   atom_ang(1, 5.3335, 0.0781, 6.2129),
      atom_ang(8, 5.4855, -0.3126, 2.9562),  atom_ang(8, 2.2882, 1.0354, 8.5086),   atom_ang(7, 5.2417, 3.4255, 3.1214),
      atom_ang(1, 4.9932, 4.3986, 2.9362),   atom_ang(6, 5.3298, 1.5965, 4.6966),   atom_ang(8, 7.4748, 0.2190, 4.2202),
      atom_ang(6, 4.8542, 2.8488, 4.3195),   atom_ang(8, 4.3167, -0.3434, 8.2987),  atom_ang(7, 4.4033, 1.8021, 9.4785),
      atom_ang(6, 3.6113, 2.9684, 6.3793),   atom_ang(7, 6.7314, 1.7362, 2.4241),   atom_ang(6, 6.1577, 2.8925, 2.2984),
      atom_ang(1, 6.4814, 3.5313, 1.4383),   atom_ang(6, 3.9842, 3.5356, 5.1748),   atom_ang(1, 3.5848, 4.5274, 4.9014),
      atom_ang(1, 3.9594, 2.6695, 9.6880),   atom_ang(1, 5.3992, 1.8563, 9.3948)};
  const Basis o = load_basis(p1, "def2-svp");
  const std::size_t nb2 = o.nbf() * o.nbf();
  const std::vector<double> D = testing::core_density(o, p1);
  ExecOptions bo;
  bo.nthreads = 8;
  bo.screening.threshold = 1e-12;
  // The build itself (the integral side, StoredJK::create): out[0] = stored bytes (results: tests, save() files)
  scf_case(c, "StoredJK create P1_test/def2-SVP", 1, 1.0, "call", {1, 8},
           [&](int nt, double* out) {
             ExecOptions e = bo;
             e.nthreads = nt;
             const auto s = StoredJK::create(o, e, std::size_t{1} << 34);
             out[0] = s ? static_cast<double>(s->bytes()) : -1.0;
           },
           {});
  auto st = StoredJK::create(o, bo, std::size_t{1} << 34);
  if (!st) return;
  scf_case(c, "StoredJK contract J+K P1_test/def2-SVP", 2 * nb2, 1.0, "call", {1, 8},
           [&](int nt, double* out) {
             ExecOptions e = bo;
             e.nthreads = nt;
             st->contract(1, D.data(), out, out + nb2, e);
           },
           {});
  // Difference-like densities (x D cos(0.3 (a + b)), symmetric) as in the incremental Fock builds of an SCF: the
  // screening drops most quartets and the late chunks are short (2026-12-11, I48). 1e-10: few quartets left; 1e-16:
  // none (2026-12-13, I73: the per-call cost of chunk buffers, fold and set-up). NoSpherA2's own P1_test run
  // contracts only full-size densities (max |D| 0.26 .. 1.8, I73).
  const std::size_t nb = o.nbf();
  for (const auto& [lab, x] : {std::pair{"1e-6", 1e-6}, std::pair{"1e-10", 1e-10}, std::pair{"1e-16", 1e-16}}) {
    std::vector<double> dD(nb2);
    for (std::size_t a = 0; a < nb; ++a)
      for (std::size_t b = 0; b < nb; ++b) dD[a * nb + b] = x * D[a * nb + b] * std::cos(0.3 * double(a + b));
    scf_case(c, std::string("StoredJK contract J+K dD ") + lab + " P1_test/def2-SVP", 2 * nb2, 1.0, "call", {1, 8},
             [&](int nt, double* out) {
               ExecOptions e = bo;
               e.nthreads = nt;
               st->contract(1, dD.data(), out, out + nb2, e);
             },
             {});
  }
}
