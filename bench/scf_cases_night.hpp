// Cases for the quiet timing run ("night "): ECP screening on 12 CH3I, B tensor on sucrose, B tensor on eicosane at 32 threads.
// Included by bench/suite_scf.hpp after the other case files (their helpers, drv::b_tensor_*_v0, are visible).
// Memory: scf_case holds two output buffers of the case size. sucrose packed: np*m doubles each (np = 93528 pairs of
// 432 functions, m = aux functions printed at run time, about 2 GB per buffer); sucrose pairs: the significant-pair
// blocks, no larger; eicosane packed: np*m with 490 functions, the same size as the existing eicosane case (below 8 GB
// for both buffers); ECP cases: n^2 doubles (a few MB).
// Run: tools\run_bench.ps1 -Suite scf -Filter "night" ...
#pragma once

void scf_cases_night(Ctx& c) {
  auto wanted = [&](const std::string& n) { return c.opt.filter.empty() || ("scf/" + n).find(c.opt.filter) != std::string::npos; };
  const double A = bohr_per_angstrom;

  // 1. ECP screening, 12 CH3I in a row (6 A apart along x), basis and ECP as in scf_cases_ecp.
  if (wanted("night ecp") || wanted("night ecp_gradient")) {
    const std::string root = BITE_SOURCE_DIR;
    const std::string heavy_file = root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs";
    BasisSet set = load_gaussian94(root + "/data/basis/def2-svp.gbs");
    const BasisSet heavy = load_gaussian94(heavy_file);
    for (int z : heavy.elements()) {
      const auto s = heavy.shells(z);
      set.set_element(z, std::vector<ElementShell>(s.begin(), s.end()));
    }
    const EcpSet ecps = load_gaussian94_ecp(heavy_file);
    std::vector<Atom> ch3i = {{6, {0, 0, 0}}, {53, {0, 0, 2.14 * A}}};
    for (int k = 0; k < 3; ++k) {
      const double th = 108.0 * 3.14159265358979323846 / 180.0, ph = 2.0 * 3.14159265358979323846 * k / 3.0;
      ch3i.push_back({1, {1.09 * A * std::sin(th) * std::cos(ph), 1.09 * A * std::sin(th) * std::sin(ph), 1.09 * A * std::cos(th)}});
    }
    std::vector<Atom> atoms;
    for (int m = 0; m < 12; ++m)
      for (Atom a : ch3i) {
        a.position[0] += 6.0 * A * m;
        atoms.push_back(a);
      }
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
    const std::string tag = "12xCH3I/def2-SVP+ECP (" + std::to_string(n) + " bf)";
    const double npairs = 0.5 * static_cast<double>(b.nshell() * (b.nshell() + 1));
    scf_case(c, "night ecp " + tag, n2, static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp(b, cs, out, opt(nt, true)); },
             {{"noscreen", [&](int nt, double* out) { ecp(b, cs, out, opt(nt, false)); }, 1e-14}});
    scf_case(c, "night ecp_gradient " + tag, 3 * static_cast<std::size_t>(natom), static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, true)); },
             {{"noscreen", [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, false)); }, npairs * 1e-14}});
  }

  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };

  // 2. sucrose (45 atoms, Angstrom), 3. eicosane at 32 threads
  static const char* sucrose_xyz = R"(O -3.1626 8.1539 9.2852
O -4.3042 6.8835 11.4474
H -4.3918 7.9192 11.6658
O -3.1839 4.5303 8.9842
H -2.5519 3.8026 8.7758
O -0.3963 5.1113 8.5560
H 0.1149 4.9539 7.7278
O 0.1432 7.8342 7.7227
H 0.7896 8.4251 8.1724
O -3.1700 10.8064 7.5366
O -5.5864 9.5590 8.7496
H -4.6391 9.2100 9.0298
O -5.7480 10.7781 5.0666
H -6.5984 10.3089 5.1215
O -3.3372 8.8618 4.5119
H -3.6557 8.0936 4.9331
O -0.3537 9.5784 5.6135
H -0.2104 8.8088 6.1716
O -2.4807 8.6104 7.1080
C -3.6880 6.8245 9.0926
H -4.1357 6.6982 8.0633
C -4.7913 6.6589 10.1310
H -5.1503 5.6429 10.0673
H -5.6493 7.4134 9.9053
C -2.5820 5.7807 9.2541
H -2.1931 5.8086 10.2875
C -1.4174 6.0831 8.3136
H -1.7671 5.9743 7.2736
C -0.9259 7.4951 8.6002
H -0.5892 7.5355 9.6523
C -2.0676 8.5129 8.4660
H -1.7717 9.4891 8.8308
C -2.5414 9.9536 6.6087
C -1.1311 10.4906 6.3830
H -0.6696 10.6840 7.3308
H -1.1889 11.4515 5.8646
C -3.4577 9.9665 5.3691
H -3.1980 10.8409 4.7955
C -4.8381 10.1804 5.9792
H -5.2345 9.2275 6.3463
C -4.5372 11.0988 7.1589
H -4.5582 12.1579 6.8587
C -5.4507 10.9194 8.3564
H -6.4673 11.2770 8.0591
H -5.0746 11.5474 9.1992
)";
  std::vector<Atom> sucrose;
  {
    std::istringstream is(sucrose_xyz);
    std::string sym;
    double x, y, z;
    while (is >> sym >> x >> y >> z) sucrose.push_back({sym == "H" ? 1 : sym == "C" ? 6 : 8, {x * A, y * A, z * A}});
  }

  auto btensor = [&](const char* label, const std::vector<Atom>& atoms, std::initializer_list<int> nts, bool with_pairs) {
    const std::string tag = std::string(label) + "/def2-SVP+jkfit";
    const std::string npk = "night b_tensor_packed A/B " + tag, npr = "night b_tensor_pairs A/B " + tag;
    if (!wanted(npk) && !(with_pairs && wanted(npr))) return;
    const Basis o = load_basis(atoms, "def2-svp"), jk = load_basis(atoms, "def2-universal-jkfit");
    const std::size_t n = o.nbf(), m = jk.nbf(), np = n * (n + 1) / 2;
    std::vector<std::unique_ptr<DensityFitter>> fit(33);
    for (int nt : nts) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      fit[static_cast<std::size_t>(nt)] = std::make_unique<DensityFitter>(jk, fo);
      (void)fit[static_cast<std::size_t>(nt)]->inverse_root();  // X computed outside the timing
    }
    auto fi = [&](int nt) -> DensityFitter& { return *fit[static_cast<std::size_t>(nt)]; };
    std::printf("[scf  ] night %s: %zu atoms, %zu functions, %zu aux functions, packed output %.2f GB\n", tag.c_str(),
                atoms.size(), n, m, 8.0 * static_cast<double>(np * m) / 1e9);
    scf_case(c, npk, np * m, static_cast<double>(np * m), "elem", nts,
             [&](int nt, double* out) { fi(nt).b_tensor_packed(o, out); },
             {{"old", [&](int nt, double* out) { drv::b_tensor_packed_v0(fi(nt), o, out); }, 1e-12},
              {"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(o, jk, out, opt_nt(nt)); }, -1.0}});
    if (!with_pairs || !wanted(npr)) return;
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(o, jk, opt_nt(8));
    const std::size_t plen = pair_blocks_size(o, jk, pairs);
    std::printf("[scf  ] night %s: %zu significant shell pairs, pair-block output %.2f GB\n", tag.c_str(), pairs.size(),
                8.0 * static_cast<double>(plen) / 1e9);
    scf_case(c, npr, plen, static_cast<double>(plen), "elem", nts,
             [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, out); },
             {{"old", [&](int nt, double* out) { drv::b_tensor_pairs_v0(fi(nt), o, pairs, out); }, 1e-12},
              {"coulomb_3c_pairs", [&](int nt, double* out) { coulomb_3c_pairs(o, jk, pairs, out, opt_nt(nt)); }, -1.0}});
  };
  btensor("sucrose", sucrose, {1, 8, 16, 32}, true);
  btensor("eicosane", testing::alkane(20), {32}, false);
}
