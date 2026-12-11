// scf cases for the density-contracted J-engine (contract_3c_density, Coulomb metric: Contract3::run_gamma_jengine,
// kernel::coulomb_3c_jdens), included by bench/suite_scf.hpp, 1 and 8 threads, no second side (build-against-build).
// System resembling the NoSpherA2 RI-fit run of audit/E2E_PROFILE_NOS.md (run B, malbac, 52 atoms, def2-TZVP gbw,
// -ri_fit def2-universal-jkfit): the malbac geometry of NoSpherA2 tests/ECP_SF/malbac.cif (Cartesian, angstrom), with
// Pd replaced by Ni because data/basis has no elements beyond Kr (so no ECP). Density: testing::core_density.

inline std::vector<Atom> malbac_ni() {
  static const double xyz[][4] = {
      {28, 2.3086, 2.3427, 0.0004},   {15, 0.7132, 3.2693, 1.2153},   {17, 3.8859, 3.4108, 1.2527},
      {8, 3.7098, 1.4664, -1.2401},   {7, 1.0896, 1.3818, -1.2582},   {6, 0.8808, 2.9937, 3.0010},
      {6, -0.9273, 2.6070, 0.7886},   {6, 0.6049, 5.0709, 0.9523},    {6, -2.0025, 2.9565, 1.6053},
      {1, -1.8263, 3.5608, 2.5541},   {6, -3.5509, 1.8222, 0.1504},   {1, -4.5162, 1.4833, -0.2030},
      {6, -2.4825, 1.4323, -0.6379},  {1, -2.5899, 0.7784, -1.5576},  {6, 0.3122, 1.8621, 3.5905},
      {1, -0.3226, 1.2376, 2.9130},   {6, -1.1595, 1.8077, -0.3441},  {6, -3.3029, 2.5782, 1.2825},
      {1, -4.1459, 2.7602, 1.9067},   {6, 1.6850, 3.8396, 3.7703},    {1, 2.1937, 4.6472, 3.2061},
      {6, 1.5077, 5.6955, 0.1150},    {1, 2.1984, 4.9889, -0.4034},   {6, 1.9209, 3.5450, 5.1115},
      {1, 2.5512, 4.1612, 5.7215},    {6, 3.3474, -0.3301, -4.3871},  {1, 2.2873, -0.2822, -4.6269},
      {6, 0.5461, 1.5860, 4.9349},    {1, 0.0600, 0.7801, 5.5249},    {6, -0.3477, 5.8423, 1.5676},
      {1, -1.0497, 5.4481, 2.1950},   {6, 5.2678, 0.0314, -3.0122},   {1, 5.6270, 0.7418, -2.2619},
      {6, 1.3632, 2.4268, 5.7003},    {1, 1.6484, 2.2032, 6.7797},    {6, -0.4143, 7.2063, 1.3131},
      {1, -1.1774, 8.0043, 1.7611},   {6, 0.4592, 7.8254, 0.4921},    {1, 0.3542, 8.9168, 0.3744},
      {6, 6.0628, -0.6058, -3.9622},  {1, 7.1260, -0.6001, -3.9305},  {6, 4.1537, -0.9522, -5.3400},
      {1, 3.6473, -1.4821, -6.2875},  {6, 1.4446, 7.0697, -0.0902},   {1, 1.8726, 7.5739, -1.0158},
      {7, 1.7736, 0.7422, -2.3018},   {6, 3.0766, 0.8421, -2.1785},   {6, -0.1741, 1.2782, -1.2894},
      {1, -0.5598, 0.6954, -2.0768},  {6, 3.9042, 0.1769, -3.2232},   {6, 5.5225, -1.0661, -5.1335},
      {1, 6.1037, -1.5773, -5.9304}};
  std::vector<Atom> a;
  for (const auto& r : xyz) {
    const double f = bohr_per_angstrom;
    a.push_back(Atom{static_cast<int>(r[0]), {r[1] * f, r[2] * f, r[3] * f}});
  }
  return a;
}

void scf_cases_jengine(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  const std::vector<Atom> mol = malbac_ni();
  for (const char* orb : {"def2-svp", "def2-tzvp"}) {
    const std::string tag = std::string("malbacNi/") + (orb[5] == 's' ? "def2-SVP" : "def2-TZVP") + "+jkfit";
    if (!c.opt.filter.empty() && ("scf/jdens gamma " + tag).find(c.opt.filter) == std::string::npos) continue;
    const Basis o = load_basis(mol, orb), x = load_basis(mol, "def2-universal-jkfit");
    const std::vector<double> D = testing::core_density(o, mol);
    std::printf("[scf  ] %s: %zu atoms, nbf %zu, naux %zu\n", tag.c_str(), mol.size(), o.nbf(), x.nbf());
    // fingerprints (outside the timing) for bit-identity checks between builds and thread counts
    auto fingerprint = [](const char* what, const std::string& t, int nt, const std::vector<double>& v) {
      std::uint64_t h = 1469598103934665603ull;
      double mx = 0.0;
      for (const double e : v) {
        std::uint64_t b;
        std::memcpy(&b, &e, sizeof b);
        h = (h ^ b) * 1099511628211ull;
        mx = std::max(mx, std::fabs(e));
      }
      std::printf("[scf  ] fingerprint %s %s @%dt: %016llx max|v| %.6e\n", what, t.c_str(), nt,
                  static_cast<unsigned long long>(h), mx);
    };
    std::vector<double> gfp(x.nbf());
    for (int nt : {1, 8}) {
      contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), gfp.data(), opt_nt(nt));
      fingerprint("gamma", tag, nt, gfp);
    }
    if (orb[5] == 's') {  // J(c) shares the R tables (lane_tables) with gamma
      std::vector<double> J(o.nbf() * o.nbf());
      for (int nt : {1, 8}) {
        contract_3c_coefficients(o, x, FitMetric::Coulomb, 1, gfp.data(), J.data(), opt_nt(nt));
        fingerprint("J(gamma)", tag, nt, J);
      }
    }
    scf_case(c, "jdens gamma " + tag, x.nbf(), static_cast<double>(x.nbf()), "auxfn", {1, 8},
             [&](int nt, double* g) { contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), g, opt_nt(nt)); }, {});
  }
}
