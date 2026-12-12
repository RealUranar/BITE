// scf cases for the density-contracted J-engine (contract_3c_density, Coulomb metric: Contract3::run_gamma_jengine,
// kernel::coulomb_3c_jdens), included by bench/suite_scf.hpp, 1 and 8 threads, no second side (build-against-build).
// System resembling the NoSpherA2 RI-fit run of audit/E2E_PROFILE_NOS.md (run B, malbac, 52 atoms, def2-TZVP gbw,
// -ri_fit def2-universal-jkfit): the malbac geometry of NoSpherA2 tests/ECP_SF/malbac.cif (Cartesian, angstrom), with
// Pd replaced by Ni because data/basis has no elements beyond Kr (so no ECP). Density: testing::core_density.
// Also "engine2c loop" (i56): the auxiliary metric (P|Q) the way NoSpherA2 compute2C (gto_integrals.cpp) builds it, one
// Engine per thread, Engine::coulomb(a, b) for i <= j shells (bra fixed, ket running), both triangles scattered.
#pragma once

#include "drivers/parallel.hpp"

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
  const std::vector<Atom> malbac = malbac_ni(), dec = testing::decane();
  struct SysJ {
    const char* label;
    const std::vector<Atom>* mol;
    const char* orb;
    bool gamma;  // also the jdens gamma and RI-J cases
  };
  auto want = [&](const std::string& name) {
    return c.opt.filter.empty() || ("scf/" + name).find(c.opt.filter) != std::string::npos;
  };
  for (const SysJ& sy : {SysJ{"malbacNi/def2-SVP+jkfit", &malbac, "def2-svp", true},
                         SysJ{"malbacNi/def2-TZVP+jkfit", &malbac, "def2-tzvp", true},
                         SysJ{"decane/def2-SVP+jkfit", &dec, "def2-svp", false}}) {
    const std::string tag = sy.label;
    const std::vector<Atom>& mol = *sy.mol;
    const bool wg = sy.gamma && want("jdens gamma " + tag), wj = want("J(c) " + tag),
               wr = sy.gamma && want("RI-J " + tag);
    if (!wg && !wj && !wr) continue;
    const Basis o = load_basis(mol, sy.orb), x = load_basis(mol, "def2-universal-jkfit");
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
    // optional dump (BITE_BENCH_DUMP=<dir>) of the vectors, for max-difference checks between builds
    auto dump = [&](const char* what, int nt, const std::vector<double>& v) {
      const char* dir = std::getenv("BITE_BENCH_DUMP");
      if (!dir || !*dir) return;
      std::string fn = std::string(dir) + "/" + what + "_" + tag + "_" + std::to_string(nt) + "t.bin";
      for (std::size_t p = std::string(dir).size() + 1; p < fn.size(); ++p)
        if (fn[p] == '/' || fn[p] == '(' || fn[p] == ')' || fn[p] == '+') fn[p] = '_';
      if (std::FILE* fp = std::fopen(fn.c_str(), "wb")) {
        std::fwrite(v.data(), sizeof(double), v.size(), fp);
        std::fclose(fp);
      }
    };
    if (wg) {
      std::vector<double> gfp(x.nbf());
      for (int nt : {1, 8}) {
        contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), gfp.data(), opt_nt(nt));
        fingerprint("gamma", tag, nt, gfp);
        dump("gamma", nt, gfp);
      }
      scf_case(c, "jdens gamma " + tag, x.nbf(), static_cast<double>(x.nbf()), "auxfn", {1, 8},
               [&](int nt, double* g) { contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), g, opt_nt(nt)); }, {});
    }
    if (wj) {  // J(c), the potential side of the J-engine; c: the Coulomb fit of D (realistic magnitude)
      FitOptions fo;
      fo.exec.nthreads = 8;
      const std::vector<double> cfit = DensityFitter(x, fo).fit(o, D);
      std::vector<double> J(o.nbf() * o.nbf());
      for (int nt : {1, 8}) {
        contract_3c_coefficients(o, x, FitMetric::Coulomb, 1, cfit.data(), J.data(), opt_nt(nt));
        fingerprint("J(c)", tag, nt, J);
        dump("Jc", nt, J);
      }
      scf_case(c, "J(c) " + tag, o.nbf() * o.nbf(), static_cast<double>(x.nbf()), "auxfn", {1, 8},
               [&](int nt, double* j) { contract_3c_coefficients(o, x, FitMetric::Coulomb, 1, cfit.data(), j, opt_nt(nt)); },
               {});
    }
    if (wr) {  // one RI-J build of an SCF iteration (metric factorised outside): gamma + solve + J(c)
      std::vector<std::unique_ptr<DensityFitter>> fit(9);
      for (int nt : {1, 8}) {
        FitOptions fo;
        fo.exec.nthreads = nt;
        fit[static_cast<std::size_t>(nt)] = std::make_unique<DensityFitter>(x, fo);
        std::vector<double> cw(x.nbf());
        fit[static_cast<std::size_t>(nt)]->fit(o, 1, D.data(), cw.data());  // factorises the metric
      }
      scf_case(c, "RI-J " + tag, o.nbf() * o.nbf(), static_cast<double>(x.nbf()), "auxfn", {1, 8},
               [&](int nt, double* j) { fit[static_cast<std::size_t>(nt)]->coulomb_matrix(o, 1, D.data(), j); }, {});
    }
  }
}

/// NoSpherA2 compute2C pattern: per-thread Engine, outer loop over bra shells i (dynamic), inner j = i .. nshell-1,
/// block scattered into the full naux x naux matrix and its mirror.
inline void engine2c_loop(const Basis& x, int nt, double* M) {
  const std::size_t n = x.nbf();
  const int nth = std::max(1, nt);
  std::vector<std::optional<Engine>> eng(static_cast<std::size_t>(nth));
  drv::parallel_tasks(x.nshell(), nt, [&](std::size_t i, drv::ThreadState& st) {
    std::optional<Engine>& e = eng[static_cast<std::size_t>(st.tid)];
    if (!e) e.emplace(x.angular());
    const ShellView a = x.shell(i);
    for (std::size_t j = i; j < x.nshell(); ++j) {
      const ShellView b = x.shell(j);
      const std::span<const double> blk = e->coulomb(a, b);
      for (int p = 0; p < a.nfunc; ++p)
        for (int q = 0; q < b.nfunc; ++q) {
          const double v = blk[static_cast<std::size_t>(p) * static_cast<std::size_t>(b.nfunc) + static_cast<std::size_t>(q)];
          const std::size_t r = a.offset + static_cast<std::size_t>(p), s = b.offset + static_cast<std::size_t>(q);
          M[r + n * s] = v;
          M[s + n * r] = v;
        }
    }
  });
}

void scf_cases_engine2c(Ctx& c) {
  const std::string name = "engine2c loop malbacNi/def2-universal-jkfit";
  if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) return;
  const Basis x = load_basis(malbac_ni(), "def2-universal-jkfit");
  const std::size_t n = x.nbf(), ns = x.nshell();
  std::printf("[scf  ] engine2c malbacNi: naux %zu, %zu shells, %zu Engine calls\n", n, ns, ns * (ns + 1) / 2);
  std::vector<double> M(n * n);
  for (int nt : {1, 8}) {
    engine2c_loop(x, nt, M.data());
    std::uint64_t h = 1469598103934665603ull;
    for (const double e : M) {
      std::uint64_t b;
      std::memcpy(&b, &e, sizeof b);
      h = (h ^ b) * 1099511628211ull;
    }
    std::printf("[scf  ] fingerprint engine2c (P|Q) @%dt: %016llx\n", nt, static_cast<unsigned long long>(h));
  }
  scf_case(c, name, n * n, static_cast<double>(ns * (ns + 1) / 2), "call", {1, 8},
           [&](int nt, double* m) { engine2c_loop(x, nt, m); }, {});
}
