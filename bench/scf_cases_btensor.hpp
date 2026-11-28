// scf cases for DensityFitter::b_tensor_packed / b_tensor_pairs (included from bench/suite_scf.hpp, inside the
// anonymous namespace of bench/main.cpp): the batched path ("new", transformation while the integrals are in
// cache) against the two-pass path (drv::*_v0, "old") and against the bare three-index integrals, same binary,
// interleaved by scf_case. benzene and decane, def2-SVP + def2-universal-jkfit, 1 / 8 / 16 threads.
// Run: tools\run_bench.ps1 -Suite scf -Filter "b_tensor" ...
#pragma once
}  // namespace (bench/main.cpp's anonymous namespace; reopened below, closed by main.cpp, as for build_jk_v0)
namespace bite::drv {
// src/drivers/density_fit.cpp: the two-pass b_tensor_* kept for the same-binary A/B below
void b_tensor_packed_v0(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v0(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);
}  // namespace bite::drv
namespace {

void scf_cases_btensor(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"benzene", testing::benzene()},
                                     std::pair<const char*, std::vector<Atom>>{"decane", testing::decane()}}) {
    const std::string tag = std::string(label) + "/def2-SVP+jkfit";
    if (!c.opt.filter.empty() && ("scf/b_tensor_packed A/B " + tag).find(c.opt.filter) == std::string::npos &&
        ("scf/b_tensor_pairs A/B " + tag).find(c.opt.filter) == std::string::npos)
      continue;
    const Basis o = load_basis(atoms, "def2-svp"), jk = load_basis(atoms, "def2-universal-jkfit");
    const std::size_t n = o.nbf(), m = jk.nbf(), np = n * (n + 1) / 2;
    std::vector<std::unique_ptr<DensityFitter>> fit(17);
    for (int nt : {1, 8, 16}) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      fit[static_cast<std::size_t>(nt)] = std::make_unique<DensityFitter>(jk, fo);
      (void)fit[static_cast<std::size_t>(nt)]->inverse_root();  // X computed outside the timing
    }
    auto fi = [&](int nt) -> DensityFitter& { return *fit[static_cast<std::size_t>(nt)]; };
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(o, jk, opt_nt(8));
    const std::size_t plen = pair_blocks_size(o, jk, pairs);
    std::printf("[scf  ] %s: %zu functions, %zu aux functions, %zu significant shell pairs\n", tag.c_str(), n, m, pairs.size());
    scf_case(c, "b_tensor_packed A/B " + tag, np * m, static_cast<double>(np * m), "elem", {1, 8, 16},
             [&](int nt, double* out) { fi(nt).b_tensor_packed(o, out); },
             {{"old", [&](int nt, double* out) { drv::b_tensor_packed_v0(fi(nt), o, out); }, 1e-12},
              {"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(o, jk, out, opt_nt(nt)); }, -1.0}});
    scf_case(c, "b_tensor_pairs A/B " + tag, plen, static_cast<double>(plen), "elem", {1, 8, 16},
             [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, out); },
             {{"old", [&](int nt, double* out) { drv::b_tensor_pairs_v0(fi(nt), o, pairs, out); }, 1e-12},
              {"coulomb_3c_pairs", [&](int nt, double* out) { coulomb_3c_pairs(o, jk, pairs, out, opt_nt(nt)); }, -1.0}});
  }
}
