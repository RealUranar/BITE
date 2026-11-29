// scf cases for DensityFitter::b_tensor_packed / b_tensor_pairs (included from bench/suite_scf.hpp, inside the
// anonymous namespace of bench/main.cpp): the two-pass path (the public default) against the bare
// three-index integrals and, for b_tensor_pairs, against the batched path ("batched": transformation while the
// integrals are in cache, b_tensor_pairs over the full Q range) and against the path before zero rows were
// skipped ("old", drv::*_v0) and against the 64-row dtrmm blocks ("v1", drv::*_v1), same binary, interleaved by scf_case.
// benzene, decane and eicosane, def2-SVP + def2-universal-jkfit, 1 / 8 / 16 threads.
// Run: tools\run_bench.ps1 -Suite scf -Filter "b_tensor" ...
#pragma once
}  // namespace
#include <chrono>
#include "drivers/parallel.hpp"
namespace bite::drv {  // the path before the zero rows were skipped (src/drivers/density_fit.cpp)
void b_tensor_packed_v0(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v0(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);
void b_tensor_packed_v1(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v1(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);
}  // namespace bite::drv
namespace {

// step-1 timing of the product T <- T X (X upper triangular, naux x naux) over blocks of rows, one block per task,
// sequential BLAS inside a task: dtrmm blocks of 64 (the v1 code), larger blocks, dtrmm+dgemm column tiles, full dgemm
// into a second buffer. Effective GFLOP/s counts the triangular work m n^2. Run: -Filter "b_tensor_trmm".
void b_tensor_trmm_timing(Ctx& c) {
  if (c.opt.filter.find("b_tensor_trmm") == std::string::npos) return;
  using clk = std::chrono::steady_clock;
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> ud(-1.0, 1.0);
  for (int n : {1000, 2000, 4000}) {
    std::vector<double> X(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
      for (int j = i; j < n; ++j) X[static_cast<std::size_t>(i) * n + j] = ud(rng) / n;
    for (int nt : {1, 8}) {
      const std::size_t R = nt == 1 ? 1024 : 4096;
      std::vector<double> T0(R * n), T(R * n), T2(R * n), ref;
      for (auto& v : T0) v = ud(rng);
      auto run = [&](const char* name, std::size_t bs, int tile, bool full) {
        std::vector<double> t;
        for (int rep = 0; rep < 4; ++rep) {
          std::copy(T0.begin(), T0.end(), T.begin());
          const auto t0 = clk::now();
          drv::parallel_for((R + bs - 1) / bs, nt, [&](std::size_t b, drv::ThreadState& st) {
            const std::size_t r0 = b * bs, nr = std::min(bs, R - r0);
            if (full) {
              st.tmp.assign(T.data() + r0 * n, T.data() + (r0 + nr) * n);
              la::gemm(false, false, (int)nr, n, n, 1.0, st.tmp.data(), n, X.data(), n, 0.0, T.data() + r0 * n, n, 1);
            } else if (tile > 0) {
              la::trmm_right_upper_tiled((int)nr, n, X.data(), T.data() + r0 * n, tile, 1);
            } else {
              la::trmm_right_upper((int)nr, n, X.data(), T.data() + r0 * n, 1);
            }
          });
          t.push_back(std::chrono::duration<double>(clk::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        if (ref.empty()) ref = T;
        double d = 0, mx = 0;
        for (std::size_t i = 0; i < T.size(); ++i) d = std::max(d, std::abs(T[i] - ref[i])), mx = std::max(mx, std::abs(ref[i]));
        const double fl = static_cast<double>(R) * n * n * 1e-9;
        std::printf("[trmm ] naux %4d nt %d %-14s bs %4zu tile %3d: best %.3f s  median %.3f s  max %.3f s  %6.1f GFLOP/s (best) %6.1f (median)  diff/max %.1e\n",
                    n, nt, name, bs, tile, t[0], t[2], t[3], fl / t[0], fl / t[2], d / mx);
      };
      run("dtrmm", 64, 0, false);
      run("dtrmm", 256, 0, false);
      run("dtrmm", 1024, 0, false);
      for (int tile : {128, 256, 512})
        for (std::size_t bs : {64, 256}) run("tiled", bs, tile, false);
      for (std::size_t bs : {64, 256}) run("gemm-full", bs, 0, true);
    }
  }
}
void scf_cases_btensor(Ctx& c) {
  b_tensor_trmm_timing(c);
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"benzene", testing::benzene()},
                                     std::pair<const char*, std::vector<Atom>>{"decane", testing::decane()},
                                     std::pair<const char*, std::vector<Atom>>{"eicosane", testing::alkane(20)}}) {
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
              {"v1", [&](int nt, double* out) { drv::b_tensor_packed_v1(fi(nt), o, out); }, 1e-12},
              {"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(o, jk, out, opt_nt(nt)); }, -1.0}});
    scf_case(c, "b_tensor_pairs A/B " + tag, plen, static_cast<double>(plen), "elem", {1, 8, 16},
             [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, out); },
             {{"old", [&](int nt, double* out) { drv::b_tensor_pairs_v0(fi(nt), o, pairs, out); }, 1e-12},
              {"v1", [&](int nt, double* out) { drv::b_tensor_pairs_v1(fi(nt), o, pairs, out); }, 1e-12},
              {"batched", [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, 0, m, out); }, 1e-12},
              {"coulomb_3c_pairs", [&](int nt, double* out) { coulomb_3c_pairs(o, jk, pairs, out, opt_nt(nt)); }, -1.0}});
  }
}
