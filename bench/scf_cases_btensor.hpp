// scf cases for DensityFitter::b_tensor_packed / b_tensor_pairs (included from bench/suite_scf.hpp, inside the
// anonymous namespace of bench/main.cpp): the two-pass path (the public default) against the bare
// three-index integrals and, for b_tensor_pairs, against the batched path ("batched": transformation while the
// integrals are in cache, b_tensor_pairs over the full Q range), same binary, interleaved by scf_case.
// benzene, decane and eicosane, def2-SVP + def2-universal-jkfit, 1 / 8 / 16 threads. "b_tensor_setup" times the
// DensityFitter construction with the inverse root (metric, factorisation, inversion) that the other cases leave out.
// Run: tools\run_bench.ps1 -Suite scf -Filter "b_tensor" ...
#pragma once
}  // namespace
#include <chrono>
#include <cstdint>
#include <cstring>
#include "drivers/parallel.hpp"
namespace {

// step-1 timing of the product T <- T X (X upper triangular, naux x naux) over blocks of rows, one block per task,
// sequential BLAS inside a task: dtrmm blocks of 64, larger blocks, dtrmm+dgemm column tiles, full dgemm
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
// Diagnostic for docs/optimization-backlog.md rows 4/6 (-Filter "b_tensor_breakdown [system]"): where the time of
// b_tensor_packed goes (three-index integrals, zero-row scan, transformation alone with its GFLOP/s, one parallel
// copy of the tensor as the memory-traffic reference) at 1 / 8 / 16 / 24 threads.
void b_tensor_breakdown(Ctx& c) {
  if (c.opt.filter.find("b_tensor_breakdown") == std::string::npos) return;
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  const std::string fsys = c.opt.filter.size() > 19 ? c.opt.filter.substr(19) : std::string();
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"benzene", testing::benzene()},
                                     std::pair<const char*, std::vector<Atom>>{"decane", testing::decane()},
                                     std::pair<const char*, std::vector<Atom>>{"eicosane", testing::alkane(20)}}) {
    if (!fsys.empty() && fsys.find(label) == std::string::npos) continue;
    const Basis o = load_basis(atoms, "def2-svp"), jk = load_basis(atoms, "def2-universal-jkfit");
    const std::size_t n = o.nbf(), m = jk.nbf(), np = n * (n + 1) / 2, sz = np * m;
    std::vector<double> I(sz), T(sz);
    coulomb_3c_packed(o, jk, I.data(), opt_nt(8));
    std::size_t nnz = 0;
    for (std::size_t r = 0; r < np; ++r) nnz += std::any_of(I.begin() + r * m, I.begin() + (r + 1) * m, [](double v) { return v != 0.0; });
    const double gfl = static_cast<double>(nnz) * static_cast<double>(m) * static_cast<double>(m + 1) * 1e-9;
    std::printf("[btdg ] %s: nbf %zu naux %zu rows %zu nonzero %zu (%.1f %%) tensor %.2f GB, triangular work %.1f GFLOP\n", label, n,
                m, np, nnz, 100.0 * nnz / np, 8e-9 * sz, gfl);
    auto copyp = [&](const std::vector<double>& s, std::vector<double>& d, int nt) {
      drv::parallel_for((np + 255) / 256, nt, [&](std::size_t b, drv::ThreadState&) {
        const std::size_t r0 = b * 256 * m, r1 = std::min(np, (b + 1) * 256) * m;
        std::copy(s.data() + r0, s.data() + r1, d.data() + r0);
      });
    };
    for (int nt : {1, 8, 16, 24}) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      DensityFitter df(jk, fo);
      (void)df.inverse_root();
      const int reps = nt == 1 ? 2 : 3;
      std::vector<double> ti, ts, tc, tt, tb;
      std::vector<std::uint8_t> nz(np);
      for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        coulomb_3c_packed(o, jk, T.data(), opt_nt(nt));
        ti.push_back(now_s() - t0);
        t0 = now_s();
        drv::parallel_for((np + 1023) / 1024, nt, [&](std::size_t b, drv::ThreadState&) {
          for (std::size_t q = b * 1024, qe = std::min(np, q + 1024); q < qe; ++q)
            nz[q] = std::any_of(T.data() + q * m, T.data() + (q + 1) * m, [](double v) { return v != 0.0; });
        });
        ts.push_back(now_s() - t0);
        t0 = now_s();
        copyp(I, T, nt);
        tc.push_back(now_s() - t0);
        t0 = now_s();
        df.apply_inverse_root(np, T.data());
        tt.push_back(now_s() - t0);
        t0 = now_s();
        df.b_tensor_packed(o, T.data());
        tb.push_back(now_s() - t0);
      }
      const double bmin = *std::min_element(tb.begin(), tb.end()), imin = *std::min_element(ti.begin(), ti.end());
      const double tmin = *std::min_element(tt.begin(), tt.end()), cmin = *std::min_element(tc.begin(), tc.end());
      std::printf("[btdg ] %-8s %2d thr: B %.4f s = int %.4f + %.4f (%.2fx int) | transform alone %.4f s %.1f GFLOP/s | zero scan %.4f s | "
                  "tensor copy %.4f s (%.1f GB/s r+w)\n",
                  label, nt, bmin, imin, bmin - imin, bmin / imin, tmin, gfl / tmin, *std::min_element(ts.begin(), ts.end()), cmin,
                  16e-9 * sz / cmin);
    }
  }
}
void scf_cases_btensor(Ctx& c) {
  b_tensor_trmm_timing(c);
  b_tensor_breakdown(c);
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
        ("scf/b_tensor_pairs A/B " + tag).find(c.opt.filter) == std::string::npos &&
        ("scf/b_tensor_setup A/B " + tag).find(c.opt.filter) == std::string::npos)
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
             {{"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(o, jk, out, opt_nt(nt)); }, -1.0}});
    scf_case(c, "b_tensor_pairs A/B " + tag, plen, static_cast<double>(plen), "elem", {1, 8, 16},
             [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, out); },
             {{"batched", [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, 0, m, out); }, 1e-12},
              {"coulomb_3c_pairs", [&](int nt, double* out) { coulomb_3c_pairs(o, jk, pairs, out, opt_nt(nt)); }, -1.0}});
    // set-up the cases above leave out: metric, factorisation, condition estimate and inverse root X
    scf_case(c, "b_tensor_setup A/B " + tag, m * m, static_cast<double>(m * m), "elem", {1, 8, 16},
             [&](int nt, double* out) {
               FitOptions fo;
               fo.exec.nthreads = nt;
               const DensityFitter df(jk, fo);
               const std::span<const double> X = df.inverse_root();
               std::copy(X.begin(), X.end(), out);
             },
             {});
  }
}
