// suite "scf", ao_values cases (included by bench/suite_scf.hpp inside bench/main.cpp's anonymous namespace).
//   1. "ao_values ab <sys> d<k>": single thread, re-pinned to the --pin CPU (suite_scf has released the pin by
//      the time this runs): ao_values against drv::ao_values_v0 (the store path before 2026-11-28) in this
//      binary, shell-list form on the ao_blocks of suite_scf_ao, one untimed warm-up pair, order alternating,
//      best / median / max of 7. Both sides must agree to 1e-14 of max|old| per component (they are expected to be
//      bit-identical: the new path only moves the same values differently).
//   2. "ao_values threads water18/def2-SVP d1 <mode> @<N>t": ao_values called from N OpenMP threads at once on
//      disjoint 256-point blocks, schedule(dynamic, 1), the way DUSK's XC::evaluate does (shell lists per
//      block, deriv 1 as for B3LYP; water18 has 432 functions like sucrose/def2-SVP). Printed: wall time of the
//      region, the per-thread time inside the ao_values calls summed over threads (DUSK's xc_cpu_ao_values) and,
//      on Windows, the CPU time of the threads (GetThreadTimes, user + kernel, summed). Modes:
//        buf    one output buffer per thread, grown once (DUSK without the AO cache)
//        fresh  a new std::vector per block, resize + call timed together (DUSK with the AO cache on: its
//               ao_block() resizes ao[k] right before ao_values and the timer covers both)
//      Needs OpenMP (skipped otherwise). Not in --quick. Thread-count numbers are only meaningful on a quiet machine.
}  // namespace (bench/main.cpp's anonymous namespace)
namespace bite::drv {
// src/core/ao_grid.cpp: the ao_values store path before 2026-11-28, kept for the same-binary A/B below
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out);
}  // namespace bite::drv
namespace {

std::vector<Atom> ao_water18() {  // 18 waters on a 3 x 3 x 2 grid, O-O 3.0 A (as in suite_scf_jk_scaling)
  constexpr double kAng = 1.8897261246;
  std::vector<Atom> w;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 2; ++k)
        for (Atom a : testing::water()) {
          a.position[0] += 3.0 * kAng * i;
          a.position[1] += 3.0 * kAng * j;
          a.position[2] += 3.0 * kAng * k;
          w.push_back(a);
        }
  return w;
}

/// CPU named by --pin on the command line, or -1.
int ao_pin_cpu() {
#ifdef _WIN32
  for (int i = 1; i + 1 < __argc; ++i)
    if (std::strcmp(__argv[i], "--pin") == 0) return std::atoi(__argv[i + 1]);
#endif
  return -1;
}

void scf_cases_ao_ab(Ctx& c) {
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
  };
#ifdef _WIN32
  const int pin = ao_pin_cpu();
  const DWORD_PTR saved = pin >= 0 ? SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << pin) : 0;
#endif
  for (const Sys& s : {Sys{"benzene/def2-SVP", testing::benzene()}, Sys{"decane/def2-SVP", testing::decane()},
                       Sys{"water18/def2-SVP", ao_water18()}}) {
    bool any = false;
    for (int d : {0, 1, 2})
      any = any || c.opt.filter.empty() ||
            (std::string("scf/ao_values ab ") + s.label + " d" + std::to_string(d)).find(c.opt.filter) != std::string::npos;
    if (!any) continue;
    const Basis b = load_basis(s.atoms, "def2-svp");
    const std::vector<AoBlock> blocks = ao_blocks(b, s.atoms);
    for (int deriv : {0, 1, 2}) {
      const std::string name = std::string("ao_values ab ") + s.label + " d" + std::to_string(deriv);
      if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
      const int nc = ao_ncomp(deriv);
      std::size_t maxsz = 0;
      double work = 0.0;
      for (const AoBlock& B : blocks) {
        maxsz = std::max(maxsz, nc * (B.pts.size() / 3) * B.nbf_list);
        work += static_cast<double>(B.pts.size() / 3 * B.nbf_list);
      }
      std::vector<double> o1(maxsz), o2(maxsz);
      double worst = 0.0, dmax = 0.0;
      for (const AoBlock& B : blocks) {
        const std::size_t np = B.pts.size() / 3, pl = np * B.nbf_list;
        ao_values(b, B.shells, np, B.pts.data(), deriv, o1.data());
        drv::ao_values_v0(b, B.shells, np, B.pts.data(), deriv, o2.data());
        for (int cc = 0; cc < nc; ++cc) {
          double mx = 0.0, d = 0.0;
          for (std::size_t i = cc * pl; i < (cc + 1) * pl; ++i) {
            mx = std::max(mx, std::fabs(o2[i]));
            d = std::max(d, std::fabs(o1[i] - o2[i]));
            if (!std::isfinite(o1[i])) d = 1e300;
          }
          dmax = std::max(dmax, d);
          worst = std::max(worst, mx > 0.0 ? d / mx : d);
        }
      }
      const bool ok = worst <= 1e-14;
      auto pass = [&](bool use_new) {
        const double t0 = now_s();
        double sink = 0.0;
        for (const AoBlock& B : blocks) {
          const std::size_t np = B.pts.size() / 3;
          if (use_new) ao_values(b, B.shells, np, B.pts.data(), deriv, o1.data());
          else drv::ao_values_v0(b, B.shells, np, B.pts.data(), deriv, o2.data());
          sink += use_new ? o1[0] : o2[0];
        }
        detail::g_sink += sink;
        return now_s() - t0;
      };
      std::vector<double> tn, to;
      const int reps = c.opt.quick ? 3 : 7;
      for (int r = 0; r <= reps; ++r)  // r = 0: untimed warm-up pair
        for (int side = 0; side < 2; ++side) {
          const bool use_new = (side == 0) == (r % 2 == 0);
          const double t = pass(use_new);
          if (r > 0) (use_new ? tn : to).push_back(t);
        }
      Result res;
      res.suite = "scf";
      res.name = name + " vs old";
      res.n_tuples = res.n_timed = blocks.size();
      res.n_integrals = work;
      res.gt_min = *std::min_element(tn.begin(), tn.end());
      res.gt_med = detail::median(tn);
      res.lc_min = *std::min_element(to.begin(), to.end());
      res.lc_med = detail::median(to);
      res.ratio = res.gt_min / res.lc_min;
      std::printf("[scf  ] %-34s new %6.2f ns/(pt*bf) [med %6.2f max %6.2f]  old %6.2f [med %6.2f max %6.2f]  new/old %.3f "
                  "(med %.3f)  N=%d  max|diff| %.1e = %.1e rel %s\n",
                  name.c_str(), 1e9 * res.gt_min / work, 1e9 * res.gt_med / work,
                  1e9 * *std::max_element(tn.begin(), tn.end()) / work, 1e9 * res.lc_min / work, 1e9 * res.lc_med / work,
                  1e9 * *std::max_element(to.begin(), to.end()) / work, res.ratio, res.gt_med / res.lc_med, reps, dmax, worst,
                  ok ? "ok" : "MISMATCH");
      std::fflush(stdout);
      if (!ok) c.failures.push_back("scf/" + name);
      c.results.push_back(std::move(res));
    }
  }
#ifdef _WIN32
  if (saved) SetThreadAffinityMask(GetCurrentThread(), saved);
#endif
}

double ao_thread_cpu_s() {
#ifdef _WIN32
  FILETIME a, b, k, u;
  if (!GetThreadTimes(GetCurrentThread(), &a, &b, &k, &u)) return 0.0;
  const auto t = [](FILETIME f) { return static_cast<double>((static_cast<unsigned long long>(f.dwHighDateTime) << 32) | f.dwLowDateTime); };
  return 1e-7 * (t(k) + t(u));
#else
  return 0.0;
#endif
}

void scf_cases_ao_threads(Ctx& c) {
  if (c.opt.quick) return;
  const std::string base = "ao_values threads water18/def2-SVP d1";
  const std::initializer_list<int> nts = {1, 4, 8, 16, 24};
  bool any = false;
  for (const char* mode : {"buf", "fresh"})
    for (int nt : nts)
      any = any || c.opt.filter.empty() ||
            ("scf/" + base + " " + mode + " @" + std::to_string(nt) + "t").find(c.opt.filter) != std::string::npos;
  if (!any) return;
#if !BITE_HAVE_OPENMP
  std::printf("[scf  ] %s: skipped (built without OpenMP)\n", base.c_str());
#else
  const std::vector<Atom> atoms = ao_water18();
  const Basis b = load_basis(atoms, "def2-svp");
  const std::vector<AoBlock> blocks = ao_blocks(b, atoms);
  constexpr int deriv = 1, passes = 8;  // 8 passes over the 216 blocks: about 1700 calls per run
  const std::size_t nblk = blocks.size() * passes;
  double work = 0.0;
  for (const AoBlock& B : blocks) work += passes * static_cast<double>(B.pts.size() / 3 * B.nbf_list);
  std::printf("[scf  ] %s: %zu functions, %zu calls of 256 points per run\n", base.c_str(), b.nbf(), nblk);
  for (const bool fresh : {false, true})
    for (int nt : nts) {
      const std::string name = base + (fresh ? " fresh" : " buf") + " @" + std::to_string(nt) + "t";
      if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
      std::vector<double> twall, tin, tcpu;
      for (int r = 0; r <= 3; ++r) {  // r = 0: untimed warm-up (first-touch of the buffers, clock ramp)
        std::vector<double> in(nt, 0.0), cpu(nt, 0.0), sink(nt, 0.0);
        const double t0 = now_s();
#pragma omp parallel num_threads(nt)
        {
          const int tid = omp_get_thread_num();
          thread_local std::vector<double> buf;
          const double c0 = ao_thread_cpu_s();
          double ti = 0.0, sk = 0.0;
#pragma omp for schedule(dynamic, 1)
          for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(nblk); ++k) {
            const AoBlock& B = blocks[static_cast<std::size_t>(k) % blocks.size()];
            const std::size_t np = B.pts.size() / 3;
            std::vector<double> local;
            std::vector<double>& out = fresh ? local : buf;
            const double a = now_s();
            out.resize(ao_ncomp(deriv) * np * B.nbf_list);
            ao_values(b, B.shells, np, B.pts.data(), deriv, out.data());
            ti += now_s() - a;
            sk += out[0];
          }
          in[tid] = ti, cpu[tid] = ao_thread_cpu_s() - c0, sink[tid] = sk;
        }
        const double tw = now_s() - t0;
        for (double s : sink) detail::g_sink += s;
        if (r == 0) continue;
        twall.push_back(tw);
        double si = 0.0, sc = 0.0;
        for (int t = 0; t < nt; ++t) si += in[t], sc += cpu[t];
        tin.push_back(si);
        tcpu.push_back(sc);
      }
      const auto mn = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
      const auto mx = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
      std::printf("[scf  ] %-50s wall %7.3f s [max %7.3f]  sum in-call %7.3f s [med %7.3f max %7.3f]  sum thread-cpu %7.3f s "
                  "[max %7.3f]  %.2f ns/(pt*bf) per thread  N=%zu\n",
                  name.c_str(), mn(twall), mx(twall), mn(tin), detail::median(tin), mx(tin), mn(tcpu), mx(tcpu),
                  1e9 * mn(tin) / work, tin.size());
      std::fflush(stdout);
      Result res;
      res.suite = "scf";
      res.name = name;
      res.n_tuples = res.n_timed = nblk;
      res.n_integrals = work;
      res.gt_min = mn(tin);  // summed in-call time, as DUSK's xc_cpu_ao_values
      res.gt_med = detail::median(tin);
      c.results.push_back(std::move(res));
    }
#endif
}

void scf_cases_ao(Ctx& c) {
  std::printf("[scf  ] ao_values: new vs drv::ao_values_v0 (pinned to the --pin CPU), then the thread case (pin released)\n");
  scf_cases_ao_ab(c);
  scf_cases_ao_threads(c);
}
