// suite "scf", ao_values cases (included by bench/suite_scf.hpp inside bench/main.cpp's anonymous namespace).
//   "ao_values threads water18/def2-SVP d1 <mode> @<N>t": ao_values called from N OpenMP threads at once on
//      disjoint 256-point blocks, schedule(dynamic, 1), the way DUSK's XC::evaluate does (shell lists per
//      block, deriv 1 as for B3LYP; water18 has 432 functions like sucrose/def2-SVP). Printed: wall time of the
//      region, the per-thread time inside the ao_values calls summed over threads (DUSK's xc_cpu_ao_values) and,
//      on Windows, the CPU time of the threads (GetThreadTimes, user + kernel, summed). Modes:
//        buf    one output buffer per thread, grown once (DUSK without the AO cache)
//        fresh  a new std::vector per block, resize + call timed together (DUSK with the AO cache on: its
//               ao_block() resizes ao[k] right before ao_values and the timer covers both)
//      Needs OpenMP (skipped otherwise). Not in --quick. Thread-count numbers are only meaningful on a quiet machine.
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
double ao_thread_cpu_s() {
#ifdef _WIN32
  FILETIME a, b, k, u;
  if (!GetThreadTimes(GetCurrentThread(), &a, &b, &k, &u)) return 0.0;
  const auto t = [](FILETIME f) { return static_cast<double>((static_cast<unsigned long long>(f.dwHighDateTime) << 32) | f.dwLowDateTime); };
  return 1e-7 * (t(k) + t(u));
#elif defined(__linux__)
  timespec ts{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
  return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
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

//   "ao_d3 <sys> <all|list> @<N>t vs d2": cost of the third derivatives. ao_values at deriv 3 ("bite" fields) against
//      deriv 2 ("libcint" fields) on the same 256-point blocks as part 1 (shell lists from ao_shell_radii(1e-10)),
//      called from N = 1 and 8 OpenMP threads over the blocks (schedule(dynamic, 1), 4 passes over the blocks per
//      run, one output buffer per thread), the two orders interleaved, minimum of 7 runs. Before timing, the first
//      10 components of every block at deriv 3 are compared with deriv 2 bit for bit (memcmp). Systems: benzene
//      def2-TZVP (l <= 3) and cc-pVQZ (g on C). 8 threads need OpenMP (skipped otherwise).
void scf_cases_ao_d3(Ctx& c) {
  struct Sys {
    const char* label;
    const char* orb;
  };
  for (const Sys& s : {Sys{"benzene/def2-TZVP", "def2-tzvp"}, Sys{"benzene/cc-pVQZ", "cc-pvqz"}}) {
    const auto name_of = [&](bool screened, int nt) {
      return std::string("ao_d3 ") + s.label + (screened ? " list" : " all") + " @" + std::to_string(nt) + "t";
    };
    bool any = false;
    for (bool screened : {false, true})
      for (int nt : {1, 8})
        any = any || c.opt.filter.empty() || ("scf/" + name_of(screened, nt) + " vs d2").find(c.opt.filter) != std::string::npos;
    if (!any) continue;
    const std::vector<Atom> atoms = testing::benzene();
    const Basis b = load_basis(atoms, s.orb);
    const std::vector<AoBlock> blocks = ao_blocks(b, atoms);
    const std::size_t nbf = b.nbf();
    for (bool screened : {false, true}) {
      std::size_t maxsz = 0;
      double work = 0.0;
      for (const AoBlock& B : blocks) {
        const std::size_t np = B.pts.size() / 3, nb = screened ? B.nbf_list : nbf;
        maxsz = std::max(maxsz, static_cast<std::size_t>(ao_ncomp(3)) * np * nb);
        work += static_cast<double>(np * nb);
      }
      const auto run = [&](const AoBlock& B, int deriv, double* o) {
        const std::size_t np = B.pts.size() / 3;
        if (screened) ao_values(b, B.shells, np, B.pts.data(), deriv, o);
        else ao_values(b, np, B.pts.data(), deriv, o);
      };
      bool same = true;
      {
        std::vector<double> o3(maxsz), o2(maxsz);
        for (const AoBlock& B : blocks) {
          run(B, 3, o3.data());
          run(B, 2, o2.data());
          const std::size_t n2 = static_cast<std::size_t>(ao_ncomp(2)) * (B.pts.size() / 3) * (screened ? B.nbf_list : nbf);
          same = same && std::memcmp(o3.data(), o2.data(), n2 * sizeof(double)) == 0;
        }
      }
      for (int nt : {1, 8}) {
        const std::string name = name_of(screened, nt);
        if (!c.opt.filter.empty() && ("scf/" + name + " vs d2").find(c.opt.filter) == std::string::npos) continue;
#if !BITE_HAVE_OPENMP
        if (nt > 1) {
          std::printf("[scf  ] %s: skipped (built without OpenMP)\n", name.c_str());
          continue;
        }
#endif
        constexpr int passes = 4;
        const int reps = c.opt.quick ? 2 : 7;
        std::vector<std::vector<double>> bufs(static_cast<std::size_t>(nt), std::vector<double>(maxsz));
        const auto pass = [&](int deriv) {
          const long nk = static_cast<long>(blocks.size()) * passes;
          std::vector<double> sink(static_cast<std::size_t>(nt), 0.0);
          const double t0 = now_s();
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
          {
#if BITE_HAVE_OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::vector<double>& o = bufs[static_cast<std::size_t>(tid)];
            double sk = 0.0;
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (long k = 0; k < nk; ++k) {
              run(blocks[static_cast<std::size_t>(k) % blocks.size()], deriv, o.data());
              sk += o[0];
            }
            sink[static_cast<std::size_t>(tid)] = sk;
          }
          const double t = now_s() - t0;
          for (double v : sink) detail::g_sink += v;
          return t;
        };
        pass(3);  // warm-up (first touch of the buffers)
        pass(2);
        std::vector<double> t3, t2;
        for (int r = 0; r < reps; ++r) {
          t3.push_back(pass(3));
          t2.push_back(pass(2));
        }
        Result res;
        res.suite = "scf";
        res.name = name + " vs d2";
        res.n_tuples = res.n_timed = blocks.size() * passes;
        res.n_integrals = work * passes;
        res.gt_min = *std::min_element(t3.begin(), t3.end());
        res.gt_med = detail::median(t3);
        res.lc_min = *std::min_element(t2.begin(), t2.end());
        res.lc_med = detail::median(t2);
        res.ratio = res.gt_min / res.lc_min;
        const double nsw = 1e9 / (work * passes);
        std::printf("[scf  ] %-42s d3 %6.2f ns/(pt*bf) [med %6.2f]  d2 %6.2f [med %6.2f]  d3/d2 %.3f  N=%d  "
                    "d0-d2 prefix %s\n",
                    name.c_str(), nsw * res.gt_min, nsw * res.gt_med, nsw * res.lc_min, nsw * res.lc_med, res.ratio, reps,
                    same ? "bit-identical" : "MISMATCH");
        std::fflush(stdout);
        if (!same) c.failures.push_back("scf/" + name);
        c.results.push_back(std::move(res));
      }
    }
  }
}

void scf_cases_ao(Ctx& c) {
  scf_cases_ao_threads(c);
  scf_cases_ao_d3(c);
}
