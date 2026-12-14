// scf cases for the RI three-centre derivative integrals (i40; DerivEngine::coulomb is the largest BITE share of a DUSK
// RI gradient run, audit E2E profile 2026-12-11). Included by bench/suite_scf.hpp (helpers of main.cpp visible).
//   "rigrad engine loop": the consumer pattern of DUSK's RI-K gradient (src/scf/gradient.cpp ri_exchange_gradient): one
//     DerivEngine per thread, all nine centre blocks of every significant shell pair (coulomb_3c_significant_pairs) with
//     every auxiliary shell, contracted with a separable weight u_mu u_nu v_P (the consumer's Gamma gemm left out);
//   "ri3c libcint check": the same loop against libcint int3c2e_ip1 (both orders of the pair) + int3c2e_ip2;
//   "ri3c classes": per-class time of the loop (one thread, each call timed, after one discarded warm-up pass: the
//     first calls carry one-time costs), bite against libcint (print only);
//   "rigrad ri_jk_gradient": the library driver, J + K of an RHF-like term (core density, cj = 1/2, ck = -1/4).
// def2-universal-jkfit throughout; 1 and 8 threads.
#pragma once

#include "drivers/parallel.hpp"

namespace rigrad {

struct Loop {
  const Basis* orb = nullptr;
  const Basis* aux = nullptr;
  std::vector<ShellPair> pairs;
  std::vector<double> u, v;
  int natom = 0;
};

/// out[3 natom] = sum over pairs (both triangles) and auxiliary shells of u_mu u_nu v_P d(mu nu|P)/dR
inline void engine_loop(const Loop& L, int nt, double* out) {
  const std::size_t na3 = 3 * static_cast<std::size_t>(L.natom);
  const int nth = std::max(1, nt);
  std::vector<std::optional<DerivEngine>> eng(static_cast<std::size_t>(nth));
  std::vector<double> part(static_cast<std::size_t>(nth) * na3, 0.0);
  drv::parallel_tasks(L.pairs.size(), nt, [&](std::size_t ip, drv::ThreadState& st) {
    std::optional<DerivEngine>& e = eng[static_cast<std::size_t>(st.tid)];
    if (!e) e.emplace(L.orb->angular());
    double* g = part.data() + static_cast<std::size_t>(st.tid) * na3;
    const ShellPair pr = L.pairs[ip];
    const ShellView sa = L.orb->shell(pr.i), sb = L.orb->shell(pr.j);
    const std::size_t fa = static_cast<std::size_t>(sa.nfunc), fb = static_cast<std::size_t>(sb.nfunc);
    const double f = pr.i == pr.j ? 1.0 : 2.0;
    const double* ua = L.u.data() + sa.offset;
    const double* ub = L.u.data() + sb.offset;
    for (std::size_t p = 0; p < L.aux->nshell(); ++p) {
      const ShellView sp = L.aux->shell(p);
      const std::size_t fp = static_cast<std::size_t>(sp.nfunc), blk = fa * fb * fp;
      const std::span<const double> d = e->coulomb(sa, sb, sp, 0.0);  // [A, B, P][xyz][a][b][p]
      const double* vp = L.v.data() + sp.offset;
      const int atom[3] = {sa.atom, sb.atom, sp.atom};
      for (int cx = 0; cx < 9; ++cx) {
        const double* dx = d.data() + static_cast<std::size_t>(cx) * blk;
        double s = 0.0;
        for (std::size_t a = 0; a < fa; ++a)
          for (std::size_t b = 0; b < fb; ++b) {
            const double wab = ua[a] * ub[b];
            const double* r = dx + (a * fb + b) * fp;
            for (std::size_t q = 0; q < fp; ++q) s += wab * vp[q] * r[q];
          }
        g[3 * static_cast<std::size_t>(atom[cx / 3]) + static_cast<std::size_t>(cx % 3)] += f * s;
      }
    }
  });
  std::fill(out, out + na3, 0.0);
  for (int t = 0; t < nth; ++t)
    for (std::size_t i = 0; i < na3; ++i) out[i] += part[static_cast<std::size_t>(t) * na3 + i];
}

/// The same quantity from libcint: dA = -ip1(i, j, P), dB = -ip1(j, i, P), dC = -ip2(i, j, P).
inline void libcint_loop(const Loop& L, LcCtx& lc1, LcCtx& lc2, int nt, double* out) {
  const int no = static_cast<int>(L.orb->nshell()), na = static_cast<int>(L.aux->nshell());
  const std::size_t na3 = 3 * static_cast<std::size_t>(L.natom);
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = std::max(lc_cache_size(lc1, int3c2e_ip1_sph, probes), lc_cache_size(lc2, int3c2e_ip2_sph, probes));
  const std::size_t maxblk = static_cast<std::size_t>(L.orb->max_nfunc()) * static_cast<std::size_t>(L.orb->max_nfunc()) *
                             static_cast<std::size_t>(L.aux->max_nfunc());
  const int nth = std::max(1, nt);
  std::vector<double> part(static_cast<std::size_t>(nth) * na3, 0.0);
  const long np = static_cast<long>(L.pairs.size());
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nth)
#endif
  {
    int tid = 0;
#if BITE_HAVE_OPENMP
    tid = omp_get_thread_num();
#endif
    double* g = part.data() + static_cast<std::size_t>(tid) * na3;
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * maxblk);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ip = 0; ip < np; ++ip) {
      const ShellPair pr = L.pairs[static_cast<std::size_t>(ip)];
      const int i = static_cast<int>(pr.i), j = static_cast<int>(pr.j);
      const ShellView sa = L.orb->shell(pr.i), sb = L.orb->shell(pr.j);
      const std::size_t fa = static_cast<std::size_t>(sa.nfunc), fb = static_cast<std::size_t>(sb.nfunc);
      const double f = i == j ? 1.0 : 2.0;
      for (int k = 0; k < na; ++k) {
        const ShellView sp = L.aux->shell(static_cast<std::size_t>(k));
        const std::size_t fp = static_cast<std::size_t>(sp.nfunc), blk = fa * fb * fp;
        for (int cen = 0; cen < 3; ++cen) {
          LcCtx& lc = cen == 2 ? lc2 : lc1;
          int shls[4] = {cen == 1 ? j : i, cen == 1 ? i : j, no + k, 0};
          if (!(cen == 2 ? int3c2e_ip2_sph : int3c2e_ip1_sph)(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(),
                                                                lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
                                                                cache.data()))
            continue;
          const int atom = cen == 0 ? sa.atom : cen == 1 ? sb.atom : sp.atom;
          for (std::size_t x = 0; x < 3; ++x) {
            double s = 0.0;
            for (std::size_t q = 0; q < fp; ++q)
              for (std::size_t b = 0; b < fb; ++b)
                for (std::size_t a = 0; a < fa; ++a) {
                  // column-major [first][second][P]; the B call has the pair swapped
                  const std::size_t e = cen == 1 ? b + fb * (a + fa * q) : a + fa * (b + fb * q);
                  s += L.u[sa.offset + a] * L.u[sb.offset + b] * L.v[sp.offset + q] * buf[x * blk + e];
                }
            g[3 * static_cast<std::size_t>(atom) + x] -= f * s;
          }
        }
      }
    }
  }
  std::fill(out, out + na3, 0.0);
  for (int t = 0; t < nth; ++t)
    for (std::size_t i = 0; i < na3; ++i) out[i] += part[static_cast<std::size_t>(t) * na3 + i];
}

/// Per-class time of the engine loop, one thread, each call timed (about 20 ns clock overhead per call): class
/// (la lb | lc) with the primitive counts Ka Kb | Kc, bite DerivEngine::coulomb (nine blocks) against the three libcint
/// calls of the same triple (ip1 both pair orders + ip2). Prints the classes with the largest bite share.
inline void class_profile(const Loop& L, LcCtx& lc1, LcCtx& lc2, const std::string& tag) {
  const int no = static_cast<int>(L.orb->nshell()), na = static_cast<int>(L.aux->nshell());
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = std::max(lc_cache_size(lc1, int3c2e_ip1_sph, probes), lc_cache_size(lc2, int3c2e_ip2_sph, probes));
  const std::size_t maxblk = static_cast<std::size_t>(L.orb->max_nfunc()) * static_cast<std::size_t>(L.orb->max_nfunc()) *
                             static_cast<std::size_t>(L.aux->max_nfunc());
  std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * maxblk);
  struct Acc {
    double tb = 0, tl = 0;
    long n = 0;
  };
  std::map<std::array<int, 6>, Acc> acc;
  DerivEngine e(L.orb->angular());
  double sink = 0, tb_all = 0, tl_all = 0;
  for (int pass = 0; pass < 2; ++pass) {  // pass 0 only warms up (first-call costs), pass 1 is reported
  acc.clear();
  tb_all = tl_all = 0;
  for (const ShellPair pr : L.pairs) {
    const ShellView sa = L.orb->shell(pr.i), sb = L.orb->shell(pr.j);
    for (int k = 0; k < na; ++k) {
      const ShellView sp = L.aux->shell(static_cast<std::size_t>(k));
      double t0 = now_s();
      const std::span<const double> d = e.coulomb(sa, sb, sp, 0.0);
      sink += d[0];
      const double t1 = now_s();
      for (int cen = 0; cen < 3; ++cen) {
        LcCtx& lc = cen == 2 ? lc2 : lc1;
        int shls[4] = {cen == 1 ? static_cast<int>(pr.j) : static_cast<int>(pr.i),
                       cen == 1 ? static_cast<int>(pr.i) : static_cast<int>(pr.j), no + k, 0};
        (cen == 2 ? int3c2e_ip2_sph : int3c2e_ip1_sph)(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(),
                                                         lc.nbas(), lc.env_.data(), lc.opt, cache.data());
        sink += buf[0];
      }
      const double t2 = now_s();
      // pair classes unordered: (la lb) with la >= lb as the consumer's pair list gives them
      Acc& a = acc[{sa.l, sb.l, sp.l, sa.nprim, sb.nprim, sp.nprim}];
      a.tb += t1 - t0;
      a.tl += t2 - t1;
      ++a.n;
      tb_all += t1 - t0;
      tl_all += t2 - t1;
    }
  }
  }  // pass
  // by angular class (primitive counts summed over)
  std::map<std::array<int, 3>, Acc> byl;
  for (const auto& [key, a] : acc) {
    Acc& b = byl[{key[0], key[1], key[2]}];
    b.tb += a.tb, b.tl += a.tl, b.n += a.n;
  }
  auto print = [&](const char* what, auto& m, int top) {
    std::vector<std::pair<double, std::string>> rows;
    for (const auto& [key, a] : m) {
      std::string k;
      for (std::size_t x = 0; x < key.size(); ++x) k += std::to_string(key[x]) + (x + 1 == key.size() ? "" : " ");
      char line[256];
      std::snprintf(line, sizeof line, "%-18s n %8ld  bite %5.1f %%  %7.2f us  libcint %7.2f us  ratio %5.2f", k.c_str(), a.n,
                    100.0 * a.tb / tb_all, 1e6 * a.tb / static_cast<double>(a.n), 1e6 * a.tl / static_cast<double>(a.n),
                    a.tb / a.tl);
      rows.emplace_back(a.tb, line);
    }
    std::sort(rows.begin(), rows.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    std::printf("[scf  ] ri3c classes %s by %s (top %d of %zu):\n", tag.c_str(), what, top, rows.size());
    for (int r = 0; r < top && r < static_cast<int>(rows.size()); ++r) std::printf("[scf  ]   %s\n", rows[static_cast<std::size_t>(r)].second.c_str());
  };
  std::printf("[scf  ] ri3c classes %s: bite %.3f s, libcint %.3f s (ratio %.2f, timed per call) %g\n", tag.c_str(), tb_all, tl_all,
              tb_all / tl_all, sink * 0.0);
  print("la lb lc", byl, 12);
  print("la lb lc Ka Kb Kc", acc, 15);
}

}  // namespace rigrad

void scf_cases_rigrad(Ctx& c) {
  auto wanted = [&](const std::string& n) { return c.opt.filter.empty() || ("scf/" + n).find(c.opt.filter) != std::string::npos; };
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* orb;
  };
  for (const Sys& s : {Sys{"water/cc-pVTZ", testing::water(), "cc-pvtz"}, Sys{"benzene/def2-TZVP", testing::benzene(), "def2-tzvp"},
                       Sys{"n-octane/def2-TZVP", testing::alkane(8), "def2-tzvp"}}) {
    const std::string tag = std::string(s.label) + "+jkfit";
    const std::string n_loop = "rigrad engine loop " + tag, n_check = "ri3c libcint check " + tag,
                      n_drv = "rigrad ri_jk_gradient J+K " + tag, n_cls = "ri3c classes " + tag;
    if (!wanted(n_loop) && !wanted(n_check) && !wanted(n_drv) && !wanted(n_cls)) continue;
    const Basis orb = load_basis(s.atoms, s.orb);
    const Basis aux = load_basis(s.atoms, "def2-universal-jkfit");
    const int natom = static_cast<int>(s.atoms.size());
    const std::size_t na3 = 3 * static_cast<std::size_t>(natom);
    rigrad::Loop L;
    L.orb = &orb;
    L.aux = &aux;
    L.natom = natom;
    L.pairs = coulomb_3c_significant_pairs(orb, aux, opt_nt(8));
    std::mt19937_64 rng(4040);
    std::normal_distribution<double> nd(0.0, 0.3);
    L.u.resize(orb.nbf());
    L.v.resize(aux.nbf());
    for (double& x : L.u) x = nd(rng);
    for (double& x : L.v) x = nd(rng);
    const double triples = static_cast<double>(L.pairs.size()) * static_cast<double>(aux.nshell());
    std::printf("[scf  ] %s: %zu functions, %zu auxiliary, %zu significant shell pairs\n", tag.c_str(), orb.nbf(), aux.nbf(),
                L.pairs.size());
    scf_case(c, n_loop, na3, triples, "triple", {1, 8}, [&](int nt, double* out) { rigrad::engine_loop(L, nt, out); }, {});
    if (wanted(n_check)) {
      const ref::CintEnv env({&orb, &aux});
      LcCtx lc1(env), lc2(env);
      lc1.make_opt(int3c2e_ip1_optimizer);
      lc2.make_opt(int3c2e_ip2_optimizer);
      scf_case(c, n_check, na3, triples, "triple", {1, 8}, [&](int nt, double* out) { rigrad::engine_loop(L, nt, out); },
               {{"libcint", [&](int nt, double* out) { rigrad::libcint_loop(L, lc1, lc2, nt, out); }, 1e-9}});
    }
    if (wanted(n_cls)) {
      const ref::CintEnv env({&orb, &aux});
      LcCtx lc1(env), lc2(env);
      lc1.make_opt(int3c2e_ip1_optimizer);
      lc2.make_opt(int3c2e_ip2_optimizer);
      rigrad::class_profile(L, lc1, lc2, tag);
    }
    if (wanted(n_drv)) {
      FitOptions fo;
      fo.exec.nthreads = 8;
      const DensityFitter fit(aux, fo);
      const std::vector<double> D = testing::core_density(orb, s.atoms);
      const double cj = 0.5, ck = -0.25;
      scf_case(c, n_drv, na3, triples, "triple", {1, 8},
               [&](int nt, double* out) {
                 std::fill(out, out + na3, 0.0);
                 ri_jk_gradient(orb, fit, 1, D.data(), &cj, &ck, natom, out, opt_nt(nt));
               },
               {});
    }
  }
}
