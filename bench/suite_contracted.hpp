// suite "contracted" (included by bench/main.cpp inside its anonymous namespace, after suite "mt"):
// the density-contracted drivers (gtoint/density_fitting.hpp, gtoint/fock.hpp) vs
//   (i)  "dense": the gtoint tensor driver (packed 3c / dense 4c, default screening) followed by BLAS
//        contraction (la::gemv / loops, MKL threads = nt);
//   (ii) "libcint": an OpenMP loop over libcint int3c2e_sph / int2e_sph blocks (CINTOpt, per-thread cache),
//        contracting every block on the fly (3c: no tensor; 4c: unique quartets, 8-fold symmetry, the same
//        Schwarz + density-weighted screening as build_jk, per-thread J/K accumulators).
// Wall time, best of 3, at 1 / 8 / 32 threads; every alternative is cross-checked element-wise against the
// gtoint result before timing (|a - g| <= tol_abs + 1e-8 |g|).
// (Headers: <functional> and the gtoint / test headers are included at the top of main.cpp.)

struct CtrAlt {
  std::string name;
  std::function<void(int, double*)> run;
  double tol_abs;
};
struct CtrRow {
  std::string name;
  int nt;
  double gt;
  std::vector<std::pair<std::string, double>> alt;
};

void ctr_case(Ctx& c, std::vector<CtrRow>& rows, const std::string& name, std::size_t size,
              const std::function<void(int, double*)>& gt, const std::vector<CtrAlt>& alts) {
  if (!c.opt.filter.empty() && ("contracted/" + name).find(c.opt.filter) == std::string::npos) return;
  std::vector<double> a(size, 0.0), b(size, 0.0);
  std::vector<bool> checked(alts.size(), false);
  for (int nt : {1, 8, 32}) {
    const int reps = c.opt.quick ? 1 : 3;
    double tg = 1e300;
    for (int r = 0; r < reps; ++r) {
      const double t0 = now_s();
      gt(nt, a.data());
      tg = std::min(tg, now_s() - t0);
      if (tg > 30.0) break;
    }
    CtrRow row{name, nt, tg, {}};
    for (std::size_t k = 0; k < alts.size(); ++k) {
      double tl = 1e300;
      for (int r = 0; r < reps; ++r) {
        const double t0 = now_s();
        alts[k].run(nt, b.data());
        tl = std::min(tl, now_s() - t0);
        if (!checked[k]) {
          double dmax = 0.0, amax = 0.0, worst = 0.0;
          for (std::size_t i = 0; i < size; ++i) {
            const double d = std::fabs(a[i] - b[i]);
            dmax = std::max(dmax, d);
            amax = std::max(amax, std::fabs(a[i]));
            worst = std::max(worst, d / (alts[k].tol_abs + 1e-8 * std::fabs(a[i])));
            if (!std::isfinite(b[i]) || !std::isfinite(a[i])) worst = 1e300;
          }
          std::printf("[ctr  ] %-40s check vs %-8s max|diff| %.2e (max|gt| %.2e) %s\n", name.c_str(),
                      alts[k].name.c_str(), dmax, amax, worst <= 1.0 ? "ok" : "MISMATCH");
          if (worst > 1.0) c.failures.push_back("contracted/" + name + " vs " + alts[k].name);
          checked[k] = true;
        }
        if (tl > 30.0) break;
      }
      row.alt.push_back({alts[k].name, tl});
      Result res;
      res.suite = "contracted";
      res.name = name + " vs " + alts[k].name + " @" + std::to_string(nt) + "t";
      res.n_tuples = 1;
      res.n_timed = 1;
      res.n_integrals = static_cast<double>(size);
      res.gt_min = res.gt_med = tg;
      res.lc_min = res.lc_med = tl;
      res.ratio = tg / tl;
      c.results.push_back(std::move(res));
    }
    std::printf("[ctr  ] %-40s %2d thr  gtoint %9.4f s", name.c_str(), nt, tg);
    for (const auto& [an, t] : row.alt) std::printf("  %s %9.4f s", an.c_str(), t);
    std::printf("\n");
    std::fflush(stdout);
    rows.push_back(std::move(row));
  }
}

/// packed density: Dp[pair(mu >= nu)] = D_mn + D_nm (mu > nu), D_mm
std::vector<double> ctr_pack_density(const std::vector<double>& D, std::size_t n) {
  std::vector<double> p(n * (n + 1) / 2);
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu <= mu; ++nu) p[packed_pair_index(mu, nu)] = mu == nu ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
  return p;
}

void ctr_unpack_sym(const std::vector<double>& p, std::size_t n, double* out) {
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu <= mu; ++nu) out[mu * n + nu] = out[nu * n + mu] = p[packed_pair_index(mu, nu)];
}

/// libcint 3c loop contracting on the fly: gamma (D != null) or J (c != null).
void lc_contract_3c(LcCtx& lc, const Basis& orb, const Basis& aux, const double* D, const double* cv, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
  const std::size_t n = orb.nbf(), m = aux.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = lc_cache_size(lc, int3c2e_sph, probes);
  const std::size_t maxblk = static_cast<std::size_t>(orb.max_nfunc()) * static_cast<std::size_t>(orb.max_nfunc()) *
                             static_cast<std::size_t>(aux.max_nfunc());
  const long npair = static_cast<long>(no) * (no + 1) / 2;
  std::vector<std::array<int, 2>> pr;
  for (int i = 0; i < no; ++i)
    for (int j = 0; j <= i; ++j) pr.push_back({i, j});
  if (D) std::fill(out, out + m, 0.0);
  std::vector<std::vector<double>> part(static_cast<std::size_t>(std::max(nt, 1)));
#if GTOINT_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
#if GTOINT_HAVE_OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    std::vector<double>& g = part[static_cast<std::size_t>(tid)];
    if (D) g.assign(m, 0.0);
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(maxblk), acc;
#if GTOINT_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < npair; ++ij) {
      const int i = pr[static_cast<std::size_t>(ij)][0], j = pr[static_cast<std::size_t>(ij)][1];
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
      acc.assign(di * dj, 0.0);
      for (int k = 0; k < na; ++k) {
        const ShellView cs = aux.shell(static_cast<std::size_t>(k));
        const std::size_t dk = static_cast<std::size_t>(cs.nfunc);
        int shls[4] = {i, j, no + k, 0};
        if (!int3c2e_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(),
                         lc.opt, cache.data()))
          continue;
        for (std::size_t z = 0; z < dk; ++z)
          for (std::size_t y = 0; y < dj; ++y)
            for (std::size_t x = 0; x < di; ++x) {
              const double v = buf[x + di * (y + dj * z)];
              const std::size_t mu = a.offset + x, nu = b.offset + y;
              if (D)
                g[cs.offset + z] += v * (i == j ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu]);
              else
                acc[x * dj + y] += v * cv[cs.offset + z];
            }
      }
      if (!D)
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) {
            const std::size_t mu = a.offset + x, nu = b.offset + y;
            out[mu * n + nu] = out[nu * n + mu] = acc[x * dj + y];
          }
    }
  }
  if (D)
    for (const auto& g : part)
      if (!g.empty())
        for (std::size_t P = 0; P < m; ++P) out[P] += g[P];
}

/// libcint direct J+K: unique quartets, 8-fold symmetry, Schwarz + density-weighted screening (as build_jk).
void lc_direct_jk(LcCtx& lc, const Basis& orb, const std::vector<double>& D, const std::vector<double>& Qs, double* out,
                  int nt) {
  const int no = static_cast<int>(orb.nshell());
  const std::size_t n = orb.nbf(), n2 = n * n, ns = orb.nshell();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < no; ++k) probes.push_back({i, i, k, k});
  const int csz = lc_cache_size(lc, int2e_sph, probes);
  const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
  std::vector<std::array<int, 2>> pr;
  for (int i = 0; i < no; ++i)
    for (int j = 0; j <= i; ++j) pr.push_back({i, j});
  const long npair = static_cast<long>(pr.size());
  std::vector<double> Dm(ns * ns, 0.0);
  for (std::size_t I = 0; I < ns; ++I)
    for (std::size_t J = 0; J < ns; ++J) {
      const ShellView a = orb.shell(I), b = orb.shell(J);
      double w = 0.0;
      for (int x = 0; x < a.nfunc; ++x)
        for (int y = 0; y < b.nfunc; ++y) w = std::max(w, std::fabs(D[(a.offset + static_cast<std::size_t>(x)) * n + b.offset + static_cast<std::size_t>(y)]));
      Dm[I * ns + J] = w;
    }
  const double tau = 1e-14;
  std::vector<std::vector<double>> part(static_cast<std::size_t>(std::max(nt, 1)));
#if GTOINT_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
#if GTOINT_HAVE_OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    std::vector<double>& acc = part[static_cast<std::size_t>(tid)];
    acc.assign(2 * n2, 0.0);
    double* Ja = acc.data();
    double* Ka = acc.data() + n2;
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(mf * mf * mf * mf);
#if GTOINT_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < npair; ++ij) {
      const int i = pr[static_cast<std::size_t>(ij)][0], j = pr[static_cast<std::size_t>(ij)][1];
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      for (long kl = 0; kl <= ij; ++kl) {
        const int k = pr[static_cast<std::size_t>(kl)][0], l = pr[static_cast<std::size_t>(kl)][1];
        const double qq = Qs[static_cast<std::size_t>(ij)] * Qs[static_cast<std::size_t>(kl)];
        const std::size_t I = static_cast<std::size_t>(i), J = static_cast<std::size_t>(j), K = static_cast<std::size_t>(k),
                          L = static_cast<std::size_t>(l);
        const double w = std::max({Dm[I * ns + J], Dm[K * ns + L], Dm[I * ns + K], Dm[I * ns + L], Dm[J * ns + K], Dm[J * ns + L]});
        if (qq * std::min(1.0, w) < tau) continue;
        const ShellView c = orb.shell(K), d = orb.shell(L);
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc),
                          dk = static_cast<std::size_t>(c.nfunc), dl = static_cast<std::size_t>(d.nfunc);
        int shls[4] = {i, j, k, l};
        if (!int2e_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
                       cache.data()))
          continue;
        const double deg = (i != j ? 2.0 : 1.0) * (k != l ? 2.0 : 1.0) * (ij != kl ? 2.0 : 1.0);
        for (std::size_t wv = 0; wv < dl; ++wv)
          for (std::size_t z = 0; z < dk; ++z)
            for (std::size_t y = 0; y < dj; ++y)
              for (std::size_t x = 0; x < di; ++x) {
                const double v = deg * buf[x + di * (y + dj * (z + dk * wv))];
                const std::size_t p = a.offset + x, q = b.offset + y, r = c.offset + z, s = d.offset + wv;
                Ja[p * n + q] += v * D[r * n + s];
                Ja[r * n + s] += v * D[p * n + q];
                Ka[p * n + r] += v * D[q * n + s];
                Ka[q * n + s] += v * D[p * n + r];
                Ka[p * n + s] += v * D[q * n + r];
                Ka[q * n + r] += v * D[p * n + s];
              }
      }
    }
  }
  std::vector<double> tot(2 * n2, 0.0);
  for (const auto& p : part)
    if (!p.empty())
      for (std::size_t x = 0; x < 2 * n2; ++x) tot[x] += p[x];
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q) {
      out[p * n + q] = 0.25 * (tot[p * n + q] + tot[q * n + p]);
      out[n2 + p * n + q] = 0.125 * (tot[n2 + p * n + q] + tot[n2 + q * n + p]);
    }
}

/// Schwarz factors sqrt(max |(ij|ij)|) of all shell pairs (i >= j, natural order) from libcint.
std::vector<double> lc_schwarz(LcCtx& lc, const Basis& orb) {
  const int no = static_cast<int>(orb.nshell());
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i) probes.push_back({i, i, i, i});
  const int csz = lc_cache_size(lc, int2e_sph, probes);
  const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
  std::vector<double> q, cache(static_cast<std::size_t>(csz)), buf(mf * mf * mf * mf);
  for (int i = 0; i < no; ++i)
    for (int j = 0; j <= i; ++j) {
      int shls[4] = {i, j, i, j};
      const std::size_t di = static_cast<std::size_t>(orb.shell(static_cast<std::size_t>(i)).nfunc),
                        dj = static_cast<std::size_t>(orb.shell(static_cast<std::size_t>(j)).nfunc);
      double mx = 0.0;
      if (int2e_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
                    cache.data()))
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) mx = std::max(mx, std::fabs(buf[(x + di * y) * (1 + di * dj)]));
      q.push_back(std::sqrt(mx));
    }
  return q;
}

void suite_contracted(Ctx& c) {
  std::vector<CtrRow> rows;
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  struct Sys3 {
    const char* label;
    std::vector<Atom> atoms;
    const char* orb;
  };
  for (const Sys3& s : {Sys3{"decane/def2-SVP+jkfit", testing::decane(), "def2-svp"},
                        Sys3{"benzene/def2-TZVP+jkfit", testing::benzene(), "def2-tzvp"}}) {
    const Basis o = load_basis(s.atoms, s.orb), x = load_basis(s.atoms, "def2-universal-jkfit");
    const std::size_t n = o.nbf(), m = x.nbf(), np = n * (n + 1) / 2;
    const ref::CintEnv env({&o, &x});
    LcCtx lc(env);
    lc.make_opt(int3c2e_optimizer);
    const std::vector<double> D = testing::core_density(o, s.atoms);
    const std::vector<double> Dp = ctr_pack_density(D, n);
    std::printf("[ctr  ] %s: nbf %zu, naux %zu, packed tensor %.2f GB\n", s.label, n, m, 8e-9 * static_cast<double>(np * m));
    std::vector<double> T;  // packed tensor of the dense alternative (allocated once, touched outside timing)
    auto dense_tensor = [&](int nt) {
      if (T.empty()) T.assign(np * m, 0.0);
      gtoint::coulomb_3c_packed(o, x, T.data(), opt_nt(nt));
    };
    ctr_case(c, rows, std::string("gamma ") + s.label, m,
             [&](int nt, double* out) { gtoint::contract_3c_density(o, x, FitMetric::Coulomb, 1, D.data(), out, opt_nt(nt)); },
             {{"dense", [&](int nt, double* out) {
                 dense_tensor(nt);
                 la::gemv(true, static_cast<int>(np), static_cast<int>(m), 1.0, T.data(), static_cast<int>(m), Dp.data(), 0.0,
                          out, nt);
               }, 1e-10},
              {"libcint", [&](int nt, double* out) { lc_contract_3c(lc, o, x, D.data(), nullptr, out, nt); }, 1e-10}});
    // coefficients: the Coulomb fit of D (realistic magnitude)
    const std::vector<double> cfit = DensityFitter(x).fit(o, D);
    ctr_case(c, rows, std::string("J(c) ") + s.label, n * n,
             [&](int nt, double* out) { gtoint::contract_3c_coefficients(o, x, FitMetric::Coulomb, 1, cfit.data(), out, opt_nt(nt)); },
             {{"dense", [&](int nt, double* out) {
                 dense_tensor(nt);
                 std::vector<double> jp(np);
                 la::gemv(false, static_cast<int>(np), static_cast<int>(m), 1.0, T.data(), static_cast<int>(m), cfit.data(), 0.0,
                          jp.data(), nt);
                 ctr_unpack_sym(jp, n, out);
               }, 1e-10},
              {"libcint", [&](int nt, double* out) { lc_contract_3c(lc, o, x, nullptr, cfit.data(), out, nt); }, 1e-10}});
    T.clear();
    T.shrink_to_fit();
    if (std::string(s.orb) == "def2-svp") {  // full RI fit: metric + factorisation + gamma + solve
      LcCtx lc2(ref::CintEnv({&x}));
      lc2.make_opt(int2c2e_optimizer);
      auto solve_dense = [&](std::vector<double>& M, double* g, int nt) {
        if (la::cholesky(static_cast<int>(m), M.data(), nt) != 0) throw std::runtime_error("metric not PD");
        la::cholesky_solve(static_cast<int>(m), 1, M.data(), g, nt);
      };
      ctr_case(c, rows, std::string("RI fit ") + s.label, m,
               [&](int nt, double* out) {
                 FitOptions fo;
                 fo.exec.nthreads = nt;
                 DensityFitter(x, fo).fit(o, 1, D.data(), out);
               },
               {{"dense", [&](int nt, double* out) {
                   std::vector<double> M(m * m);
                   gtoint::coulomb_2c(x, M.data(), opt_nt(nt));
                   dense_tensor(nt);
                   la::gemv(true, static_cast<int>(np), static_cast<int>(m), 1.0, T.data(), static_cast<int>(m), Dp.data(), 0.0,
                            out, nt);
                   solve_dense(M, out, nt);
                 }, 1e-5},  // coefficients: integral round-off amplified by the metric condition (~1e9)
                {"libcint", [&](int nt, double* out) {
                   std::vector<double> M(m * m);
                   lc_loop_2c(lc2, x, M.data(), nt);
                   lc_contract_3c(lc, o, x, D.data(), nullptr, out, nt);
                   solve_dense(M, out, nt);
                 }, 1e-5}});
      T.clear();
      T.shrink_to_fit();
    }
  }
  for (const Sys3& s : {Sys3{"benzene/def2-SVP", testing::benzene(), "def2-svp"},
                        Sys3{"decane/def2-SVP", testing::decane(), "def2-svp"}}) {
    const Basis o = load_basis(s.atoms, s.orb);
    const std::size_t n = o.nbf(), n2 = n * n;
    const ref::CintEnv env({&o});
    LcCtx lc(env);
    lc.make_opt(int2e_optimizer);
    const std::vector<double> D = testing::core_density(o, s.atoms);
    const std::vector<double> Q = lc_schwarz(lc, o);
    const double gb = 8e-9 * static_cast<double>(n2) * static_cast<double>(n2);
    std::printf("[ctr  ] %s: nbf %zu, dense (ab|cd) %.2f GB\n", s.label, n, gb);
    std::vector<CtrAlt> alts;
    std::vector<double> eri;
    if (gb < 4.0)
      alts.push_back({"dense", [&](int nt, double* out) {
                        if (eri.empty()) eri.assign(n2 * n2, 0.0);
                        gtoint::coulomb_4c(o, eri.data(), opt_nt(nt));
                        la::gemv(false, static_cast<int>(n2), static_cast<int>(n2), 1.0, eri.data(), static_cast<int>(n2),
                                 D.data(), 0.0, out, nt);  // J
                        double* K = out + n2;
#if GTOINT_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nt)
#endif
                        for (long a = 0; a < static_cast<long>(n); ++a) {  // K[a][b] = sum_cd (ac|bd) D_cd
                          double* Ka = K + static_cast<std::size_t>(a) * n;
                          std::fill(Ka, Ka + n, 0.0);
                          for (std::size_t cc = 0; cc < n; ++cc)
                            la::gemv(false, static_cast<int>(n), static_cast<int>(n), 1.0,
                                     eri.data() + (static_cast<std::size_t>(a) * n + cc) * n2, static_cast<int>(n), D.data() + cc * n,
                                     1.0, Ka, 1);
                        }
                      }, 1e-10});
    alts.push_back({"libcint", [&](int nt, double* out) { lc_direct_jk(lc, o, D, Q, out, nt); }, 1e-10});
    ctr_case(c, rows, std::string("J+K ") + s.label, 2 * n2,
             [&](int nt, double* out) { gtoint::build_jk(o, 1, D.data(), out, out + n2, opt_nt(nt)); }, alts);
  }
  std::printf("\n[ctr  ] %-40s %4s %10s %s\n", "case", "thr", "gtoint s", "alternatives (s, ratio gtoint/alt)");
  for (const CtrRow& r : rows) {
    std::printf("[ctr  ] %-40s %4d %10.4f", r.name.c_str(), r.nt, r.gt);
    for (const auto& [an, t] : r.alt) std::printf("  %s %.4f (%.2f)", an.c_str(), t, r.gt / t);
    std::printf("\n");
  }
  std::fflush(stdout);
}
