// deriv cases for coulomb_4c_gradient (included by bench/main.cpp inside its anonymous namespace, after
// deriv_drv_case): the J+K gradient of one RHF-like term (Da = Db = core density, cj = 1/2, ck = -1/4)
//   * against a libcint int2e_ip1 loop as PySCF's grad.rhf.get_jk writes it (all (i, j), k >= l, the
//     density weights contracted per block; no shell-quartet screening, as libcint's optimizer has none),
//   * against the previous implementation drv::coulomb_4c_gradient_v0 (side "old", same binary).
// water cc-pVTZ and benzene def2-SVP, 1 and 8 threads.

}  // namespace
namespace bite::drv {
void coulomb_4c_gradient_v0(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                            const double* ck, int natom, double* out, const ExecOptions& opt);
}  // namespace bite::drv
namespace {

/// out[natom][3] = sum over all (mu nu la si) of d(mu nu|la si)/dR (cj A_mn B_ls + ck A_ml B_ns), A, B symmetric:
/// only centre 1 is differentiated (int2e_ip1 = -d/dA), the other centres by the permutational images, which
/// gives the weight G = 2cj (A_mn B_ls + A_ls B_mn) + 2ck (A_ml B_ns + A_nl B_ms) on every ordered (mn|ls).
void lc_jk_gradient(LcCtx& lc, const Basis& orb, const double* A, const double* B, double cj, double ck, int natom,
                    double* out, int nt) {
  const int no = static_cast<int>(orb.nshell());
  const std::size_t n = orb.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < no; ++k) probes.push_back({i, i, k, k});
  const int csz = lc_cache_size(lc, int2e_ip1_sph, probes);
  const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
  std::vector<std::array<int, 2>> kl;
  for (int k = 0; k < no; ++k)
    for (int l = 0; l <= k; ++l) kl.push_back({k, l});
  const long nij = static_cast<long>(no) * no;
  const int nth = std::max(1, nt);
  const std::size_t g3 = 3 * static_cast<std::size_t>(natom);
  std::vector<double> part(static_cast<std::size_t>(nth) * g3, 0.0);
  const double J2 = 2.0 * cj, K2 = 2.0 * ck;
  auto G = [&](std::size_t m, std::size_t nn, std::size_t l, std::size_t s) {
    return J2 * (A[m * n + nn] * B[l * n + s] + A[l * n + s] * B[m * n + nn]) +
           K2 * (A[m * n + l] * B[nn * n + s] + A[nn * n + l] * B[m * n + s]);
  };
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    int tid = 0;
#if BITE_HAVE_OPENMP
    tid = omp_get_thread_num();
#endif
    double* g = part.data() + static_cast<std::size_t>(tid) * g3;
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * mf * mf * mf * mf);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < nij; ++ij) {
      const int i = static_cast<int>(ij / no), j = static_cast<int>(ij % no);
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      double s[3] = {0, 0, 0};
      for (const auto& q : kl) {
        const ShellView c = orb.shell(static_cast<std::size_t>(q[0])), d = orb.shell(static_cast<std::size_t>(q[1]));
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc),
                          dk = static_cast<std::size_t>(c.nfunc), dl = static_cast<std::size_t>(d.nfunc);
        const std::size_t blk = di * dj * dk * dl;
        int shls[4] = {i, j, q[0], q[1]};
        if (!int2e_ip1_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(),
                           lc.opt, cache.data()))
          continue;
        const bool off = q[0] != q[1];
        for (std::size_t w = 0; w < dl; ++w)
          for (std::size_t z = 0; z < dk; ++z)
            for (std::size_t y = 0; y < dj; ++y)
              for (std::size_t u = 0; u < di; ++u) {
                const std::size_t M = a.offset + u, N = b.offset + y, K = c.offset + z, L = d.offset + w;
                const double wt = G(M, N, K, L) + (off ? G(M, N, L, K) : 0.0);
                const std::size_t e = u + di * (y + dj * (z + dk * w));
                for (std::size_t x = 0; x < 3; ++x) s[x] -= wt * buf[x * blk + e];  // ip1 = -d/dA
              }
      }
      for (std::size_t x = 0; x < 3; ++x) g[3 * static_cast<std::size_t>(a.atom) + x] += s[x];
    }
  }
  std::fill(out, out + g3, 0.0);
  for (int t = 0; t < nth; ++t)
    for (std::size_t e = 0; e < g3; ++e) out[e] += part[static_cast<std::size_t>(t) * g3 + e];
}

void deriv_cases_jkgrad(Ctx& c) {
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* orb;
  };
  for (const Sys& s : {Sys{"water/cc-pVTZ", testing::water(), "cc-pvtz"},
                       Sys{"benzene/def2-SVP", testing::benzene(), "def2-svp"}}) {
    const std::string name = std::string(s.label) + " coulomb_4c_gradient J+K";
    auto want = [&](const std::string& nm) {
      return c.opt.filter.empty() || ("deriv/" + nm).find(c.opt.filter) != std::string::npos;
    };
    if (!want(name) && !want(name + " new vs old")) continue;
    const Basis o = load_basis(s.atoms, s.orb);
    const int natom = static_cast<int>(s.atoms.size());
    const std::vector<double> D = testing::core_density(o, s.atoms);
    const double cj = 0.5, ck = -0.25;
    const ref::CintEnv env({&o});
    LcCtx lc(env);
    lc.make_opt(int2e_ip1_optimizer);
    auto opt_nt = [](int t) {
      ExecOptions e;
      e.nthreads = t;
      return e;
    };
    auto gt = [&](int t, double* out) { coulomb_4c_gradient(o, 1, D.data(), D.data(), &cj, &ck, natom, out, opt_nt(t)); };
    for (int nt : {1, 8}) {
      // default screening on the bite side: agreement to the screening estimate, not to 1e-10
      deriv_drv_case(c, name, 3 * static_cast<std::size_t>(natom), nt, gt,
                     [&](int t, double* out) { lc_jk_gradient(lc, o, D.data(), D.data(), cj, ck, natom, out, t); }, 1e-8);
      deriv_drv_case(c, name + " new vs old", 3 * static_cast<std::size_t>(natom), nt, gt,
                     [&](int t, double* out) {
                       bite::drv::coulomb_4c_gradient_v0(o, 1, D.data(), D.data(), &cj, &ck, natom, out, opt_nt(t));
                     },
                     1e-11);
    }
  }
}
