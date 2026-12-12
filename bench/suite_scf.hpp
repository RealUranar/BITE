// suite "scf" (included by bench/main.cpp inside its anonymous namespace; runs only when named):
// the SCF / DFT building blocks that had no benchmark.
//   part 1 (single thread, pinned): ao_values (bite/grid.hpp) against a verbatim copy of the scalar
//          implementation it replaced (ao_ref_eval below), same inputs, timed interleaved in this one binary
//          (same-sitting A/B); every block is checked: |new - ref| <= 1e-13 max|ref| per component.
//          Systems: benzene def2-SVP / def2-TZVP (l <= 3), decane def2-SVP, benzene cc-pVQZ (g on C), water
//          cc-pV6Z (h on H, i on O). The reference is about 4 times slower than ao_values and takes most
//          of a profile of these cases: with the environment variable BITE_BENCH_NO_REF set, or under the
//          gperftools profiler (CPUPROFILE set, as prof.sh runs it), it is not timed and checks only every
//          8th block ("libcint" fields 0).
//   part 2 (pin released, 1 and 8 threads): contract_point_potential, DensityFitter::b_tensor_packed,
//          coulomb_4c_gradient, build_jk with nonsymmetric_k, pnucp, each against a reference route.
// JSON: "bite" fields = the case, "libcint" fields = the alternative named after "vs" (ratio case / alt).

// ---- reference: the scalar ao_values of src/core/ao_grid.cpp as of 3cfeb0f, unchanged ---------------------
constexpr int kAoRefMaxCart = ncart(max_angular_momentum);

void ao_ref_eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
                 const double* pts, int deriv, double* out) {
  if (deriv < 0 || deriv > 2) throw std::invalid_argument("bite::ao_values: deriv must be 0, 1 or 2");
  const int nc = ao_ncomp(deriv);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  thread_local std::vector<double> radial;  // R0, R1, R2 per contraction
  radial.resize(3 * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  double cart[10][kAoRefMaxCart], sbuf[10][2 * max_angular_momentum + 1];
  double px[max_angular_momentum + 1], py[max_angular_momentum + 1], pz[max_angular_momentum + 1];
  px[0] = py[0] = pz[0] = 1.0;

  for (std::size_t g = 0; g < npts; ++g) {
    double* row = out + g * nbf_out;
    std::size_t col = 0;
    for (std::size_t s = 0; s < nsh; ++s) {
      const ShellView sh = basis.shell(shells ? shells[s] : s);
      const int l = sh.l, nf = sh.nfunc_per_contr;
      const double x = pts[3 * g] - sh.center[0], y = pts[3 * g + 1] - sh.center[1], z = pts[3 * g + 2] - sh.center[2];
      const double r2 = x * x + y * y + z * z;

      // radial sums
      double* R = radial.data();
      std::fill(R, R + 3 * sh.ncontr, 0.0);
      for (int p = 0; p < sh.nprim; ++p) {
        const double a = sh.exps[p], e = std::exp(-a * r2);
        const double e1 = -2.0 * a * e, e2 = 4.0 * a * a * e;
        for (int k = 0; k < sh.ncontr; ++k) {
          const double c = sh.coefs[k * sh.nprim + p];
          R[3 * k] += c * e;
          R[3 * k + 1] += c * e1;
          R[3 * k + 2] += c * e2;
        }
      }

      // angular polynomial and its derivatives, cartesian components in lexicographic order
      for (int n = 1; n <= l; ++n) {
        px[n] = px[n - 1] * x;
        py[n] = py[n - 1] * y;
        pz[n] = pz[n - 1] * z;
      }
      int idx = 0;
      for (int i = l; i >= 0; --i)
        for (int j = l - i; j >= 0; --j, ++idx) {
          const int k = l - i - j;
          cart[0][idx] = px[i] * py[j] * pz[k];
          if (deriv == 0) continue;
          const double dx = i ? i * px[i - 1] : 0.0, dy = j ? j * py[j - 1] : 0.0, dz = k ? k * pz[k - 1] : 0.0;
          cart[1][idx] = dx * py[j] * pz[k];
          cart[2][idx] = px[i] * dy * pz[k];
          cart[3][idx] = px[i] * py[j] * dz;
          if (deriv == 1) continue;
          cart[4][idx] = i > 1 ? i * (i - 1) * px[i - 2] * py[j] * pz[k] : 0.0;
          cart[5][idx] = dx * dy * pz[k];
          cart[6][idx] = dx * py[j] * dz;
          cart[7][idx] = j > 1 ? px[i] * j * (j - 1) * py[j - 2] * pz[k] : 0.0;
          cart[8][idx] = px[i] * dy * dz;
          cart[9][idx] = k > 1 ? px[i] * py[j] * k * (k - 1) * pz[k - 2] : 0.0;
        }
      const double (*S)[kAoRefMaxCart] = cart;
      if (sph) {
        const math::Cart2SphRow* rows = math::cart2sph_sparse(l);
        for (int c = 0; c < nc; ++c)
          for (int m = 0; m < nf; ++m) {
            double v = 0.0;
            for (int t = 0; t < rows[m].count; ++t) v += rows[m].val[t] * cart[c][rows[m].idx[t]];
            sbuf[c][m] = v;
          }
      }
      const auto A = [&](int c, int m) { return sph ? sbuf[c][m] : S[c][m]; };

      for (int k = 0; k < sh.ncontr; ++k) {
        const double R0 = R[3 * k], R1 = R[3 * k + 1], R2 = R[3 * k + 2];
        double* o = row + col + static_cast<std::size_t>(k) * nf;
        for (int m = 0; m < nf; ++m) {
          const double s0 = A(0, m);
          o[m] = s0 * R0;
          if (deriv == 0) continue;
          const double sx = A(1, m), sy = A(2, m), sz = A(3, m);
          o[plane + m] = sx * R0 + s0 * x * R1;
          o[2 * plane + m] = sy * R0 + s0 * y * R1;
          o[3 * plane + m] = sz * R0 + s0 * z * R1;
          if (deriv == 1) continue;
          o[4 * plane + m] = A(4, m) * R0 + 2.0 * sx * x * R1 + s0 * (R1 + x * x * R2);
          o[5 * plane + m] = A(5, m) * R0 + (sx * y + sy * x) * R1 + s0 * x * y * R2;
          o[6 * plane + m] = A(6, m) * R0 + (sx * z + sz * x) * R1 + s0 * x * z * R2;
          o[7 * plane + m] = A(7, m) * R0 + 2.0 * sy * y * R1 + s0 * (R1 + y * y * R2);
          o[8 * plane + m] = A(8, m) * R0 + (sy * z + sz * y) * R1 + s0 * y * z * R2;
          o[9 * plane + m] = A(9, m) * R0 + 2.0 * sz * z * R1 + s0 * (R1 + z * z * R2);
        }
      }
      col += static_cast<std::size_t>(sh.nfunc);
    }
  }
}

// ---- part 1: ao_values ---------------------------------------------------------------------------------
struct AoBlock {
  std::vector<double> pts;           // 3 * npts
  std::vector<std::size_t> shells;   // screened shell list (ao_shell_radii, 1e-10)
  std::size_t nbf_list = 0;
};

/// Blocks of 256 spatially close points: per atom 16 radii (0.1 .. 12 bohr, geometric) x 64 Fibonacci
/// directions; a block is 4 consecutive radii around one atom. Shell list: every shell whose cutoff sphere
/// reaches the block's bounding shell around the atom.
std::vector<AoBlock> ao_blocks(const Basis& b, const std::vector<Atom>& atoms) {
  const std::vector<double> rad = ao_shell_radii(b, 1e-10);
  std::vector<AoBlock> blocks;
  const int nrad = 16, ndir = 64, per_block = 4;
  const double r0 = 0.1, r1 = 12.0, golden = 2.399963229728653;
  for (const Atom& at : atoms)
    for (int blk = 0; blk < nrad / per_block; ++blk) {
      AoBlock B;
      double rmax = 0.0;
      for (int ir = blk * per_block; ir < (blk + 1) * per_block; ++ir) {
        const double r = r0 * std::pow(r1 / r0, ir / (nrad - 1.0));
        rmax = std::max(rmax, r);
        for (int k = 0; k < ndir; ++k) {
          const double z = 1.0 - (2.0 * k + 1.0) / ndir, rho = std::sqrt(1.0 - z * z), phi = golden * k + 0.37 * ir;
          B.pts.push_back(at.position[0] + r * rho * std::cos(phi));
          B.pts.push_back(at.position[1] + r * rho * std::sin(phi));
          B.pts.push_back(at.position[2] + r * z);
        }
      }
      for (std::size_t s = 0; s < b.nshell(); ++s) {
        const ShellView sv = b.shell(s);
        const double d = std::hypot(sv.center[0] - at.position[0], sv.center[1] - at.position[1], sv.center[2] - at.position[2]);
        if (rad[s] > 0.0 && d - rmax <= rad[s]) {
          B.shells.push_back(s);
          B.nbf_list += static_cast<std::size_t>(sv.nfunc);
        }
      }
      blocks.push_back(std::move(B));
    }
  return blocks;
}

void suite_scf_ao(Ctx& c) {
  struct Sys1 {
    const char* label;
    std::vector<Atom> atoms;
    const char* orb;
  };
  const auto env_set = [](const char* v) {
    const char* e = std::getenv(v);
    return e != nullptr && *e != '\0' && std::string(e) != "0";
  };
  const bool no_ref = env_set("BITE_BENCH_NO_REF") || env_set("CPUPROFILE");
  // under the profiler (prof.sh) 10 times the passes, so that a case gives a few thousand samples
  const int reps = c.opt.quick ? 3 : env_set("CPUPROFILE") ? 70 : 7;
  for (const Sys1& s : {Sys1{"benzene/def2-SVP", testing::benzene(), "def2-svp"},
                        Sys1{"benzene/def2-TZVP", testing::benzene(), "def2-tzvp"},
                        Sys1{"decane/def2-SVP", testing::decane(), "def2-svp"},
                        Sys1{"benzene/cc-pVQZ", testing::benzene(), "cc-pvqz"},
                        Sys1{"water/cc-pV6Z", testing::water(), "cc-pv6z"}}) {
    const Basis b = load_basis(s.atoms, s.orb);
    const std::vector<AoBlock> blocks = ao_blocks(b, s.atoms);
    const std::size_t nbf = b.nbf();
    for (bool screened : {false, true})
      for (int deriv : {0, 1, 2}) {
        const std::string name = std::string("ao_values ") + s.label + " d" + std::to_string(deriv) + (screened ? " list" : " all");
        if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
        const int nc = ao_ncomp(deriv);
        std::size_t maxsz = 0;
        double work = 0.0;  // sum over blocks of npts * nbf computed
        for (const AoBlock& B : blocks) {
          const std::size_t np = B.pts.size() / 3, nb = screened ? B.nbf_list : nbf;
          maxsz = std::max(maxsz, nc * np * nb);
          work += static_cast<double>(np * nb);
        }
        std::vector<double> o1(maxsz), o2(maxsz);
        auto run_new = [&](const AoBlock& B, double* o) {
          const std::size_t np = B.pts.size() / 3;
          if (screened) ao_values(b, B.shells, np, B.pts.data(), deriv, o);
          else ao_values(b, np, B.pts.data(), deriv, o);
        };
        auto run_ref = [&](const AoBlock& B, double* o) {
          const std::size_t np = B.pts.size() / 3;
          if (screened) ao_ref_eval(b, B.shells.data(), B.shells.size(), B.nbf_list, np, B.pts.data(), deriv, o);
          else ao_ref_eval(b, nullptr, b.nshell(), nbf, np, B.pts.data(), deriv, o);
        };
        // agreement on every block and component: |new - ref| <= 1e-13 max|ref|
        double worst = 0.0;
        for (std::size_t ib = 0; ib < blocks.size(); ib += no_ref ? 8 : 1) {
          const AoBlock& B = blocks[ib];
          const std::size_t np = B.pts.size() / 3, nb = screened ? B.nbf_list : nbf, pl = np * nb;
          run_new(B, o1.data());
          run_ref(B, o2.data());
          for (int cc = 0; cc < nc; ++cc) {
            double mx = 0.0, d = 0.0;
            for (std::size_t i = cc * pl; i < (cc + 1) * pl; ++i) {
              mx = std::max(mx, std::fabs(o2[i]));
              d = std::max(d, std::fabs(o1[i] - o2[i]));
              if (!std::isfinite(o1[i])) d = 1e300;
            }
            worst = std::max(worst, mx > 0.0 ? d / mx : d);
          }
        }
        const bool ok = worst <= 1e-13;
        // timing: whole pass over all blocks, the two sides interleaved, best and median of reps
        std::vector<double> tn, tr;
        auto pass = [&](auto&& f, double* o) {
          const double t0 = now_s();
          double sink = 0.0;
          for (const AoBlock& B : blocks) {
            f(B, o);
            sink += o[0];
          }
          detail::g_sink += sink;
          return now_s() - t0;
        };
        pass(run_new, o1.data());  // warm-up
        if (!no_ref) pass(run_ref, o2.data());
        for (int r = 0; r < reps; ++r) {
          tn.push_back(pass(run_new, o1.data()));
          tr.push_back(no_ref ? 0.0 : pass(run_ref, o2.data()));
        }
        Result res;
        res.suite = "scf";
        res.name = name + " vs scalar-ref";
        res.n_tuples = blocks.size();
        res.n_timed = blocks.size();
        res.n_integrals = work;
        res.gt_min = *std::min_element(tn.begin(), tn.end());
        res.gt_med = detail::median(tn);
        res.lc_min = *std::min_element(tr.begin(), tr.end());
        res.lc_med = detail::median(tr);
        res.ratio = no_ref ? 0.0 : res.gt_min / res.lc_min;
        const double tnmax = *std::max_element(tn.begin(), tn.end()), trmax = *std::max_element(tr.begin(), tr.end());
        std::printf("[scf  ] %-42s new %6.2f ns/(pt*bf) [med %6.2f max %6.2f]  ref %6.2f [med %6.2f max %6.2f]  "
                    "new/ref %.3f  N=%d  %.2e pt*bf  maxrel %.1e %s\n",
                    name.c_str(), 1e9 * res.gt_min / work, 1e9 * res.gt_med / work, 1e9 * tnmax / work, 1e9 * res.lc_min / work,
                    1e9 * res.lc_med / work, 1e9 * trmax / work, res.ratio, reps, work, worst, ok ? "ok" : "MISMATCH");
        std::fflush(stdout);
        if (!ok) c.failures.push_back("scf/" + name);
        c.results.push_back(std::move(res));
      }
  }
}

// ---- part 2: threaded drivers ----------------------------------------------------------------------------
struct ScfAlt {
  std::string name;
  std::function<void(int, double*)> run;
  double tol_abs;  ///< < 0: different quantity, no element check (pure cost comparison)
};

/// Times gt and every alternative at each thread count (best and median of reps, interleaved). work / unit:
/// the throughput figure printed (ns per unit). size: doubles of the output (shared by gt and the checked alts).
void scf_case(Ctx& c, const std::string& name, std::size_t size, double work, const char* unit, std::initializer_list<int> nts,
              const std::function<void(int, double*)>& gt, const std::vector<ScfAlt>& alts) {
  if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) return;
  std::vector<double> a(size, 0.0), bv(size, 0.0);
  std::vector<bool> checked(alts.size(), false);
  const int reps = c.opt.quick ? 2 : 3;
  for (int nt : nts) {
    std::vector<double> tg;
    std::vector<std::vector<double>> ta(alts.size());
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      gt(nt, a.data());
      tg.push_back(now_s() - t0);
      for (std::size_t k = 0; k < alts.size(); ++k) {
        t0 = now_s();
        alts[k].run(nt, bv.data());
        ta[k].push_back(now_s() - t0);
        if (!checked[k] && alts[k].tol_abs >= 0) {
          double dmax = 0.0, amax = 0.0, worst = 0.0;
          double amax_gt = 0.0;
          for (std::size_t i = 0; i < size; ++i) amax_gt = std::max(amax_gt, std::fabs(a[i]));
          for (std::size_t i = 0; i < size; ++i) {
            const double d = std::fabs(a[i] - bv[i]);
            dmax = std::max(dmax, d);
            amax = std::max(amax, std::fabs(a[i]));
            // tolerance: absolute floor + 1e-8 per element + 1e-11 of the tensor max (batched vs unbatched B tensors differ by
            // summation order, 1.1e-12 absolute = 6e-13 relative on benzene, which an absolute 1e-12 floor rejected)
            worst = std::max(worst, d / (alts[k].tol_abs + 1e-8 * std::fabs(a[i]) + 1e-11 * amax_gt));
            if (!std::isfinite(bv[i]) || !std::isfinite(a[i])) worst = 1e300;
          }
          std::printf("[scf  ] %-46s check vs %-12s max|diff| %.2e (max|gt| %.2e) %s\n", name.c_str(), alts[k].name.c_str(),
                      dmax, amax, worst <= 1.0 ? "ok" : "MISMATCH");
          if (worst > 1.0) c.failures.push_back("scf/" + name + " vs " + alts[k].name);
        }
        checked[k] = true;
      }
      if (tg.back() > 20.0) break;
    }
    const double gmin = *std::min_element(tg.begin(), tg.end()), gmed = detail::median(tg);
    std::printf("[scf  ] %-46s %2d thr  %9.4f s [med %9.4f] %10.2f ns/%s", name.c_str(), nt, gmin, gmed, 1e9 * gmin / work, unit);
    for (std::size_t k = 0; k < alts.size(); ++k) {
      const double amin = *std::min_element(ta[k].begin(), ta[k].end());
      std::printf("  | %s %9.4f s (%.2f)", alts[k].name.c_str(), amin, gmin / amin);
      Result res;
      res.suite = "scf";
      res.name = name + " vs " + alts[k].name + " @" + std::to_string(nt) + "t";
      res.n_tuples = 1;
      res.n_timed = 1;
      res.n_integrals = work;
      res.gt_min = gmin;
      res.gt_med = gmed;
      res.lc_min = amin;
      res.lc_med = detail::median(ta[k]);
      res.ratio = gmin / amin;
      c.results.push_back(std::move(res));
    }
    if (alts.empty()) {
      Result res;
      res.suite = "scf";
      res.name = name + " @" + std::to_string(nt) + "t";
      res.n_tuples = res.n_timed = 1;
      res.n_integrals = work;
      res.gt_min = gmin;
      res.gt_med = gmed;
      c.results.push_back(std::move(res));
    }
    std::printf("  N=%zu\n", tg.size());
    std::fflush(stdout);
  }
}

void suite_scf_threaded(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  const auto benz = testing::benzene();
  const Basis svp = load_basis(benz, "def2-svp");
  const std::size_t n = svp.nbf(), n2 = n * n;

  // contract_point_potential: points around the atoms, random F
  {
    std::mt19937_64 rng(4711);
    std::normal_distribution<double> g01(0.0, 1.5);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    auto make_pts = [&](std::size_t np) {
      std::vector<double> p(3 * np);
      for (std::size_t i = 0; i < np; ++i)
        for (int x = 0; x < 3; ++x) p[3 * i + x] = benz[i % benz.size()].position[x] + g01(rng);
      return p;
    };
    const std::size_t npb = c.opt.quick ? 4000 : 20000, nps = 200;
    const std::vector<double> P = make_pts(npb), Ps = make_pts(nps);
    std::vector<double> F(npb * n);
    for (double& v : F) v = u(rng);
    std::vector<double> A;  // dense route buffer, allocated once
    scf_case(c, "contract_point_potential benzene/def2-SVP " + std::to_string(nps) + "pt", nps * n, static_cast<double>(nps), "pt",
             {1, 8}, [&](int nt, double* G) { contract_point_potential(svp, nps, Ps.data(), F.data(), G, opt_nt(nt)); },
             {{"dense", [&](int nt, double* G) {
                 if (A.empty()) A.assign(nps * n2, 0.0);
                 point_potential(svp, nps, Ps.data(), A.data(), opt_nt(nt));
                 for (std::size_t g = 0; g < nps; ++g)
                   la::gemv(false, static_cast<int>(n), static_cast<int>(n), 1.0, A.data() + g * n2, static_cast<int>(n),
                            F.data() + g * n, 0.0, G + g * n, nt);
               }, 1e-10}});
    A.clear();
    A.shrink_to_fit();
    scf_case(c, "contract_point_potential benzene/def2-SVP " + std::to_string(npb) + "pt", npb * n, static_cast<double>(npb), "pt",
             {1, 8}, [&](int nt, double* G) { contract_point_potential(svp, npb, P.data(), F.data(), G, opt_nt(nt)); }, {});
  }

  // DensityFitter::b_tensor_packed vs the bare packed three-index integrals (difference = transformation)
  {
    const Basis jk = load_basis(benz, "def2-universal-jkfit");
    const std::size_t m = jk.nbf(), np = n * (n + 1) / 2;
    std::vector<std::unique_ptr<DensityFitter>> fit(9);
    for (int nt : {1, 8}) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      fit[static_cast<std::size_t>(nt)] = std::make_unique<DensityFitter>(jk, fo);
      (void)fit[static_cast<std::size_t>(nt)]->inverse_root();  // X computed outside the timing
    }
    scf_case(c, "b_tensor_packed benzene/def2-SVP+jkfit", np * m, static_cast<double>(np * m), "elem", {1, 8},
             [&](int nt, double* out) { fit[static_cast<std::size_t>(nt)]->b_tensor_packed(svp, out); },
             {{"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(svp, jk, out, opt_nt(nt)); }, -1.0}});
  }

  // coulomb_4c_gradient (RHF-like J+K term) vs the dense coulomb_4c_deriv contraction where it fits
  {
    struct Sys4 {
      const char* label;
      std::vector<Atom> atoms;
      const char* orb;
      bool dense;
    };
    for (const Sys4& s : {Sys4{"water/cc-pVTZ", testing::water(), "cc-pvtz", true},
                          Sys4{"benzene/def2-SVP", benz, "def2-svp", false}}) {
      const Basis o = load_basis(s.atoms, s.orb);
      const std::size_t nb = o.nbf(), nb2 = nb * nb;
      const int natom = static_cast<int>(s.atoms.size());
      const std::vector<double> D = testing::core_density(o, s.atoms);
      const double cj = 0.5, ck = -0.25;
      std::vector<int> fatom(nb);
      for (std::size_t sh = 0; sh < o.nshell(); ++sh) {
        const ShellView v = o.shell(sh);
        for (int f = 0; f < v.nfunc; ++f) fatom[v.offset + static_cast<std::size_t>(f)] = v.atom;
      }
      std::vector<double> T;
      std::vector<ScfAlt> alts;
      if (s.dense)
        alts.push_back({"dense", [&](int nt, double* out) {
                          if (T.empty()) T.assign(3 * nb2 * nb2, 0.0);
                          coulomb_4c_deriv(o, T.data(), opt_nt(nt));
                          // all four slots contribute equally for Da = Db = D symmetric: 4 x the d/dA_mu slot
                          std::vector<double> part(3 * nb, 0.0);
#if BITE_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nt)
#endif
                          for (long xm = 0; xm < static_cast<long>(3 * nb); ++xm) {
                            const std::size_t x = static_cast<std::size_t>(xm) / nb, mu = static_cast<std::size_t>(xm) % nb;
                            const double* t = T.data() + (x * nb + mu) * nb * nb2;
                            double acc = 0.0;
                            for (std::size_t nu = 0; nu < nb; ++nu)
                              for (std::size_t la = 0; la < nb; ++la)
                                for (std::size_t si = 0; si < nb; ++si)
                                  acc += t[(nu * nb + la) * nb + si] * (cj * D[mu * nb + nu] * D[la * nb + si] + ck * D[mu * nb + la] * D[nu * nb + si]);
                            part[static_cast<std::size_t>(xm)] = acc;
                          }
                          std::fill(out, out + 3 * natom, 0.0);
                          for (std::size_t x = 0; x < 3; ++x)
                            for (std::size_t mu = 0; mu < nb; ++mu) out[3 * fatom[mu] + static_cast<int>(x)] += 4.0 * part[x * nb + mu];
                        }, 1e-8});
      const double quartets = std::pow(static_cast<double>(nb), 4) / 8.0;
      scf_case(c, std::string("coulomb_4c_gradient J+K ") + s.label, static_cast<std::size_t>(3 * natom), quartets, "fquartet",
               {1, 8}, [&](int nt, double* out) {
                 coulomb_4c_gradient(o, 1, D.data(), D.data(), &cj, &ck, natom, out, opt_nt(nt));
               }, alts);
    }
  }

  // build_jk: nonsymmetric_k on vs off for the same symmetric density (overhead of the option)
  {
    const std::vector<double> D = testing::core_density(svp, benz);
    const double quartets = std::pow(static_cast<double>(n), 4) / 8.0;
    scf_case(c, "build_jk nonsymmetric_k benzene/def2-SVP", 2 * n2, quartets, "fquartet", {1, 8},
             [&](int nt, double* out) {
               ExecOptions o = opt_nt(nt);
               o.nonsymmetric_k = true;
               build_jk(svp, 1, D.data(), out, out + n2, o);
             },
             {{"symmetric_k", [&](int nt, double* out) { build_jk(svp, 1, D.data(), out, out + n2, opt_nt(nt)); }, 1e-10}});
    // two non-symmetric densities (response trial pair: lower and upper triangle scaled differently), J + K,
    // against the flag off (K of the symmetric parts only: the cost of the antisymmetric part; no comparison)
    std::vector<double> Dn(2 * n2);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) {
        Dn[a * n + b] = D[a * n + b] * (a > b ? 1.3 : 0.7);
        Dn[n2 + a * n + b] = D[a * n + b] * (a > b ? 0.6 : 1.2);
      }
    scf_case(c, "build_jk nonsymmetric_k nonsymmetric D x2 benzene/def2-SVP", 4 * n2, quartets, "fquartet", {1, 8},
             [&](int nt, double* out) {
               ExecOptions o = opt_nt(nt);
               o.nonsymmetric_k = true;
               build_jk(svp, 2, Dn.data(), out, out + 2 * n2, o);
             },
             {{"symmetric_k", [&](int nt, double* out) { build_jk(svp, 2, Dn.data(), out, out + 2 * n2, opt_nt(nt)); }, -1.0}});
  }

  // StoredJK: build once, contract per Fock build, against build_jk for the same density. Break-even number
  // of Fock builds N = t_build / (t_build_jk - t_contract). Full density and a small difference density (1e-6 D).
  for (const auto& [label, atoms, orb] : {std::tuple{"water/cc-pVTZ", testing::water(), "cc-pvtz"},
                                          std::tuple{"benzene/def2-SVP", benz, "def2-svp"}}) {
    const Basis o = load_basis(atoms, orb);
    const std::size_t nb2 = o.nbf() * o.nbf();
    const std::vector<double> D = testing::core_density(o, atoms);
    std::vector<double> dD = D;
    for (double& x : dD) x *= 1e-6;
    const double quartets = std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
    std::optional<StoredJK> st;
    scf_case(c, std::string("stored_jk build ") + label, 1, quartets, "fquartet", {1, 8},
             [&](int nt, double* out) {
               st.reset();
               st = StoredJK::create(o, opt_nt(nt), std::size_t{1} << 34);
               out[0] = static_cast<double>(st->bytes());
             }, {});
    if (!st) {  // the build case was filtered out: only build if a contract case will run
      if (!c.opt.filter.empty() && (std::string("scf/stored_jk contract")).find(c.opt.filter) == std::string::npos &&
          c.opt.filter.find("stored_jk contract") == std::string::npos)
        continue;
      st = StoredJK::create(o, opt_nt(8), std::size_t{1} << 34);
      if (!st) continue;
    }
    std::printf("[scf  ] stored_jk %s: %zu bytes\n", label, st->bytes());
    for (const std::vector<double>* dens : {&D, static_cast<const std::vector<double>*>(&dD)})
      scf_case(c, std::string("stored_jk contract ") + (dens == &D ? "D " : "dD ") + label, 2 * nb2, quartets, "fquartet",
               {1, 8}, [&](int nt, double* out) { st->contract(1, dens->data(), out, out + nb2, opt_nt(nt)); },
               {{"build_jk", [&](int nt, double* out) { build_jk(o, 1, dens->data(), out, out + nb2, opt_nt(nt)); },
                 1e-10 * std::max(1.0, testing::max_abs(*dens))}});
  }

  // DensityFitter set-up on the Cholesky path: inverse of the factor (inverse_root), LAPACK dtrtri (MKL builds)
  // against the forward substitution that was the only implementation before
  for (int n : {1000, 3000}) {
    const std::size_t un = static_cast<std::size_t>(n);
    std::vector<double> L(un * un);
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (std::size_t i = 0; i < un; ++i) {
      for (std::size_t j = 0; j < i; ++j) L[i * un + j] = L[j * un + i] = u(rng) / static_cast<double>(n);
      L[i * un + i] = 2.0 + u(rng) * 0.5;
    }
    if (la::cholesky(n, L.data(), 0) != 0) continue;
    scf_case(c, "invert_lower n=" + std::to_string(n), un * un, static_cast<double>(n) * n * n / 3.0, "flop", {1, 8},
             [&](int nt, double* out) {
               std::copy(L.begin(), L.end(), out);
               la::invert_lower(n, out, nt);
             },
             {{"forward-substitution", [&](int, double* out) {
                 std::copy(L.begin(), L.end(), out);
                 la::fallback::invert_lower(n, out);
               }, 1e-9}});
  }

  // pnucp vs nuclear on the same basis
  for (const char* orb : {"def2-svp", "def2-tzvp"}) {
    const Basis o = load_basis(benz, orb);
    std::vector<PointCharge> q;
    for (const Atom& a : benz) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
    const std::size_t nb2 = o.nbf() * o.nbf();
    scf_case(c, std::string("pnucp benzene/") + orb, nb2, static_cast<double>(nb2), "elem", {1, 8},
             [&](int nt, double* out) { pnucp(o, q, out, opt_nt(nt)); },
             {{"nuclear", [&](int nt, double* out) { nuclear(o, q, out, opt_nt(nt)); }, -1.0}});
  }
}

// build_jk thread scaling (K3): J + K for one core-Hamiltonian density of molecules of sucrose size (water18:
// compact, 432 functions; eicosane: linear, 490) and of decane (250), at 1 .. 32 threads; the present build_jk,
// after one untimed warm-up run, best / median / max of 5. Efficiency is against the 1-thread time of the same case, which runs at single-core boost
// clock: on the i9-13900 sustained all-core load is power-limited (P-core about 4.8 GHz at 1 thread, 3.8 at 8,
// 2.8 at 24), so it is not an algorithmic efficiency. One case per (system, thread count): --filter "@8t" or
// "water18" selects. Not in --quick.
void suite_scf_jk_scaling(Ctx& c) {
  if (c.opt.quick) return;
  constexpr double kAng = 1.8897261246;  // bohr per angstrom
  std::vector<Atom> w18;  // 18 waters on a 3 x 3 x 2 grid, O-O 3.0 A (compact, 54 atoms, 432 functions)
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 2; ++k)
        for (Atom a : testing::water()) {
          a.position[0] += 3.0 * kAng * i;
          a.position[1] += 3.0 * kAng * j;
          a.position[2] += 3.0 * kAng * k;
          w18.push_back(a);
        }
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"water18", w18},
                                     std::pair<const char*, std::vector<Atom>>{"eicosane", testing::alkane(20)},
                                     std::pair<const char*, std::vector<Atom>>{"decane", testing::decane()}}) {
    const std::string base = std::string("build_jk scaling ") + label + "/def2-SVP";
    bool any = false;
    for (int nt : {1, 2, 4, 8, 16, 24, 32})
      any = any || c.opt.filter.empty() || ("scf/" + base + " @" + std::to_string(nt) + "t").find(c.opt.filter) != std::string::npos;
    if (!any) continue;
    const Basis o = load_basis(atoms, "def2-svp");
    const std::size_t nb2 = o.nbf() * o.nbf();
    const std::vector<double> D = testing::core_density(o, atoms);
    std::printf("[scf  ] %s: %zu functions, %zu shells\n", base.c_str(), o.nbf(), o.nshell());
    std::vector<double> a(2 * nb2);
    double t1 = 0.0;
    for (int nt : {1, 2, 4, 8, 16, 24, 32}) {
      const std::string name = base + " @" + std::to_string(nt) + "t";
      if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
      ExecOptions eo;
      eo.nthreads = nt;
      std::vector<double> tn;
      // r = 0 is an untimed warm-up: the first seconds of all-core load run at a higher clock than the
      // sustained (power-limited) state that an SCF sees.
      for (int r = 0; r <= 5; ++r) {
        const double t0 = now_s();
        build_jk(o, 1, D.data(), a.data(), a.data() + nb2, eo);
        if (r > 0) tn.push_back(now_s() - t0);
      }
      const double nmin = *std::min_element(tn.begin(), tn.end()), nmax = *std::max_element(tn.begin(), tn.end());
      if (nt == 1) t1 = nmin;
      std::printf("[scf  ] %-44s %7.3f s [med %7.3f max %7.3f]", name.c_str(), nmin, detail::median(tn), nmax);
      if (t1 > 0.0) std::printf(" x%5.2f eff %3.0f%%", t1 / nmin, 100.0 * t1 / nmin / nt);
      std::printf("  N=5\n");
      std::fflush(stdout);
      Result res;
      res.suite = "scf";
      res.name = name;
      res.n_tuples = res.n_timed = 1;
      res.n_integrals = std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
      res.gt_min = nmin;
      res.gt_med = detail::median(tn);
      c.results.push_back(std::move(res));
    }
  }
}

#include "scf_cases_ao.hpp"
#include "scf_cases_btensor.hpp"
#include "scf_cases_ecp.hpp"
#include "scf_cases_pnucp.hpp"
#include "scf_cases_pointpot.hpp"
#include "scf_cases_jengine.hpp"
#include "scf_cases_moeri.hpp"
#include "scf_cases_storedjk.hpp"
#include "scf_cases_night.hpp"
#include "scf_cases_rigrad.hpp"
#include "scf_cases_hess3c.hpp"
#include "scf_cases_hess4c.hpp"

void suite_scf(Ctx& c) {
  std::printf("[scf  ] part 1: ao_values, single thread (pinned if --pin), new vs scalar reference in this binary\n");
  suite_scf_ao(c);
  release_pin();
  std::printf("[scf  ] part 2: threaded drivers, thread pinning released\n");
  suite_scf_threaded(c);
  suite_scf_jk_scaling(c);
  scf_cases_pnucp(c);
  scf_cases_ao(c);
  scf_cases_btensor(c);
  scf_cases_ecp(c);
  scf_cases_storedjk(c);
  scf_cases_moeri(c);
  scf_cases_pointpot(c);
  scf_cases_jengine(c);
  scf_cases_engine2c(c);
  scf_cases_night(c);
  scf_cases_rigrad(c);
  scf_cases_hess3c(c);
  scf_cases_hess4c(c);
}
