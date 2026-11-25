// gtoint_bench: gtoint shell-block kernels vs libcint (with optimizer), same tuples, spherical.
//   gtoint_bench --suite <1e|2c|3c|4c|micro|batch|all[,..]> --json <file> [--pin <cpu>] [--quick]
//                [--filter <substring>] [--min-time <s>] [--sample-limit <s>]
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// libcint_adapter.hpp must come BEFORE cint.h (function-like macros atm/bas clash with its members)
#include "libcint_adapter.hpp"
#include "ref/libcint_api.hpp"

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "gtoint/basis_io.hpp"
#include "harness.hpp"
#include "integrals/kernels.hpp"
#include "math/boys.hpp"
#include "math/boys_simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <intrin.h>
#endif

#ifndef GTOINT_BENCH_ARCH
#define GTOINT_BENCH_ARCH "unknown"
#endif
#ifndef GTOINT_BENCH_BUILD_TYPE
#define GTOINT_BENCH_BUILD_TYPE "unknown"
#endif

using namespace gtoint;
using namespace gtoint::bench;
namespace fs = std::filesystem;
constexpr Angular kSph = Angular::Spherical;

namespace {

// ---------------------------------------------------------------------------------------------
// setup helpers
// ---------------------------------------------------------------------------------------------
struct Sys {  // all shells of the bases in libcint order (global index == libcint shell index)
  std::vector<ShellView> v;
  std::vector<std::uint64_t> tid;
};

std::uint64_t type_id(const ShellView& s) {
  static std::map<std::array<int, 3>, std::uint64_t> ids;
  const std::array<int, 3> k{s.l, s.nprim, s.ncontr};
  auto it = ids.find(k);
  if (it == ids.end()) it = ids.emplace(k, ids.size() + 1).first;
  return it->second;
}

Sys make_sys(std::initializer_list<const Basis*> bases) {
  Sys s;
  for (const Basis* b : bases)
    for (std::size_t i = 0; i < b->nshell(); ++i) {
      s.v.push_back(b->shell(i));
      s.tid.push_back(type_id(s.v.back()));
    }
  return s;
}

Tup mk(const Sys& s, int arity, int a, int b = 0, int c = 0, int d = 0) {
  Tup t{};
  const int idx[4] = {a, b, c, d};
  t.n = 1;
  for (int k = 0; k < arity; ++k) {
    t.s[k] = idx[k];
    t.n *= s.v[static_cast<std::size_t>(idx[k])].nfunc;
    t.key |= s.tid[static_cast<std::size_t>(idx[k])] << (16 * k);
  }
  return t;
}

Basis load_basis(const std::vector<Atom>& atoms, const std::string& name) {
  const fs::path f = fs::path(GTOINT_SOURCE_DIR) / "data" / "basis" / (name + ".gbs");
  return make_basis(atoms, load_gaussian94(f), kSph);
}

/// libcint arrays (copies, so nuclei can be appended) + optimizer.
struct LcCtx {
  std::vector<int> atm_, bas_;
  std::vector<double> env_;
  CINTOpt* opt = nullptr;
  explicit LcCtx(const ref::CintEnv& e) : atm_((e.atm)()), bas_((e.bas)()), env_(e.env()) {}
  ~LcCtx() {
    if (opt) CINTdel_optimizer(&opt);
  }
  LcCtx(const LcCtx&) = delete;
  LcCtx& operator=(const LcCtx&) = delete;
  int natm() const { return static_cast<int>(atm_.size() / ATM_SLOTS); }
  int nbas() const { return static_cast<int>(bas_.size() / BAS_SLOTS); }
  void make_opt(CINTOptimizerFunction* f) { f(&opt, atm_.data(), natm(), bas_.data(), nbas(), env_.data()); }
  void add_nuclei(const std::vector<Atom>& atoms) {
    for (const Atom& a : atoms) {
      const std::size_t i = atm_.size();
      atm_.resize(i + ATM_SLOTS, 0);
      atm_[i + CHARGE_OF] = a.Z;
      atm_[i + PTR_COORD] = static_cast<int>(env_.size());
      for (double x : a.position) env_.push_back(x);
    }
  }
  long call(CINTIntegralFunction* f, const Tup& t, double* out, double* cache) {
    int shls[4] = {t.s[0], t.s[1], t.s[2], t.s[3]};
    return static_cast<long>(f(out, nullptr, shls, atm_.data(), natm(), bas_.data(), nbas(), env_.data(), opt, cache));
  }
};

struct Ctx {
  Options opt;
  std::vector<Result> results;
  std::vector<std::string> failures;

  template <class G, class L>
  void run(const std::string& suite, const std::string& name, const std::vector<Tup>& tuples, G&& gt, L&& lc,
           bool per_tuple = false, double tol = 0) {
    if (!opt.filter.empty() && (suite + "/" + name).find(opt.filter) == std::string::npos) return;
    Result r;
    const double t0 = now_s();
    Options o = opt;
    if (tol > 0) o.tol = tol;
    if (!run_case(o, suite, name, tuples, gt, lc, r, per_tuple)) {
      failures.push_back(suite + "/" + name);
      return;
    }
    std::printf("[%-5s] %-44s gt %10.4f ms  lc %10.4f ms  ratio %7.2f%s  (%.1f s)\n", suite.c_str(), name.c_str(),
                r.gt_min * 1e3, r.lc_min * 1e3, r.ratio, r.sampled ? "  sampled" : "", now_s() - t0);
    std::fflush(stdout);
    results.push_back(std::move(r));
  }
};

std::vector<Tup> pair_tuples(const Sys& s, int a0, int a1, int b0, int b1, bool lower_only) {
  std::vector<Tup> t;
  for (int a = a0; a < a1; ++a)
    for (int b = b0; b < b1; ++b) {
      if (lower_only && b > a) continue;
      t.push_back(mk(s, 2, a, b));
    }
  return t;
}

// ---------------------------------------------------------------------------------------------
// suites
// ---------------------------------------------------------------------------------------------
void suite_1e(Ctx& c) {
  const auto atoms = testing::benzene();
  const Basis orb = load_basis(atoms, "def2-tzvp");
  const ref::CintEnv env({&orb});
  const Sys sys = make_sys({&orb});
  const int n = static_cast<int>(orb.nshell());
  const auto tuples = pair_tuples(sys, 0, n, 0, n, false);
  kernel::Workspace ws;
  const std::string nm = "benzene/def2-TZVP ";

  {
    LcCtx lc(env);
    lc.make_opt(int1e_ovlp_optimizer);
    c.run("1e", nm + "overlap", tuples,
          [&](const Tup& t, double* o) {
            kernel::overlap(sys.v[static_cast<std::size_t>(t.s[0])], sys.v[static_cast<std::size_t>(t.s[1])], kSph, ws, o);
          },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int1e_ovlp_sph, t, o, ca); });
  }
  {
    LcCtx lc(env);
    lc.make_opt(int1e_kin_optimizer);
    c.run("1e", nm + "kinetic", tuples,
          [&](const Tup& t, double* o) {
            kernel::kinetic(sys.v[static_cast<std::size_t>(t.s[0])], sys.v[static_cast<std::size_t>(t.s[1])], kSph, ws, o);
          },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int1e_kin_sph, t, o, ca); });
  }
  {
    std::vector<PointCharge> q;
    for (const Atom& a : atoms) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
    LcCtx lc(env);
    lc.add_nuclei(atoms);
    lc.make_opt(int1e_nuc_optimizer);
    c.run("1e", nm + "nuclear", tuples,
          [&](const Tup& t, double* o) {
            kernel::nuclear(sys.v[static_cast<std::size_t>(t.s[0])], sys.v[static_cast<std::size_t>(t.s[1])], q, kSph, ws, o);
          },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int1e_nuc_sph, t, o, ca); });
  }
  // multipoles about a common origin: dipole (int1e_r, 3 components) and second moment (int1e_rr: 9
  // components xx xy xz yx yy yz zx zy zz, of which the 6 unique ones xx xy xz yy yz zz are kept, as
  // gtoint returns them; the compaction copy is part of the libcint side's time)
  const std::array<double, 3> org = {0.27, -0.61, 0.95};
  for (int order : {1, 2}) {
    const int nc = kernel::multipole_ncomp(order);
    std::vector<Tup> mt = tuples;
    for (Tup& t : mt) t.n *= nc;
    LcCtx lc(env);
    for (int d = 0; d < 3; ++d) lc.env_[PTR_COMMON_ORIG + d] = org[static_cast<std::size_t>(d)];
    lc.make_opt(order == 1 ? int1e_r_optimizer : int1e_rr_optimizer);
    std::vector<double> buf9;
    c.run("1e", nm + (order == 1 ? "dipole" : "second moment"), mt,
          [&](const Tup& t, double* o) {
            kernel::multipole(sys.v[static_cast<std::size_t>(t.s[0])], sys.v[static_cast<std::size_t>(t.s[1])],
                              org.data(), order, kSph, ws, o);
          },
          [&](const Tup& t, double* o, double* ca) {
            if (order == 1 || o == nullptr) return lc.call(order == 1 ? int1e_r_sph : int1e_rr_sph, t, o, ca);
            const std::size_t n1 = static_cast<std::size_t>(t.n / 6);
            if (buf9.size() < 9 * n1) buf9.resize(9 * n1);
            const long r = lc.call(int1e_rr_sph, t, buf9.data(), ca);
            constexpr int keep[6] = {0, 1, 2, 4, 5, 8};
            for (int k = 0; k < 6; ++k) std::memcpy(o + k * n1, buf9.data() + keep[k] * n1, n1 * sizeof(double));
            return r;
          });
  }
}

void suite_2c(Ctx& c) {
  struct Cs {
    std::vector<Atom> atoms;
    const char* mol;
    const char* aux;
  };
  const Cs cases[] = {{testing::benzene(), "benzene", "def2-universal-jkfit"},
                      {testing::water(), "water", "cc-pv6z-rifit"}};
  for (const Cs& cs : cases) {
    const Basis aux = load_basis(cs.atoms, cs.aux);
    const ref::CintEnv env({&aux});
    const Sys sys = make_sys({&aux});
    const int n = static_cast<int>(aux.nshell());
    const auto tuples = pair_tuples(sys, 0, n, 0, n, false);
    kernel::Workspace ws, ws_shell;
    // per-shell one-centre data, built once (the analogue of libcint's optimizer; drivers do the same)
    std::vector<kernel::ShellPairData> one;
    for (const ShellView& s : sys.v) one.push_back(kernel::make_one_centre_data(s, kSph, ws_shell));
    LcCtx lc(env);
    lc.make_opt(int2c2e_optimizer);
    c.run("2c", std::string(cs.mol) + "/" + cs.aux + " (P|Q)", tuples,
          [&](const Tup& t, double* o) {
            kernel::coulomb_2c(one[static_cast<std::size_t>(t.s[0])], one[static_cast<std::size_t>(t.s[1])], 0.0, ws, o);
          },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int2c2e_sph, t, o, ca); });
  }
}

void suite_3c(Ctx& c) {
  struct Cs {
    std::vector<Atom> atoms;
    const char* mol;
    const char* orb;
    bool lower;
    bool is3c1e;
  };
  const Cs cases[] = {{testing::water(), "water", "def2-svp", false, false},
                      {testing::benzene(), "benzene", "def2-svp", false, false},
                      {testing::benzene(), "benzene", "def2-tzvp", true, false},
                      {testing::benzene(), "benzene", "def2-svp", false, true}};
  for (const Cs& cs : cases) {
    const Basis orb = load_basis(cs.atoms, cs.orb);
    const Basis aux = load_basis(cs.atoms, "def2-universal-jkfit");
    const ref::CintEnv env({&orb, &aux});
    const Sys sys = make_sys({&orb, &aux});
    const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
    std::vector<Tup> tuples;
    for (int a = 0; a < no; ++a)
      for (int b = 0; b < no; ++b) {
        if (cs.lower && b > a) continue;
        for (int p = 0; p < na; ++p) tuples.push_back(mk(sys, 3, a, b, no + p));
      }
    kernel::Workspace ws;
    LcCtx lc(env);
    lc.make_opt(cs.is3c1e ? int3c1e_optimizer : int3c2e_optimizer);
    CINTIntegralFunction* f = cs.is3c1e ? int3c1e_sph : int3c2e_sph;
    const std::string nm = std::string(cs.mol) + "/" + cs.orb + "+jkfit " + (cs.is3c1e ? "<abP>" : "(ab|P)") + (cs.lower ? " a>=b" : "");
    auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
    if (cs.is3c1e) {
      // overlap pair data of (a,b) built inside the timed loop whenever the pair changes and reused for
      // all auxiliary shells of that pair, as the drivers do
      kernel::Workspace ws_pair;
      int cur_a = -1, cur_b = -1;
      kernel::OverlapPairData pd;
      c.run("3c", nm, tuples,
            [&](const Tup& t, double* o) {
              if (t.s[0] != cur_a || t.s[1] != cur_b) {
                ws_pair.release(kernel::Workspace::Mark{});
                pd = kernel::make_overlap_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pair);
                cur_a = t.s[0];
                cur_b = t.s[1];
              }
              kernel::overlap_3c(pd, V(t.s[2]), ws, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(f, t, o, ca); });
    } else {
      // auxiliary one-centre data built once (like libcint's optimizer); the (a,b) pair data is built
      // inside the timed loop whenever the pair changes (tuples are ordered pair-major) and reused
      // for all auxiliary shells of that pair, as the drivers do.
      kernel::Workspace ws_aux, ws_pair;
      std::vector<kernel::ShellPairData> aux1;
      for (int p = 0; p < na; ++p) aux1.push_back(kernel::make_one_centre_data(V(no + p), kSph, ws_aux));
      int cur_a = -1, cur_b = -1;
      kernel::ShellPairData pd;
      c.run("3c", nm, tuples,
            [&](const Tup& t, double* o) {
              if (t.s[0] != cur_a || t.s[1] != cur_b) {
                ws_pair.release(kernel::Workspace::Mark{});
                pd = kernel::make_shell_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pair);
                cur_a = t.s[0];
                cur_b = t.s[1];
              }
              kernel::coulomb_3c(pd, aux1[static_cast<std::size_t>(t.s[2] - no)], 0.0, ws, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(f, t, o, ca); });
    }
  }
}

void suite_4c(Ctx& c) {
  struct Cs {
    std::vector<Atom> atoms;
    const char* mol;
    const char* orb;
    const char* label;
  };
  const Cs cases[] = {{testing::water(), "water", "def2-svp", "def2-SVP"},
                      {testing::water(), "water", "cc-pvtz", "cc-pVTZ"},
                      {testing::benzene(), "benzene", "def2-svp", "def2-SVP"}};
  for (const Cs& cs : cases) {
    const Basis orb = load_basis(cs.atoms, cs.orb);
    const ref::CintEnv env({&orb});
    const Sys sys = make_sys({&orb});
    const int n = static_cast<int>(orb.nshell());
    std::vector<Tup> tuples;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        const int ij = i * (i + 1) / 2 + j;
        for (int k = 0; k <= i; ++k)
          for (int l = 0; l <= k; ++l) {
            if (k * (k + 1) / 2 + l > ij) continue;
            tuples.push_back(mk(sys, 4, i, j, k, l));
          }
      }
    kernel::Workspace ws;
    LcCtx lc(env);
    lc.make_opt(int2e_optimizer);
    auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
    // shell-pair data of every (i >= j) pair built once (the analogue of libcint's optimizer; the
    // coulomb_4c driver does the same) and reused for all quartets
    kernel::Workspace ws_pairs;
    std::vector<kernel::ShellPairData> pd;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) pd.push_back(kernel::make_shell_pair_data(V(i), V(j), kSph, ws_pairs));
    auto P = [&](int i, int j) -> const kernel::ShellPairData& {
      return pd[static_cast<std::size_t>(i * (i + 1) / 2 + j)];
    };
    c.run("4c", std::string(cs.mol) + "/" + cs.label + " (ab|cd)", tuples,
          [&](const Tup& t, double* o) { kernel::coulomb_4c(P(t.s[0], t.s[1]), P(t.s[2], t.s[3]), 0.0, ws, o); },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_sph, t, o, ca); });
  }
}

void suite_micro(Ctx& c) {
  // independent random shell sets per class (cycled inside one timed pass); fewer for the very slow classes
  auto sets_for = [](int l) { return l >= 6 ? 3 : 16; };
  const char L[] = "spdfghi";
  std::mt19937_64 rng(20240607);
  struct Cls4 { int l; };
  const int l4[] = {0, 1, 2, 3, 4, 6};
  const int l3[][3] = {{0, 0, 0}, {1, 1, 2}, {2, 2, 3}, {3, 3, 4}, {4, 4, 6}};
  for (int K : {1, 3}) {
    for (int l : l4) {
      const int kSets = sets_for(l);
      std::vector<std::unique_ptr<Basis>> bs;
      for (int slot = 0; slot < 4; ++slot) {
        std::vector<testing::ShellSpec> sp(kSets, testing::ShellSpec{l, K, 1});
        bs.push_back(std::make_unique<Basis>(testing::random_basis(rng, sp, kSph)));
      }
      const ref::CintEnv env({bs[0].get(), bs[1].get(), bs[2].get(), bs[3].get()});
      const Sys sys = make_sys({bs[0].get(), bs[1].get(), bs[2].get(), bs[3].get()});
      std::vector<Tup> tuples;
      for (int t = 0; t < kSets; ++t) tuples.push_back(mk(sys, 4, t, kSets + t, 2 * kSets + t, 3 * kSets + t));
      kernel::Workspace ws;
      LcCtx lc(env);
      lc.make_opt(int2e_optimizer);
      auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
      std::string nm = std::string("(") + L[l] + L[l] + "|" + L[l] + L[l] + ") K=" + std::to_string(K);
      // pair data of the bra and ket pair of every tuple built once outside the timed loop (libcint's
      // optimizer likewise precomputes its pair data for all shell pairs)
      kernel::Workspace ws_pairs;
      std::vector<kernel::ShellPairData> pd;
      for (const Tup& t : tuples) {
        pd.push_back(kernel::make_shell_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pairs));
        pd.push_back(kernel::make_shell_pair_data(V(t.s[2]), V(t.s[3]), kSph, ws_pairs));
      }
      c.run("micro", nm, tuples,
            [&](const Tup& t, double* o) {
              const std::size_t i = 2 * static_cast<std::size_t>(t.s[0]);  // tuple index t.s[0] = set index
              kernel::coulomb_4c(pd[i], pd[i + 1], 0.0, ws, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_sph, t, o, ca); }, true, l >= 6 ? 1e-5 : 1e-8);
    }
    for (const auto& ls : l3) {
      const int kSets = sets_for(ls[2]);
      std::vector<std::unique_ptr<Basis>> bs;
      for (int slot = 0; slot < 3; ++slot) {
        std::vector<testing::ShellSpec> sp(kSets, testing::ShellSpec{ls[slot], K, 1});
        bs.push_back(std::make_unique<Basis>(testing::random_basis(rng, sp, kSph)));
      }
      const ref::CintEnv env({bs[0].get(), bs[1].get(), bs[2].get()});
      const Sys sys = make_sys({bs[0].get(), bs[1].get(), bs[2].get()});
      std::vector<Tup> tuples;
      for (int t = 0; t < kSets; ++t) tuples.push_back(mk(sys, 3, t, kSets + t, 2 * kSets + t));
      kernel::Workspace ws;
      LcCtx lc(env);
      lc.make_opt(int3c2e_optimizer);
      auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
      std::string nm = std::string("(") + L[ls[0]] + L[ls[1]] + "|" + L[ls[2]] + ") K=" + std::to_string(K);
      c.run("micro", nm, tuples,
            [&](const Tup& t, double* o) { kernel::coulomb_3c(V(t.s[0]), V(t.s[1]), V(t.s[2]), 0.0, kSph, ws, o); },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int3c2e_sph, t, o, ca); }, true, ls[2] >= 6 ? 1e-5 : 1e-8);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// suite "batch": SIMD batch building blocks (Boys, Hermite R) and the batched nuclear attraction.
// "gt" = new batched/SIMD code, "lc" = libcint where it has an equivalent, otherwise the scalar
// gtoint routine it replaces (ratio < 1: the batched code is faster).
// ---------------------------------------------------------------------------------------------

/// The scalar nuclear-attraction kernel as it was before batching (one hermite_r per charge).
void nuclear_scalar_prev(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, kernel::Workspace& ws,
                         double* out) {
  auto z = [](int n) { return static_cast<std::size_t>(n); };
  kernel::Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb;
  const std::size_t contr_size = z(kernel::cart_block_dim(a)) * z(kernel::cart_block_dim(b));
  double* contr = ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));
  const int nh = md::nherm(L);
  double* prim = ws.alloc(z(ncart(la)) * z(ncart(lb)));
  const std::size_t esz = md::e_size(la, lb);
  double* E = ws.alloc(3 * esz);
  double* R = ws.alloc(z(nh));
  double* Rsum = ws.alloc(z(nh));
  double* scratch = ws.alloc(z(nh));
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib], p = ea + eb;
      md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, E);
      if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;
      double P[3];
      for (int d = 0; d < 3; ++d) P[d] = (ea * a.center[d] + eb * b.center[d]) / p;
      std::memset(Rsum, 0, z(nh) * sizeof(double));
      for (const PointCharge& c : q) {
        if (c.charge == 0.0) continue;
        const double PC[3] = {P[0] - c.position[0], P[1] - c.position[1], P[2] - c.position[2]};
        md::hermite_r(L, p, PC, 0.0, R, scratch);
        for (int h = 0; h < nh; ++h) Rsum[h] += -c.charge * R[h];
      }
      md::hermite_contract_e3_r(la, lb, E, Rsum, prim);
      const kernel::ContractionIndex idx[2] = {kernel::contraction_index(a, ia), kernel::contraction_index(b, ib)};
      kernel::accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
    }
  const ShellView* sh[2] = {&a, &b};
  kernel::finish_block(1, sh, kSph, contr, out, ws);
}

void suite_batch(Ctx& c) {
  std::mt19937_64 rng(8080);
  const std::string sw = " [W=" + std::to_string(math::boys_simd_width()) + "]";
  // ---- Boys: blocks of 256 T in [0, 50] (as tests/unit/test_boys.cpp), SoA output [m][256] ----
  {
    constexpr int kBlk = 256, kNblk = 64;
    std::uniform_real_distribution<double> u(0.0, 50.0);
    std::vector<double> T(static_cast<std::size_t>(kBlk) * kNblk);
    for (double& t : T) t = u(rng);
    for (int mmax : {0, 4, 8, 16, 24}) {
      std::vector<Tup> tuples;
      for (int k = 0; k < kNblk; ++k) tuples.push_back(Tup{{k, 0, 0, 0}, (mmax + 1) * kBlk, 1});
      auto Tb = [&](const Tup& t) { return T.data() + static_cast<std::size_t>(t.s[0]) * kBlk; };
      c.run("batch", "Boys mmax=" + std::to_string(mmax) + " x256 SIMD vs scalar" + sw, tuples,
            [&](const Tup& t, double* o) { math::boys_batch_simd(mmax, Tb(t), kBlk, o); },
            [&](const Tup& t, double* o, double*) -> long {
              if (!o) return 0;
              math::boys_batch(mmax, Tb(t), kBlk, o);
              return 1;
            });
    }
  }
  // ---- Hermite R: blocks of 64 (alpha, PC) pairs, R[h][64] -------------------------------------
  {
    constexpr int kBlk = 64, kNblk = 16;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const std::size_t np = static_cast<std::size_t>(kBlk) * kNblk;
    std::vector<double> al(np), x(np), y(np), zz(np);
    for (std::size_t i = 0; i < np; ++i) {
      al[i] = std::pow(10.0, -1.0 + 3.0 * u(rng));
      x[i] = 4.0 * u(rng) - 2.0;
      y[i] = 4.0 * u(rng) - 2.0;
      zz[i] = 4.0 * u(rng) - 2.0;
    }
    for (int L : {0, 4, 8, 12, 20}) {
      const int nh = md::nherm(L);
      std::vector<Tup> tuples;
      for (int k = 0; k < kNblk; ++k) tuples.push_back(Tup{{k, 0, 0, 0}, nh * kBlk, 1});
      std::vector<double> scratch(md::hermite_r_batch_scratch_size(L)), R(static_cast<std::size_t>(nh)), sc(R.size());
      c.run("batch", "Hermite R L=" + std::to_string(L) + " x64 batch vs scalar loop" + sw, tuples,
            [&](const Tup& t, double* o) {
              const std::size_t i0 = static_cast<std::size_t>(t.s[0]) * kBlk;
              md::hermite_r_batch(L, kBlk, al.data() + i0, x.data() + i0, y.data() + i0, zz.data() + i0, 0.0, o, kBlk,
                                  scratch.data());
            },
            [&](const Tup& t, double* o, double*) -> long {
              if (!o) return 0;
              const std::size_t i0 = static_cast<std::size_t>(t.s[0]) * kBlk;
              for (int i = 0; i < kBlk; ++i) {
                const std::size_t k = i0 + static_cast<std::size_t>(i);
                const double PC[3] = {x[k], y[k], zz[k]};
                md::hermite_r(L, al[k], PC, 0.0, R.data(), sc.data());
                for (int h = 0; h < nh; ++h) o[h * kBlk + i] = R[static_cast<std::size_t>(h)];
              }
              return 1;
            });
    }
  }
  // ---- nuclear attraction, benzene / def2-TZVP --------------------------------------------------
  const auto atoms = testing::benzene();
  const Basis orb = load_basis(atoms, "def2-tzvp");
  const ref::CintEnv env({&orb});
  const Sys sys = make_sys({&orb});
  const int n = static_cast<int>(orb.nshell());
  const auto tuples = pair_tuples(sys, 0, n, 0, n, false);
  kernel::Workspace ws, ws2;
  auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
  std::vector<PointCharge> nuc;
  for (const Atom& a : atoms) nuc.push_back(PointCharge{static_cast<double>(a.Z), a.position});
  {
    LcCtx lc(env);
    lc.add_nuclei(atoms);
    lc.make_opt(int1e_nuc_optimizer);
    c.run("batch", "benzene/def2-TZVP nuclear 12 nuclei vs libcint", tuples,
          [&](const Tup& t, double* o) { kernel::nuclear(V(t.s[0]), V(t.s[1]), nuc, kSph, ws, o); },
          [&](const Tup& t, double* o, double* ca) { return lc.call(int1e_nuc_sph, t, o, ca); });
  }
  c.run("batch", "benzene/def2-TZVP nuclear 12 nuclei vs previous scalar", tuples,
        [&](const Tup& t, double* o) { kernel::nuclear(V(t.s[0]), V(t.s[1]), nuc, kSph, ws, o); },
        [&](const Tup& t, double* o, double*) -> long {
          if (!o) return 0;
          nuclear_scalar_prev(V(t.s[0]), V(t.s[1]), nuc, ws2, o);
          return 1;
        });
  {
    // 2000 random point charges (QM/MM-like): box of +-20 bohr around the molecule, none closer
    // than 3 bohr to a nucleus, charges in [-1, 1]. Lower triangle of shell pairs.
    std::uniform_real_distribution<double> ub(-20.0, 20.0), uq(-1.0, 1.0);
    std::vector<PointCharge> mm;
    while (mm.size() < 2000) {
      const std::array<double, 3> r{ub(rng), ub(rng), ub(rng)};
      bool ok = true;
      for (const Atom& a : atoms) {
        const double d2 = (r[0] - a.position[0]) * (r[0] - a.position[0]) + (r[1] - a.position[1]) * (r[1] - a.position[1]) +
                          (r[2] - a.position[2]) * (r[2] - a.position[2]);
        if (d2 < 9.0) ok = false;
      }
      if (ok) mm.push_back(PointCharge{uq(rng), r});
    }
    const auto lower = pair_tuples(sys, 0, n, 0, n, true);
    c.run("batch", "benzene/def2-TZVP 2000 point charges vs previous scalar (a>=b)", lower,
          [&](const Tup& t, double* o) { kernel::nuclear(V(t.s[0]), V(t.s[1]), mm, kSph, ws, o); },
          [&](const Tup& t, double* o, double*) -> long {
            if (!o) return 0;
            nuclear_scalar_prev(V(t.s[0]), V(t.s[1]), mm, ws2, o);
            return 1;
          });
  }
}

// ---------------------------------------------------------------------------------------------
// platform / output
// ---------------------------------------------------------------------------------------------
std::string cpu_brand() {
#ifdef _WIN32
  int r[4];
  char b[49] = {0};
  __cpuid(r, static_cast<int>(0x80000000));
  if (static_cast<unsigned>(r[0]) < 0x80000004u) return "unknown";
  for (int i = 0; i < 3; ++i) {
    __cpuid(r, static_cast<int>(0x80000002 + i));
    std::memcpy(b + 16 * i, r, 16);
  }
  std::string s(b);
  while (!s.empty() && s.front() == ' ') s.erase(s.begin());
  return s;
#else
  return "unknown";
#endif
}

std::string compiler_string() {
  std::ostringstream o;
#if defined(__clang__)
  o << "clang " << __clang_version__;
#elif defined(_MSC_VER)
  o << "msvc " << _MSC_VER;
#elif defined(__GNUC__)
  o << "gcc " << __VERSION__;
#endif
#if defined(_MSC_VER)
  o << " (clang-cl, _MSC_VER=" << _MSC_VER << ")";
#endif
  return o.str();
}

std::string jesc(const std::string& s) {
  std::string o;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') o += '\\';
    if (static_cast<unsigned char>(ch) >= 0x20) o += ch;
  }
  return o;
}

bool write_json(const std::string& path, const Ctx& c, int pin, bool pin_ok, const std::string& suites) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  char date[64];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
  std::fprintf(f, "{\n  \"metadata\": {\n");
  std::fprintf(f, "    \"date\": \"%s\",\n    \"compiler\": \"%s\",\n", date, jesc(compiler_string()).c_str());
  std::fprintf(f, "    \"arch_option\": \"%s\",\n    \"build_type\": \"%s\",\n", GTOINT_BENCH_ARCH, GTOINT_BENCH_BUILD_TYPE);
  std::fprintf(f, "    \"cpu\": \"%s\",\n    \"cpu_pin\": %d,\n    \"cpu_pin_ok\": %s,\n", jesc(cpu_brand()).c_str(), pin,
               pin_ok ? "true" : "false");
  std::fprintf(f, "    \"quick\": %s,\n    \"suites\": \"%s\",\n", c.opt.quick ? "true" : "false", jesc(suites).c_str());
  std::fprintf(f, "    \"libcint\": \"with optimizer, preallocated cache, *_sph\",\n");
  std::fprintf(f, "    \"timing\": \"min and median of repeated passes (>= %d reps and >= %.2f s per side)\",\n",
               c.opt.quick ? 3 : c.opt.min_reps, c.opt.quick ? 0.1 : c.opt.min_time);
  std::fprintf(f, "    \"failed_cases\": [");
  for (std::size_t i = 0; i < c.failures.size(); ++i) std::fprintf(f, "%s\"%s\"", i ? ", " : "", jesc(c.failures[i]).c_str());
  std::fprintf(f, "]\n  },\n  \"cases\": [\n");
  for (std::size_t i = 0; i < c.results.size(); ++i) {
    const Result& r = c.results[i];
    std::fprintf(f,
                 "    {\"suite\": \"%s\", \"name\": \"%s\", \"n_tuples\": %zu, \"n_integrals\": %.0f, "
                 "\"gtoint_s_min\": %.9e, \"gtoint_s_median\": %.9e, \"libcint_s_min\": %.9e, "
                 "\"libcint_s_median\": %.9e, \"ratio\": %.6f, \"sampled\": %s, \"n_timed_tuples\": %zu, "
                 "\"sample_fraction\": %.6g, \"per_tuple\": %s}%s\n",
                 jesc(r.suite).c_str(), jesc(r.name).c_str(), r.n_tuples, r.n_integrals, r.gt_min, r.gt_med, r.lc_min,
                 r.lc_med, r.ratio, r.sampled ? "true" : "false", r.n_timed, r.sample_fraction,
                 r.per_tuple ? "true" : "false", i + 1 < c.results.size() ? "," : "");
  }
  std::fprintf(f, "  ]\n}\n");
  std::fclose(f);
  return true;
}

/// libcint prints "lrys_wheeler singular value" warnings (high-L Rys roots) to stderr: mute fd 2 while
/// the suites run; our own diagnostics go to stdout.
struct StderrMute {
#ifdef _WIN32
  int saved = -1;
  StderrMute() {
    std::fflush(stderr);
    saved = _dup(2);
    const int nul = _open("NUL", _O_WRONLY);
    if (nul >= 0) {
      _dup2(nul, 2);
      _close(nul);
    }
  }
  ~StderrMute() {
    if (saved >= 0) {
      std::fflush(stderr);
      _dup2(saved, 2);
      _close(saved);
    }
  }
#endif
};

}  // namespace

int main(int argc, char** argv) {
  Ctx c;
  std::string suites = "all", json;
  int pin = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value after %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--suite") suites = next();
    else if (a == "--json") json = next();
    else if (a == "--pin") pin = std::atoi(next().c_str());
    else if (a == "--quick") c.opt.quick = true;
    else if (a == "--filter") c.opt.filter = next();
    else if (a == "--min-time") c.opt.min_time = std::atof(next().c_str());
    else if (a == "--sample-limit") c.opt.sample_limit = std::atof(next().c_str());
    else {
      std::fprintf(stderr,
                   "usage: gtoint_bench --suite <1e|2c|3c|4c|micro|batch|all[,..]> --json <file> [--pin <cpu>] [--quick] "
                   "[--filter s] [--min-time s] [--sample-limit s]\n");
      return 2;
    }
  }
  bool pin_ok = false;
#ifdef _WIN32
  if (pin >= 0) {
    pin_ok = SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << pin) != 0;
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (!pin_ok) std::fprintf(stderr, "warning: could not pin to CPU %d\n", pin);
  }
#endif
  auto want = [&](const char* s) {
    return suites == "all" || ("," + suites + ",").find(std::string(",") + s + ",") != std::string::npos;
  };
  std::printf("gtoint_bench: %s | %s | pin=%d%s | %s\n", compiler_string().c_str(), cpu_brand().c_str(), pin,
              pin_ok ? " (ok)" : "", c.opt.quick ? "quick" : "full");
  const double t0 = now_s();
  try {
    StderrMute mute;
    if (want("1e")) suite_1e(c);
    if (want("2c")) suite_2c(c);
    if (want("3c")) suite_3c(c);
    if (want("4c")) suite_4c(c);
    if (want("micro")) suite_micro(c);
    if (want("batch")) suite_batch(c);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 3;
  }
  if (!json.empty()) {
    fs::path p(json);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    if (!write_json(json, c, pin, pin_ok, suites)) {
      std::fprintf(stderr, "cannot write %s\n", json.c_str());
      return 4;
    }
  }
  std::printf("total %.1f s, %zu cases, %zu failed\n", now_s() - t0, c.results.size(), c.failures.size());
  for (const auto& f : c.failures) std::printf("FAILED: %s\n", f.c_str());
  return c.failures.empty() ? 0 : 1;
}
