// bite_bench: bite shell-block kernels vs libcint (with optimizer), same tuples, spherical.
//   bite_bench --suite <1e|2c|3c|4c|micro|batch|all|mt|contracted|deriv|scf[,..]> --json <file> [--pin <cpu>] [--quick]
//                [--filter <substring>] [--min-time <s>] [--sample-limit <s>]
// "all" = every single-thread kernel suite; "deriv" (derivative blocks pinned + derivative drivers at 8
// threads vs libcint ip integrals) runs only when named explicitly; "mt" (multi-threaded whole-tensor drivers vs a libcint
// OpenMP loop, 1/8/32 threads, never pinned) runs only when named explicitly; so does "scf" (ao_values pinned
// against a scalar reference copy, then SCF drivers at 1/8 threads with the pin released).
#include <algorithm>
#include <array>
#include <cmath>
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
#include <tuple>
#include <vector>

// libcint_adapter.hpp must come BEFORE cint.h (function-like macros atm/bas clash with its members)
#include "libcint_adapter.hpp"
#include "ref/libcint_api.hpp"

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include <functional>              // suite "contracted"
#include "common/contracted.hpp"  // suite "contracted"
#include "drivers/linalg.hpp"     // suite "contracted"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "bite/grid.hpp"             // suite "scf"
#include "bite/point_potential.hpp"  // suite "scf"
#include "bite/relativistic.hpp"    // suite "scf"
#include "bite/stored_jk.hpp"       // suite "scf"
#include "math/cart2sph.hpp"          // suite "scf" (scalar ao_values reference)
#include "bite/basis_io.hpp"
#include "bite/config.hpp"
#include "bite/derivatives.hpp"
#include "bite/drivers.hpp"
#include "harness.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "math/boys.hpp"
#include "math/boys_simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"

#if BITE_HAVE_OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <intrin.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <fstream>
#endif

#ifdef __linux__
inline cpu_set_t g_start_mask;  // affinity of the main thread before --pin, restored by release_pin()
inline bool g_have_start_mask = false;
#endif

/// Pins the calling thread to one CPU (single-thread suites); raises the priority on Windows.
bool pin_thread(int cpu) {
#ifdef _WIN32
  const bool ok = SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << cpu) != 0;
  SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
  return ok;
#elif defined(__linux__)
  g_have_start_mask = sched_getaffinity(0, sizeof g_start_mask, &g_start_mask) == 0;
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  return sched_setaffinity(0, sizeof s, &s) == 0;
#else
  (void)cpu;
  return false;
#endif
}

/// Undoes pin_thread before a multi-threaded part.
void release_pin() {
#ifdef _WIN32
  DWORD_PTR pmask = 0, smask = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &pmask, &smask)) SetThreadAffinityMask(GetCurrentThread(), pmask);
  SetPriorityClass(GetCurrentProcess(), NORMAL_PRIORITY_CLASS);
#elif defined(__linux__)
  if (!g_have_start_mask) return;
  sched_setaffinity(0, sizeof g_start_mask, &g_start_mask);
#if BITE_HAVE_OPENMP
  // OpenMP workers created while the main thread was pinned inherited its one-CPU mask
#pragma omp parallel
  sched_setaffinity(0, sizeof g_start_mask, &g_start_mask);
#endif
#endif
}

#ifndef BITE_BENCH_ARCH
#define BITE_BENCH_ARCH "unknown"
#endif
#ifndef BITE_BENCH_BUILD_TYPE
#define BITE_BENCH_BUILD_TYPE "unknown"
#endif

using namespace bite;
using namespace bite::bench;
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
  const fs::path f = fs::path(BITE_SOURCE_DIR) / "data" / "basis" / (name + ".gbs");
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
  // bite returns them; the compaction copy is part of the libcint side's time)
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
      // The drivers compute all auxiliary shells of a pair with ONE call of the batched list entry
      // (kernel::coulomb_3c(pair, list, ...)); so does the timed loop: the whole row [pair][all P] is
      // computed when the pair changes and each tuple copies its block out of it (the driver copies too).
      kernel::Workspace ws_aux, ws_pair;
      std::vector<kernel::ShellPairData> aux1;
      std::vector<const kernel::ShellPairData*> auxp;
      std::vector<std::size_t> aoff;
      std::size_t m = 0;
      for (int p = 0; p < na; ++p) aux1.push_back(kernel::make_one_centre_data(V(no + p), kSph, ws_aux));
      for (int p = 0; p < na; ++p) {
        auxp.push_back(&aux1[static_cast<std::size_t>(p)]);
        aoff.push_back(m);
        m += static_cast<std::size_t>(kernel::block_dim(V(no + p), kSph));
      }
      std::vector<double> rowbuf;
      int cur_a = -1, cur_b = -1;
      kernel::ShellPairData pd;
      c.run("3c", nm, tuples,
            [&](const Tup& t, double* o) {
              if (t.s[0] != cur_a || t.s[1] != cur_b) {
                ws_pair.release(kernel::Workspace::Mark{});
                pd = kernel::make_shell_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pair);
                cur_a = t.s[0];
                cur_b = t.s[1];
                if (rowbuf.size() < pd.row_dim() * m) rowbuf.resize(pd.row_dim() * m);
                kernel::coulomb_3c(pd, auxp, aoff.data(), m, 0.0, ws, rowbuf.data());
              }
              const std::size_t p = static_cast<std::size_t>(t.s[2] - no), dc = static_cast<std::size_t>(kernel::block_dim(V(t.s[2]), kSph));
              for (std::size_t r = 0; r < pd.row_dim(); ++r)
                std::memcpy(o + r * dc, rowbuf.data() + r * m + aoff[p], dc * sizeof(double));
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
// bite routine it replaces (ratio < 1: the batched code is faster).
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
// suite "mt": the public multi-threaded drivers (bite/drivers.hpp, default screening) vs an
// equivalent libcint OpenMP loop as PySCF-style drivers write it: parallel over shell pairs
// (schedule(dynamic)), one cache + block buffer per thread, CINTOpt optimizer, the same permutational
// symmetry, results scattered into the same dense / packed layout. Wall time, best of several runs,
// at 1, 8 and 32 threads (num_threads only; no affinity changes). Not part of "all".
// ---------------------------------------------------------------------------------------------
struct MtRow {
  std::string name;
  int nt;
  double gt, lc;
};

int lc_cache_size(LcCtx& lc, CINTIntegralFunction* f, const std::vector<std::array<int, 4>>& probes) {
  int m = 0;
  for (const auto& s : probes) {
    int shls[4] = {s[0], s[1], s[2], s[3]};
    m = std::max(m, f(nullptr, nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt, nullptr));
  }
  return 2 * m + 1024;
}

/// libcint (ab|c) loop over a >= b, c all; layout dense [mu][nu][P] (mirror copy) or packed [mu>=nu][P].
void lc_loop_3c(LcCtx& lc, CINTIntegralFunction* f, const Basis& orb, const Basis& aux, bool packed, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
  const std::size_t n = orb.nbf(), m = aux.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = lc_cache_size(lc, f, probes);
  const std::size_t maxblk = static_cast<std::size_t>(orb.max_nfunc()) * static_cast<std::size_t>(orb.max_nfunc()) *
                             static_cast<std::size_t>(aux.max_nfunc());
  const long npair = static_cast<long>(no) * (no + 1) / 2;
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(maxblk);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < npair; ++ij) {
      int i = static_cast<int>((std::sqrt(8.0 * static_cast<double>(ij) + 1.0) - 1.0) / 2.0);
      while (static_cast<long>(i) * (i + 1) / 2 > ij) --i;
      while (static_cast<long>(i + 1) * (i + 2) / 2 <= ij) ++i;
      const int j = static_cast<int>(ij - static_cast<long>(i) * (i + 1) / 2);
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
      for (int k = 0; k < na; ++k) {
        const ShellView c = aux.shell(static_cast<std::size_t>(k));
        const std::size_t dk = static_cast<std::size_t>(c.nfunc);
        int shls[4] = {i, j, no + k, 0};
        if (!f(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
               cache.data()))
          std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(di * dj * dk), 0.0);
        // libcint block is column-major: buf[x + di (y + dj z)]
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < (packed && i == j ? x + 1 : dj); ++y) {
            const std::size_t mu = a.offset + x, nu = b.offset + y;
            double* d1 = packed ? out + packed_pair_index(mu, nu) * m + c.offset : out + (mu * n + nu) * m + c.offset;
            for (std::size_t z = 0; z < dk; ++z) d1[z] = buf[x + di * (y + dj * z)];
            if (!packed && i != j) {
              double* d2 = out + (nu * n + mu) * m + c.offset;
              for (std::size_t z = 0; z < dk; ++z) d2[z] = buf[x + di * (y + dj * z)];
            }
          }
      }
    }
  }
}

/// libcint (P|Q) loop over P >= Q, dense with mirror.
void lc_loop_2c(LcCtx& lc, const Basis& aux, double* out, int nt) {
  const int na = static_cast<int>(aux.nshell());
  const std::size_t m = aux.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < na; ++i) probes.push_back({i, i, 0, 0});
  const int csz = lc_cache_size(lc, int2c2e_sph, probes);
  const std::size_t maxblk = static_cast<std::size_t>(aux.max_nfunc()) * static_cast<std::size_t>(aux.max_nfunc());
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(maxblk);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (int i = 0; i < na; ++i) {
      const ShellView a = aux.shell(static_cast<std::size_t>(i));
      for (int j = 0; j <= i; ++j) {
        const ShellView b = aux.shell(static_cast<std::size_t>(j));
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
        int shls[4] = {i, j, 0, 0};
        if (!int2c2e_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(),
                         lc.opt, cache.data()))
          std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(di * dj), 0.0);
        for (std::size_t x = 0; x < di; ++x)
          for (std::size_t y = 0; y < dj; ++y) {
            const double v = buf[x + di * y];
            out[(a.offset + x) * m + b.offset + y] = v;
            out[(b.offset + y) * m + a.offset + x] = v;
          }
      }
    }
  }
}

/// libcint (ab|cd) loop over unique quartets (ij >= kl), dense with the 8-fold scatter.
void lc_loop_4c(LcCtx& lc, const Basis& orb, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell());
  const std::size_t n = orb.nbf(), n2 = n * n, n3 = n2 * n;
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < no; ++k) probes.push_back({i, i, k, k});
  const int csz = lc_cache_size(lc, int2e_sph, probes);
  const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
  const long npair = static_cast<long>(no) * (no + 1) / 2;
  std::vector<std::array<int, 2>> pr;
  for (int i = 0; i < no; ++i)
    for (int j = 0; j <= i; ++j) pr.push_back({i, j});
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(mf * mf * mf * mf);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < npair; ++ij) {
      const int i = pr[static_cast<std::size_t>(ij)][0], j = pr[static_cast<std::size_t>(ij)][1];
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      for (long kl = 0; kl <= ij; ++kl) {
        const int k = pr[static_cast<std::size_t>(kl)][0], l = pr[static_cast<std::size_t>(kl)][1];
        const ShellView c = orb.shell(static_cast<std::size_t>(k)), d = orb.shell(static_cast<std::size_t>(l));
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc),
                          dk = static_cast<std::size_t>(c.nfunc), dl = static_cast<std::size_t>(d.nfunc);
        int shls[4] = {i, j, k, l};
        if (!int2e_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
                       cache.data()))
          std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(di * dj * dk * dl), 0.0);
        for (std::size_t w = 0; w < dl; ++w)
          for (std::size_t z = 0; z < dk; ++z)
            for (std::size_t y = 0; y < dj; ++y)
              for (std::size_t x = 0; x < di; ++x) {
                const double v = buf[x + di * (y + dj * (z + dk * w))];
                const std::size_t I = a.offset + x, J = b.offset + y, K = c.offset + z, L = d.offset + w;
                out[I * n3 + J * n2 + K * n + L] = v;
                out[J * n3 + I * n2 + K * n + L] = v;
                out[I * n3 + J * n2 + L * n + K] = v;
                out[J * n3 + I * n2 + L * n + K] = v;
                out[K * n3 + L * n2 + I * n + J] = v;
                out[L * n3 + K * n2 + I * n + J] = v;
                out[K * n3 + L * n2 + J * n + I] = v;
                out[L * n3 + K * n2 + J * n + I] = v;
              }
      }
    }
  }
}

/// Runs one mt case at 1, 8, 32 threads; gt(nt, out) / lc(nt, out) fill buffers of `size` doubles.
template <class G, class L>
void mt_case(Ctx& c, std::vector<MtRow>& rows, const std::string& name, std::size_t size, G&& gt, L&& lc) {
  if (!c.opt.filter.empty() && ("mt/" + name).find(c.opt.filter) == std::string::npos) return;
  std::vector<double> a(size, 0.0), b(size, 0.0);  // touched once, outside the timing
  bool checked = false;
  for (int nt : {1, 8, 32}) {
    double tg = 1e300, tl = 1e300;
    const int reps = c.opt.quick ? 1 : 3;
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      gt(nt, a.data());
      tg = std::min(tg, now_s() - t0);
      t0 = now_s();
      lc(nt, b.data());
      tl = std::min(tl, now_s() - t0);
      if (!checked) {
        double dmax = 0.0, worst = 0.0, amax = 0.0;
        for (std::size_t i = 0; i < size; ++i) {
          const double d = std::fabs(a[i] - b[i]);
          dmax = std::max(dmax, d);
          amax = std::max(amax, std::fabs(b[i]));
          worst = std::max(worst, d / (1e-10 + 1e-8 * std::fabs(b[i])));
          if (!std::isfinite(a[i])) worst = 1e300;
        }
        std::printf("[mt   ] %-44s check: max|gt-lc| %.2e (max|lc| %.2e) %s\n", name.c_str(), dmax, amax,
                    worst <= 1.0 ? "ok" : "MISMATCH");
        if (worst > 1.0) {
          c.failures.push_back("mt/" + name);
          return;
        }
        checked = true;
      }
      if (tg + tl > 60.0) break;  // very slow single-thread passes: fewer repetitions
    }
    rows.push_back({name, nt, tg, tl});
    Result res;
    res.suite = "mt";
    res.name = name + " @" + std::to_string(nt) + "t";
    res.n_tuples = 1;
    res.n_timed = 1;
    res.n_integrals = static_cast<double>(size);
    res.gt_min = res.gt_med = tg;
    res.lc_min = res.lc_med = tl;
    res.ratio = tg / tl;
    std::printf("[mt   ] %-44s %2d thr  gt %9.4f s  lc %9.4f s  ratio %5.2f\n", name.c_str(), nt, tg, tl, tg / tl);
    std::fflush(stdout);
    c.results.push_back(std::move(res));
  }
}

void suite_mt(Ctx& c) {
  std::vector<MtRow> rows;
  const auto bz = testing::benzene();
  const auto dc = testing::decane();
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  {  // (ab|P) benzene / def2-TZVP + jkfit, dense
    const Basis o = load_basis(bz, "def2-tzvp"), x = load_basis(bz, "def2-universal-jkfit");
    const ref::CintEnv env({&o, &x});
    LcCtx lc(env);
    lc.make_opt(int3c2e_optimizer);
    mt_case(c, rows, "(ab|P) benzene/def2-TZVP+jkfit dense", o.nbf() * o.nbf() * x.nbf(),
            [&](int nt, double* out) { bite::coulomb_3c(o, x, out, opt_nt(nt)); },
            [&](int nt, double* out) { lc_loop_3c(lc, int3c2e_sph, o, x, false, out, nt); });
  }
  {  // (ab|P) decane / def2-SVP + jkfit, packed
    const Basis o = load_basis(dc, "def2-svp"), x = load_basis(dc, "def2-universal-jkfit");
    const ref::CintEnv env({&o, &x});
    LcCtx lc(env);
    lc.make_opt(int3c2e_optimizer);
    mt_case(c, rows, "(ab|P) decane/def2-SVP+jkfit packed", o.nbf() * (o.nbf() + 1) / 2 * x.nbf(),
            [&](int nt, double* out) { bite::coulomb_3c_packed(o, x, out, opt_nt(nt)); },
            [&](int nt, double* out) { lc_loop_3c(lc, int3c2e_sph, o, x, true, out, nt); });
  }
  {  // (ab|cd) benzene / def2-SVP, dense
    const Basis o = load_basis(bz, "def2-svp");
    const ref::CintEnv env({&o});
    LcCtx lc(env);
    lc.make_opt(int2e_optimizer);
    const std::size_t n = o.nbf();
    mt_case(c, rows, "(ab|cd) benzene/def2-SVP dense", n * n * n * n,
            [&](int nt, double* out) { bite::coulomb_4c(o, out, opt_nt(nt)); },
            [&](int nt, double* out) { lc_loop_4c(lc, o, out, nt); });
  }
  {  // (P|Q) decane / jkfit
    const Basis x = load_basis(dc, "def2-universal-jkfit");
    const ref::CintEnv env({&x});
    LcCtx lc(env);
    lc.make_opt(int2c2e_optimizer);
    mt_case(c, rows, "(P|Q) decane/jkfit", x.nbf() * x.nbf(),
            [&](int nt, double* out) { bite::coulomb_2c(x, out, opt_nt(nt)); },
            [&](int nt, double* out) { lc_loop_2c(lc, x, out, nt); });
  }
  {  // <abP> decane / def2-SVP + jkfit, packed
    const Basis o = load_basis(dc, "def2-svp"), x = load_basis(dc, "def2-universal-jkfit");
    const ref::CintEnv env({&o, &x});
    LcCtx lc(env);
    lc.make_opt(int3c1e_optimizer);
    mt_case(c, rows, "<abP> decane/def2-SVP+jkfit packed", o.nbf() * (o.nbf() + 1) / 2 * x.nbf(),
            [&](int nt, double* out) { bite::overlap_3c_packed(o, x, out, opt_nt(nt)); },
            [&](int nt, double* out) { lc_loop_3c(lc, int3c1e_sph, o, x, true, out, nt); });
  }
  // summary: parallel efficiency = t(1) / (nt t(nt))
  std::printf("\n[mt   ] %-40s %4s %10s %10s %7s %8s %8s\n", "case", "thr", "bite s", "libcint s", "ratio", "eff gt", "eff lc");
  for (const MtRow& r : rows) {
    double g1 = r.gt, l1 = r.lc;
    for (const MtRow& q : rows)
      if (q.name == r.name && q.nt == 1) {
        g1 = q.gt;
        l1 = q.lc;
      }
    std::printf("[mt   ] %-40s %4d %10.4f %10.4f %7.2f %7.0f%% %7.0f%%\n", r.name.c_str(), r.nt, r.gt, r.lc, r.gt / r.lc,
                100.0 * g1 / (r.nt * r.gt), 100.0 * l1 / (r.nt * r.lc));
  }
  std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------
// suite "deriv": first derivatives (bite/derivatives.hpp) vs libcint "ip" integrals (with optimizer),
// together with the matching energy integrals so that the derivative / energy cost ratio of BOTH
// libraries is measured in the same run. libcint ip = -d/d(centre): the bite side negates its block
// (the negation is part of its timed cost). Part 1: single-thread shell blocks (pinned); part 2:
// whole-tensor drivers and gradient helpers at 8 threads (pin released) vs libcint OpenMP loops.
// Runs only when named explicitly (--suite deriv).
// ---------------------------------------------------------------------------------------------
struct DerivPairing {
  std::string label, energy, deriv;  // full "suite/name" of the energy and derivative cases
};

void neg_copy(const double* src, int n, double* dst) {
  for (int i = 0; i < n; ++i) dst[i] = -src[i];
}

void suite_deriv_blocks(Ctx& c, std::vector<DerivPairing>& pairing) {
  const auto bz = testing::benzene();
  const std::string S = "deriv";
  auto add = [&](const std::string& label, const std::string& en, const std::string& dn) {
    pairing.push_back({label, S + "/" + en, S + "/" + dn});
  };
  auto times3 = [](std::vector<Tup> t) {
    for (Tup& x : t) x.n *= 3;
    return t;
  };
  // ---- one-electron, benzene / def2-SVP, all ordered shell pairs ----
  {
    const Basis orb = load_basis(bz, "def2-svp");
    const ref::CintEnv env({&orb});
    const Sys sys = make_sys({&orb});
    const int n = static_cast<int>(orb.nshell());
    const auto tuples = pair_tuples(sys, 0, n, 0, n, false);
    const auto t3 = times3(tuples);
    kernel::Workspace ws;
    std::vector<double> scr(static_cast<std::size_t>(6 * orb.max_nfunc() * orb.max_nfunc()) + 64);
    auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
    std::vector<PointCharge> q;
    for (const Atom& a : bz) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
    const std::string nm = "benzene/def2-SVP ";
    struct One {
      const char* e;
      const char* d;
      CINTOptimizerFunction* eo;
      CINTOptimizerFunction* dopt;
      CINTIntegralFunction* ef;
      CINTIntegralFunction* df;
      int kind;
    };
    const One ones[] = {{"ovlp", "ipovlp", int1e_ovlp_optimizer, int1e_ipovlp_optimizer, int1e_ovlp_sph, int1e_ipovlp_sph, 0},
                        {"kin", "ipkin", int1e_kin_optimizer, int1e_ipkin_optimizer, int1e_kin_sph, int1e_ipkin_sph, 1},
                        {"nuc", "ipnuc", int1e_nuc_optimizer, int1e_ipnuc_optimizer, int1e_nuc_sph, int1e_ipnuc_sph, 2}};
    for (const One& o : ones) {
      {
        LcCtx lc(env);
        if (o.kind == 2) lc.add_nuclei(bz);
        lc.make_opt(o.eo);
        c.run(S, nm + "int1e_" + o.e, tuples,
              [&](const Tup& t, double* out) {
                if (o.kind == 0) kernel::overlap(V(t.s[0]), V(t.s[1]), kSph, ws, out);
                if (o.kind == 1) kernel::kinetic(V(t.s[0]), V(t.s[1]), kSph, ws, out);
                if (o.kind == 2) kernel::nuclear(V(t.s[0]), V(t.s[1]), q, kSph, ws, out);
              },
              [&](const Tup& t, double* out, double* ca) { return lc.call(o.ef, t, out, ca); });
      }
      {
        LcCtx lc(env);
        if (o.kind == 2) lc.add_nuclei(bz);
        lc.make_opt(o.dopt);
        c.run(S, nm + "int1e_" + o.d, t3,
              [&](const Tup& t, double* out) {
                if (o.kind == 0) kernel::overlap_deriv(V(t.s[0]), V(t.s[1]), kSph, ws, scr.data());
                if (o.kind == 1) kernel::kinetic_deriv(V(t.s[0]), V(t.s[1]), kSph, ws, scr.data());
                if (o.kind == 2) kernel::nuclear_deriv(V(t.s[0]), V(t.s[1]), q, kSph, ws, scr.data());
                neg_copy(scr.data(), t.n, out);  // centre A = first 3 * block
              },
              [&](const Tup& t, double* out, double* ca) { return lc.call(o.df, t, out, ca); });
      }
      add(std::string("1e ") + o.d, nm + "int1e_" + o.e, nm + "int1e_" + o.d);
    }
  }
  // ---- (P|Q), benzene / def2-universal-jkfit ----
  {
    const Basis aux = load_basis(bz, "def2-universal-jkfit");
    const ref::CintEnv env({&aux});
    const Sys sys = make_sys({&aux});
    const int n = static_cast<int>(aux.nshell());
    const auto tuples = pair_tuples(sys, 0, n, 0, n, false);
    kernel::Workspace ws, ws_shell;
    std::vector<kernel::ShellPairData> one;
    for (const ShellView& s : sys.v) one.push_back(kernel::make_one_centre_data(s, kSph, ws_shell));
    std::vector<double> scr(static_cast<std::size_t>(6 * aux.max_nfunc() * aux.max_nfunc()) + 64);
    const std::string en = "benzene/jkfit int2c2e", dn = "benzene/jkfit int2c2e_ip1";
    {
      LcCtx lc(env);
      lc.make_opt(int2c2e_optimizer);
      c.run(S, en, tuples,
            [&](const Tup& t, double* o) {
              kernel::coulomb_2c(one[static_cast<std::size_t>(t.s[0])], one[static_cast<std::size_t>(t.s[1])], 0.0, ws, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int2c2e_sph, t, o, ca); });
    }
    {
      LcCtx lc(env);
      lc.make_opt(int2c2e_ip1_optimizer);
      c.run(S, dn, times3(tuples),
            [&](const Tup& t, double* o) {
              kernel::coulomb_2c_deriv(sys.v[static_cast<std::size_t>(t.s[0])], sys.v[static_cast<std::size_t>(t.s[1])], 0.0,
                                       kSph, ws, scr.data());
              neg_copy(scr.data(), t.n, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int2c2e_ip1_sph, t, o, ca); });
    }
    add("2c ip1", en, dn);
  }
  // ---- (ab|P), benzene / def2-SVP + jkfit, all ordered (a, b), pair data built per pair ----
  {
    const Basis orb = load_basis(bz, "def2-svp");
    const Basis aux = load_basis(bz, "def2-universal-jkfit");
    const ref::CintEnv env({&orb, &aux});
    const Sys sys = make_sys({&orb, &aux});
    const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
    std::vector<Tup> tuples;
    for (int a = 0; a < no; ++a)
      for (int b = 0; b < no; ++b)
        for (int p = 0; p < na; ++p) tuples.push_back(mk(sys, 3, a, b, no + p));
    auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
    kernel::Workspace ws, ws_aux, ws_pair;
    std::vector<kernel::ShellPairData> aux1;
    for (int p = 0; p < na; ++p) aux1.push_back(kernel::make_one_centre_data(V(no + p), kSph, ws_aux));
    const std::size_t mx = static_cast<std::size_t>(orb.max_nfunc()) * static_cast<std::size_t>(orb.max_nfunc()) *
                           static_cast<std::size_t>(aux.max_nfunc());
    std::vector<double> scr(9 * mx + 64);
    const std::string nm = "benzene/def2-SVP+jkfit ";
    {
      int ca_ = -1, cb_ = -1;
      kernel::ShellPairData pd;
      LcCtx lc(env);
      lc.make_opt(int3c2e_optimizer);
      c.run(S, nm + "int3c2e", tuples,
            [&](const Tup& t, double* o) {
              if (t.s[0] != ca_ || t.s[1] != cb_) {
                ws_pair.release(kernel::Workspace::Mark{});
                pd = kernel::make_shell_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pair);
                ca_ = t.s[0];
                cb_ = t.s[1];
              }
              kernel::coulomb_3c(pd, aux1[static_cast<std::size_t>(t.s[2] - no)], 0.0, ws, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int3c2e_sph, t, o, ca); });
    }
    for (int which : {1, 2}) {
      int ca_ = -1, cb_ = -1;
      kernel::DerivPair dp;
      const unsigned need = which == 1 ? kernel::kPairNeedA : kernel::kPairNeedBase;
      const unsigned mask = which == 1 ? kernel::kDerivA : kernel::kDerivC;
      LcCtx lc(env);
      lc.make_opt(which == 1 ? int3c2e_ip1_optimizer : int3c2e_ip2_optimizer);
      CINTIntegralFunction* f = which == 1 ? int3c2e_ip1_sph : int3c2e_ip2_sph;
      c.run(S, nm + "int3c2e_ip" + std::to_string(which), times3(tuples),
            [&](const Tup& t, double* o) {
              if (t.s[0] != ca_ || t.s[1] != cb_) {
                ws_pair.release(kernel::Workspace::Mark{});
                dp = kernel::make_deriv_pair(V(t.s[0]), V(t.s[1]), kSph, need, ws_pair);
                ca_ = t.s[0];
                cb_ = t.s[1];
              }
              kernel::coulomb_3c_deriv(dp, aux1[static_cast<std::size_t>(t.s[2] - no)], 0.0, mask, ws, scr.data());
              neg_copy(scr.data(), t.n, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(f, t, o, ca); });
      add("3c ip" + std::to_string(which), nm + "int3c2e", nm + "int3c2e_ip" + std::to_string(which));
    }
  }
  // ---- (ab|cd), water / cc-pVTZ, unique quartets, pair data of all pairs prebuilt ----
  {
    const auto w = testing::water();
    const Basis orb = load_basis(w, "cc-pvtz");
    const ref::CintEnv env({&orb});
    const Sys sys = make_sys({&orb});
    const int n = static_cast<int>(orb.nshell());
    std::vector<Tup> tuples;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        const int ij = i * (i + 1) / 2 + j;
        for (int k = 0; k <= i; ++k)
          for (int l = 0; l <= k; ++l)
            if (k * (k + 1) / 2 + l <= ij) tuples.push_back(mk(sys, 4, i, j, k, l));
      }
    auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
    kernel::Workspace ws, ws_pairs;
    std::vector<kernel::ShellPairData> pd;
    std::vector<kernel::DerivPair> dp;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        pd.push_back(kernel::make_shell_pair_data(V(i), V(j), kSph, ws_pairs));
        dp.push_back(kernel::make_deriv_pair(V(i), V(j), kSph, kernel::kPairNeedAll, ws_pairs));
      }
    auto P = [&](int i, int j) { return static_cast<std::size_t>(i * (i + 1) / 2 + j); };
    const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
    std::vector<double> scr(12 * mf * mf * mf * mf + 64);
    const std::string en = "water/cc-pVTZ int2e", dn = "water/cc-pVTZ int2e_ip1";
    {
      LcCtx lc(env);
      lc.make_opt(int2e_optimizer);
      c.run(S, en, tuples, [&](const Tup& t, double* o) { kernel::coulomb_4c(pd[P(t.s[0], t.s[1])], pd[P(t.s[2], t.s[3])], 0.0, ws, o); },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_sph, t, o, ca); });
    }
    {
      LcCtx lc(env);
      lc.make_opt(int2e_ip1_optimizer);
      c.run(S, dn, times3(tuples),
            [&](const Tup& t, double* o) {
              kernel::coulomb_4c_deriv(dp[P(t.s[0], t.s[1])], dp[P(t.s[2], t.s[3])], 0.0, kernel::kDerivA, ws, scr.data());
              neg_copy(scr.data(), t.n, o);
            },
            [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_ip1_sph, t, o, ca); });
    }
    add("4c ip1", en, dn);
  }
  // ---- micro classes (random shells, per-tuple times) ----
  {
    std::mt19937_64 rng(77031);
    const char L[] = "spdfghi";
    constexpr int kSets = 12;
    for (int K : {1, 3}) {
      for (int l : {1, 2, 3}) {
        std::vector<std::unique_ptr<Basis>> bs;
        for (int slot = 0; slot < 4; ++slot) {
          std::vector<testing::ShellSpec> sp(kSets, testing::ShellSpec{l, K, 1});
          bs.push_back(std::make_unique<Basis>(testing::random_basis(rng, sp, kSph)));
        }
        const ref::CintEnv env({bs[0].get(), bs[1].get(), bs[2].get(), bs[3].get()});
        const Sys sys = make_sys({bs[0].get(), bs[1].get(), bs[2].get(), bs[3].get()});
        std::vector<Tup> tuples;
        for (int t = 0; t < kSets; ++t) tuples.push_back(mk(sys, 4, t, kSets + t, 2 * kSets + t, 3 * kSets + t));
        auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
        kernel::Workspace ws, ws_pairs;
        std::vector<kernel::ShellPairData> pd;
        std::vector<kernel::DerivPair> dp;
        for (const Tup& t : tuples) {
          pd.push_back(kernel::make_shell_pair_data(V(t.s[0]), V(t.s[1]), kSph, ws_pairs));
          pd.push_back(kernel::make_shell_pair_data(V(t.s[2]), V(t.s[3]), kSph, ws_pairs));
          dp.push_back(kernel::make_deriv_pair(V(t.s[0]), V(t.s[1]), kSph, kernel::kPairNeedAll, ws_pairs));
          dp.push_back(kernel::make_deriv_pair(V(t.s[2]), V(t.s[3]), kSph, kernel::kPairNeedAll, ws_pairs));
        }
        const std::size_t nf = static_cast<std::size_t>(2 * l + 1);
        std::vector<double> scr(12 * nf * nf * nf * nf + 64);
        const std::string cls = std::string("(") + L[l] + L[l] + "|" + L[l] + L[l] + ") K=" + std::to_string(K);
        {
          LcCtx lc(env);
          lc.make_opt(int2e_optimizer);
          c.run(S, cls + " int2e", tuples,
                [&](const Tup& t, double* o) {
                  const std::size_t i = 2 * static_cast<std::size_t>(t.s[0]);
                  kernel::coulomb_4c(pd[i], pd[i + 1], 0.0, ws, o);
                },
                [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_sph, t, o, ca); }, true);
        }
        {
          LcCtx lc(env);
          lc.make_opt(int2e_ip1_optimizer);
          c.run(S, cls + " int2e_ip1", times3(tuples),
                [&](const Tup& t, double* o) {
                  const std::size_t i = 2 * static_cast<std::size_t>(t.s[0]);
                  kernel::coulomb_4c_deriv(dp[i], dp[i + 1], 0.0, kernel::kDerivA, ws, scr.data());
                  neg_copy(scr.data(), t.n, o);
                },
                [&](const Tup& t, double* o, double* ca) { return lc.call(int2e_ip1_sph, t, o, ca); }, true);
        }
        add("micro " + cls + " ip1", cls + " int2e", cls + " int2e_ip1");
      }
      const int l3[][3] = {{2, 2, 3}, {3, 3, 4}, {2, 1, 5}};
      for (const auto& ls : l3) {
        std::vector<std::unique_ptr<Basis>> bs;
        for (int slot = 0; slot < 3; ++slot) {
          std::vector<testing::ShellSpec> sp(kSets, testing::ShellSpec{ls[slot], K, 1});
          bs.push_back(std::make_unique<Basis>(testing::random_basis(rng, sp, kSph)));
        }
        const ref::CintEnv env({bs[0].get(), bs[1].get(), bs[2].get()});
        const Sys sys = make_sys({bs[0].get(), bs[1].get(), bs[2].get()});
        std::vector<Tup> tuples;
        for (int t = 0; t < kSets; ++t) tuples.push_back(mk(sys, 3, t, kSets + t, 2 * kSets + t));
        auto V = [&](int i) -> const ShellView& { return sys.v[static_cast<std::size_t>(i)]; };
        kernel::Workspace ws;
        std::vector<double> scr(9 * 11 * 11 * 15 + 64);
        const std::string cls = std::string("(") + L[ls[0]] + L[ls[1]] + "|" + L[ls[2]] + ") K=" + std::to_string(K);
        {
          LcCtx lc(env);
          lc.make_opt(int3c2e_optimizer);
          c.run(S, cls + " int3c2e", tuples,
                [&](const Tup& t, double* o) { kernel::coulomb_3c(V(t.s[0]), V(t.s[1]), V(t.s[2]), 0.0, kSph, ws, o); },
                [&](const Tup& t, double* o, double* ca) { return lc.call(int3c2e_sph, t, o, ca); }, true);
        }
        for (int which : {1, 2}) {
          LcCtx lc(env);
          lc.make_opt(which == 1 ? int3c2e_ip1_optimizer : int3c2e_ip2_optimizer);
          CINTIntegralFunction* f = which == 1 ? int3c2e_ip1_sph : int3c2e_ip2_sph;
          const unsigned mask = which == 1 ? kernel::kDerivA : kernel::kDerivC;
          const std::string dn = cls + " int3c2e_ip" + std::to_string(which);
          c.run(S, dn, times3(tuples),
                [&](const Tup& t, double* o) {
                  kernel::coulomb_3c_deriv(V(t.s[0]), V(t.s[1]), V(t.s[2]), 0.0, kSph, mask, ws, scr.data());
                  neg_copy(scr.data(), t.n, o);
                },
                [&](const Tup& t, double* o, double* ca) { return lc.call(f, t, o, ca); }, true);
          add("micro " + cls + " ip" + std::to_string(which), cls + " int3c2e", dn);
        }
        if (K == 1 && ls[0] == ls[1]) {
          // Give each probe its own warmed engines so the next call shares its bra.
          kernel::Workspace pair_ws;
          std::vector<kernel::DerivPair> pairs;
          std::vector<Engine> energies;
          std::vector<DerivEngine> engines;
          for (const Tup& t : tuples) {
            pairs.push_back(kernel::make_deriv_pair(V(t.s[0]), V(t.s[1]), kSph, kernel::kPairNeedAll, pair_ws));
            energies.emplace_back(kSph);
            (void)energies.back().coulomb(V(t.s[0]), V(t.s[1]), V(t.s[2]));
            engines.emplace_back(kSph);
            (void)engines.back().coulomb(V(t.s[0]), V(t.s[1]), V(t.s[2]));
          }
          LcCtx lc_energy(env);
          lc_energy.make_opt(int3c2e_optimizer);
          c.run(S, cls + " int3c2e warm Engine", tuples,
                [&](const Tup& t, double* o) {
                  const auto result =
                      energies[static_cast<std::size_t>(t.s[0])].coulomb(V(t.s[0]), V(t.s[1]), V(t.s[2]));
                  std::copy(result.begin(), result.end(), o);
                },
                [&](const Tup& t, double* o, double* ca) { return lc_energy.call(int3c2e_sph, t, o, ca); }, true);
          LcCtx lc(env);
          lc.make_opt(int3c2e_ip1_optimizer);
          const auto reference = [&](const Tup& t, double* o, double* ca) {
            return lc.call(int3c2e_ip1_sph, t, o, ca);
          };
          c.run(S, cls + " int3c2e_ip1 cached bra", times3(tuples),
                [&](const Tup& t, double* o) {
                  kernel::coulomb_3c_deriv(pairs[static_cast<std::size_t>(t.s[0])], V(t.s[2]), 0.0, kernel::kDerivA,
                                          ws, scr.data());
                  neg_copy(scr.data(), t.n, o);
                },
                reference, true);
          c.run(S, cls + " int3c2e_ip1 warm DerivEngine (all centres)", times3(tuples),
                [&](const Tup& t, double* o) {
                  auto result =
                      engines[static_cast<std::size_t>(t.s[0])].coulomb(V(t.s[0]), V(t.s[1]), V(t.s[2]));
                  neg_copy(result.data(), t.n, o);
                },
                reference, true);
        }
      }
    }
  }
}

// ---- part 2: drivers at 8 threads ------------------------------------------------------------

/// libcint loop over two-index blocks: out[comp][mu][nu] = sign * f; sym: i >= j with mirror.
void lc_loop_1e(LcCtx& lc, CINTIntegralFunction* f, const Basis& b, int ncomp, double sign, bool sym, double* out, int nt) {
  const int ns = static_cast<int>(b.nshell());
  const std::size_t n = b.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < ns; ++i) probes.push_back({i, i, 0, 0});
  const int csz = lc_cache_size(lc, f, probes);
  const std::size_t mf = static_cast<std::size_t>(b.max_nfunc());
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(static_cast<std::size_t>(ncomp) * mf * mf);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (int i = 0; i < ns; ++i) {
      const ShellView a = b.shell(static_cast<std::size_t>(i));
      for (int j = 0; j < (sym ? i + 1 : ns); ++j) {
        const ShellView s = b.shell(static_cast<std::size_t>(j));
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(s.nfunc);
        int shls[4] = {i, j, 0, 0};
        if (!f(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
               cache.data()))
          std::fill(buf.begin(), buf.end(), 0.0);
        for (int k = 0; k < ncomp; ++k) {
          double* o = out + static_cast<std::size_t>(k) * n * n;
          const double* bk = buf.data() + static_cast<std::size_t>(k) * di * dj;
          for (std::size_t y = 0; y < dj; ++y)
            for (std::size_t x = 0; x < di; ++x) {
              const double v = sign * bk[x + di * y];
              o[(a.offset + x) * n + s.offset + y] = v;
              if (sym) o[(s.offset + y) * n + a.offset + x] = v;
            }
        }
      }
    }
  }
}

/// libcint (ab|P) derivative loop, out[3][mu][nu][P] = -f. ip1: all ordered (i, j); ip2: i >= j + mirror.
void lc_loop_3c_ip(LcCtx& lc, CINTIntegralFunction* f, bool ip2, const Basis& orb, const Basis& aux, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
  const std::size_t n = orb.nbf(), m = aux.nbf(), n2m = n * n * m;
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = lc_cache_size(lc, f, probes);
  const std::size_t maxblk = static_cast<std::size_t>(orb.max_nfunc()) * static_cast<std::size_t>(orb.max_nfunc()) *
                             static_cast<std::size_t>(aux.max_nfunc());
  std::vector<std::array<int, 2>> pr;
  for (int i = 0; i < no; ++i)
    for (int j = 0; j < (ip2 ? i + 1 : no); ++j) pr.push_back({i, j});
  const long npair = static_cast<long>(pr.size());
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * maxblk);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < npair; ++ij) {
      const int i = pr[static_cast<std::size_t>(ij)][0], j = pr[static_cast<std::size_t>(ij)][1];
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
      for (int k = 0; k < na; ++k) {
        const ShellView cc = aux.shell(static_cast<std::size_t>(k));
        const std::size_t dk = static_cast<std::size_t>(cc.nfunc), blk = di * dj * dk;
        int shls[4] = {i, j, no + k, 0};
        if (!f(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
               cache.data()))
          std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(3 * blk), 0.0);
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t p = 0; p < di; ++p)
            for (std::size_t q = 0; q < dj; ++q) {
              const std::size_t mu = a.offset + p, nu = b.offset + q;
              double* d1 = out + x * n2m + (mu * n + nu) * m + cc.offset;
              double* d2 = out + x * n2m + (nu * n + mu) * m + cc.offset;
              for (std::size_t z = 0; z < dk; ++z) {
                const double v = -buf[x * blk + p + di * (q + dj * z)];
                d1[z] = v;
                if (ip2 && i != j) d2[z] = v;
              }
            }
      }
    }
  }
}

/// libcint (P|Q) ip1 loop, out[3][P][Q] = -int2c2e_ip1, all ordered pairs.
void lc_loop_2c_ip1(LcCtx& lc, const Basis& aux, double* out, int nt) {
  lc_loop_1e(lc, int2c2e_ip1_sph, aux, 3, -1.0, false, out, nt);
}

/// libcint int2e_ip1 loop as PySCF writes it (all (i, j), k >= l), out[3][I][J][K][L] = -int2e_ip1.
void lc_loop_4c_ip1(LcCtx& lc, const Basis& orb, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell());
  const std::size_t n = orb.nbf(), n2 = n * n, n3 = n2 * n, n4 = n3 * n;
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < no; ++k) probes.push_back({i, i, k, k});
  const int csz = lc_cache_size(lc, int2e_ip1_sph, probes);
  const std::size_t mf = static_cast<std::size_t>(orb.max_nfunc());
  std::vector<std::array<int, 2>> kl;
  for (int k = 0; k < no; ++k)
    for (int l = 0; l <= k; ++l) kl.push_back({k, l});
  const long nij = static_cast<long>(no) * no;
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * mf * mf * mf * mf);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < nij; ++ij) {
      const int i = static_cast<int>(ij / no), j = static_cast<int>(ij % no);
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      for (const auto& q : kl) {
        const ShellView c = orb.shell(static_cast<std::size_t>(q[0])), d = orb.shell(static_cast<std::size_t>(q[1]));
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc),
                          dk = static_cast<std::size_t>(c.nfunc), dl = static_cast<std::size_t>(d.nfunc);
        const std::size_t blk = di * dj * dk * dl;
        int shls[4] = {i, j, q[0], q[1]};
        if (!int2e_ip1_sph(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(),
                           lc.opt, cache.data()))
          std::fill(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(3 * blk), 0.0);
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t w = 0; w < dl; ++w)
            for (std::size_t z = 0; z < dk; ++z)
              for (std::size_t y = 0; y < dj; ++y)
                for (std::size_t u = 0; u < di; ++u) {
                  const double v = -buf[x * blk + u + di * (y + dj * (z + dk * w))];
                  const std::size_t I = a.offset + u, J = b.offset + y, K = c.offset + z, Lx = d.offset + w;
                  out[x * n4 + I * n3 + J * n2 + K * n + Lx] = v;
                  out[x * n4 + I * n3 + J * n2 + Lx * n + K] = v;
                }
      }
    }
  }
}

/// RI-J gradient from libcint as PySCF builds it: sum (D+D^T)_mn c_P ip1 (all ordered pairs) for the
/// orbital atoms, sum W_mn c_P ip2 (i >= j) for the auxiliary atoms; out[natom][3] = dE/dR.
void lc_rij_gradient(LcCtx& lc1, LcCtx& lc2, const Basis& orb, const Basis& aux, const double* D, const double* cvec,
                     int natom, double* out, int nt) {
  const int no = static_cast<int>(orb.nshell()), na = static_cast<int>(aux.nshell());
  const std::size_t n = orb.nbf();
  std::vector<std::array<int, 4>> probes;
  for (int i = 0; i < no; ++i)
    for (int k = 0; k < na; ++k) probes.push_back({i, i, no + k, 0});
  const int csz = std::max(lc_cache_size(lc1, int3c2e_ip1_sph, probes), lc_cache_size(lc2, int3c2e_ip2_sph, probes));
  const std::size_t maxblk = static_cast<std::size_t>(orb.max_nfunc()) * static_cast<std::size_t>(orb.max_nfunc()) *
                             static_cast<std::size_t>(aux.max_nfunc());
  const int nth = std::max(1, nt);
  std::vector<double> part(static_cast<std::size_t>(nth) * 3 * static_cast<std::size_t>(natom), 0.0);
  const long nij = static_cast<long>(no) * no;
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    int tid = 0;
#if BITE_HAVE_OPENMP
    tid = omp_get_thread_num();
#endif
    double* g = part.data() + static_cast<std::size_t>(tid) * 3 * static_cast<std::size_t>(natom);
    std::vector<double> cache(static_cast<std::size_t>(csz)), buf(3 * maxblk);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (long ij = 0; ij < nij; ++ij) {
      const int i = static_cast<int>(ij / no), j = static_cast<int>(ij % no);
      const ShellView a = orb.shell(static_cast<std::size_t>(i)), b = orb.shell(static_cast<std::size_t>(j));
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
      for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && j > i) continue;
        CINTIntegralFunction* f = pass == 0 ? int3c2e_ip1_sph : int3c2e_ip2_sph;
        LcCtx& lc = pass == 0 ? lc1 : lc2;
        for (int k = 0; k < na; ++k) {
          const ShellView cc = aux.shell(static_cast<std::size_t>(k));
          const std::size_t dk = static_cast<std::size_t>(cc.nfunc), blk = di * dj * dk;
          int shls[4] = {i, j, no + k, 0};
          if (!f(buf.data(), nullptr, shls, lc.atm_.data(), lc.natm(), lc.bas_.data(), lc.nbas(), lc.env_.data(), lc.opt,
                 cache.data()))
            continue;
          const int atom = pass == 0 ? a.atom : cc.atom;
          for (std::size_t x = 0; x < 3; ++x) {
            double s = 0.0;
            for (std::size_t z = 0; z < dk; ++z)
              for (std::size_t q = 0; q < dj; ++q)
                for (std::size_t p = 0; p < di; ++p) {
                  const std::size_t mu = a.offset + p, nu = b.offset + q;
                  const double w = (pass == 1 && i == j) ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
                  s += w * cvec[cc.offset + z] * buf[x * blk + p + di * (q + dj * z)];
                }
            g[3 * static_cast<std::size_t>(atom) + x] -= s;
          }
        }
      }
    }
  }
  std::fill(out, out + 3 * natom, 0.0);
  for (int t = 0; t < nth; ++t)
    for (int e = 0; e < 3 * natom; ++e) out[e] += part[static_cast<std::size_t>(t) * 3 * static_cast<std::size_t>(natom) + static_cast<std::size_t>(e)];
}

/// One driver case at `nt` threads (best of 3); checks gt against lc elementwise (abs_tol + rel 1e-8).
template <class G, class L>
void deriv_drv_case(Ctx& c, const std::string& name, std::size_t size, int nt, G&& gt, L&& lc, double abs_tol = 1e-10) {
  if (!c.opt.filter.empty() && ("deriv/" + name).find(c.opt.filter) == std::string::npos) return;
  std::vector<double> a(size, 0.0), b(size, 0.0);
  double tg = 1e300, tl = 1e300;
  const int reps = c.opt.quick ? 1 : 3;
  for (int r = 0; r < reps; ++r) {
    double t0 = now_s();
    gt(nt, a.data());
    tg = std::min(tg, now_s() - t0);
    t0 = now_s();
    lc(nt, b.data());
    tl = std::min(tl, now_s() - t0);
    if (r == 0) {
      double dmax = 0.0, amax = 0.0, worst = 0.0;
      for (std::size_t i = 0; i < size; ++i) {
        const double d = std::fabs(a[i] - b[i]);
        dmax = std::max(dmax, d);
        amax = std::max(amax, std::fabs(b[i]));
        worst = std::max(worst, d / (abs_tol + 1e-8 * std::fabs(b[i])));
        if (!std::isfinite(a[i])) worst = 1e300;
      }
      std::printf("[deriv] %-52s check: max|gt-lc| %.2e (max|lc| %.2e) %s\n", name.c_str(), dmax, amax,
                  worst <= 1.0 ? "ok" : "MISMATCH");
      if (worst > 1.0) {
        c.failures.push_back("deriv/" + name);
        return;
      }
    }
    if (tg + tl > 60.0) break;
  }
  Result res;
  res.suite = "deriv";
  res.name = name + " @" + std::to_string(nt) + "t";
  res.n_tuples = 1;
  res.n_timed = 1;
  res.n_integrals = static_cast<double>(size);
  res.gt_min = res.gt_med = tg;
  res.lc_min = res.lc_med = tl;
  res.ratio = tg / tl;
  std::printf("[deriv] %-52s %2d thr  gt %9.4f s  lc %9.4f s  ratio %5.2f\n", name.c_str(), nt, tg, tl, tg / tl);
  std::fflush(stdout);
  c.results.push_back(std::move(res));
}

#include "deriv_cases_jkgrad.hpp"  // coulomb_4c_gradient vs libcint int2e_ip1

void suite_deriv_drivers(Ctx& c, std::vector<DerivPairing>& pairing) {
  constexpr int nt = 8;
  const std::string S = "deriv", at = " @8t";
  auto add = [&](const std::string& label, const std::string& en, const std::string& dn) {
    pairing.push_back({label, S + "/" + en + at, S + "/" + dn + at});
  };
  auto opt_nt = [](int t) {
    ExecOptions o;
    o.nthreads = t;
    return o;
  };
  const auto bz = testing::benzene();
  const Basis orb = load_basis(bz, "def2-svp");
  const Basis aux = load_basis(bz, "def2-universal-jkfit");
  const std::size_t n = orb.nbf(), m = aux.nbf();
  {  // one-electron ip1 drivers
    const ref::CintEnv env({&orb});
    std::vector<PointCharge> q;
    for (const Atom& a : bz) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
    struct One {
      const char* e;
      const char* d;
      CINTOptimizerFunction* eo;
      CINTOptimizerFunction* dopt;
      CINTIntegralFunction* ef;
      CINTIntegralFunction* df;
      int kind;
    };
    const One ones[] = {{"overlap", "overlap_deriv", int1e_ovlp_optimizer, int1e_ipovlp_optimizer, int1e_ovlp_sph, int1e_ipovlp_sph, 0},
                        {"kinetic", "kinetic_deriv", int1e_kin_optimizer, int1e_ipkin_optimizer, int1e_kin_sph, int1e_ipkin_sph, 1},
                        {"nuclear", "nuclear_deriv", int1e_nuc_optimizer, int1e_ipnuc_optimizer, int1e_nuc_sph, int1e_ipnuc_sph, 2}};
    for (const One& o : ones) {
      const std::string en = std::string("benzene/def2-SVP ") + o.e, dn = std::string("benzene/def2-SVP ") + o.d;
      {
        LcCtx lc(env);
        if (o.kind == 2) lc.add_nuclei(bz);
        lc.make_opt(o.eo);
        deriv_drv_case(c, en, n * n, nt,
                       [&](int t, double* out) {
                         if (o.kind == 0) bite::overlap(orb, out, opt_nt(t));
                         if (o.kind == 1) bite::kinetic(orb, out, opt_nt(t));
                         if (o.kind == 2) bite::nuclear(orb, q, out, opt_nt(t));
                       },
                       [&](int t, double* out) { lc_loop_1e(lc, o.ef, orb, 1, 1.0, true, out, t); });
      }
      {
        LcCtx lc(env);
        if (o.kind == 2) lc.add_nuclei(bz);
        lc.make_opt(o.dopt);
        deriv_drv_case(c, dn, 3 * n * n, nt,
                       [&](int t, double* out) {
                         if (o.kind == 0) bite::overlap_deriv(orb, out, opt_nt(t));
                         if (o.kind == 1) bite::kinetic_deriv(orb, out, opt_nt(t));
                         if (o.kind == 2) bite::nuclear_deriv(orb, q, out, opt_nt(t));
                       },
                       [&](int t, double* out) { lc_loop_1e(lc, o.df, orb, 3, -1.0, false, out, t); });
      }
      add(std::string("drv ") + o.d, en, dn);
    }
  }
  {  // (P|Q)
    const ref::CintEnv env({&aux});
    const std::string en = "benzene/jkfit coulomb_2c", dn = "benzene/jkfit coulomb_2c_deriv";
    {
      LcCtx lc(env);
      lc.make_opt(int2c2e_optimizer);
      deriv_drv_case(c, en, m * m, nt, [&](int t, double* out) { bite::coulomb_2c(aux, out, opt_nt(t)); },
                     [&](int t, double* out) { lc_loop_2c(lc, aux, out, t); });
    }
    {
      LcCtx lc(env);
      lc.make_opt(int2c2e_ip1_optimizer);
      deriv_drv_case(c, dn, 3 * m * m, nt, [&](int t, double* out) { bite::coulomb_2c_deriv(aux, out, opt_nt(t)); },
                     [&](int t, double* out) { lc_loop_2c_ip1(lc, aux, out, t); });
    }
    add("drv coulomb_2c_deriv", en, dn);
  }
  {  // (ab|P)
    const ref::CintEnv env({&orb, &aux});
    const std::string base = "benzene/def2-SVP+jkfit ";
    const std::string en = base + "coulomb_3c";
    {
      LcCtx lc(env);
      lc.make_opt(int3c2e_optimizer);
      deriv_drv_case(c, en, n * n * m, nt, [&](int t, double* out) { bite::coulomb_3c(orb, aux, out, opt_nt(t)); },
                     [&](int t, double* out) { lc_loop_3c(lc, int3c2e_sph, orb, aux, false, out, t); });
    }
    for (int which : {1, 2}) {
      const std::string dn = base + (which == 1 ? "coulomb_3c_deriv_orb" : "coulomb_3c_deriv_aux");
      LcCtx lc(env);
      lc.make_opt(which == 1 ? int3c2e_ip1_optimizer : int3c2e_ip2_optimizer);
      deriv_drv_case(c, dn, 3 * n * n * m, nt,
                     [&](int t, double* out) {
                       if (which == 1)
                         bite::coulomb_3c_deriv_orb(orb, aux, out, opt_nt(t));
                       else
                         bite::coulomb_3c_deriv_aux(orb, aux, out, opt_nt(t));
                     },
                     [&](int t, double* out) {
                       lc_loop_3c_ip(lc, which == 1 ? int3c2e_ip1_sph : int3c2e_ip2_sph, which == 2, orb, aux, out, t);
                     });
      add(std::string("drv ") + (which == 1 ? "coulomb_3c_deriv_orb" : "coulomb_3c_deriv_aux"), en, dn);
    }
    // RI-J gradient helper: D a symmetric pseudo-density, c random
    std::mt19937_64 rng(4242);
    std::normal_distribution<double> nd(0.0, 0.1);
    std::vector<double> D(n * n), cv(m);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = nd(rng);
    for (double& x : cv) x = nd(rng);
    const int natom = static_cast<int>(bz.size());
    const std::string dn = base + "coulomb_3c_gradient (RI-J)";
    LcCtx lc1(env), lc2(env);
    lc1.make_opt(int3c2e_ip1_optimizer);
    lc2.make_opt(int3c2e_ip2_optimizer);
    deriv_drv_case(c, dn, 3 * static_cast<std::size_t>(natom), nt,
                   [&](int t, double* out) { bite::coulomb_3c_gradient(orb, aux, D.data(), cv.data(), natom, out, opt_nt(t)); },
                   [&](int t, double* out) { lc_rij_gradient(lc1, lc2, orb, aux, D.data(), cv.data(), natom, out, t); }, 1e-9);
    add("drv coulomb_3c_gradient", en, dn);
  }
  {  // (ab|cd) water / cc-pVTZ
    const auto w = testing::water();
    const Basis o4 = load_basis(w, "cc-pvtz");
    const ref::CintEnv env({&o4});
    const std::size_t n4 = o4.nbf();
    const std::string en = "water/cc-pVTZ coulomb_4c", dn = "water/cc-pVTZ coulomb_4c_deriv";
    {
      LcCtx lc(env);
      lc.make_opt(int2e_optimizer);
      deriv_drv_case(c, en, n4 * n4 * n4 * n4, nt, [&](int t, double* out) { bite::coulomb_4c(o4, out, opt_nt(t)); },
                     [&](int t, double* out) { lc_loop_4c(lc, o4, out, t); });
    }
    {
      LcCtx lc(env);
      lc.make_opt(int2e_ip1_optimizer);
      deriv_drv_case(c, dn, 3 * n4 * n4 * n4 * n4, nt, [&](int t, double* out) { bite::coulomb_4c_deriv(o4, out, opt_nt(t)); },
                     [&](int t, double* out) { lc_loop_4c_ip1(lc, o4, out, t); });
    }
    add("drv coulomb_4c_deriv", en, dn);
  }
}

void suite_deriv(Ctx& c) {
  std::vector<DerivPairing> pairing;
  suite_deriv_blocks(c, pairing);
  release_pin();
  std::printf("[deriv] driver part: thread pinning released, 8 threads\n");
  suite_deriv_drivers(c, pairing);
  deriv_cases_jkgrad(c);
  // summary: derivative / energy cost of both libraries
  auto find = [&](const std::string& full) -> const Result* {
    for (const Result& r : c.results)
      if (r.suite + "/" + r.name == full) return &r;
    return nullptr;
  };
  std::printf("\n[deriv] %-34s %11s %11s %7s | %9s %9s\n", "case", "gt ms", "lc ms", "gt/lc", "gt d/E", "lc d/E");
  for (const DerivPairing& p : pairing) {
    const Result* e = find(p.energy);
    const Result* d = find(p.deriv);
    if (!e || !d) continue;
    std::printf("[deriv] %-34s %11.3f %11.3f %7.2f | %9.2f %9.2f\n", p.label.c_str(), d->gt_min * 1e3, d->lc_min * 1e3,
                d->gt_min / d->lc_min, d->gt_min / e->gt_min, d->lc_min / e->lc_min);
  }
  std::fflush(stdout);
}

// suite "contracted": density-contracted drivers (runs only when named; multi-threaded, never pinned)
#include "suite_contracted.hpp"

// suite "scf": ao_values (pinned, vs scalar reference) + SCF drivers at 1/8 threads (runs only when named)
#include "suite_scf.hpp"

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
  std::ifstream f("/proc/cpuinfo");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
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
  std::fprintf(f, "    \"arch_option\": \"%s\",\n    \"build_type\": \"%s\",\n", BITE_BENCH_ARCH, BITE_BENCH_BUILD_TYPE);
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
                 "\"bite_s_min\": %.9e, \"bite_s_median\": %.9e, \"libcint_s_min\": %.9e, "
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
#elif defined(__linux__)
  int saved = -1;
  StderrMute() {
    std::fflush(stderr);
    saved = dup(2);
    const int nul = open("/dev/null", O_WRONLY);
    if (nul >= 0) {
      dup2(nul, 2);
      close(nul);
    }
  }
  ~StderrMute() {
    if (saved >= 0) {
      std::fflush(stderr);
      dup2(saved, 2);
      close(saved);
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
                   "usage: bite_bench --suite <1e|2c|3c|4c|micro|batch|all|mt|contracted|deriv|scf[,..]> --json <file> [--pin <cpu>] [--quick] "
                   "[--filter s] [--min-time s] [--sample-limit s]\n");
      return 2;
    }
  }
  bool pin_ok = false;
  if (pin >= 0) {
    pin_ok = pin_thread(pin);
    if (!pin_ok) std::fprintf(stderr, "warning: could not pin to CPU %d\n", pin);
  }
  auto want_explicit = [&](const char* s) {
    return ("," + suites + ",").find(std::string(",") + s + ",") != std::string::npos;
  };
  auto want = [&](const char* s) { return suites == "all" || want_explicit(s); };
  std::printf("bite_bench: %s | %s | pin=%d%s | %s\n", compiler_string().c_str(), cpu_brand().c_str(), pin,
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
    if (want_explicit("scf")) suite_scf(c);  // releases the pin for its threaded part
    if (want_explicit("deriv")) suite_deriv(c);  // releases the pin for its driver part
    if (want_explicit("mt")) {  // multi-threaded: never pinned, normal priority
      release_pin();
      std::printf("[mt   ] multi-threaded suite: thread pinning released (pin applies to single-thread suites only)\n");
      suite_mt(c);
    }
    if (want_explicit("contracted")) {  // multi-threaded: never pinned, normal priority
      release_pin();
      std::printf("[ctr  ] contracted suite: thread pinning released\n");
      suite_contracted(c);
    }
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
