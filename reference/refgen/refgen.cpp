// gtoint_refgen <output dir>: writes the golden regression data in data/golden (deterministic).
//
// For every data set the gtoint result (public API, same code as the golden tests) is computed too and
// compared with libcint; if they disagree beyond the documented criterion nothing is written and the
// program exits with status 1, so golden data never bakes in an unexplained discrepancy.
//   source libcint      : stored = libcint, criterion |gtoint - libcint| <= 1e-12 + 1e-10 |libcint|
//   source gtoint-self  : stored = gtoint,  sanity    |gtoint - libcint| <= 1e-6 max|block|
// libcint is used for omega < 0 as libcint(0) - libcint(|omega|) (its own erfc kernels are less accurate).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "common/golden_io.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "libcint_adapter.hpp"

using namespace gtoint;
using namespace gtoint::testing;
using namespace gtoint::testing::golden;
namespace fs = std::filesystem;

namespace {

using Vec = std::vector<double>;

constexpr double kStrictAbs = 1e-12, kStrictRel = 1e-10;
constexpr double kSelfRel = 1e-11, kSelfAbs = 1e-13;
constexpr double kSanityRel = 1e-6, kSanityAbs = 1e-13;
constexpr double kBox = 1.2;  // random shell centres in [-kBox, kBox]^3 (bohr)

// --------------------------------------------------------------------------------- results
struct Pending {
  Dataset d;
  Vec values, scale, shells;
  std::vector<std::int64_t> index;
  std::vector<std::size_t> vshape, ishape;
  std::string index_name;  // file name of the (possibly shared) index array
  bool write_index = true;
};

struct Stats {
  double max_abs = 0.0, worst_ratio = 0.0;
  std::size_t n = 0;
  std::string worst_desc;
  void add(double dev, double ratio, const std::string& desc) {
    ++n;
    max_abs = std::max(max_abs, dev);
    if (ratio >= worst_ratio) { worst_ratio = ratio; worst_desc = desc; }
  }
};

std::vector<Pending> g_out;
std::map<std::string, Stats> g_group;  // per group
std::vector<std::string> g_fail;

void fail(const std::string& m) {
  g_fail.push_back(m);
  std::fprintf(stderr, "FAIL: %s\n", m.c_str());
}

std::string gen_dev_string(const Stats& s) {
  char b[96];
  std::snprintf(b, sizeof b, "max_abs=%.2e worst_ratio=%.2e (n=%zu)", s.max_abs, s.worst_ratio, s.n);
  return b;
}

// Check one pair (gtoint g, libcint c) against the criterion of the data set; returns ratio.
double criterion_ratio(const Dataset& d, double g, double c, double block_max) {
  const double dev = std::abs(g - c);
  if (!std::isfinite(dev)) return std::numeric_limits<double>::infinity();
  const double tol = d.source == "libcint" ? kStrictAbs + kStrictRel * std::abs(c) : kSanityRel * block_max + kSanityAbs;
  return dev / tol;
}

// --------------------------------------------------------------------------------- sampling
struct SplitMix {
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  std::uint64_t below(std::uint64_t n) { return next() % n; }  // modulo bias irrelevant here
};

std::vector<std::int64_t> sample_unique(std::uint64_t total, std::size_t n, std::uint64_t seed) {
  std::vector<std::int64_t> v;
  if (n >= total) {
    for (std::uint64_t i = 0; i < total; ++i) v.push_back(static_cast<std::int64_t>(i));
    return v;
  }
  SplitMix r{seed};
  std::set<std::int64_t> s;
  while (s.size() < n) s.insert(static_cast<std::int64_t>(r.below(total)));
  v.assign(s.begin(), s.end());
  return v;
}

// --------------------------------------------------------------------------------- libcint side
ref::RefOp ref_op(const std::string& op) {
  if (op == "overlap") return ref::RefOp::Overlap;
  if (op == "kinetic") return ref::RefOp::Kinetic;
  if (op == "coulomb_3c") return ref::RefOp::Coulomb3c;
  if (op == "overlap_3c") return ref::RefOp::Overlap3c;
  if (op == "coulomb_4c") return ref::RefOp::Coulomb4c;
  throw std::runtime_error("no libcint block op for " + op);
}

template <class F>
Vec with_omega(F&& f, double omega) {  // f(w) -> tensor for w >= 0
  if (omega >= 0.0) return f(omega);
  Vec r = f(0.0);
  const Vec erf = f(-omega);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= erf[i];
  return r;
}

Vec libcint_full(const Dataset& d, const Setup& s) {
  const Basis& b = *s.orb;
  if (d.op == "overlap") return ref::overlap(b);
  if (d.op == "kinetic") return ref::kinetic(b);
  if (d.op == "nuclear") return ref::nuclear(b, s.charges);
  if (d.op == "dipole") return ref::dipole(b, d.origin);
  if (d.op == "second_moment") {
    const Vec full = ref::second_moment(b, d.origin);  // 9 comps xx xy xz yx yy yz zx zy zz
    const std::size_t n2 = b.nbf() * b.nbf();
    Vec r;
    for (std::size_t c : {0, 1, 2, 4, 5, 8}) r.insert(r.end(), full.begin() + c * n2, full.begin() + (c + 1) * n2);
    return r;
  }
  if (d.op == "coulomb_2c") return with_omega([&](double w) { return ref::coulomb_2c(b, w); }, d.omega);
  if (d.op == "coulomb_3c") return with_omega([&](double w) { return ref::coulomb_3c(b, *s.aux, w); }, d.omega);
  if (d.op == "overlap_3c") return ref::overlap_3c(b, *s.aux);
  if (d.op == "coulomb_4c") return with_omega([&](double w) { return ref::coulomb_4c(b, w); }, d.omega);
  throw std::runtime_error("unknown op " + d.op);
}

// libcint block (gtoint layout) for shells given as (basis number, shell) pairs
Vec libcint_block(ref::CintEnv& env, const Dataset& d, const std::pair<int, std::size_t>* sh, std::span<const PointCharge> q) {
  const std::size_t n = static_cast<std::size_t>(arity_of(d.op));
  if (d.op == "nuclear") return env.nuclear_block(sh[0], sh[1], q);
  const ref::RefOp op = ref_op(d.op);
  const bool coul = d.op == "coulomb_3c" || d.op == "coulomb_4c";
  if (!coul || d.omega == 0.0) {
    env.set_omega(0.0);
    return env.block_n(op, sh, n);
  }
  if (d.omega > 0.0) {
    env.set_omega(d.omega);
    Vec r = env.block_n(op, sh, n);
    env.set_omega(0.0);
    return r;
  }
  env.set_omega(0.0);
  Vec r = env.block_n(op, sh, n);
  env.set_omega(-d.omega);
  const Vec e = env.block_n(op, sh, n);
  env.set_omega(0.0);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
  return r;
}

// --------------------------------------------------------------------------------- data-set builders
Dataset make_ds(const std::string& name, const std::string& mol, const std::vector<Atom>& atoms, const std::string& basis,
                const std::string& aux, Angular ang, const std::string& op, const std::string& source) {
  Dataset d;
  d.name = name;
  d.file = name + ".npy";
  d.molecule = mol;
  d.atoms = atoms;
  d.basis = basis;
  d.aux = aux;
  d.angular = ang;
  d.op = op;
  d.source = source;
  if (source == "libcint") {
    d.tol_mode = "elementwise";
    d.tol_abs = kStrictAbs;
    d.tol_rel = kStrictRel;
  } else {
    d.tol_mode = "blockmax";
    d.tol_abs = kSelfAbs;
    d.tol_rel = kSelfRel;
    d.scale_file = name + ".scale.npy";
  }
  if (op == "nuclear") d.charges = "nuclei";
  return d;
}

std::string group_name(const Dataset& d) { return d.source + "/" + d.storage; }

void finish(Pending&& p, const Stats& st) {
  p.d.gen_dev = gen_dev_string(st);
  Stats& g = g_group[group_name(p.d)];
  g.n += st.n;
  g.max_abs = std::max(g.max_abs, st.max_abs);
  if (st.worst_ratio >= g.worst_ratio) { g.worst_ratio = st.worst_ratio; g.worst_desc = p.d.name; }
  std::printf("  %-48s %-22s %s\n", p.d.name.c_str(), group_name(p.d).c_str(), p.d.gen_dev.c_str());
  g_out.push_back(std::move(p));
}

// ---- full tensors (libcint source) ----
void add_full(Dataset d) {
  d.storage = "full";
  const Setup s = make_setup(d);
  Pending p;
  const Vec gt = compute_full(d, s);
  const Vec ci = libcint_full(d, s);
  if (gt.size() != ci.size()) { fail(d.name + ": size mismatch gtoint vs libcint"); return; }
  const std::size_t nb = s.orb->nbf();
  if (d.op == "overlap" || d.op == "kinetic" || d.op == "nuclear") d.shape = {nb, nb};
  else if (d.op == "dipole") d.shape = {3, nb, nb};
  else if (d.op == "second_moment") d.shape = {6, nb, nb};
  else if (d.op == "coulomb_2c") d.shape = {nb, nb};
  else if (d.op == "coulomb_3c" || d.op == "overlap_3c") d.shape = {nb, nb, s.aux->nbf()};
  else d.shape = {nb, nb, nb, nb};
  Stats st;
  for (std::size_t i = 0; i < gt.size(); ++i) {
    const double r = criterion_ratio(d, gt[i], ci[i], 0.0);
    st.add(std::abs(gt[i] - ci[i]), r, std::to_string(i));
    if (r > 1.0 && g_fail.size() < 20)
      fail(d.name + ": element " + std::to_string(i) + " gtoint=" + fmt_g(gt[i]) + " libcint=" + fmt_g(ci[i]));
  }
  p.values = ci;
  p.vshape = d.shape;
  p.d = d;
  finish(std::move(p), st);
}

// ---- sampled elements of molecule-based data sets ----
// source libcint: stored = libcint; gtoint-self: stored = gtoint (+ scale), libcint as sanity check.
void add_sampled(Dataset d, const std::vector<std::int64_t>& index, const std::string& index_name, bool write_index) {
  d.storage = "sampled";
  const Setup s = make_setup(d);
  const int n = arity_of(d.op);
  const auto bases = slot_bases(d, s);
  for (int k = 0; k < n; ++k) d.shape.push_back(bases[k]->nbf());
  d.index_file = index_name;
  d.nsamples = index.size();
  const bool self = d.source == "gtoint-self";

  // libcint environment: basis numbers 0 (orb) and 1 (aux) for 3c
  std::optional<ref::CintEnv> env;
  if (n == 3) env.emplace(std::initializer_list<const Basis*>{&*s.orb, &*s.aux});
  else env.emplace(std::initializer_list<const Basis*>{&*s.orb});
  Vec gtv(index.size()), civ(index.size()), bmax(index.size());
  Engine e(d.angular);
  const auto groups = group_samples(d, s, index);
  Stats st;
  for (const BlockGroup& g : groups) {
    std::array<ShellView, 4> v{};
    std::array<std::pair<int, std::size_t>, 4> sh{};
    for (int k = 0; k < n; ++k) {
      v[k] = bases[k]->shell(g.shell[k]);
      sh[k] = {(n == 3 && k == 2) ? 1 : 0, g.shell[k]};
    }
    const auto gb = eval_block(e, d, s.charges, v.data());
    const Vec cb = libcint_block(*env, d, sh.data(), s.charges);
    if (gb.size() != cb.size()) { fail(d.name + ": block size mismatch"); return; }
    double mx = 0.0;
    for (double x : gb) mx = std::max(mx, std::abs(x));
    for (const auto& [id, pos] : g.samples) {
      gtv[id] = gb[pos];
      civ[id] = cb[pos];
      bmax[id] = mx;
      const double r = criterion_ratio(d, gb[pos], cb[pos], mx);
      st.add(std::abs(gb[pos] - cb[pos]), r, std::to_string(index[id]));
      if (r > 1.0 && g_fail.size() < 20)
        fail(d.name + ": index " + std::to_string(index[id]) + " gtoint=" + fmt_g(gb[pos]) + " libcint=" + fmt_g(cb[pos]) +
             " block max " + fmt_g(mx));
    }
  }
  Pending p;
  p.values = self ? gtv : civ;
  if (self) p.scale = bmax;
  p.index = index;
  p.index_name = index_name;
  p.write_index = write_index;
  p.vshape = {index.size()};
  p.d = d;
  finish(std::move(p), st);
}

// ---- random-shell blocks (gtoint-self) ----
Shell make_random_shell(std::mt19937_64& rng, int l) {
  const int nprim = l <= 1 ? 3 : 2;
  const int ncontr = l <= 1 ? 2 : 1;
  return random_shell(rng, l, nprim, ncontr, kBox);
}

void add_blocks(const std::string& name, const std::string& op, Angular ang, const std::vector<std::vector<int>>& classes,
                std::uint64_t seed) {
  Dataset d = make_ds(name, "random shells", {}, "-", "-", ang, op, "gtoint-self");
  d.storage = "blocks";
  d.samples_per_block = 500;
  d.classes = classes;
  d.shells_file = name + ".shells.npy";
  d.index_file = name + ".idx.npy";
  d.note = "random shells: exponents log-uniform 0.08..60, centres in [-1.2,1.2]^3 bohr, mt19937_64 seed " + std::to_string(seed) +
           "; shell parameters are stored (shells file), the RNG is not needed to use the data";
  std::mt19937_64 rng(seed);
  const std::size_t arity = static_cast<std::size_t>(arity_of(op));
  Pending p;
  std::vector<std::vector<Shell>> blocks;
  for (const auto& cl : classes) {
    std::vector<Shell> sh;
    for (std::size_t a = 0; a < arity; ++a) sh.push_back(make_random_shell(rng, cl[a]));
    for (const Shell& s : sh) pack_shell(p.shells, s);
    blocks.push_back(std::move(sh));
  }
  Stats st;
  Engine e(ang);
  SplitMix pick{seed ^ 0xabcdef12345ULL};
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    std::vector<Basis> bs;
    bs.reserve(arity);
    for (std::size_t a = 0; a < arity; ++a) bs.emplace_back(std::vector<Shell>{blocks[b][a]}, ang);
    std::array<ShellView, 4> v{};
    std::array<std::pair<int, std::size_t>, 4> sh{};
    std::vector<const Basis*> bp;
    for (std::size_t a = 0; a < arity; ++a) { v[a] = bs[a].shell(0); sh[a] = {int(a), 0}; bp.push_back(&bs[a]); }
    ref::CintEnv env = bp.size() == 3 ? ref::CintEnv({bp[0], bp[1], bp[2]}) : ref::CintEnv({bp[0], bp[1], bp[2], bp[3]});
    const auto gb = eval_block(e, d, {}, v.data());
    const Vec cb = libcint_block(env, d, sh.data(), {});
    if (gb.size() != cb.size()) { fail(name + ": block size mismatch"); return; }
    double mx = 0.0;
    for (double x : gb) mx = std::max(mx, std::abs(x));
    const auto pos = sample_unique(gb.size(), d.samples_per_block, pick.next());
    double bdev = 0.0;
    for (std::size_t k = 0; k < gb.size(); ++k) bdev = std::max(bdev, std::abs(gb[k] - cb[k]));
    {
      char buf[160];
      std::snprintf(buf, sizeof buf, "class %zu max|block|=%.3e libcint dev (whole block)/max=%.2e", b, mx, bdev / mx);
      if (std::getenv("REFGEN_VERBOSE")) std::printf("      %s\n", buf);
      if (bdev > kSanityRel * mx + kSanityAbs) fail(name + ": " + buf + " exceeds the 1e-6 sanity bound");
    }
    st.add(bdev, bdev / (kSanityRel * mx + kSanityAbs), "block " + std::to_string(b));
    for (std::int64_t q : pos) {
      p.index.push_back(static_cast<std::int64_t>(b));
      p.index.push_back(q);
      p.values.push_back(gb[static_cast<std::size_t>(q)]);
      p.scale.push_back(mx);
    }
  }
  p.index_name = d.index_file;
  d.nsamples = p.values.size();
  p.vshape = {p.values.size()};
  p.ishape = {p.values.size(), 2};
  p.d = d;
  finish(std::move(p), st);
}

// quartets containing a shell with l >= lmin, nsamples_per_quartet elements each (4c, gtoint-self)
std::vector<std::int64_t> high_l_quartet_index(const Basis& b, std::size_t nquartets, std::size_t per, int lmin, std::uint64_t seed) {
  SplitMix r{seed};
  std::set<std::array<std::size_t, 4>> seen;
  std::set<std::int64_t> idx;
  const std::size_t ns = b.nshell(), nbf = b.nbf();
  while (seen.size() < nquartets) {
    std::array<std::size_t, 4> q;
    bool high = false;
    for (auto& x : q) { x = r.below(ns); high |= b.shell(x).l >= lmin; }
    if (!high || !seen.insert(q).second) continue;
    std::array<ShellView, 4> v;
    std::uint64_t size = 1;
    for (int k = 0; k < 4; ++k) { v[k] = b.shell(q[k]); size *= static_cast<std::uint64_t>(v[k].nfunc); }
    std::set<std::uint64_t> pos;
    while (pos.size() < std::min<std::uint64_t>(per, size)) pos.insert(r.below(size));
    for (std::uint64_t p : pos) {
      std::array<std::size_t, 4> f;
      std::uint64_t rem = p;
      for (int k = 3; k >= 0; --k) { f[k] = v[k].offset + rem % static_cast<std::uint64_t>(v[k].nfunc); rem /= static_cast<std::uint64_t>(v[k].nfunc); }
      idx.insert(static_cast<std::int64_t>(((f[0] * nbf + f[1]) * nbf + f[2]) * nbf + f[3]));
    }
  }
  return {idx.begin(), idx.end()};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: gtoint_refgen <output dir>\n");
    return 2;
  }
  const fs::path outdir = argv[1];
  const auto t0 = std::chrono::steady_clock::now();
  try {
    const std::vector<Atom> water = testing::water();
    const std::vector<Atom> benzene = testing::benzene();
    const std::array<double, 3> origin{0.25, -0.5, 0.75};
    const Angular SPH = Angular::Spherical, CART = Angular::Cartesian;
    const char* LC = "libcint";
    const char* SELF = "gtoint-self";

    // ---------------------------------------------------------------- libcint, strict
    std::printf("== libcint sources, full tensors\n");
    for (Angular ang : {SPH, CART}) {
      const std::string a = ang == SPH ? "sph" : "cart";
      for (const char* op : {"overlap", "kinetic", "nuclear", "dipole", "second_moment"}) {
        Dataset d = make_ds("water_svp_" + a + "_" + op, "water", water, "def2-svp", "-", ang, op, LC);
        if (std::string(op) == "dipole" || std::string(op) == "second_moment") d.origin = origin;
        add_full(d);
      }
    }
    for (double w : {0.0, 0.3, -0.3}) {
      const std::string nm = w == 0.0 ? "" : (w > 0 ? "_wp0.3" : "_wm0.3");
      Dataset d = make_ds("water_jkfit_sph_coulomb_2c" + nm, "water", water, "def2-universal-jkfit", "-", SPH, "coulomb_2c", LC);
      d.omega = w;
      add_full(d);
    }
    add_full(make_ds("water_svp_jkfit_sph_coulomb_3c", "water", water, "def2-svp", "def2-universal-jkfit", SPH, "coulomb_3c", LC));
    add_full(make_ds("water_svp_jkfit_sph_overlap_3c", "water", water, "def2-svp", "def2-universal-jkfit", SPH, "overlap_3c", LC));
    for (Angular ang : {SPH, CART})
      add_full(make_ds(std::string("water_sto3g_") + (ang == SPH ? "sph" : "cart") + "_coulomb_4c", "water", water, "sto-3g", "-", ang,
                       "coulomb_4c", LC));
    for (const char* op : {"overlap", "kinetic", "nuclear"})
      add_full(make_ds(std::string("benzene_svp_sph_") + op, "benzene", benzene, "def2-svp", "-", SPH, op, LC));

    std::printf("== libcint sources, sampled elements\n");
    {
      // water 3c (ab|P): omega variants (sampled)
      Dataset base = make_ds("water_svp_jkfit_sph_coulomb_3c_samp", "water", water, "def2-svp", "def2-universal-jkfit", SPH, "coulomb_3c", LC);
      const Setup s = make_setup(base);
      const auto idx = sample_unique(static_cast<std::uint64_t>(s.orb->nbf()) * s.orb->nbf() * s.aux->nbf(), 5000, 101);
      const std::string iname = "water_svp_jkfit_sph_coulomb_3c_samp.idx.npy";
      bool first = true;
      for (double w : {0.3, -0.3}) {
        Dataset d = base;
        d.omega = w;
        d.name += w > 0 ? "_wp0.3" : "_wm0.3";
        d.file = d.name + ".npy";
        add_sampled(d, idx, iname, first);
        first = false;
      }
    }
    {
      Dataset base = make_ds("water_svp_sph_coulomb_4c_samp", "water", water, "def2-svp", "-", SPH, "coulomb_4c", LC);
      const Setup s = make_setup(base);
      const std::uint64_t nb = s.orb->nbf();
      const auto idx = sample_unique(nb * nb * nb * nb, 20000, 202);
      const std::string iname = "water_svp_sph_coulomb_4c_samp.idx.npy";
      bool first = true;
      for (double w : {0.0, 0.3, -0.3}) {
        Dataset d = base;
        d.omega = w;
        if (w != 0.0) d.name += w > 0 ? "_wp0.3" : "_wm0.3";
        d.file = d.name + ".npy";
        add_sampled(d, idx, iname, first);
        first = false;
      }
    }
    {
      Dataset d = make_ds("benzene_svp_jkfit_sph_coulomb_3c_samp", "benzene", benzene, "def2-svp", "def2-universal-jkfit", SPH, "coulomb_3c", LC);
      const Setup s = make_setup(d);
      const auto idx = sample_unique(static_cast<std::uint64_t>(s.orb->nbf()) * s.orb->nbf() * s.aux->nbf(), 20000, 303);
      add_sampled(d, idx, d.name + ".idx.npy", true);
    }
    {
      Dataset d = make_ds("benzene_svp_sph_coulomb_4c_samp", "benzene", benzene, "def2-svp", "-", SPH, "coulomb_4c", LC);
      const Setup s = make_setup(d);
      const std::uint64_t nb = s.orb->nbf();
      const auto idx = sample_unique(nb * nb * nb * nb, 10000, 404);
      add_sampled(d, idx, d.name + ".idx.npy", true);
    }

    // ---------------------------------------------------------------- gtoint-self, high angular momentum
    std::printf("== gtoint-self sources (libcint sanity bound 1e-6 max|block|)\n");
    {
      Dataset base = make_ds("water_pv6z_sph_overlap_samp", "water", water, "cc-pv6z", "-", SPH, "overlap", SELF);
      const Setup s = make_setup(base);
      const auto idx = sample_unique(static_cast<std::uint64_t>(s.orb->nbf()) * s.orb->nbf(), 20000, 505);
      const std::string iname = "water_pv6z_sph_1e_samp.idx.npy";
      bool first = true;
      for (const char* op : {"overlap", "kinetic", "nuclear"}) {
        Dataset d = make_ds(std::string("water_pv6z_sph_") + op + "_samp", "water", water, "cc-pv6z", "-", SPH, op, SELF);
        add_sampled(d, idx, iname, first);
        first = false;
      }
    }
    {
      Dataset d = make_ds("water_pv6z_rifit_sph_coulomb_3c_samp", "water", water, "cc-pv6z", "cc-pv6z-rifit", SPH, "coulomb_3c", SELF);
      const Setup s = make_setup(d);
      const auto idx = sample_unique(static_cast<std::uint64_t>(s.orb->nbf()) * s.orb->nbf() * s.aux->nbf(), 5000, 606);
      add_sampled(d, idx, d.name + ".idx.npy", true);
    }
    {
      Dataset d = make_ds("water_pv6z_sph_coulomb_4c_samp", "water", water, "cc-pv6z", "-", SPH, "coulomb_4c", SELF);
      d.note = "400 shell quartets containing at least one g/h/i shell, 5 random elements each";
      const Setup s = make_setup(d);
      const auto idx = high_l_quartet_index(*s.orb, 400, 5, 4, 707);
      add_sampled(d, idx, d.name + ".idx.npy", true);
    }
    {
      const std::vector<std::vector<int>> c3 = {{0, 0, 0}, {1, 0, 1}, {1, 1, 2}, {2, 1, 3}, {2, 2, 2}, {3, 2, 4}, {3, 3, 5},
                                                {4, 3, 6}, {4, 4, 6}, {5, 4, 7}, {5, 5, 7}, {6, 6, 8}, {6, 0, 8}, {0, 6, 8}};
      // libcint's 3-centre overlap loses accuracy quickly with L (docs/libcint_accuracy_notes.md): lower L here
      std::vector<std::vector<int>> c3o = c3;
      c3o[9] = {5, 4, 5};
      c3o[10] = {5, 5, 5};
      c3o[11] = {6, 6, 4};
      c3o[12] = {6, 0, 6};
      c3o[13] = {0, 6, 6};
      const std::vector<std::vector<int>> c4 = {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 1, 2, 1}, {2, 2, 2, 2}, {3, 2, 3, 2},
                                                {3, 3, 3, 3}, {4, 3, 2, 1}, {4, 4, 2, 2}, {4, 4, 4, 4}, {5, 5, 3, 3},
                                                {5, 4, 5, 4}, {6, 6, 6, 6}, {6, 0, 6, 0}, {6, 6, 0, 0}};
      std::uint64_t seed = 1000;
      for (Angular ang : {SPH, CART}) {
        const std::string a = ang == SPH ? "sph" : "cart";
        add_blocks("random_3c_coulomb_" + a, "coulomb_3c", ang, c3, ++seed);
        add_blocks("random_3c_overlap_" + a, "overlap_3c", ang, c3o, ++seed);
        add_blocks("random_4c_coulomb_" + a, "coulomb_4c", ang, c4, ++seed);
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gtoint_refgen: exception: %s\n", e.what());
    return 1;
  }

  std::printf("\n== agreement gtoint vs libcint at generation time (per group)\n");
  for (const auto& [k, s] : g_group)
    std::printf("  %-24s n=%-9zu max_abs_dev=%.3e worst criterion ratio=%.3e (%s)\n", k.c_str(), s.n, s.max_abs,
                s.worst_ratio, s.worst_desc.c_str());
  if (!g_fail.empty()) {
    std::fprintf(stderr, "\ngtoint_refgen: REFUSING to write golden data: gtoint and libcint disagree beyond the criterion "
                         "(%zu failure(s), first ones listed above)\n", g_fail.size());
    return 1;
  }

  // ---------------------------------------------------------------- write
  fs::create_directories(outdir);
  for (const auto& e : fs::directory_iterator(outdir))
    if (e.path().extension() == ".npy" || e.path().filename() == "manifest.txt") fs::remove(e.path());
  std::vector<Dataset> ds;
  for (const Pending& p : g_out) {
    write_npy(outdir / p.d.file, p.values, p.vshape);
    if (!p.d.scale_file.empty()) write_npy(outdir / p.d.scale_file, p.scale, p.vshape);
    if (!p.d.index_file.empty() && p.write_index)
      write_npy(outdir / p.d.index_file, p.index, p.ishape.empty() ? std::vector<std::size_t>{p.index.size()} : p.ishape);
    if (!p.d.shells_file.empty()) write_npy(outdir / p.d.shells_file, p.shells, {p.shells.size()});
    ds.push_back(p.d);
  }
  {
    std::ofstream m(outdir / "manifest.txt", std::ios::binary);
    m << manifest_text(ds);
  }
  std::uintmax_t total = 0;
  for (const auto& e : fs::directory_iterator(outdir)) total += e.file_size();
  std::printf("\nwrote %zu data sets, %.2f MB, to %s (%.1f s)\n", ds.size(), total / 1048576.0, outdir.string().c_str(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}
