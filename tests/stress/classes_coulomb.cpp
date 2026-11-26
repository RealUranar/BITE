// gtoint_stress: Coulomb classes (a|b), (ab|c), (ab|cd) incl. erf / erfc, all entry points.
#include <array>
#include <numeric>
#include <span>
#include <vector>

#include "gtoint/engine.hpp"
#include "integrals/kernels.hpp"
#include "oracle/kernels.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"
#include "oracle_util.hpp"

namespace stress {
namespace {

namespace K = gtoint::kernel;
namespace O = gtoint::oracle;

double pick_omega(Rng& r) { return r.pick(omega_set()); }

/// erfc is computed as full - erf (md/hermite.hpp, as in libcint): its absolute rounding error is ~1e-16 of the
/// FULL-RANGE (1/r) integral, which can exceed the erfc block and even its Schwarz bound by many orders
/// (|omega|^2 >> alpha, or distant centres where erfc is exponentially small). Every erfc check therefore uses
/// a scale of at least 1e-4 of the 1/r Schwarz scale (cx.floor_scale, set per case); |omega| >= 5 is in
/// addition tracked as separate routes with a looser tolerance.
void tag_omega(Ctx& cx, double w) {
  if (w <= -5.0) {
    cx.suffix = "@erfc-big";
    cx.suffix_tol = 1e-6;
  }
}

/// --dump: cartesian blocks of library and oracle with the same coefficients (+ spherical blocks)
template <class LibF, class OrcF>
void dump_case(Ctx& cx, std::initializer_list<ShellView> sv, Angular ang, double w, double scale, const double* got,
               const double* ref, std::size_t n, LibF lib, OrcF orc) {
  if (cx.opt->dump.empty()) return;
  Dump d(cx.opt->dump);
  d.line("class " + cx.cls);
  std::ostringstream os;
  os.precision(17);
  os << "omega " << w;
  d.line(os.str());
  std::size_t nc = 1;
  for (const ShellView& s : sv) {
    d.shell(s);
    nc *= static_cast<std::size_t>(ndim(s, Angular::Cartesian));
  }
  std::ostringstream sc;
  sc.precision(17);
  sc << "scale " << scale;
  d.line(sc.str());
  std::vector<double> lc(nc), oc(nc);
  lib(Angular::Cartesian, lc.data());
  orc(Angular::Cartesian, oc.data());
  d.block("block", "lib", lc.data(), nc);
  d.block("block", "oracle", oc.data(), nc);
  if (ang == Angular::Spherical) {
    d.block("sphblock", "lib", got, n);
    d.block("sphblock", "oracle", ref, n);
    bool done[11] = {};
    for (const ShellView& s : sv)
      if (!done[s.l]) {
        done[s.l] = true;
        d.c2s(s.l);
      }
  }
}

std::string omega_desc(double w) {
  std::ostringstream os;
  os << " omega " << w;
  return os.str();
}

std::size_t dprod(const std::vector<int>& d) {
  std::size_t s = 1;
  for (int x : d) s *= static_cast<std::size_t>(x);
  return s;
}

double diag_max_sq(const std::vector<double>& x, int n) {
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[static_cast<std::size_t>(i) * n + i]));
  return m;
}

/// max over the diagonal of (ab|ab) by the library diag entry (cross-checked in coulomb_4c)
double pair_diag_max(const ShellView& a, const ShellView& b, Angular ang, double omega) {
  K::Workspace ws;
  const K::ShellPairData ab = K::make_shell_pair_data(a, b, ang, ws, 0.0);
  std::vector<double> d(static_cast<std::size_t>(ab.nrows));
  K::coulomb_4c_diag(ab, omega, ws, d.data());
  return max_abs(d.data(), d.size());
}
double one_diag_max(const ShellView& a, Angular ang, double omega) {
  O::Workspace ows;
  const int n = ndim(a, ang);
  std::vector<double> x(static_cast<std::size_t>(n) * n);
  O::coulomb_2c(a, a, omega, ang, ows, x.data());
  return diag_max_sq(x, n);
}

// ============================================================================================
// (a|b)
// ============================================================================================
void case_2c(Ctx& cx, Rng& r) {
  GenParams gp;
  gp.maxl = cx.opt->maxl;
  gp.arity = 2;
  gp.max_block = 1e5;
  const Tuple t = random_tuple(r, 2, gp);
  const double w = pick_omega(r);
  cx.desc = t.desc + omega_desc(w);
  tag_omega(cx, w);
  cx.cond_tol = conditioning_tol(t.sh);
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1);
  const int na = ndim(a, t.ang), nb = ndim(b, t.ang);
  const std::size_t n = static_cast<std::size_t>(na) * nb;
  const int L = a.l + b.l;
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> ref(n), got(n), x(n);
  cx.abs_scale_fn = [a, b, w]() {
    AbsViews av{a, b};
    std::vector<double> o(cart_size(av.v));
    O::Workspace ow;
    O::coulomb_2c(av.v[0], av.v[1], w, Angular::Cartesian, ow, o.data());
    return max_abs(o.data(), o.size());
  };
  const double floor = oracle_block([&](Angular g, double* o) { O::coulomb_2c(a, b, w, g, ows, o); }, {a, b}, 1, t.ang,
                                    ref.data());
  const double scale =
      std::max({std::sqrt(one_diag_max(a, t.ang, w) * one_diag_max(b, t.ang, w)), max_abs(ref.data(), n), floor});
  if (w < 0) cx.floor_scale = 1e-4 * std::sqrt(one_diag_max(a, t.ang, 0.0) * one_diag_max(b, t.ang, 0.0));
  if (w < 0) {  // the full-range block itself (its Schwarz factors can underflow while the block does not)
    std::vector<double> fb(n);
    K::coulomb_2c(a, b, 0.0, t.ang, ws, fb.data());
    cx.floor_scale = std::max(cx.floor_scale, 1e-4 * max_abs(fb.data(), n));
  }
  K::coulomb_2c(a, b, w, t.ang, ws, got.data());
  cx.check("sv-oracle", L, got.data(), ref.data(), n, scale);
  dump_case(
      cx, {a, b}, t.ang, w, scale, got.data(), ref.data(), n,
      [&](Angular g, double* o) { K::coulomb_2c(a, b, w, g, ws, o); },
      [&](Angular g, double* o) { O::coulomb_2c(a, b, w, g, ows, o); });
  {
    K::Workspace::Scope s(ws);
    const K::ShellPairData da = K::make_one_centre_data(a, t.ang, ws, r.chance(0.5));
    const K::ShellPairData db = K::make_one_centre_data(b, t.ang, ws, r.chance(0.5));
    K::coulomb_2c(da, db, w, ws, x.data());
    cx.check("pd-oracle", L, x.data(), ref.data(), n, scale);
  }
  Engine eng(t.ang);
  auto e = eng.coulomb(a, b, w);
  cx.check("engine-oracle", L, e.data(), ref.data(), n, scale);
  // transpose
  K::coulomb_2c(b, a, w, t.ang, ws, x.data());
  std::vector<double> tr(n);
  for (int i = 0; i < na; ++i)
    for (int j = 0; j < nb; ++j) tr[static_cast<std::size_t>(i) * nb + j] = x[static_cast<std::size_t>(j) * na + i];
  cx.check("perm", L, tr.data(), got.data(), n, scale);
  // erf + erfc = full
  if (w != 0.0) {
    std::vector<double> f(n), c(n);
    K::coulomb_2c(a, b, 0.0, t.ang, ws, f.data());
    K::coulomb_2c(a, b, -w, t.ang, ws, c.data());
    for (std::size_t i = 0; i < n; ++i) c[i] += got[i];
    const double fs = std::sqrt(one_diag_max(a, t.ang, 0.0) * one_diag_max(b, t.ang, 0.0));
    cx.check("erf+erfc", L, c.data(), f.data(), n, std::max(fs, max_abs(f.data(), n)));
  }
  if (t.ang == Angular::Spherical) {
    const Basis rs = make_basis(t.sh, Angular::Spherical, Normalization::Raw);
    const Basis rc = make_basis(t.sh, Angular::Cartesian, Normalization::Raw);
    const ShellView ca = rc.shell(0), cb = rc.shell(1);
    std::vector<double> cart(static_cast<std::size_t>(ndim(ca, Angular::Cartesian)) * ndim(cb, Angular::Cartesian)), s(n), trs(n);
    K::coulomb_2c(ca, cb, w, Angular::Cartesian, ws, cart.data());
    K::coulomb_2c(rs.shell(0), rs.shell(1), w, Angular::Spherical, ws, s.data());
    const int l[2] = {a.l, b.l}, k[2] = {a.ncontr, b.ncontr};
    O::cart_to_sph(1, l, k, cart.data(), trs.data(), ows);
    const double sc = std::sqrt(one_diag_max(rs.shell(0), Angular::Spherical, w) *
                                one_diag_max(rs.shell(1), Angular::Spherical, w));
    cx.check("cart2sph", L, s.data(), trs.data(), n, std::max({sc, max_abs(trs.data(), n), max_abs(cart.data(), cart.size())}));
  }
}

// ============================================================================================
// (ab|c)
// ============================================================================================
const std::vector<int>& list_lengths() {
  static const std::vector<int> v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33};
  return v;
}

void case_3c(Ctx& cx, Rng& r) {
  GenParams gp;
  gp.maxl = cx.opt->maxl;
  gp.arity = 3;
  gp.max_block = 3e5;
  const Tuple t = random_tuple(r, 3, gp);
  const double w = pick_omega(r);
  cx.desc = t.desc + omega_desc(w);
  tag_omega(cx, w);
  cx.cond_tol = conditioning_tol(t.sh);
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1), c = bs.shell(2);
  const std::vector<int> dims = {ndim(a, t.ang), ndim(b, t.ang), ndim(c, t.ang)};
  const std::size_t n = dprod(dims);
  const int L = a.l + b.l + c.l;
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> ref(n), got(n), x(n);
  cx.abs_scale_fn = [a, b, c, w]() {
    AbsViews av{a, b, c};
    std::vector<double> o(cart_size(av.v));
    O::Workspace ow;
    O::coulomb_3c(av.v[0], av.v[1], av.v[2], w, Angular::Cartesian, ow, o.data());
    return max_abs(o.data(), o.size());
  };
  const double floor = oracle_block([&](Angular g, double* o) { O::coulomb_3c(a, b, c, w, g, ows, o); }, {a, b, c}, 1,
                                    t.ang, ref.data());
  const double scale =
      std::max({std::sqrt(pair_diag_max(a, b, t.ang, w) * one_diag_max(c, t.ang, w)), max_abs(ref.data(), n), floor});
  if (w < 0) cx.floor_scale = 1e-4 * std::sqrt(pair_diag_max(a, b, t.ang, 0.0) * one_diag_max(c, t.ang, 0.0));
  if (w < 0) {
    std::vector<double> fb(n);
    K::coulomb_3c(a, b, c, 0.0, t.ang, ws, fb.data());
    cx.floor_scale = std::max(cx.floor_scale, 1e-4 * max_abs(fb.data(), n));
  }
  K::coulomb_3c(a, b, c, w, t.ang, ws, got.data());
  cx.check("sv-oracle", L, got.data(), ref.data(), n, scale);
  dump_case(
      cx, {a, b, c}, t.ang, w, scale, got.data(), ref.data(), n,
      [&](Angular g, double* o) { K::coulomb_3c(a, b, c, w, g, ws, o); },
      [&](Angular g, double* o) { O::coulomb_3c(a, b, c, w, g, ows, o); });
  {
    K::Workspace::Scope s(ws);
    const bool thr0 = r.chance(0.3);
    const K::ShellPairData ab = thr0 ? K::make_shell_pair_data(a, b, t.ang, ws, 0.0) : K::make_shell_pair_data(a, b, t.ang, ws);
    K::coulomb_3c(ab, c, w, ws, x.data());
    cx.check("pd-view", L, x.data(), ref.data(), n, scale);
    const K::ShellPairData c1 = K::make_one_centre_data(c, t.ang, ws, r.chance(0.3));
    K::coulomb_3c(ab, c1, w, ws, x.data());
    cx.check("pd-one", L, x.data(), ref.data(), n, scale);
    // list entry: random other auxiliary shells, random position of c, random row stride
    const int len = r.pick(list_lengths());
    const int pos = r.i(0, len - 1);
    std::vector<Shell> others;
    GenParams go = gp;
    go.arity = 1;
    go.max_block = 200;
    for (int i = 0; i < len; ++i) {
      if (i == pos) {
        others.push_back(t.sh[2]);
        continue;
      }
      const int choice = r.i(0, 3);
      if (choice == 0) {
        others.push_back(t.sh[2]);  // duplicates of c
      } else {
        Vec3 cc = choice == 1 ? t.sh[2].center : Vec3{r.u(-5, 5), r.u(-5, 5), r.u(-5, 5)};
        others.push_back(random_shell(r, random_l(r, std::min(gp.maxl, 4)), go, cc));
      }
    }
    const Basis lb = make_basis(others, t.ang, t.norm);
    std::vector<K::ShellPairData> ones;
    for (std::size_t i = 0; i < lb.nshell(); ++i) ones.push_back(K::make_one_centre_data(lb.shell(i), t.ang, ws));
    std::vector<const K::ShellPairData*> ptr;
    std::vector<std::size_t> off;
    std::size_t col = static_cast<std::size_t>(r.i(0, 3));
    for (std::size_t i = 0; i < ones.size(); ++i) {
      ptr.push_back(&ones[i]);
      off.push_back(col);
      col += static_cast<std::size_t>(ndim(lb.shell(i), t.ang)) + static_cast<std::size_t>(r.chance(0.2) ? 1 : 0);
    }
    const std::size_t ldo = col + static_cast<std::size_t>(r.i(0, 2));
    const std::size_t rows = static_cast<std::size_t>(dims[0]) * dims[1];
    std::vector<double> big(rows * ldo, 1234.5);
    K::coulomb_3c(ab, std::span<const K::ShellPairData* const>(ptr), off.data(), ldo, w, ws, big.data());
    const std::size_t nc = static_cast<std::size_t>(dims[2]);
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t j = 0; j < nc; ++j) x[row * nc + j] = big[row * ldo + off[pos] + j];
    cx.check("list", L, x.data(), ref.data(), n, scale);
    // untouched gaps
    std::vector<char> owned(ldo, 0);
    for (std::size_t i = 0; i < ones.size(); ++i)
      for (int j = 0; j < ndim(lb.shell(i), t.ang); ++j) owned[off[i] + j] = 1;
    bool gaps_ok = true;
    for (std::size_t row = 0; row < rows && gaps_ok; ++row)
      for (std::size_t j = 0; j < ldo; ++j)
        if (!owned[j] && big[row * ldo + j] != 1234.5) {
          gaps_ok = false;
          break;
        }
    cx.expect("list-gaps", gaps_ok, "list kernel wrote outside its blocks (len " + std::to_string(len) + ")");
    // single-entry list must be bit-identical to the same entry in a long list (documented)
    {
      std::vector<double> one(rows * nc);
      const K::ShellPairData* p1[1] = {&ones[static_cast<std::size_t>(pos)]};
      const std::size_t o1[1] = {0};
      K::coulomb_3c(ab, std::span<const K::ShellPairData* const>(p1, 1), o1, nc, w, ws, one.data());
      cx.check("list-composition", L, one.data(), x.data(), n, scale, 0.0);
    }
  }
  // Engine (twice: cached pair; then with a different pair in between)
  {
    Engine eng(t.ang);
    auto e1 = eng.coulomb(a, b, c, w);
    std::vector<double> v1(e1.begin(), e1.end());
    cx.check("engine-oracle", L, v1.data(), ref.data(), n, scale);
    (void)eng.coulomb(b, a, c, w);
    auto e2 = eng.coulomb(a, b, c, w);
    cx.check("engine-cache", L, e2.data(), v1.data(), n, scale, 0.0);
  }
  // a <-> b
  K::coulomb_3c(b, a, c, w, t.ang, ws, x.data());
  {
    const std::vector<double> xp = permute_axes(x, {dims[1], dims[0], dims[2]}, {1, 0, 2});
    cx.check("perm-ab", L, xp.data(), got.data(), n, scale);
  }
  if (w != 0.0) {
    std::vector<double> f(n), cc(n);
    K::coulomb_3c(a, b, c, 0.0, t.ang, ws, f.data());
    K::coulomb_3c(a, b, c, -w, t.ang, ws, cc.data());
    for (std::size_t i = 0; i < n; ++i) cc[i] += got[i];
    const double fs = std::sqrt(pair_diag_max(a, b, t.ang, 0.0) * one_diag_max(c, t.ang, 0.0));
    cx.check("erf+erfc", L, cc.data(), f.data(), n, std::max(fs, max_abs(f.data(), n)));
  }
  if (t.ang == Angular::Spherical) {
    const Basis rs = make_basis(t.sh, Angular::Spherical, Normalization::Raw);
    const Basis rc = make_basis(t.sh, Angular::Cartesian, Normalization::Raw);
    std::vector<double> cart(static_cast<std::size_t>(ndim(rc.shell(0), Angular::Cartesian)) *
                             ndim(rc.shell(1), Angular::Cartesian) * ndim(rc.shell(2), Angular::Cartesian));
    std::vector<double> s(n), trs(n);
    K::coulomb_3c(rc.shell(0), rc.shell(1), rc.shell(2), w, Angular::Cartesian, ws, cart.data());
    K::coulomb_3c(rs.shell(0), rs.shell(1), rs.shell(2), w, Angular::Spherical, ws, s.data());
    const int l[3] = {a.l, b.l, c.l}, k[3] = {a.ncontr, b.ncontr, c.ncontr};
    O::cart_to_sph(1, l, k, cart.data(), trs.data(), ows);
    const double sc = std::sqrt(pair_diag_max(rs.shell(0), rs.shell(1), Angular::Spherical, w) *
                                one_diag_max(rs.shell(2), Angular::Spherical, w));
    cx.check("cart2sph", L, s.data(), trs.data(), n, std::max({sc, max_abs(trs.data(), n), max_abs(cart.data(), cart.size())}));
  }
}

// ============================================================================================
// (ab|cd)
// ============================================================================================
void case_4c(Ctx& cx, Rng& r) {
  GenParams gp;
  gp.maxl = cx.opt->maxl;
  gp.arity = 4;
  gp.max_block = 2e5;
  gp.maxprim = 8;
  const Tuple t = random_tuple(r, 4, gp);
  const double w = pick_omega(r);
  cx.desc = t.desc + omega_desc(w);
  tag_omega(cx, w);
  cx.cond_tol = conditioning_tol(t.sh);
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  const ShellView s[4] = {bs.shell(0), bs.shell(1), bs.shell(2), bs.shell(3)};
  const std::vector<int> dims = {ndim(s[0], t.ang), ndim(s[1], t.ang), ndim(s[2], t.ang), ndim(s[3], t.ang)};
  const std::size_t n = dprod(dims);
  const int L = t.Ltot();
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> ref(n), got(n), x(n);
  // oracle only where its cost is acceptable
  double nprimq = 1;
  for (const Shell& q : t.sh) nprimq *= static_cast<double>(q.exponents.size());
  const bool use_oracle = nprimq * std::pow(static_cast<double>(L + 1), 3) < 4e7 || cx.opt->only_case >= 0;
  const double sab = pair_diag_max(s[0], s[1], t.ang, w), scd = pair_diag_max(s[2], s[3], t.ang, w);
  cx.abs_scale_fn = [s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], w]() {
    AbsViews av{s0, s1, s2, s3};
    std::vector<double> o(cart_size(av.v));
    K::Workspace kw;  // library kernel (the oracle is too slow here); a magnitude, not a reference
    K::coulomb_4c(av.v[0], av.v[1], av.v[2], av.v[3], w, Angular::Cartesian, kw, o.data());
    return max_abs(o.data(), o.size());
  };
  K::coulomb_4c(s[0], s[1], s[2], s[3], w, t.ang, ws, got.data());
  double scale = std::max(std::sqrt(sab * scd), max_abs(got.data(), n));
  if (w < 0)
    cx.floor_scale = 1e-4 * std::sqrt(pair_diag_max(s[0], s[1], t.ang, 0.0) * pair_diag_max(s[2], s[3], t.ang, 0.0));
  if (w < 0) {
    std::vector<double> fb(n);
    K::coulomb_4c(s[0], s[1], s[2], s[3], 0.0, t.ang, ws, fb.data());
    cx.floor_scale = std::max(cx.floor_scale, 1e-4 * max_abs(fb.data(), n));
  }
  if (use_oracle) {
    const double floor =
        oracle_block([&](Angular g, double* o) { O::coulomb_4c(s[0], s[1], s[2], s[3], w, g, ows, o); },
                     {s[0], s[1], s[2], s[3]}, 1, t.ang, ref.data());
    scale = std::max({scale, max_abs(ref.data(), n), floor});
    cx.check("sv-oracle", L, got.data(), ref.data(), n, scale);
    dump_case(
        cx, {s[0], s[1], s[2], s[3]}, t.ang, w, scale, got.data(), ref.data(), n,
        [&](Angular g, double* o) { K::coulomb_4c(s[0], s[1], s[2], s[3], w, g, ws, o); },
        [&](Angular g, double* o) { O::coulomb_4c(s[0], s[1], s[2], s[3], w, g, ows, o); });
  } else {
    ref = got;
  }
  {
    K::Workspace::Scope sc(ws);
    const K::ShellPairData ab = K::make_shell_pair_data(s[0], s[1], t.ang, ws);
    const K::ShellPairData cd = K::make_shell_pair_data(s[2], s[3], t.ang, ws);
    K::coulomb_4c(ab, cd, w, ws, x.data());
    cx.check("pd", L, x.data(), ref.data(), n, scale);
    const K::ShellPairData ab0 = K::make_shell_pair_data(s[0], s[1], t.ang, ws, 0.0);
    const K::ShellPairData cd0 = K::make_shell_pair_data(s[2], s[3], t.ang, ws, 0.0);
    K::coulomb_4c(ab0, cd0, w, ws, x.data(), 0.0);
    cx.check("pd-noscreen", L, x.data(), ref.data(), n, scale);
    // Schwarz diagonal of the bra pair vs the diagonal of the full (ab|ab) block
    const std::size_t nr = static_cast<std::size_t>(ab0.nrows);
    if (nr * nr <= 3e6) {
      // second-chance scale of THIS block: (ab|ab) with |coefficients|
      auto saved_fn = cx.abs_scale_fn;
      const double saved = cx.abs_scale;
      cx.abs_scale = -1.0;
      cx.abs_scale_fn = [s0 = s[0], s1 = s[1], w]() {
        AbsViews av{s0, s1, s0, s1};
        std::vector<double> o(cart_size(av.v));
        K::Workspace kw;
        K::coulomb_4c(av.v[0], av.v[1], av.v[2], av.v[3], w, Angular::Cartesian, kw, o.data());
        return max_abs(o.data(), o.size());
      };
      struct Restore {
        Ctx& c;
        std::function<double()> f;
        double v;
        ~Restore() {
          c.abs_scale_fn = f;
          c.abs_scale = v;
        }
      } restore{cx, saved_fn, saved};
      std::vector<double> full(nr * nr), dg(nr), fd(nr);
      K::coulomb_4c(ab0, ab0, w, ws, full.data(), 0.0);
      K::coulomb_4c_diag(ab0, w, ws, dg.data());
      for (std::size_t i = 0; i < nr; ++i) fd[i] = full[i * nr + i];
      cx.check("diag", s[0].l * 2 + s[1].l * 2, dg.data(), fd.data(), nr, std::max(sab, max_abs(fd.data(), nr)));
      bool nonneg = true;
      for (double v : dg) nonneg &= v >= -1e-14 * sab;
      cx.expect("diag-nonneg", nonneg, "negative Schwarz diagonal");
      if (use_oracle && nr * nr <= 2e5) {
        std::vector<double> of(nr * nr);
        const double fl = oracle_block([&](Angular g, double* o) { O::coulomb_4c(s[0], s[1], s[0], s[1], w, g, ows, o); },
                                       {s[0], s[1], s[0], s[1]}, 1, t.ang, of.data());
        for (std::size_t i = 0; i < nr; ++i) fd[i] = of[i * nr + i];
        cx.check("diag-oracle", s[0].l * 2 + s[1].l * 2, dg.data(), fd.data(), nr, std::max({sab, max_abs(fd.data(), nr), fl}));
        if (!cx.opt->dump.empty()) {  // (ab|ab): library (full kernel) and oracle blocks for hp_ref.py
          dump_case(cx, {s[0], s[1], s[0], s[1]}, t.ang, w, sab, full.data(), of.data(), nr * nr,
                    [&](Angular g, double* o) { K::coulomb_4c(s[0], s[1], s[0], s[1], w, g, ws, o); },
                    [&](Angular g, double* o) { O::coulomb_4c(s[0], s[1], s[0], s[1], w, g, ows, o); });
        }
      }
    }
  }
  {
    Engine eng(t.ang);
    auto e = eng.coulomb(s[0], s[1], s[2], s[3], w);
    cx.check("engine", L, e.data(), ref.data(), n, scale);
  }
  // 8 permutations: (ab|cd) (ba|cd) (ab|dc) (ba|dc) (cd|ab) (dc|ab) (cd|ba) (dc|ba)
  static const int perms[8][4] = {{0, 1, 2, 3}, {1, 0, 2, 3}, {0, 1, 3, 2}, {1, 0, 3, 2},
                                  {2, 3, 0, 1}, {3, 2, 0, 1}, {2, 3, 1, 0}, {3, 2, 1, 0}};
  const int np = cx.opt->smoke ? 3 : 8;
  for (int pi = 1; pi < np; ++pi) {
    const int* p = perms[pi];
    std::vector<double> y(n);
    K::coulomb_4c(s[p[0]], s[p[1]], s[p[2]], s[p[3]], w, t.ang, ws, y.data());
    // y has axes (p0, p1, p2, p3); bring back to (0,1,2,3): out axis j = in axis inv[j]
    int inv[4];
    for (int j = 0; j < 4; ++j) inv[p[j]] = j;
    const std::vector<double> yb = permute_axes(y, {dims[p[0]], dims[p[1]], dims[p[2]], dims[p[3]]},
                                                {inv[0], inv[1], inv[2], inv[3]});
    cx.check("perm", L, yb.data(), ref.data(), n, scale);
  }
  if (w != 0.0) {
    std::vector<double> f(n), c(n);
    K::coulomb_4c(s[0], s[1], s[2], s[3], 0.0, t.ang, ws, f.data());
    K::coulomb_4c(s[0], s[1], s[2], s[3], -w, t.ang, ws, c.data());
    for (std::size_t i = 0; i < n; ++i) c[i] += got[i];
    const double fs = std::sqrt(pair_diag_max(s[0], s[1], t.ang, 0.0) * pair_diag_max(s[2], s[3], t.ang, 0.0));
    cx.check("erf+erfc", L, c.data(), f.data(), n, std::max(fs, max_abs(f.data(), n)));
  }
  if (t.ang == Angular::Spherical && !cx.opt->smoke) {
    const Basis rs = make_basis(t.sh, Angular::Spherical, Normalization::Raw);
    const Basis rc = make_basis(t.sh, Angular::Cartesian, Normalization::Raw);
    std::size_t nc = 1;
    for (int i = 0; i < 4; ++i) nc *= static_cast<std::size_t>(ndim(rc.shell(i), Angular::Cartesian));
    std::vector<double> cart(nc), sp(n), trs(n);
    K::coulomb_4c(rc.shell(0), rc.shell(1), rc.shell(2), rc.shell(3), w, Angular::Cartesian, ws, cart.data());
    K::coulomb_4c(rs.shell(0), rs.shell(1), rs.shell(2), rs.shell(3), w, Angular::Spherical, ws, sp.data());
    const int l[4] = {s[0].l, s[1].l, s[2].l, s[3].l}, k[4] = {s[0].ncontr, s[1].ncontr, s[2].ncontr, s[3].ncontr};
    O::cart_to_sph(1, l, k, cart.data(), trs.data(), ows);
    const double sc = std::sqrt(pair_diag_max(rs.shell(0), rs.shell(1), Angular::Spherical, w) *
                                pair_diag_max(rs.shell(2), rs.shell(3), Angular::Spherical, w));
    cx.check("cart2sph", L, sp.data(), trs.data(), n, std::max({sc, max_abs(trs.data(), n), max_abs(cart.data(), cart.size())}));
  }
}

const Register r1("coulomb_2c", case_2c, 1.0);
const Register r2("coulomb_3c", case_3c, 3.0);
const Register r3("coulomb_4c", case_4c, 10.0);

}  // namespace
}  // namespace stress
