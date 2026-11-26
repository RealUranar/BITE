// gtoint_stress: one-electron classes (overlap, kinetic, nuclear attraction, multipoles).
#include <array>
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

/// Two random shells (a, b) in a random centre pattern; desc filled.
struct Pair2 {
  std::vector<Shell> sh;
  Angular ang;
  Normalization norm;
};
Pair2 random_pair(Rng& r, const Options& opt, Ctx& cx, int extra_l = 0) {
  GenParams gp;
  gp.maxl = opt.maxl;
  gp.arity = 2;
  gp.max_block = 1e5;
  std::string pat;
  const auto c = random_centres(r, 2, pat);
  Pair2 p;
  p.ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  p.norm = random_norm(r);
  const int la = std::min(random_l(r, opt.maxl) + extra_l, max_angular_momentum);
  const int lb = random_l(r, opt.maxl);
  p.sh.push_back(random_shell(r, la, gp, c[0]));
  if (r.chance(0.1)) {  // the same shell twice
    p.sh.push_back(p.sh[0]);
  } else {
    p.sh.push_back(random_shell(r, lb, gp, c[1]));
  }
  cx.desc = std::string(p.ang == Angular::Spherical ? "sph " : "cart ") + norm_name(p.norm) + " " + pat + " a=" +
            shell_desc(p.sh[0]) + " b=" + shell_desc(p.sh[1]);
  return p;
}

std::vector<double> transpose(const std::vector<double>& x, int ncomp, int na, int nb) {
  std::vector<double> t(x.size());
  for (int c = 0; c < ncomp; ++c)
    for (int i = 0; i < na; ++i)
      for (int j = 0; j < nb; ++j)
        t[(static_cast<std::size_t>(c) * nb + j) * na + i] = x[(static_cast<std::size_t>(c) * na + i) * nb + j];
  return t;
}

double diag_max(const std::vector<double>& x, int n) {
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[static_cast<std::size_t>(i) * n + i]));
  return m;
}

// kind: 0 overlap, 1 kinetic, 2 multipole, 3 nuclear
using OneFn = std::function<void(const ShellView&, const ShellView&, Angular, K::Workspace&, double*)>;
using OneOracle = std::function<void(const ShellView&, const ShellView&, Angular, O::Workspace&, double*)>;
using ScaleFn = std::function<double(const ShellView&, const ShellView&, Angular)>;

/// sqrt(max_i X_ii(a) max_j X_jj(b)) for a positive operator X evaluated by the oracle
template <class F>
double cs_scale(const ShellView& a, const ShellView& b, Angular ang, F diagfn) {
  O::Workspace ows;
  const int na = ndim(a, ang), nb = ndim(b, ang);
  std::vector<double> sa(static_cast<std::size_t>(na) * na), sb(static_cast<std::size_t>(nb) * nb);
  diagfn(a, ang, ows, sa.data());
  diagfn(b, ang, ows, sb.data());
  double ma = 0, mb = 0;
  for (int i = 0; i < na; ++i) ma = std::max(ma, std::abs(sa[static_cast<std::size_t>(i) * na + i]));
  for (int i = 0; i < nb; ++i) mb = std::max(mb, std::abs(sb[static_cast<std::size_t>(i) * nb + i]));
  return std::sqrt(ma * mb);
}

/// Shared checks of a two-index one-electron class.
void check_one(Ctx& cx, const Pair2& p, int ncomp, int Lrec, const OneFn& lib, const OneOracle& orc,
               const OneFn& engine_fn, const ScaleFn& scale_fn, const std::vector<std::string>& extra = {}) {
  const Basis bs = make_basis(p.sh, p.ang, p.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1);
  const int na = ndim(a, p.ang), nb = ndim(b, p.ang);
  const std::size_t n = static_cast<std::size_t>(ncomp) * na * nb;
  cx.cond_tol = std::max(cx.cond_tol, conditioning_tol(p.sh));
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> got(n), ref(n), tmp(n);
  cx.abs_scale_fn = [a, b, ncomp, orc]() {
    AbsViews av{a, b};
    std::vector<double> o(cart_size(av.v, ncomp));
    O::Workspace w;
    orc(av.v[0], av.v[1], Angular::Cartesian, w, o.data());
    return max_abs(o.data(), o.size());
  };
  lib(a, b, p.ang, ws, got.data());
  const double floor = oracle_block([&](Angular g, double* o) { orc(a, b, g, ows, o); }, {a, b}, ncomp, p.ang, ref.data());
  const double scale = std::max({scale_fn(a, b, p.ang), max_abs(ref.data(), n), floor});
  if (!cx.opt->dump.empty()) {
    Dump d(cx.opt->dump);
    d.line("class " + cx.cls);
    for (const std::string& e : extra) d.line(e);
    d.shell(a);
    d.shell(b);
    std::ostringstream os;
    os.precision(17);
    os << "scale " << scale;
    d.line(os.str());
    const std::size_t nc = static_cast<std::size_t>(ncomp) * ndim(a, Angular::Cartesian) * ndim(b, Angular::Cartesian);
    std::vector<double> lc(nc), oc(nc);
    lib(a, b, Angular::Cartesian, ws, lc.data());
    orc(a, b, Angular::Cartesian, ows, oc.data());
    d.block("block", "lib", lc.data(), nc);
    d.block("block", "oracle", oc.data(), nc);
    if (p.ang == Angular::Spherical) {
      d.block("sphblock", "lib", got.data(), n);
      d.block("sphblock", "oracle", ref.data(), n);
      d.c2s(a.l);
      if (b.l != a.l) d.c2s(b.l);
    }
  }
  cx.check("oracle", Lrec, got.data(), ref.data(), n, scale);
  // swapped arguments
  std::vector<double> sw(n);
  lib(b, a, p.ang, ws, sw.data());
  const std::vector<double> swt = transpose(sw, ncomp, nb, na);
  cx.check("perm", Lrec, swt.data(), got.data(), n, scale);
  // repeated call with a dirty workspace / output must give the same bits
  std::fill(tmp.begin(), tmp.end(), std::numeric_limits<double>::quiet_NaN());
  lib(a, b, p.ang, ws, tmp.data());
  cx.check("repeat", Lrec, tmp.data(), got.data(), n, scale, 0.0);
  if (engine_fn) {
    engine_fn(a, b, p.ang, ws, tmp.data());
    cx.check("engine", Lrec, tmp.data(), got.data(), n, scale, 0.0);
  }
  // spherical = cart2sph(cartesian) with the same raw coefficients
  if (p.ang == Angular::Spherical) {
    const Basis rs = make_basis(p.sh, Angular::Spherical, Normalization::Raw);
    const Basis rc = make_basis(p.sh, Angular::Cartesian, Normalization::Raw);
    const ShellView ca = rc.shell(0), cb = rc.shell(1);
    std::vector<double> cart(static_cast<std::size_t>(ncomp) * ndim(ca, Angular::Cartesian) * ndim(cb, Angular::Cartesian));
    std::vector<double> sph(n), tr(n);
    lib(ca, cb, Angular::Cartesian, ws, cart.data());
    lib(rs.shell(0), rs.shell(1), Angular::Spherical, ws, sph.data());
    const int l[2] = {a.l, b.l}, k[2] = {a.ncontr, b.ncontr};
    O::cart_to_sph(ncomp, l, k, cart.data(), tr.data(), ows);
    // natural (Cauchy-Schwarz type) scale of the raw blocks, both angular types
    const double sc = std::max({scale_fn(rs.shell(0), rs.shell(1), Angular::Spherical),
                                scale_fn(ca, cb, Angular::Cartesian), max_abs(tr.data(), n)});
    cx.check("cart2sph", Lrec, sph.data(), tr.data(), n, sc);
  }
}

void case_overlap(Ctx& cx, Rng& r) {
  const Pair2 p = random_pair(r, *cx.opt, cx);
  Engine eng(p.ang);
  // Cauchy-Schwarz scale sqrt(max S_aa max S_bb)
  check_one(
      cx, p, 1, p.sh[0].l + p.sh[1].l,
      [](auto& x, auto& y, Angular g, K::Workspace& w, double* o) { K::overlap(x, y, g, w, o); },
      [](auto& x, auto& y, Angular g, O::Workspace& w, double* o) { O::overlap(x, y, g, w, o); },
      [&](auto& x, auto& y, Angular, K::Workspace&, double* o) {
        auto s = eng.overlap(x, y);
        std::copy(s.begin(), s.end(), o);
      },
      [](const ShellView& x, const ShellView& y, Angular g) {
        return cs_scale(x, y, g, [](const ShellView& s, Angular h, O::Workspace& w, double* o) { O::overlap(s, s, h, w, o); });
      });
}

void case_kinetic(Ctx& cx, Rng& r) {
  const Pair2 p = random_pair(r, *cx.opt, cx);
  Engine eng(p.ang);
  check_one(
      cx, p, 1, p.sh[0].l + p.sh[1].l + 2,
      [](auto& x, auto& y, Angular g, K::Workspace& w, double* o) { K::kinetic(x, y, g, w, o); },
      [](auto& x, auto& y, Angular g, O::Workspace& w, double* o) { O::kinetic(x, y, g, w, o); },
      [&](auto& x, auto& y, Angular, K::Workspace&, double* o) {
        auto s = eng.kinetic(x, y);
        std::copy(s.begin(), s.end(), o);
      },
      [](const ShellView& x, const ShellView& y, Angular g) {
        return cs_scale(x, y, g, [](const ShellView& s, Angular h, O::Workspace& w, double* o) { O::kinetic(s, s, h, w, o); });
      });
}

std::vector<PointCharge> random_charges(Rng& r, const std::vector<Shell>& sh, std::string& d) {
  std::vector<PointCharge> q;
  const int mode = r.i(0, 6);
  auto add = [&](double z, Vec3 x) { q.push_back(PointCharge{z, x}); };
  switch (mode) {
    case 0:
      d = "charges: on centres";
      for (const Shell& s : sh) add(r.u(0.5, 30), s.center);
      break;
    case 1:
      d = "charges: one far";
      add(r.u(-5, 5), {r.u(-400, 400), r.u(-400, 400), r.u(-400, 400)});
      break;
    case 2: {
      const int n = r.i(500, 3000);
      d = "charges: " + std::to_string(n) + " random";
      for (int i = 0; i < n; ++i) add(r.u(-1, 1), {r.u(-20, 20), r.u(-20, 20), r.u(-20, 20)});
      break;
    }
    case 3: {
      const int n = r.i(1, 17);
      d = "charges: " + std::to_string(n) + " incl. zero charges and duplicates";
      for (int i = 0; i < n; ++i) {
        if (i > 0 && r.chance(0.3))
          q.push_back(q[r.i(0, i - 1)]);
        else
          add(r.chance(0.3) ? 0.0 : r.u(-3, 3), {r.u(-3, 3), r.u(-3, 3), r.u(-3, 3)});
      }
      break;
    }
    case 4:
      d = "charges: near-coincident with centre";
      for (const Shell& s : sh) add(r.u(1, 8), {s.center[0] + 1e-9, s.center[1], s.center[2] - 1e-9});
      break;
    case 5:
      d = "charges: none";
      break;
    default: {
      const int n = r.i(1, 40);
      d = "charges: " + std::to_string(n) + " mixed near/far";
      for (int i = 0; i < n; ++i) {
        const double box = r.chance(0.5) ? 3.0 : 300.0;
        add(r.u(-10, 10), {r.u(-box, box), r.u(-box, box), r.u(-box, box)});
      }
    }
  }
  return q;
}

void case_nuclear(Ctx& cx, Rng& r) {
  const Pair2 p = random_pair(r, *cx.opt, cx);
  std::string qd;
  const std::vector<PointCharge> q = random_charges(r, p.sh, qd);
  cx.desc += " " + qd;
  {
    double R = 0;
    for (const PointCharge& c : q)
      for (double x : c.position) R = std::max(R, std::abs(x));
    cx.cond_tol = conditioning_tol(p.sh, R);
  }
  const Basis bs = make_basis(p.sh, p.ang, p.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1);
  // Cauchy-Schwarz scale with the positive operator sum |q_C| / |r - C|
  std::vector<PointCharge> qa = q;
  for (auto& c : qa) c.charge = std::abs(c.charge);
  O::Workspace ows;
  std::vector<double> sa(static_cast<std::size_t>(ndim(a, p.ang)) * ndim(a, p.ang)),
      sb(static_cast<std::size_t>(ndim(b, p.ang)) * ndim(b, p.ang));
  O::nuclear(a, a, qa, p.ang, ows, sa.data());
  O::nuclear(b, b, qa, p.ang, ows, sb.data());
  const double scale = std::sqrt(diag_max(sa, ndim(a, p.ang)) * diag_max(sb, ndim(b, p.ang)));
  Engine eng(p.ang);
  const std::span<const PointCharge> qs(q);
  std::vector<std::string> ex;
  for (const PointCharge& c : q) {
    std::ostringstream os;
    os.precision(17);
    os << "charge " << c.charge << " " << c.position[0] << " " << c.position[1] << " " << c.position[2];
    ex.push_back(os.str());
  }
  check_one(
      cx, p, 1, a.l + b.l,
      [qs](auto& x, auto& y, Angular g, K::Workspace& w, double* o) { K::nuclear(x, y, qs, g, w, o); },
      [qs](auto& x, auto& y, Angular g, O::Workspace& w, double* o) { O::nuclear(x, y, qs, g, w, o); },
      [&](auto& x, auto& y, Angular, K::Workspace&, double* o) {
        auto s = eng.nuclear(x, y, qs);
        std::copy(s.begin(), s.end(), o);
      },
      [&qa](const ShellView& x, const ShellView& y, Angular g) {
        return cs_scale(x, y, g, [&qa](const ShellView& s, Angular h, O::Workspace& w, double* o) {
          O::nuclear(s, s, qa, h, w, o);
        });
      },
      ex);
  // linearity: V(q) = V(q[0..m)) + V(q[m..n))
  if (q.size() >= 2) {
    const std::size_t m = static_cast<std::size_t>(r.i(1, static_cast<int>(q.size()) - 1));
    const int na = ndim(a, p.ang), nb = ndim(b, p.ang);
    const std::size_t n = static_cast<std::size_t>(na) * nb;
    std::vector<double> v(n), v1(n), v2(n);
    K::Workspace ws;
    K::nuclear(a, b, qs, p.ang, ws, v.data());
    K::nuclear(a, b, qs.subspan(0, m), p.ang, ws, v1.data());
    K::nuclear(a, b, qs.subspan(m), p.ang, ws, v2.data());
    for (std::size_t i = 0; i < n; ++i) v1[i] += v2[i];
    cx.check("linearity", a.l + b.l, v1.data(), v.data(), n, std::max(scale, max_abs(v.data(), n)));
  }
}

void case_multipole(Ctx& cx, Rng& r) {
  const Pair2 p = random_pair(r, *cx.opt, cx);
  const int order = r.i(0, 4);
  Vec3 O3;
  const int om = r.i(0, 3);
  if (om == 0) O3 = {0, 0, 0};
  else if (om == 1) O3 = p.sh[0].center;
  else if (om == 2) O3 = {r.u(-3, 3), r.u(-3, 3), r.u(-3, 3)};
  else O3 = {r.u(-300, 300), r.u(-300, 300), r.u(-300, 300)};
  {
    std::ostringstream os;
    os << " order " << order << " origin (" << O3[0] << "," << O3[1] << "," << O3[2] << ")";
    cx.desc += os.str();
  }
  const Basis bs = make_basis(p.sh, p.ang, p.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1);
  const int ncomp = K::multipole_ncomp(order);
  cx.cond_tol = conditioning_tol(p.sh, std::max({std::abs(O3[0]), std::abs(O3[1]), std::abs(O3[2])}));
  Engine eng(p.ang);
  // scale: Cauchy-Schwarz of the overlap times the largest |r - O|^order over both envelopes
  O::Workspace ows;
  std::vector<double> sa(static_cast<std::size_t>(ndim(a, p.ang)) * ndim(a, p.ang)),
      sb(static_cast<std::size_t>(ndim(b, p.ang)) * ndim(b, p.ang));
  O::overlap(a, a, p.ang, ows, sa.data());
  O::overlap(b, b, p.ang, ows, sb.data());
  double emin_a = 1e300, emin_b = 1e300;
  for (int i = 0; i < a.nprim; ++i) emin_a = std::min(emin_a, a.exps[i]);
  for (int i = 0; i < b.nprim; ++i) emin_b = std::min(emin_b, b.exps[i]);
  double D = 0;
  for (const double* X : {a.center, b.center})
    D = std::max(D, std::sqrt((X[0] - O3[0]) * (X[0] - O3[0]) + (X[1] - O3[1]) * (X[1] - O3[1]) +
                              (X[2] - O3[2]) * (X[2] - O3[2])));
  const double wext = std::sqrt((a.l + b.l + order + 2.0) / (emin_a + emin_b));
  const double envelope = std::pow(std::max(1.0, D + wext), order);
  const double mscale = std::sqrt(diag_max(sa, ndim(a, p.ang)) * diag_max(sb, ndim(b, p.ang))) * envelope;
  std::ostringstream ex;
  ex.precision(17);
  ex << "order " << order << " " << O3[0] << " " << O3[1] << " " << O3[2];
  check_one(
      cx, p, ncomp, a.l + b.l + order,
      [&](auto& x, auto& y, Angular g, K::Workspace& w, double* o) { K::multipole(x, y, O3.data(), order, g, w, o); },
      [&](auto& x, auto& y, Angular g, O::Workspace& w, double* o) { O::multipole(x, y, O3.data(), order, g, w, o); },
      [&](auto& x, auto& y, Angular, K::Workspace&, double* o) {
        auto s = eng.multipole(x, y, O3, order);
        std::copy(s.begin(), s.end(), o);
      },
      [envelope](const ShellView& x, const ShellView& y, Angular g) {
        return envelope * cs_scale(x, y, g, [](const ShellView& s, Angular h, O::Workspace& w, double* o) {
                 O::overlap(s, s, h, w, o);
               });
      },
      {ex.str()});
  // origin shift identity for order 1: <a|x - O'|b> = <a|x - O|b> + (O - O') <a|b>
  if (order == 1) {
    const Vec3 O2 = {O3[0] + r.u(-2, 2), O3[1] + r.u(-2, 2), O3[2] + r.u(-2, 2)};
    const int na = ndim(a, p.ang), nb = ndim(b, p.ang);
    const std::size_t n = static_cast<std::size_t>(na) * nb;
    std::vector<double> m1(3 * n), m2(3 * n), s(n);
    K::Workspace ws;
    K::multipole(a, b, O3.data(), 1, p.ang, ws, m1.data());
    K::multipole(a, b, O2.data(), 1, p.ang, ws, m2.data());
    K::overlap(a, b, p.ang, ws, s.data());
    for (int c = 0; c < 3; ++c)
      for (std::size_t i = 0; i < n; ++i) m1[c * n + i] += (O3[c] - O2[c]) * s[i];
    cx.check("origin-shift", a.l + b.l + 1, m1.data(), m2.data(), 3 * n,
             std::max({mscale, max_abs(m2.data(), 3 * n), max_abs(m1.data(), 3 * n)}));
  }
}

const Register r1("overlap", case_overlap, 1.0);
const Register r2("kinetic", case_kinetic, 1.0);
const Register r3("nuclear", case_nuclear, 4.0);
const Register r4("multipole", case_multipole, 1.5);

}  // namespace
}  // namespace stress
