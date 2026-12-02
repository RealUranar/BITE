// bite_stress: three-centre overlap int a b c (ShellView, pair data, list, Engine, permutations).
#include <array>
#include <span>
#include <vector>

#include "bite/engine.hpp"
#include "integrals/kernels.hpp"
#include "math/cart2sph.hpp"
#include "oracle/kernels.hpp"
#include "oracle/ovl3_ref.hpp"
#include "oracle_util.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"

namespace stress {
namespace {

namespace K = bite::kernel;
namespace O = bite::oracle;

void case_ovl3(Ctx& cx, Rng& r) {
  GenParams gp;
  gp.maxl = cx.opt->maxl;
  gp.arity = 3;
  gp.max_block = 3e5;
  const Tuple t = random_tuple(r, 3, gp);
  cx.desc = t.desc;
  cx.cond_tol = conditioning_tol(t.sh);
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  const ShellView a = bs.shell(0), b = bs.shell(1), c = bs.shell(2);
  const std::vector<int> dims = {ndim(a, t.ang), ndim(b, t.ang), ndim(c, t.ang)};
  const std::size_t n = static_cast<std::size_t>(dims[0]) * dims[1] * dims[2];
  const int L = a.l + b.l + c.l;
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> ref(n), got(n), x(n);
  cx.abs_scale_fn = [a, b, c]() {
    AbsViews av{a, b, c};
    std::vector<double> o(cart_size(av.v));
    O::ovl3_ref(av.v[0], av.v[1], av.v[2], o.data());
    return max_abs(o.data(), o.size());
  };
  const double floor =
      oracle_block([&](Angular, double* o) { O::ovl3_ref(a, b, c, o); }, {a, b, c}, 1, t.ang, ref.data());
  const double scale = std::max({ovl3_scale(a, b, c, t.ang), max_abs(ref.data(), n), floor});
  K::overlap_3c(a, b, c, t.ang, ws, got.data());
  cx.check("sv-oracle", L, got.data(), ref.data(), n, scale);
  if (!cx.opt->dump.empty()) {
    Dump d(cx.opt->dump);
    d.line("class overlap_3c");
    d.shell(a);
    d.shell(b);
    d.shell(c);
    std::ostringstream os;
    os.precision(17);
    os << "scale " << scale;
    d.line(os.str());
    const std::size_t nc = static_cast<std::size_t>(ndim(a, Angular::Cartesian)) * ndim(b, Angular::Cartesian) *
                           ndim(c, Angular::Cartesian);
    std::vector<double> lc(nc), oc(nc);
    K::overlap_3c(a, b, c, Angular::Cartesian, ws, lc.data());
    O::ovl3_ref(a, b, c, oc.data());
    d.block("block", "lib", lc.data(), nc);
    d.block("block", "oracle", oc.data(), nc);
    if (t.ang == Angular::Spherical) {
      d.block("sphblock", "lib", got.data(), n);
      d.block("sphblock", "oracle", ref.data(), n);
      bool done[11] = {};
      for (const ShellView* s : {&a, &b, &c})
        if (!done[s->l]) {
          done[s->l] = true;
          d.c2s(s->l);
        }
    }
  }
  {
    K::Workspace::Scope sc(ws);
    const K::OverlapPairData pd = K::make_overlap_pair_data(a, b, t.ang, ws);
    K::overlap_3c(pd, c, ws, x.data());
    cx.check("pd-bits", L, x.data(), got.data(), n, scale, 0.0);  // documented bit-identical
    // list form: random other shells around c, blocks one after another
    const int len = r.pick(std::vector<int>{1, 2, 3, 5, 8, 9, 16, 17});
    const int pos = r.i(0, len - 1);
    std::vector<Shell> others;
    GenParams go = gp;
    go.arity = 1;
    go.max_block = 100;
    for (int i = 0; i < len; ++i) {
      if (i == pos || r.chance(0.2)) {
        others.push_back(t.sh[2]);
      } else {
        others.push_back(random_shell(r, random_l(r, gp.maxl), go, Vec3{r.u(-4, 4), r.u(-4, 4), r.u(-4, 4)}));
      }
    }
    const Basis lb = make_basis(others, t.ang, t.norm);
    std::vector<ShellView> cs;
    std::size_t tot = 0, off = 0;
    for (std::size_t i = 0; i < lb.nshell(); ++i) {
      cs.push_back(lb.shell(i));
      if (static_cast<int>(i) == pos) off = tot;
      tot += static_cast<std::size_t>(dims[0]) * dims[1] * ndim(lb.shell(i), t.ang);
    }
    std::vector<double> big(tot + 5, 777.0);
    K::overlap_3c(pd, std::span<const ShellView>(cs), ws, big.data());
    cx.check("list", L, big.data() + off, got.data(), n, scale, 0.0);
    bool tail = true;
    for (int i = 0; i < 5; ++i) tail &= big[tot + static_cast<std::size_t>(i)] == 777.0;
    cx.expect("list-tail", tail, "list kernel wrote past its blocks");
  }
  {
    Engine eng(t.ang);
    auto e = eng.overlap_3c(a, b, c);
    cx.check("engine", L, e.data(), got.data(), n, scale, 0.0);
    (void)eng.overlap_3c(b, c, a);
    auto e2 = eng.overlap_3c(a, b, c);
    cx.check("engine-cache", L, e2.data(), got.data(), n, scale, 0.0);
  }
  // 5 non-trivial permutations
  const ShellView sv[3] = {a, b, c};
  static const int perms[6][3] = {{0, 1, 2}, {1, 0, 2}, {0, 2, 1}, {2, 1, 0}, {1, 2, 0}, {2, 0, 1}};
  for (int pi = 1; pi < 6; ++pi) {
    const int* p = perms[pi];
    std::vector<double> y(n);
    K::overlap_3c(sv[p[0]], sv[p[1]], sv[p[2]], t.ang, ws, y.data());
    int inv[3];
    for (int j = 0; j < 3; ++j) inv[p[j]] = j;
    const std::vector<double> yb = permute_axes(y, {dims[p[0]], dims[p[1]], dims[p[2]]}, {inv[0], inv[1], inv[2]});
    cx.check("perm", L, yb.data(), got.data(), n, scale);
  }
  if (t.ang == Angular::Spherical) {
    const Basis rs = make_basis(t.sh, Angular::Spherical, Normalization::Raw);
    const Basis rc = make_basis(t.sh, Angular::Cartesian, Normalization::Raw);
    std::vector<double> cart(static_cast<std::size_t>(ndim(rc.shell(0), Angular::Cartesian)) *
                             ndim(rc.shell(1), Angular::Cartesian) * ndim(rc.shell(2), Angular::Cartesian));
    std::vector<double> s(n), trs(n);
    K::overlap_3c(rc.shell(0), rc.shell(1), rc.shell(2), Angular::Cartesian, ws, cart.data());
    K::overlap_3c(rs.shell(0), rs.shell(1), rs.shell(2), Angular::Spherical, ws, s.data());
    const int l[3] = {a.l, b.l, c.l}, k[3] = {a.ncontr, b.ncontr, c.ncontr};
    O::cart_to_sph(1, l, k, cart.data(), trs.data(), ows);
    const double sc = std::max({ovl3_scale(rs.shell(0), rs.shell(1), rs.shell(2), Angular::Spherical),
                                ovl3_scale(rc.shell(0), rc.shell(1), rc.shell(2), Angular::Cartesian),
                                max_abs(trs.data(), n)});
    cx.check("cart2sph", L, s.data(), trs.data(), n, sc);
  }
}

const Register r1("overlap_3c", case_ovl3, 2.0);

}  // namespace
}  // namespace stress
