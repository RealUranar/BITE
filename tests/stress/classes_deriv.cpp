// gtoint_stress: first derivatives (DerivEngine, mask kernels, pair-data entries, deriv_ref) against an
// independent auxiliary-shell oracle built on the prototype kernels:
//     d/dA_x s_(i,j,k) = s+_(i+1,j,k) - i s-_(i-1,j,k),  s+ : l+1, coefs 2 a_p d_kp;  s- : l-1, coefs d_kp,
// plus translational invariance and (for smooth shells) a 4-point finite-difference check.
#include <array>
#include <functional>
#include <span>
#include <vector>

#include "gtoint/derivatives.hpp"
#include "gtoint/engine.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "math/cart2sph.hpp"
#include "oracle/kernels.hpp"
#include "oracle/ovl3_ref.hpp"
#include "oracle_util.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"

namespace stress {
namespace {

namespace K = gtoint::kernel;
namespace O = gtoint::oracle;

using Views = std::vector<ShellView>;
/// oracle in CARTESIAN output for arbitrary (cartesian-coefficient) views: out [ncomp][dims...]
using CartOp = std::function<void(const Views&, double*)>;
/// natural scale of an energy block for given views and angular type
using ScaleOp = std::function<double(const Views&, Angular)>;

struct AuxShells {
  std::vector<double> cp;  // plus coefficients
  ShellView plus{}, minus{};
  bool has_minus = false;
};
AuxShells make_aux(const ShellView& s) {
  AuxShells x;
  x.cp.resize(static_cast<std::size_t>(s.nprim) * s.ncontr);
  for (int k = 0; k < s.ncontr; ++k)
    for (int p = 0; p < s.nprim; ++p)
      x.cp[static_cast<std::size_t>(k) * s.nprim + p] = 2.0 * s.exps[p] * s.coefs[static_cast<std::size_t>(k) * s.nprim + p];
  x.plus = s;
  x.plus.l = s.l + 1;
  x.plus.coefs = x.cp.data();
  if (s.l > 0) {
    x.minus = s;
    x.minus.l = s.l - 1;
    x.has_minus = true;
  }
  return x;
}

std::size_t cdim(const ShellView& s) { return static_cast<std::size_t>(s.ncontr) * ncart(s.l); }

/// [3][ncomp][cartesian dims] derivative w.r.t. the centre of views[d]; term_max (optional): largest magnitude of
/// the two auxiliary-shell terms (the oracle's own rounding is relative to it: 2a s+ - i s- cancels for tight a)
std::vector<double> deriv_cart(const CartOp& op, const Views& sv, int ncomp, int d, double* term_max = nullptr) {
  const AuxShells ax = make_aux(sv[d]);
  std::size_t outer = static_cast<std::size_t>(ncomp), inner = 1;
  for (int i = 0; i < d; ++i) outer *= cdim(sv[i]);
  for (std::size_t i = d + 1; i < sv.size(); ++i) inner *= cdim(sv[i]);
  const int l = sv[d].l, kc = sv[d].ncontr, nc = ncart(l), ncp = ncart(l + 1), ncm = l > 0 ? ncart(l - 1) : 0;
  Views vp = sv;
  vp[d] = ax.plus;
  std::vector<double> P(outer * kc * ncp * inner), M;
  op(vp, P.data());
  if (ax.has_minus) {
    Views vm = sv;
    vm[d] = ax.minus;
    M.resize(outer * kc * ncm * inner);
    op(vm, M.data());
  }
  const std::size_t n1 = outer * kc * nc * inner;
  if (term_max) *term_max = std::max(max_abs(P.data(), P.size()), l * (M.empty() ? 0.0 : max_abs(M.data(), M.size())));
  std::vector<double> R(3 * n1, 0.0);
  for (int c = 0; c < nc; ++c) {
    int pw[3];
    cart_powers(l, c, pw[0], pw[1], pw[2]);
    for (int x = 0; x < 3; ++x) {
      int qp[3] = {pw[0], pw[1], pw[2]};
      ++qp[x];
      const int ip = cart_index(qp[0], qp[1], qp[2]);
      int im = -1;
      if (pw[x] > 0) {
        int qm[3] = {pw[0], pw[1], pw[2]};
        --qm[x];
        im = cart_index(qm[0], qm[1], qm[2]);
      }
      for (std::size_t o = 0; o < outer; ++o)
        for (int k = 0; k < kc; ++k) {
          double* dst = &R[x * n1 + ((o * kc + k) * nc + c) * inner];
          const double* sp = &P[((o * kc + k) * ncp + ip) * inner];
          for (std::size_t i = 0; i < inner; ++i) dst[i] = sp[i];
          if (im >= 0) {
            const double* sm = &M[((o * kc + k) * ncm + im) * inner];
            for (std::size_t i = 0; i < inner; ++i) dst[i] -= pw[x] * sm[i];
          }
        }
    }
  }
  return R;
}

/// derivative block of centre d in output angular type: [3][ncomp][dims]
/// cart_floor (optional): 1e-3 max|cartesian derivative block| for spherical output (the oracle transforms a
/// cartesian block, so its rounding is relative to that block; see oracle_util.hpp)
std::vector<double> deriv_block(const CartOp& op, const Views& sv, int ncomp, int d, Angular ang,
                                double* cart_floor = nullptr) {
  double tm = 0.0;
  std::vector<double> R = deriv_cart(op, sv, ncomp, d, &tm);
  if (cart_floor)
    *cart_floor = std::max(ang == Angular::Spherical ? 1e-2 * max_abs(R.data(), R.size()) : 0.0, 1e-4 * tm);
  if (ang == Angular::Cartesian) return R;
  std::vector<int> l, k;
  std::size_t n = 3 * static_cast<std::size_t>(ncomp);
  for (const ShellView& s : sv) {
    l.push_back(s.l);
    k.push_back(s.ncontr);
    n *= static_cast<std::size_t>(ndim(s, ang));
  }
  std::vector<double> out(n);
  O::Workspace ws;
  O::cart_to_sph(3 * ncomp, l, k, R.data(), out.data(), ws);
  return out;
}

/// natural scale of the derivative w.r.t. centre d: scale(s+) + l scale(s-), cartesian views
double deriv_scale(const ScaleOp& sc, const Views& sv, int d) {
  const AuxShells ax = make_aux(sv[d]);
  Views vp = sv;
  vp[d] = ax.plus;
  double s = sc(vp, Angular::Cartesian);
  if (ax.has_minus) {
    Views vm = sv;
    vm[d] = ax.minus;
    s += sv[d].l * sc(vm, Angular::Cartesian);
  }
  return s;
}

std::size_t block_size(const Views& sv, int ncomp, Angular ang) {
  std::size_t n = static_cast<std::size_t>(ncomp);
  for (const ShellView& s : sv) n *= static_cast<std::size_t>(ndim(s, ang));
  return n;
}

double diag_of(const std::vector<double>& x, int n) {
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[static_cast<std::size_t>(i) * n + i]));
  return m;
}
/// sqrt(max X_aa max X_bb) for a two-index positive operator evaluated by the oracle (cartesian views ok)
template <class F>
double cs2(const ShellView& a, const ShellView& b, Angular ang, F f) {
  O::Workspace w;
  const int na = ndim(a, ang), nb = ndim(b, ang);
  std::vector<double> xa(static_cast<std::size_t>(na) * na), xb(static_cast<std::size_t>(nb) * nb);
  f(a, a, ang, w, xa.data());
  f(b, b, ang, w, xb.data());
  return std::sqrt(diag_of(xa, na) * diag_of(xb, nb));
}
double pair_diag(const ShellView& a, const ShellView& b, Angular ang, double omega) {
  K::Workspace ws;
  const K::ShellPairData ab = K::make_shell_pair_data(a, b, ang, ws, 0.0);
  std::vector<double> d(static_cast<std::size_t>(ab.nrows));
  K::coulomb_4c_diag(ab, omega, ws, d.data());
  return max_abs(d.data(), d.size());
}
double one_diag(const ShellView& a, Angular ang, double omega) {
  O::Workspace w;
  const int n = ndim(a, ang);
  std::vector<double> x(static_cast<std::size_t>(n) * n);
  O::coulomb_2c(a, a, omega, ang, w, x.data());
  return diag_of(x, n);
}

struct DerivCase {
  Tuple t;
  int ncentre = 2;
  int ncomp = 1;
  CartOp op;
  ScaleOp scale;
  std::function<std::vector<double>(DerivEngine&, const Views&)> engine;  ///< [centre][3][ncomp][dims]
  bool invariant = true;   ///< sum over the returned centres vanishes
  std::string dump_class;  ///< energy class name for hp_ref.py (--dump), empty: no dump
  double omega = 0.0;
};

/// shared checks; returns the oracle derivative tensor [centre][3][ncomp][dims] (for further routes)
std::vector<double> run_common(Ctx& cx, const DerivCase& dc, const Views& sv, int L, double& scale_out,
                               const std::vector<double>* engine_override = nullptr) {
  const Angular ang = dc.t.ang;
  const std::size_t nb = block_size(sv, dc.ncomp, ang);
  std::vector<double> ref;
  double scale = 0, oracle_floor = 0;
  for (int d = 0; d < dc.ncentre; ++d) {
    double fl = 0.0;
    const std::vector<double> r = deriv_block(dc.op, sv, dc.ncomp, d, ang, &fl);
    ref.insert(ref.end(), r.begin(), r.end());
    scale = std::max({scale, deriv_scale(dc.scale, sv, d), fl});
    oracle_floor = std::max(oracle_floor, fl);
  }
  scale = std::max(scale, max_abs(ref.data(), ref.size()));
  scale_out = scale;
  DerivEngine eng(ang);
  const std::vector<double> got = engine_override ? *engine_override : dc.engine(eng, sv);
  if (got.size() < ref.size()) {
    cx.expect("engine-size", false, "DerivEngine block smaller than expected");
    return ref;
  }
  cx.check("engine-oracle", L + 1, got.data(), ref.data(), ref.size(), scale);
  (void)oracle_floor;
  if (!cx.opt->dump.empty() && !dc.dump_class.empty()) {
    // the derivative slice (centre, direction) with the largest engine-oracle difference, for hp_ref.py
    std::size_t wi = 0;
    max_diff(got.data(), ref.data(), ref.size(), &wi);
    const std::size_t slice = wi / nb;
    const int d = static_cast<int>(slice / 3), x = static_cast<int>(slice % 3);
    Dump du(cx.opt->dump);
    du.line("class " + dc.dump_class);
    std::ostringstream os;
    os.precision(17);
    os << "omega " << dc.omega << "\nscale " << scale << "\nderiv " << d << " " << x;
    du.line(os.str());
    for (const ShellView& s : sv) du.shell(s);
    const char* tag = dc.t.ang == Angular::Spherical ? "sphblock" : "block";
    du.block(tag, "lib", got.data() + slice * nb, nb);
    du.block(tag, "oracle", ref.data() + slice * nb, nb);
    if (dc.t.ang == Angular::Spherical) {
      bool done[11] = {};
      for (const ShellView& s : sv)
        if (!done[s.l]) {
          done[s.l] = true;
          du.c2s(s.l);
        }
    }
  }
  if (dc.invariant) {
    std::vector<double> sum(3 * nb, 0.0);
    for (int d = 0; d < dc.ncentre; ++d)
      for (std::size_t i = 0; i < 3 * nb; ++i) sum[i] += got[d * 3 * nb + i];
    std::vector<double> zero(3 * nb, 0.0);
    cx.check("invariance", L + 1, sum.data(), zero.data(), 3 * nb, scale);
  }
  return ref;
}

GenParams deriv_gp(const Options& o, int arity) {
  GenParams gp;
  gp.maxl = std::min(o.maxl, K::deriv_max_l);
  gp.arity = arity;
  gp.max_block = arity == 4 ? 6e4 : 1e5;
  gp.maxprim = arity == 4 ? 5 : 8;
  return gp;
}

// ---- one-electron ------------------------------------------------------------------------------
void case_d1e(Ctx& cx, Rng& r) {
  DerivCase dc;
  dc.t = random_tuple(r, 2, deriv_gp(*cx.opt, 2));
  const int kind = r.i(0, 3);  // 0 overlap, 1 kinetic, 2 nuclear(all), 3 multipole
  static const char* names[4] = {"overlap", "kinetic", "nuclear", "multipole"};
  cx.desc = std::string(names[kind]) + " " + dc.t.desc;
  cx.cond_tol = conditioning_tol(dc.t.sh, 4.0);  // charges / origins within 4 bohr
  const Basis bs = make_basis(dc.t.sh, dc.t.ang, dc.t.norm);
  const Views sv = {bs.shell(0), bs.shell(1)};
  const int L = sv[0].l + sv[1].l;
  std::vector<PointCharge> q;
  int order = 0;
  Vec3 org{};
  if (kind == 2) {
    const int nq = r.i(0, 6);
    for (int i = 0; i < nq; ++i) {
      const bool on = r.chance(0.4);
      const Vec3 pos = on ? dc.t.sh[static_cast<std::size_t>(r.i(0, 1))].center
                          : Vec3{r.u(-4, 4), r.u(-4, 4), r.u(-4, 4)};
      q.push_back(PointCharge{r.u(-5, 8), pos});
    }
    cx.desc += " nq " + std::to_string(nq);
  }
  if (kind == 3) {
    order = r.i(0, 4);
    org = {r.u(-3, 3), r.u(-3, 3), r.u(-3, 3)};
    cx.desc += " order " + std::to_string(order);
  }
  dc.ncentre = 2;
  dc.ncomp = kind == 3 ? K::multipole_ncomp(order) : 1;
  if (kind <= 1) dc.dump_class = kind == 0 ? "overlap" : "kinetic";
  std::vector<PointCharge> qa = q;
  for (auto& c : qa) c.charge = std::abs(c.charge);
  switch (kind) {
    case 0:
      dc.op = [](const Views& v, double* o) {
        O::Workspace w;
        O::overlap(v[0], v[1], Angular::Cartesian, w, o);
      };
      dc.scale = [](const Views& v, Angular g) { return cs2(v[0], v[1], g, [](auto&&... a) { O::overlap(a...); }); };
      dc.engine = [](DerivEngine& e, const Views& v) {
        auto s = e.overlap(v[0], v[1]);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
    case 1:
      dc.op = [](const Views& v, double* o) {
        O::Workspace w;
        O::kinetic(v[0], v[1], Angular::Cartesian, w, o);
      };
      dc.scale = [](const Views& v, Angular g) { return cs2(v[0], v[1], g, [](auto&&... a) { O::kinetic(a...); }); };
      dc.engine = [](DerivEngine& e, const Views& v) {
        auto s = e.kinetic(v[0], v[1]);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
    case 2:
      dc.op = [q](const Views& v, double* o) {
        O::Workspace w;
        O::nuclear(v[0], v[1], q, Angular::Cartesian, w, o);
      };
      dc.scale = [qa](const Views& v, Angular g) {
        return cs2(v[0], v[1], g, [&qa](const ShellView& x, const ShellView& y, Angular h, O::Workspace& w, double* o) {
          O::nuclear(x, y, qa, h, w, o);
        });
      };
      dc.engine = [q](DerivEngine& e, const Views& v) {
        auto s = e.nuclear(v[0], v[1], q);
        return std::vector<double>(s.begin(), s.end());
      };
      dc.invariant = false;  // function part only
      break;
    default:
      dc.op = [order, org](const Views& v, double* o) {
        O::Workspace w;
        O::multipole(v[0], v[1], org.data(), order, Angular::Cartesian, w, o);
      };
      dc.scale = [order, org](const Views& v, Angular g) {
        // envelope as in classes_1e: overlap CS times (distance to the origin + extent)^order
        double D = 0, emin = 1e300;
        for (const ShellView& s : v) {
          double d2 = 0;
          for (int x = 0; x < 3; ++x) d2 += (s.center[x] - org[x]) * (s.center[x] - org[x]);
          D = std::max(D, std::sqrt(d2));
          for (int p = 0; p < s.nprim; ++p) emin = std::min(emin, s.exps[p]);
        }
        const double env = std::pow(std::max(1.0, D + std::sqrt((v[0].l + v[1].l + order + 2.0) / (2 * emin))), order);
        return env * cs2(v[0], v[1], g, [](auto&&... a) { O::overlap(a...); });
      };
      dc.engine = [org, order](DerivEngine& e, const Views& v) {
        auto s = e.multipole(v[0], v[1], org, order);
        return std::vector<double>(s.begin(), s.end());
      };
      dc.invariant = false;  // origin derivative not returned
      break;
  }
  double scale = 0;
  const std::vector<double> ref = run_common(cx, dc, sv, L, scale);
  const Angular ang = dc.t.ang;
  const std::size_t nb = block_size(sv, dc.ncomp, ang);
  // nuclear_all: charge-position derivatives via invariance of each single-charge term
  if (kind == 2) {
    DerivEngine eng(ang);
    auto all = eng.nuclear_all(sv[0], sv[1], q);
    std::vector<double> va(all.begin(), all.end());
    cx.check("nuclear_all-AB", L + 1, va.data(), ref.data(), 6 * nb, scale);
    std::vector<double> sum(3 * nb, 0.0), zero(3 * nb, 0.0);
    for (std::size_t c = 0; c < 2 + q.size(); ++c)
      for (std::size_t i = 0; i < 3 * nb; ++i) sum[i] += va[c * 3 * nb + i];
    cx.check("nuclear_all-invariance", L + 1, sum.data(), zero.data(), 3 * nb, scale);
    for (std::size_t k = 0; k < q.size(); ++k) {
      const std::vector<PointCharge> q1 = {q[k]};
      DerivCase d1 = dc;
      d1.op = [q1](const Views& v, double* o) {
        O::Workspace w;
        O::nuclear(v[0], v[1], q1, Angular::Cartesian, w, o);
      };
      std::vector<double> rc(3 * nb, 0.0);
      for (int d = 0; d < 2; ++d) {
        const std::vector<double> r1 = deriv_block(d1.op, sv, 1, d, ang);
        for (std::size_t i = 0; i < 3 * nb; ++i) rc[i] -= r1[i];
      }
      cx.check("nuclear_all-charge", L + 1, va.data() + (2 + k) * 3 * nb, rc.data(), 3 * nb, scale);
    }
  }
  // kernel entry (bit-identical to the engine)
  {
    K::Workspace ws;
    std::vector<double> kb(2 * 3 * nb);
    if (kind == 0) K::overlap_deriv(sv[0], sv[1], ang, ws, kb.data());
    if (kind == 1) K::kinetic_deriv(sv[0], sv[1], ang, ws, kb.data());
    if (kind == 2) K::nuclear_deriv(sv[0], sv[1], q, ang, ws, kb.data());
    if (kind == 3) K::multipole_deriv(sv[0], sv[1], org.data(), order, ang, ws, kb.data());
    cx.check("kernel-oracle", L + 1, kb.data(), ref.data(), kb.size(), scale);
  }
}

// ---- Coulomb and three-centre overlap -----------------------------------------------------------
void case_dcoul(Ctx& cx, Rng& r) {
  const int kind = r.i(0, 3);  // 0 (a|b), 1 (ab|c), 2 int abc, 3 (ab|cd)
  static const char* names[4] = {"2c", "3c", "ovl3c", "4c"};
  const int n = kind == 0 ? 2 : kind == 3 ? 4 : 3;
  DerivCase dc;
  dc.t = random_tuple(r, n, deriv_gp(*cx.opt, n));
  const double w = kind == 2 ? 0.0 : r.pick(omega_set());
  std::ostringstream os;
  os << names[kind] << " " << dc.t.desc << " omega " << w;
  cx.desc = os.str();
  cx.cond_tol = conditioning_tol(dc.t.sh);
  if (w <= -5.0) {
    cx.suffix = "@erfc-big";
    cx.suffix_tol = 1e-6;
  }
  const Basis bs = make_basis(dc.t.sh, dc.t.ang, dc.t.norm);
  Views sv;
  for (int i = 0; i < n; ++i) sv.push_back(bs.shell(static_cast<std::size_t>(i)));
  int L = 0;
  for (const auto& s : sv) L += s.l;
  dc.ncentre = n;
  dc.omega = w;
  dc.dump_class = kind == 0 ? "coulomb_2c" : kind == 1 ? "coulomb_3c" : kind == 2 ? "overlap_3c" : "coulomb_4c";
  const Angular ang = dc.t.ang;
  switch (kind) {
    case 0:
      dc.op = [w](const Views& v, double* o) {
        O::Workspace ws;
        O::coulomb_2c(v[0], v[1], w, Angular::Cartesian, ws, o);
      };
      dc.scale = [w](const Views& v, Angular g) { return std::sqrt(one_diag(v[0], g, w) * one_diag(v[1], g, w)); };
      dc.engine = [w](DerivEngine& e, const Views& v) {
        auto s = e.coulomb(v[0], v[1], w);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
    case 1:
      dc.op = [w](const Views& v, double* o) {
        O::Workspace ws;
        O::coulomb_3c(v[0], v[1], v[2], w, Angular::Cartesian, ws, o);
      };
      dc.scale = [w](const Views& v, Angular g) { return std::sqrt(pair_diag(v[0], v[1], g, w) * one_diag(v[2], g, w)); };
      dc.engine = [w](DerivEngine& e, const Views& v) {
        auto s = e.coulomb(v[0], v[1], v[2], w);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
    case 2:
      dc.op = [](const Views& v, double* o) { O::ovl3_ref(v[0], v[1], v[2], o); };
      dc.scale = [](const Views& v, Angular g) {
        // crude rigorous-type scale: product of overlap CS factors (no sup norm): use the oracle block max
        std::size_t nn = block_size(v, 1, Angular::Cartesian);
        std::vector<double> x(nn);
        O::ovl3_ref(v[0], v[1], v[2], x.data());
        return std::max(max_abs(x.data(), nn), ovl3_scale(v[0], v[1], v[2], g));
      };
      dc.engine = [](DerivEngine& e, const Views& v) {
        auto s = e.overlap(v[0], v[1], v[2]);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
    default:
      dc.op = [w](const Views& v, double* o) {
        O::Workspace ws;
        O::coulomb_4c(v[0], v[1], v[2], v[3], w, Angular::Cartesian, ws, o);
      };
      dc.scale = [w](const Views& v, Angular g) {
        return std::sqrt(pair_diag(v[0], v[1], g, w) * pair_diag(v[2], v[3], g, w));
      };
      dc.engine = [w](DerivEngine& e, const Views& v) {
        auto s = e.coulomb(v[0], v[1], v[2], v[3], w);
        return std::vector<double>(s.begin(), s.end());
      };
      break;
  }
  if (w < 0) {  // erfc: absolute noise ~1e-16 of the full-range integrals (see classes_coulomb.cpp)
    ScaleOp full;
    if (kind == 0) full = [](const Views& v, Angular g) { return std::sqrt(one_diag(v[0], g, 0.0) * one_diag(v[1], g, 0.0)); };
    if (kind == 1) full = [](const Views& v, Angular g) { return std::sqrt(pair_diag(v[0], v[1], g, 0.0) * one_diag(v[2], g, 0.0)); };
    if (kind == 3)
      full = [](const Views& v, Angular g) { return std::sqrt(pair_diag(v[0], v[1], g, 0.0) * pair_diag(v[2], v[3], g, 0.0)); };
    double fs = 0;
    for (int d = 0; d < n; ++d) fs = std::max(fs, deriv_scale(full, sv, d));
    DerivEngine e0(ang);  // the full-range derivative block itself (Schwarz factors can underflow)
    std::span<const double> f0;
    if (kind == 0) f0 = e0.coulomb(sv[0], sv[1], 0.0);
    if (kind == 1) f0 = e0.coulomb(sv[0], sv[1], sv[2], 0.0);
    if (kind == 3) f0 = e0.coulomb(sv[0], sv[1], sv[2], sv[3], 0.0);
    cx.floor_scale = 1e-4 * std::max(fs, max_abs(f0.data(), f0.size()));
  }
  double scale = 0;
  const std::vector<double> ref = run_common(cx, dc, sv, L, scale);
  const std::size_t nb = block_size(sv, 1, ang);
  K::Workspace ws;
  // mask kernels: every non-empty subset of centres must reproduce the corresponding slices
  const unsigned full = (1u << n) - 1;
  const unsigned mask = static_cast<unsigned>(r.i(1, static_cast<int>(full)));
  auto extract = [&](unsigned m) {
    std::vector<double> e;
    for (int d = 0; d < n; ++d)
      if (m & (1u << d)) e.insert(e.end(), ref.begin() + d * 3 * nb, ref.begin() + (d + 1) * 3 * nb);
    return e;
  };
  const std::vector<double> want = extract(mask);
  std::vector<double> got(want.size());
  const std::string ms = "mask" + std::to_string(mask);
  if (kind == 1) {
    K::coulomb_3c_deriv(sv[0], sv[1], sv[2], w, ang, mask, ws, got.data());
    cx.check("sv-mask", L + 1, got.data(), want.data(), want.size(), scale);
    // pair-data entries with random need bits (must contain what the mask asks for)
    unsigned need = 0;
    if (mask & 1u) need |= K::kPairNeedA;
    if (mask & 2u) need |= K::kPairNeedB;
    if (r.chance(0.5)) need |= K::kPairNeedA | K::kPairNeedB;
    K::Workspace::Scope sc(ws);
    const K::DerivPair dp = K::make_deriv_pair(sv[0], sv[1], ang, need | K::kPairNeedBase, ws);
    std::fill(got.begin(), got.end(), 0.0);
    K::coulomb_3c_deriv(dp, sv[2], w, mask, ws, got.data());
    cx.check("pair-view", L + 1, got.data(), want.data(), want.size(), scale);
    const K::ShellPairData c1 = K::make_one_centre_data(sv[2], ang, ws);
    K::coulomb_3c_deriv(dp, c1, w, mask, ws, got.data());
    cx.check("pair-one", L + 1, got.data(), want.data(), want.size(), scale);
    K::deriv_ref::coulomb_3c_deriv(sv[0], sv[1], sv[2], w, ang, mask, ws, got.data());
    cx.check("deriv_ref", L + 1, got.data(), want.data(), want.size(), scale);
  } else if (kind == 0) {
    std::vector<double> g2(2 * 3 * nb);
    K::coulomb_2c_deriv(sv[0], sv[1], w, ang, ws, g2.data());
    cx.check("sv", L + 1, g2.data(), ref.data(), g2.size(), scale);
    K::Workspace::Scope sc(ws);
    const K::ShellPairData a1 = K::make_one_centre_data(sv[0], ang, ws, r.chance(0.5));
    const K::ShellPairData b1 = K::make_one_centre_data(sv[1], ang, ws, r.chance(0.5));
    K::coulomb_2c_deriv(a1, b1, w, ws, g2.data());
    cx.check("pair-one", L + 1, g2.data(), ref.data(), g2.size(), scale);
    K::deriv_ref::coulomb_2c_deriv(sv[0], sv[1], w, ang, ws, g2.data());
    cx.check("deriv_ref", L + 1, g2.data(), ref.data(), g2.size(), scale);
  } else if (kind == 2) {
    K::overlap_3c_deriv(sv[0], sv[1], sv[2], ang, mask, ws, got.data());
    cx.check("sv-mask", L + 1, got.data(), want.data(), want.size(), scale);
    unsigned need = 0;
    if (mask & 1u) need |= K::kPairNeedA;
    if (mask & 2u) need |= K::kPairNeedB;
    if (mask & 4u) need |= K::kPairNeedBase;
    K::Workspace::Scope sc(ws);
    const K::DerivOverlapPair dp = K::make_deriv_overlap_pair(sv[0], sv[1], ang, need | K::kPairNeedBase, ws);
    K::overlap_3c_deriv(dp, sv[2], mask, ws, got.data());
    cx.check("pair", L + 1, got.data(), want.data(), want.size(), scale);
  } else {
    K::coulomb_4c_deriv(sv[0], sv[1], sv[2], sv[3], w, ang, mask, ws, got.data());
    cx.check("sv-mask", L + 1, got.data(), want.data(), want.size(), scale);
    K::Workspace::Scope sc(ws);
    unsigned nab = K::kPairNeedBase, ncd = K::kPairNeedBase;
    if (mask & 1u) nab |= K::kPairNeedA;
    if (mask & 2u) nab |= K::kPairNeedB;
    if (mask & 4u) ncd |= K::kPairNeedA;
    if (mask & 8u) ncd |= K::kPairNeedB;
    if (mask == full && r.chance(0.5)) {
      nab |= K::kPairNeedA | K::kPairNeedB | (r.chance(0.5) ? K::kPairNeedCombined : 0u);
      ncd |= r.chance(0.5) ? K::kPairNeedA : K::kPairNeedB;
    }
    const K::DerivPair ab = K::make_deriv_pair(sv[0], sv[1], ang, nab, ws);
    const K::DerivPair cd = K::make_deriv_pair(sv[2], sv[3], ang, ncd, ws);
    std::fill(got.begin(), got.end(), 0.0);
    K::coulomb_4c_deriv(ab, cd, w, mask, ws, got.data());
    cx.check("pair", L + 1, got.data(), want.data(), want.size(), scale);
    if (!cx.opt->smoke) {
      K::deriv_ref::coulomb_4c_deriv(sv[0], sv[1], sv[2], sv[3], w, ang, mask, ws, got.data());
      cx.check("deriv_ref", L + 1, got.data(), want.data(), want.size(), scale);
    }
  }
  // finite differences (4-point) of the energy Engine for one random centre and direction, smooth shells only
  double emax = 0;
  for (const auto& s : sv)
    for (int p = 0; p < s.nprim; ++p) emax = std::max(emax, s.exps[p]);
  if (emax < 50.0 && kind != 2) {
    const int d = r.i(0, n - 1), x = r.i(0, 2);
    const double h = 1e-3;
    std::vector<Shell> sh = dc.t.sh;
    std::vector<double> f[4];
    const double off[4] = {-2 * h, -h, h, 2 * h};
    for (int s = 0; s < 4; ++s) {
      std::vector<Shell> s2 = sh;
      s2[static_cast<std::size_t>(d)].center[x] += off[s];
      const Basis b2 = make_basis(s2, ang, dc.t.norm);
      Engine e(ang);
      std::span<const double> v;
      if (kind == 0) v = e.coulomb(b2.shell(0), b2.shell(1), w);
      if (kind == 1) v = e.coulomb(b2.shell(0), b2.shell(1), b2.shell(2), w);
      if (kind == 3) v = e.coulomb(b2.shell(0), b2.shell(1), b2.shell(2), b2.shell(3), w);
      f[s].assign(v.begin(), v.end());
    }
    std::vector<double> fd(nb);
    for (std::size_t i = 0; i < nb; ++i) fd[i] = (f[0][i] - 8 * f[1][i] + 8 * f[2][i] - f[3][i]) / (12 * h);
    cx.check("finite-diff", L + 1, ref.data() + (d * 3 + x) * nb, fd.data(), nb, scale, 1e-6);
  }
}

const Register r1("deriv_1e", case_d1e, 2.0);
const Register r2("deriv_coulomb", case_dcoul, 8.0);

}  // namespace
}  // namespace stress
