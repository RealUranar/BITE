// gtoint_stress: short-range (erfc) Coulomb at large |omega| and large separations (class "erfc").
//
// The erfc integrals are evaluated directly (math::boys_erfc). Checks, all relative to the erfc block's OWN
// Schwarz scale with the default tolerance (no 1/r floor):
//  * library kernels (ShellView, pair data, Engine) vs the prototype oracle (whose md::hermite_r shares the
//    seeds; the seeds themselves are checked against a 40-digit reference in unit.test_boys_erfc);
//  * erf + erfc = 1/r (relative to the 1/r scale);
//  * one primitive s pair: erfc/1r ratio against the closed form (erfc(sqrt(uT)) - erfc(sqrt T)) / erf(sqrt T)
//    with std::erfc, RELATIVE TO THE VALUE ITSELF (exponentially small blocks included), wherever that formula
//    is cancellation-free (erfc(sqrt T) <= erfc(sqrt(uT)) / 2).
#include <cmath>
#include <vector>

#include "gtoint/engine.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "oracle/kernels.hpp"
#include "oracle_util.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"

namespace stress {
namespace {

namespace K = gtoint::kernel;
namespace O = gtoint::oracle;

double pdiag(const ShellView& a, const ShellView& b, Angular ang, double w) {
  K::Workspace ws;
  const K::ShellPairData ab = K::make_shell_pair_data(a, b, ang, ws, 0.0);
  std::vector<double> d(static_cast<std::size_t>(ab.nrows));
  K::coulomb_4c_diag(ab, w, ws, d.data());
  return max_abs(d.data(), d.size());
}
double odiag(const ShellView& a, Angular ang, double w) {
  O::Workspace ows;
  const int n = ndim(a, ang);
  std::vector<double> x(static_cast<std::size_t>(n) * n);
  O::coulomb_2c(a, a, w, ang, ows, x.data());
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[static_cast<std::size_t>(i) * n + i]));
  return m;
}

/// centres of a "separated" tuple: a chain with random gaps 0.5..60 bohr (or all coincident)
std::vector<Vec3> separated_centres(Rng& r, int n, std::string& pat) {
  std::vector<Vec3> c(static_cast<std::size_t>(n));
  if (r.chance(0.1)) {
    pat = "coincident";
    for (auto& x : c) x = {0.3, -0.2, 0.1};
    return c;
  }
  pat = "separated";
  Vec3 p = {r.u(-1, 1), r.u(-1, 1), r.u(-1, 1)};
  for (int i = 0; i < n; ++i) {
    c[static_cast<std::size_t>(i)] = p;
    Vec3 d = {r.u(-1, 1), r.u(-1, 1), r.u(-1, 1)};
    const double nd = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-12;
    const double gap = r.chance(0.2) ? 0.0 : r.logu(0.5, 60.0);
    for (int k = 0; k < 3; ++k) p[k] += gap * d[k] / nd;
  }
  return c;
}

void case_erfc(Ctx& cx, Rng& r) {
  static const std::vector<double> ws_set = {-0.3, -5.0, -30.0, -1e3, -1e4};
  const double w0 = r.pick(ws_set);
  const double w = std::isnan(cx.opt->omega) ? w0 : cx.opt->omega;
  const int kind = r.i(0, 3);  // 0: (a|b), 1: (ab|c), 2: (ab|cd), 3: one primitive (s|s) closed form
  const int n = kind == 1 ? 3 : kind == 2 ? 4 : 2;
  GenParams gp;
  gp.arity = n;
  gp.maxl = kind == 3 ? 0 : std::min(cx.opt->maxl, kind == 0 ? 8 : kind == 1 ? 6 : 4);
  gp.maxprim = kind == 2 ? 5 : 8;
  gp.max_block = kind == 2 ? 1e5 : 3e5;
  std::string pat;
  const auto cen = separated_centres(r, n, pat);
  Tuple t;
  t.ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  t.norm = random_norm(r);
  for (int i = 0; i < n; ++i) {
    Shell s = random_shell(r, random_l(r, gp.maxl), gp, cen[static_cast<std::size_t>(i)]);
    if (kind == 3) {  // one primitive
      s.exponents.resize(1);
      s.ncontr = 1;
      s.coefficients = {1.0};
    }
    t.sh.push_back(s);
  }
  {
    std::ostringstream os;
    os << (t.ang == Angular::Spherical ? "sph " : "cart ") << norm_name(t.norm) << " " << pat << " kind " << kind
       << " omega " << w;
    for (std::size_t i = 0; i < t.sh.size(); ++i) os << " " << static_cast<char>('a' + i) << "=" << shell_desc(t.sh[i]);
    cx.desc = os.str();
  }
  cx.cond_tol = conditioning_tol(t.sh);
  tag_erfc(cx, w, t.sh);
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  std::vector<ShellView> sv;
  for (int i = 0; i < n; ++i) sv.push_back(bs.shell(static_cast<std::size_t>(i)));
  std::size_t nb = 1;
  int L = 0;
  for (const auto& s : sv) {
    nb *= static_cast<std::size_t>(ndim(s, t.ang));
    L += s.l;
  }
  K::Workspace ws;
  O::Workspace ows;
  std::vector<double> got(nb), ref(nb), x(nb), full(nb), erf(nb);
  Engine eng(t.ang);
  auto lib = [&](double om, double* o) {
    if (n == 2) K::coulomb_2c(sv[0], sv[1], om, t.ang, ws, o);
    else if (n == 3) K::coulomb_3c(sv[0], sv[1], sv[2], om, t.ang, ws, o);
    else K::coulomb_4c(sv[0], sv[1], sv[2], sv[3], om, t.ang, ws, o);
  };
  auto scale_of = [&](double om) {
    if (n == 2) return std::sqrt(odiag(sv[0], t.ang, om) * odiag(sv[1], t.ang, om));
    if (n == 3) return std::sqrt(pdiag(sv[0], sv[1], t.ang, om) * odiag(sv[2], t.ang, om));
    return std::sqrt(pdiag(sv[0], sv[1], t.ang, om) * pdiag(sv[2], sv[3], t.ang, om));
  };
  lib(w, got.data());
  const double floor = oracle_block(
      [&](Angular g, double* o) {
        if (n == 2) O::coulomb_2c(sv[0], sv[1], w, g, ows, o);
        else if (n == 3) O::coulomb_3c(sv[0], sv[1], sv[2], w, g, ows, o);
        else O::coulomb_4c(sv[0], sv[1], sv[2], sv[3], w, g, ows, o);
      },
      n == 2 ? std::initializer_list<ShellView>{sv[0], sv[1]}
             : n == 3 ? std::initializer_list<ShellView>{sv[0], sv[1], sv[2]}
                      : std::initializer_list<ShellView>{sv[0], sv[1], sv[2], sv[3]},
      1, t.ang, ref.data());
  const double scale = std::max({scale_of(w), max_abs(ref.data(), nb), floor});
  cx.check("sv-oracle", L, got.data(), ref.data(), nb, scale);
  if (!cx.opt->dump.empty()) {  // cartesian blocks for hp_ref.py
    Dump d(cx.opt->dump);
    d.line(n == 2 ? "class coulomb_2c" : n == 3 ? "class coulomb_3c" : "class coulomb_4c");
    std::ostringstream os;
    os.precision(17);
    os << "omega " << w;
    d.line(os.str());
    std::size_t nc = 1;
    for (const auto& s : sv) {
      d.shell(s);
      nc *= static_cast<std::size_t>(ndim(s, Angular::Cartesian));
    }
    std::ostringstream sc;
    sc.precision(17);
    sc << "scale " << scale;
    d.line(sc.str());
    std::vector<double> lc(nc), oc(nc);
    if (n == 2) {
      K::coulomb_2c(sv[0], sv[1], w, Angular::Cartesian, ws, lc.data());
      O::coulomb_2c(sv[0], sv[1], w, Angular::Cartesian, ows, oc.data());
    } else if (n == 3) {
      K::coulomb_3c(sv[0], sv[1], sv[2], w, Angular::Cartesian, ws, lc.data());
      O::coulomb_3c(sv[0], sv[1], sv[2], w, Angular::Cartesian, ows, oc.data());
    } else {
      K::coulomb_4c(sv[0], sv[1], sv[2], sv[3], w, Angular::Cartesian, ws, lc.data());
      O::coulomb_4c(sv[0], sv[1], sv[2], sv[3], w, Angular::Cartesian, ows, oc.data());
    }
    d.block("block", "lib", lc.data(), nc);
    d.block("block", "oracle", oc.data(), nc);
  }
  // pair-data / Engine routes
  if (n == 2) {
    auto e = eng.coulomb(sv[0], sv[1], w);
    cx.check("engine-oracle", L, e.data(), ref.data(), nb, scale);
  } else if (n == 3) {
    auto e = eng.coulomb(sv[0], sv[1], sv[2], w);
    cx.check("engine-oracle", L, e.data(), ref.data(), nb, scale);
    K::Workspace::Scope s(ws);
    const K::ShellPairData ab = K::make_shell_pair_data(sv[0], sv[1], t.ang, ws, 0.0);
    K::coulomb_3c(ab, sv[2], w, ws, x.data());
    cx.check("pd-oracle", L, x.data(), ref.data(), nb, scale);
  } else {
    auto e = eng.coulomb(sv[0], sv[1], sv[2], sv[3], w);
    cx.check("engine-oracle", L, e.data(), ref.data(), nb, scale);
    K::Workspace::Scope s(ws);
    const K::ShellPairData ab = K::make_shell_pair_data(sv[0], sv[1], t.ang, ws, 0.0);
    const K::ShellPairData cd = K::make_shell_pair_data(sv[2], sv[3], t.ang, ws, 0.0);
    K::coulomb_4c(ab, cd, w, ws, x.data(), 0.0);
    cx.check("pd-oracle", L, x.data(), ref.data(), nb, scale);
  }
  // erf + erfc = 1/r
  lib(0.0, full.data());
  lib(-w, erf.data());
  for (std::size_t i = 0; i < nb; ++i) x[i] = erf[i] + got[i];
  cx.check("erf+erfc", L, x.data(), full.data(), nb, std::max(scale_of(0.0), max_abs(full.data(), nb)));
  // closed form, relative to the value itself
  if (kind == 3) {
    const double a = t.sh[0].exponents[0], b = t.sh[1].exponents[0];
    double R2 = 0;
    for (int k = 0; k < 3; ++k) {
      const double d = t.sh[0].center[k] - t.sh[1].center[k];
      R2 += d * d;
    }
    const double rho = a * b / (a + b), T = rho * R2, w2 = w * w, u = w2 / (rho + w2);
    const double e1 = std::erfc(std::sqrt(u * T)), e2 = std::erfc(std::sqrt(T));
    if (T > 0 && e1 > 1e-280 && e2 <= 0.5 * e1 && std::abs(full[0]) > 0) {
      const double ratio_ref = (e1 - e2) / std::erf(std::sqrt(T));
      const double ratio = got[0] / full[0];
      const double rel = std::abs(ratio - ratio_ref) / ratio_ref;
      // std::erfc ~1 ulp; d ln erfc(x)/d ln x ~ 2 x^2 = 2uT amplifies the rounding of T (and of R2)
      const double tol = 1e-13 + 4.4e-16 * (u * T + 1.0) + cx.cond_tol;
      cx.record("closed-form-rel", 0, rel / tol * cx.opt->tol);
      if (!(rel <= tol)) {
        std::ostringstream os;
        os.precision(17);
        os << "relative error " << rel << " > " << tol << " (ratio " << ratio << " ref " << ratio_ref << ", T " << T
           << ", u " << u << ")";
        cx.fail_msg("closed-form-rel", os.str());
      }
    }
  }
}

}  // namespace

const Register r_erfc("erfc", case_erfc, 2.0);

}  // namespace stress
