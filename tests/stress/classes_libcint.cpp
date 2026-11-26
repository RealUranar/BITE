// gtoint_stress: libcint as an additional oracle where it is trustworthy (low angular momentum, omega >= 0;
// docs/libcint_accuracy_notes.md). Built only when the libcint reference target exists.
#if defined(GTOINT_STRESS_LIBCINT)
#include <vector>

#include "gtoint/engine.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"

namespace stress {
namespace {

namespace K = gtoint::kernel;

void case_libcint(Ctx& cx, Rng& r) {
  const int kind = r.i(0, 5);  // 0 overlap, 1 kinetic, 2 nuclear, 3 (a|b), 4 (ab|c), 5 (ab|cd)
  const int nsh = kind <= 3 ? 2 : (kind == 4 ? 3 : 4);
  GenParams gp;
  gp.maxl = std::min(cx.opt->maxl, 3);
  gp.arity = nsh;
  gp.max_block = 5e4;
  gp.maxprim = 6;
  gp.emin = 1e-2;  // libcint's own accuracy degrades for extreme exponents; stay in its reliable range
  gp.emax = 1e5;
  const Tuple t = random_tuple(r, nsh, gp, 0.5, true);
  const double w = (kind >= 3) ? r.pick(std::vector<double>{0.0, 0.0, 0.3, 5.0}) : 0.0;
  static const char* names[6] = {"overlap", "kinetic", "nuclear", "2c", "3c", "4c"};
  std::ostringstream os;
  os << names[kind] << " " << t.desc << " omega " << w;
  cx.desc = os.str();
  cx.cond_tol = conditioning_tol(t.sh);
  cx.floor_scale = 1e-100;  // libcint drops primitive products below its exponential cut-off
  const Basis bs = make_basis(t.sh, t.ang, t.norm);
  gtoint::ref::CintEnv env({&bs});
  env.set_omega(w);
  Engine eng(t.ang);
  std::vector<ShellView> v;
  for (int i = 0; i < nsh; ++i) v.push_back(bs.shell(static_cast<std::size_t>(i)));
  std::vector<double> got, ref;
  std::vector<PointCharge> q;
  auto cp = [&](std::span<const double> s) { got.assign(s.begin(), s.end()); };
  using gtoint::ref::RefOp;
  switch (kind) {
    case 0:
      cp(eng.overlap(v[0], v[1]));
      ref = env.block(RefOp::Overlap, {{0, 0}, {0, 1}});
      break;
    case 1:
      cp(eng.kinetic(v[0], v[1]));
      ref = env.block(RefOp::Kinetic, {{0, 0}, {0, 1}});
      break;
    case 2:
      q = {{r.u(1, 8), t.sh[0].center}, {r.u(-2, 2), {r.u(-3, 3), r.u(-3, 3), r.u(-3, 3)}}};
      cp(eng.nuclear(v[0], v[1], q));
      ref = env.nuclear_block({0, 0}, {0, 1}, q);
      break;
    case 3:
      cp(eng.coulomb(v[0], v[1], w));
      ref = env.block(RefOp::Coulomb2c, {{0, 0}, {0, 1}});
      break;
    case 4:
      cp(eng.coulomb(v[0], v[1], v[2], w));
      ref = env.block(RefOp::Coulomb3c, {{0, 0}, {0, 1}, {0, 2}});
      break;
    default:
      cp(eng.coulomb(v[0], v[1], v[2], v[3], w));
      ref = env.block(RefOp::Coulomb4c, {{0, 0}, {0, 1}, {0, 2}, {0, 3}});
      break;
  }
  if (got.size() != ref.size()) {
    cx.expect("size", false, "libcint block size differs");
    return;
  }
  // scale: Cauchy-Schwarz of the class (positive operators), at least the block maxima
  auto dmax = [&](std::span<const double> s, std::size_t nn) {
    double m = 0;
    for (std::size_t i = 0; i < nn; ++i) m = std::max(m, std::abs(s[i * nn + i]));
    return m;
  };
  auto nd = [&](const ShellView& s) { return static_cast<std::size_t>(eng.dim(s)); };
  double cs = 0;
  std::vector<PointCharge> qa = q;
  for (auto& c : qa) c.charge = std::abs(c.charge);
  if (kind <= 3) {
    auto one = [&](const ShellView& s) {
      if (kind == 0) return dmax(eng.overlap(s, s), nd(s));
      if (kind == 1) return dmax(eng.kinetic(s, s), nd(s));
      if (kind == 2) return dmax(eng.nuclear(s, s, qa), nd(s));
      return dmax(eng.coulomb(s, s, w), nd(s));
    };
    cs = std::sqrt(one(v[0]) * one(v[1]));
  } else {
    const double qab = dmax(eng.coulomb(v[0], v[1], v[0], v[1], w), nd(v[0]) * nd(v[1]));
    const double qcd = kind == 4 ? dmax(eng.coulomb(v[2], v[2], w), nd(v[2]))
                                 : dmax(eng.coulomb(v[2], v[3], v[2], v[3], w), nd(v[2]) * nd(v[3]));
    cs = std::sqrt(qab * qcd);
  }
  const double scale = std::max({cs, max_abs(ref.data(), ref.size()), max_abs(got.data(), got.size())});
  // libcint screens primitive products (exponential cut-off): its Coulomb blocks carry errors up to ~1e-6 of the
  // Schwarz scale and tiny blocks come back as exact zeros (hp_ref.py confirms gtoint in such cases)
  if (kind >= 3 && max_abs(ref.data(), ref.size()) == 0.0) return;
  cx.check(std::string("libcint-") + names[kind], t.Ltot(), got.data(), ref.data(), got.size(), scale,
           kind >= 3 ? 1e-5 : 1e-10);
  if (!cx.opt->dump.empty() && kind >= 3) {  // for hp_ref.py: library and libcint blocks
    Dump du(cx.opt->dump);
    std::ostringstream o2;
    o2.precision(17);
    o2 << "class coulomb_" << (kind - 1) << "c\nomega " << w << "\nscale " << scale;
    du.line(o2.str());
    for (const ShellView& s : v) du.shell(s);
    const char* tag = t.ang == Angular::Spherical ? "sphblock" : "block";
    du.block(tag, "lib", got.data(), got.size());
    du.block(tag, "libcint", ref.data(), ref.size());
    if (t.ang == Angular::Spherical) {
      bool done[11] = {};
      for (const ShellView& s : v)
        if (!done[s.l]) {
          done[s.l] = true;
          du.c2s(s.l);
        }
    }
  }
}

const Register r1("libcint", case_libcint, 1.0);

}  // namespace
}  // namespace stress
#endif
