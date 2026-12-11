// bite_stress: whole-tensor drivers (dense, packed, pair list), screening on/off/estimate, thread counts,
// C ABI, density-contracted drivers, derivative drivers and gradient helpers - every element / block
// against the ShellView-level routes (Engine / DerivEngine), which the kernel classes check against the
// oracles.
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/drivers.hpp"
#include "bite/engine.hpp"
#include "bite/fock.hpp"
#include "bite/bite.h"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "oracle_util.hpp"
#include "stress_common.hpp"
#include "stress_dump.hpp"

namespace stress {
namespace {

// ---------------------------------------------------------------------------------------------
// random basis sets for the drivers
// ---------------------------------------------------------------------------------------------
struct BasisSet {
  std::vector<Shell> sh;
  Angular ang = Angular::Spherical;
  Normalization norm = Normalization::Unit;
  std::unique_ptr<Basis> b;
  bite_basis* cb = nullptr;
  BasisSet() = default;
  BasisSet(const BasisSet&) = delete;
  ~BasisSet() { bite_basis_destroy(cb); }
  void build() {
    b = std::make_unique<Basis>(sh, ang, norm);
    std::vector<int> l, np, nc;
    std::vector<double> ctr, ex, co;
    for (const Shell& s : sh) {
      l.push_back(s.l);
      np.push_back(static_cast<int>(s.exponents.size()));
      nc.push_back(s.ncontr);
      ctr.insert(ctr.end(), s.center.begin(), s.center.end());
      ex.insert(ex.end(), s.exponents.begin(), s.exponents.end());
      co.insert(co.end(), s.coefficients.begin(), s.coefficients.end());
    }
    const int normc = norm == Normalization::Unit ? BITE_NORM_UNIT
                      : norm == Normalization::Primitive ? BITE_NORM_PRIMITIVE : BITE_NORM_RAW;
    if (bite_basis_create(&cb, static_cast<int64_t>(sh.size()), l.data(), ctr.data(), np.data(), nc.data(), ex.data(),
                            static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()),
                            ang == Angular::Spherical ? 1 : 0, normc) != 0)
      throw std::runtime_error(std::string("bite_basis_create failed: ") + bite_last_error());
  }
  std::vector<int> atoms() const {
    std::vector<int> a;
    for (const Shell& s : sh) a.push_back(s.atom);
    return a;
  }
};

struct System {
  std::vector<Vec3> atoms;
  std::string desc;
};

System random_system(Rng& r) {
  System s;
  const int na = r.i(1, 5);
  const int mode = r.i(0, 3);
  for (int i = 0; i < na; ++i) {
    Vec3 x{r.u(-2.5, 2.5), r.u(-2.5, 2.5), r.u(-2.5, 2.5)};
    if (mode == 1 && i > 0) x = {s.atoms[0][0] + r.u(-0.5, 0.5) * 1e-6, s.atoms[0][1], s.atoms[0][2]};
    if (mode == 2 && r.chance(0.4)) x = {r.u(-150, 150), r.u(-150, 150), r.u(-150, 150)};  // far fragments
    if (mode == 3) x = {3.0 * i, 0.0, 0.0};                                              // chain
    s.atoms.push_back(x);
  }
  s.desc = std::to_string(na) + " atoms mode " + std::to_string(mode);
  return s;
}

void fill_basis(Rng& r, BasisSet& bs, const System& sys, int nshell, int maxl, Angular ang, Normalization norm,
                int maxcontr = 3) {
  GenParams gp;
  gp.maxl = maxl;
  gp.maxprim = 6;
  gp.maxcontr = maxcontr;
  gp.arity = 2;
  gp.max_block = 2e3;
  bs.ang = ang;
  bs.norm = norm;
  for (int i = 0; i < nshell; ++i) {
    const int at = r.i(0, static_cast<int>(sys.atoms.size()) - 1);
    Shell s = random_shell(r, random_l(r, maxl), gp, sys.atoms[static_cast<std::size_t>(at)]);
    s.atom = at;
    if (r.chance(0.15))  // extreme primitive (tight ones capped at the supported maximum, bite::max_exponent)
      s.exponents[0] = r.chance(0.5) ? 1e-3 * r.u(1, 3) : std::min(1e6 * r.u(1, 5), bite::max_exponent(s.l));
    bs.sh.push_back(s);
  }
  bs.build();
}

std::string basis_desc(const BasisSet& bs) {
  std::ostringstream os;
  os << (bs.ang == Angular::Spherical ? "sph " : "cart ") << norm_name(bs.norm) << " [";
  for (const Shell& s : bs.sh) os << " " << s.l << "/" << s.exponents.size() << "/" << s.ncontr;
  os << " ] nbf " << bs.b->nbf();
  return os.str();
}

int pick_threads(Rng& r) {
  static const std::vector<int> t = {1, 3, 8, 32};
  return r.pick(t);
}

ExecOptions exec(int nt, double w, const Screening& s) {
  ExecOptions o;
  o.nthreads = nt;
  o.omega = w;
  o.screening = s;
  return o;
}
bite_exec_options cexec(const ExecOptions& o) {
  bite_exec_options c;
  bite_exec_options_init(&c);
  c.nthreads = o.nthreads;
  c.omega = o.omega;
  c.screening = !o.screening.enabled || !(o.screening.threshold > 0)
                    ? BITE_SCREEN_OFF
                    : (o.screening.mode == Screening::Mode::Estimate ? BITE_SCREEN_ESTIMATE : BITE_SCREEN_RIGOROUS);
  c.threshold = o.screening.threshold;
  return c;
}

/// screened vs unscreened: every element bit-equal, or the unscreened value below the allowed error
void check_screened(Ctx& cx, const std::string& route, int L, const std::vector<double>& scr,
                    const std::vector<double>& off, double allowed_in) {
  const double allowed = allowed_in > 0 ? allowed_in + cx.opt->tol * cx.floor_scale : 0.0;
  double worst = 0;
  std::size_t wi = 0;
  for (std::size_t i = 0; i < off.size(); ++i) {
    const double d = std::abs(scr[i] - off[i]);
    if (d > worst) {
      worst = d;
      wi = i;
    }
  }
  cx.record(route, L, allowed > 0 ? worst / allowed : worst);  // recorded as a fraction of the allowed error
  if (!(worst <= allowed)) {
    std::ostringstream os;
    os.precision(17);
    os << "screening error " << worst << " > allowed " << allowed << " at " << wi << " (screened " << scr[wi]
       << ", unscreened " << off[wi] << ")";
    cx.fail_msg(route, os.str());
  }
}

Screening random_screening(Rng& r) {
  Screening s;
  const int m = r.i(0, 3);
  if (m == 0) return Screening::off();
  s.threshold = m == 1 ? 1e-14 : (m == 2 ? 1e-10 : 1e-8);
  s.mode = r.chance(0.3) ? Screening::Mode::Estimate : Screening::Mode::Rigorous;
  return s;
}
double allowed_error(const Screening& s) {
  if (!s.enabled || !(s.threshold > 0)) return 0.0;
  return (s.mode == Screening::Mode::Estimate ? 10.0 : 1.0) * s.threshold * (1 + 1e-6);
}

int maxL(const BasisSet& b) {
  int m = 0;
  for (const Shell& s : b.sh) m = std::max(m, s.l);
  return m;
}

// ============================================================================================
// one-electron drivers
// ============================================================================================
void case_drv1e(Ctx& cx, Rng& r) {
  const System sys = random_system(r);
  BasisSet bs;
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  fill_basis(r, bs, sys, r.i(1, 6), std::min(cx.opt->maxl, 4), ang, random_norm(r));
  cx.desc = sys.desc + " " + basis_desc(bs);
  cx.cond_tol = conditioning_tol(bs.sh, 6.0);
  const Basis& B = *bs.b;
  const std::size_t n = B.nbf();
  const int nt = pick_threads(r);
  Engine eng(ang);
  std::vector<PointCharge> q;
  const int nq = r.chance(0.2) ? r.i(500, 2000) : r.i(0, 8);
  for (int i = 0; i < nq; ++i) q.push_back(PointCharge{r.u(-3, 9), {r.u(-6, 6), r.u(-6, 6), r.u(-6, 6)}});
  const int order = r.i(0, 4);
  const std::array<double, 3> O3{r.u(-2, 2), r.u(-2, 2), r.u(-2, 2)};
  const int ncomp = (order + 1) * (order + 2) / 2;
  const int L = 2 * maxL(bs);
  for (int kind = 0; kind < 4; ++kind) {
    const int nc = kind == 3 ? ncomp : 1;
    std::vector<double> d1(nc * n * n), dk(nc * n * n), ref(nc * n * n), cv(nc * n * n);
    const ExecOptions o1 = exec(1, 0, {}), ok = exec(nt, 0, {});
    int rc = 0;
    const bite_exec_options cok = cexec(ok);
    if (kind == 0) {
      overlap(B, d1.data(), o1);
      overlap(B, dk.data(), ok);
      rc = bite_overlap(bs.cb, cv.data(), static_cast<int64_t>(cv.size()), &cok);
    } else if (kind == 1) {
      kinetic(B, d1.data(), o1);
      kinetic(B, dk.data(), ok);
      rc = bite_kinetic(bs.cb, cv.data(), static_cast<int64_t>(cv.size()), &cok);
    } else if (kind == 2) {
      nuclear(B, q, d1.data(), o1);
      nuclear(B, q, dk.data(), ok);
      std::vector<double> qc, qx;
      for (const auto& c : q) {
        qc.push_back(c.charge);
        qx.insert(qx.end(), c.position.begin(), c.position.end());
      }
      rc = bite_nuclear(bs.cb, static_cast<int64_t>(q.size()), qc.data(), qx.data(), cv.data(),
                          static_cast<int64_t>(cv.size()), &cok);
    } else {
      multipole(B, O3, order, d1.data(), o1);
      multipole(B, O3, order, dk.data(), ok);
      rc = bite_multipole(bs.cb, O3.data(), order, cv.data(), static_cast<int64_t>(cv.size()), &cok);
    }
    static const char* names[4] = {"overlap", "kinetic", "nuclear", "multipole"};
    const std::string nm = names[kind];
    cx.expect(nm + "-capi-rc", rc == 0, std::string("C ABI failed: ") + bite_last_error());
    // reference: Engine blocks
    for (std::size_t i = 0; i < B.nshell(); ++i)
      for (std::size_t j = 0; j < B.nshell(); ++j) {
        const ShellView a = B.shell(i), b = B.shell(j);
        std::span<const double> blk;
        if (kind == 0) blk = eng.overlap(a, b);
        if (kind == 1) blk = eng.kinetic(a, b);
        if (kind == 2) blk = eng.nuclear(a, b, q);
        if (kind == 3) blk = eng.multipole(a, b, O3, order);
        const int na = ndim(a, ang), nb = ndim(b, ang);
        for (int c = 0; c < nc; ++c)
          for (int x = 0; x < na; ++x)
            for (int y = 0; y < nb; ++y)
              ref[(c * n + a.offset + x) * n + b.offset + y] = blk[(static_cast<std::size_t>(c) * na + x) * nb + y];
      }
    const double sc = max_abs(ref.data(), ref.size());
    cx.check(nm + "-dense", L, d1.data(), ref.data(), ref.size(), sc);
    cx.check(nm + "-threads", L, dk.data(), d1.data(), ref.size(), sc, 0.0);
    if (rc == 0) cx.check(nm + "-capi", L, cv.data(), d1.data(), ref.size(), sc, 0.0);
    // symmetric operators: exactly symmetric output (documented)
    bool sym = true;
    for (int c = 0; c < nc && sym; ++c)
      for (std::size_t x = 0; x < n && sym; ++x)
        for (std::size_t y = 0; y < x; ++y)
          if (d1[(c * n + x) * n + y] != d1[(c * n + y) * n + x]) {
            sym = false;
            break;
          }
    cx.expect(nm + "-exact-symmetry", sym, "driver output not exactly symmetric");
  }
  // overlap(bra, ket) with a second basis
  {
    BasisSet b2;
    fill_basis(r, b2, sys, r.i(1, 4), std::min(cx.opt->maxl, 4), ang, random_norm(r));
    const std::size_t n2 = b2.b->nbf();
    std::vector<double> m(n * n2), ref(n * n2), cv(n * n2);
    overlap(B, *b2.b, m.data(), exec(nt, 0, {}));
    for (std::size_t i = 0; i < B.nshell(); ++i)
      for (std::size_t j = 0; j < b2.b->nshell(); ++j) {
        const ShellView a = B.shell(i), b = b2.b->shell(j);
        auto blk = eng.overlap(a, b);
        const int na = ndim(a, ang), nb = ndim(b, ang);
        for (int x = 0; x < na; ++x)
          for (int y = 0; y < nb; ++y) ref[(a.offset + x) * n2 + b.offset + y] = blk[static_cast<std::size_t>(x) * nb + y];
      }
    cx.check("overlap-mixed", L, m.data(), ref.data(), m.size(), max_abs(ref.data(), ref.size()));
    const bite_exec_options cok = cexec(exec(nt, 0, {}));
    const int rc = bite_overlap_mixed(bs.cb, b2.cb, cv.data(), static_cast<int64_t>(cv.size()), &cok);
    cx.expect("overlap-mixed-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check("overlap-mixed-capi", L, cv.data(), m.data(), m.size(), 1.0, 0.0);
  }
}

// ============================================================================================
// (P|Q), (mu nu|P), <mu nu P>: dense, packed, pair list; screening; threads; C ABI
// ============================================================================================
void case_drv3c(Ctx& cx, Rng& r) {
  const System sys = random_system(r);
  BasisSet orb, aux;
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  const int ml = std::min(cx.opt->maxl, 3);
  fill_basis(r, orb, sys, r.i(1, 6), ml, ang, random_norm(r));
  fill_basis(r, aux, sys, r.i(1, 6), std::min(cx.opt->maxl, 4), ang, random_norm(r), 2);
  const double w = r.pick(omega_set());
  {
    std::vector<Shell> tag_sh = orb.sh;
    tag_sh.insert(tag_sh.end(), aux.sh.begin(), aux.sh.end());
    tag_erfc(cx, w, tag_sh);
  }
  const Screening scr = random_screening(r);
  const int nt = pick_threads(r);
  std::ostringstream os;
  os << sys.desc << " orb " << basis_desc(orb) << " aux " << basis_desc(aux) << " omega " << w << " thr "
     << (scr.enabled ? scr.threshold : 0) << (scr.mode == Screening::Mode::Estimate ? " est" : "") << " nt " << nt;
  cx.desc = os.str();
  {
    std::vector<Shell> all = orb.sh;
    all.insert(all.end(), aux.sh.begin(), aux.sh.end());
    cx.cond_tol = conditioning_tol(all);
  }
  const Basis &Bo = *orb.b, &Ba = *aux.b;
  const std::size_t n = Bo.nbf(), m = Ba.nbf();
  const int L = 2 * maxL(orb) + maxL(aux);
  Engine eng(ang);
  const double allowed = allowed_error(scr);
  // ---- (P|Q)
  {
    std::vector<double> off(m * m), s1(m * m), sk(m * m), ref(m * m), cv(m * m);
    coulomb_2c(Ba, off.data(), exec(1, w, Screening::off()));
    coulomb_2c(Ba, s1.data(), exec(1, w, scr));
    coulomb_2c(Ba, sk.data(), exec(nt, w, scr));
    for (std::size_t i = 0; i < Ba.nshell(); ++i)
      for (std::size_t j = 0; j < Ba.nshell(); ++j) {
        const ShellView a = Ba.shell(i), b = Ba.shell(j);
        auto blk = eng.coulomb(a, b, w);
        const int na = ndim(a, ang), nb = ndim(b, ang);
        for (int x = 0; x < na; ++x)
          for (int y = 0; y < nb; ++y) ref[(a.offset + x) * m + b.offset + y] = blk[static_cast<std::size_t>(x) * nb + y];
      }
    const double sc = max_abs(ref.data(), ref.size());
    cx.check("2c-dense", L, off.data(), ref.data(), ref.size(), sc);
    check_screened(cx, "2c-screen", L, s1, off, allowed);
    cx.check("2c-threads", L, sk.data(), s1.data(), ref.size(), sc, 0.0);
    const bite_exec_options co = cexec(exec(nt, w, scr));
    const int rc = bite_coulomb_2c(aux.cb, cv.data(), static_cast<int64_t>(cv.size()), &co);
    cx.expect("2c-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check("2c-capi", L, cv.data(), s1.data(), cv.size(), sc, 0.0);
  }
  for (int cls = 0; cls < 2; ++cls) {  // 0 Coulomb, 1 overlap
    const std::string nm = cls == 0 ? "3c" : "ovl3c";
    const double ww = cls == 0 ? w : 0.0;
    std::vector<double> off(n * n * m), s1(n * n * m), sk(n * n * m), ref(n * n * m), cv(n * n * m);
    auto dense = [&](const ExecOptions& o, double* out) {
      if (cls == 0) coulomb_3c(Bo, Ba, out, o);
      else overlap_3c(Bo, Ba, out, o);
    };
    dense(exec(1, ww, Screening::off()), off.data());
    dense(exec(1, ww, scr), s1.data());
    dense(exec(nt, ww, scr), sk.data());
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j < Bo.nshell(); ++j)
        for (std::size_t k = 0; k < Ba.nshell(); ++k) {
          const ShellView a = Bo.shell(i), b = Bo.shell(j), c = Ba.shell(k);
          auto blk = cls == 0 ? eng.coulomb(a, b, c, ww) : eng.overlap_3c(a, b, c);
          const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang);
          for (int x = 0; x < na; ++x)
            for (int y = 0; y < nb; ++y)
              for (int z = 0; z < nc; ++z)
                ref[((a.offset + x) * n + b.offset + y) * m + c.offset + z] =
                    blk[(static_cast<std::size_t>(x) * nb + y) * nc + z];
        }
    // natural scale of the tensor: Schwarz (Coulomb) or sup-norm bound (overlap), maximised over blocks
    double nat = 0.0;
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        const ShellView a = Bo.shell(i), b = Bo.shell(j);
        double qab = 0.0;
        if (cls == 0) {
          auto d4 = eng.coulomb(a, b, a, b, ww);
          const std::size_t nr = static_cast<std::size_t>(ndim(a, ang)) * ndim(b, ang);
          for (std::size_t x = 0; x < nr; ++x) qab = std::max(qab, std::abs(d4[x * nr + x]));
        }
        for (std::size_t k = 0; k < Ba.nshell(); ++k) {
          const ShellView c = Ba.shell(k);
          if (cls == 0) {
            auto d2 = eng.coulomb(c, c, ww);
            const int nc = ndim(c, ang);
            double qc = 0.0;
            for (int x = 0; x < nc; ++x) qc = std::max(qc, std::abs(d2[static_cast<std::size_t>(x) * nc + x]));
            nat = std::max(nat, std::sqrt(qab * qc));
          } else {
            nat = std::max(nat, ovl3_scale(a, b, c, ang));
          }
        }
      }
    const double sc = std::max(max_abs(ref.data(), ref.size()), nat);
    cx.check(nm + "-dense", L, off.data(), ref.data(), ref.size(), sc);
    check_screened(cx, nm + "-screen", L, s1, off, allowed);
    cx.check(nm + "-threads", L, sk.data(), s1.data(), ref.size(), sc, 0.0);
    const bite_exec_options co = cexec(exec(nt, ww, scr));
    int rc = cls == 0 ? bite_coulomb_3c(orb.cb, aux.cb, cv.data(), static_cast<int64_t>(cv.size()), &co)
                      : bite_overlap_3c(orb.cb, aux.cb, cv.data(), static_cast<int64_t>(cv.size()), &co);
    cx.expect(nm + "-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check(nm + "-capi", L, cv.data(), s1.data(), cv.size(), sc, 0.0);
    // packed
    const std::size_t np = n * (n + 1) / 2;
    std::vector<double> pk(np * m, -1.0), pkc(np * m);
    if (cls == 0) coulomb_3c_packed(Bo, Ba, pk.data(), exec(nt, ww, scr));
    else overlap_3c_packed(Bo, Ba, pk.data(), exec(nt, ww, scr));
    std::vector<double> pref(np * m);
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu <= mu; ++nu)
        for (std::size_t P = 0; P < m; ++P) pref[packed_pair_index(mu, nu) * m + P] = s1[(mu * n + nu) * m + P];
    cx.check(nm + "-packed", L, pk.data(), pref.data(), pk.size(), sc, 0.0);
    rc = cls == 0 ? bite_coulomb_3c_packed(orb.cb, aux.cb, pkc.data(), static_cast<int64_t>(pkc.size()), &co)
                  : bite_overlap_3c_packed(orb.cb, aux.cb, pkc.data(), static_cast<int64_t>(pkc.size()), &co);
    cx.expect(nm + "-packed-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check(nm + "-packed-capi", L, pkc.data(), pk.data(), pk.size(), sc, 0.0);
    // significant pairs and pair-list layout (random order, duplicates allowed)
    const std::vector<ShellPair> sig = cls == 0 ? coulomb_3c_significant_pairs(Bo, Ba, exec(nt, ww, scr))
                                                : overlap_3c_significant_pairs(Bo, Ba, exec(nt, ww, scr));
    // every pair absent from the list must have only zero blocks in the screened dense tensor
    {
      std::vector<char> in(Bo.nshell() * Bo.nshell(), 0);
      for (const ShellPair& p : sig) in[p.i * Bo.nshell() + p.j] = 1;
      bool ok = true;
      for (std::size_t i = 0; i < Bo.nshell() && ok; ++i)
        for (std::size_t j = 0; j <= i && ok; ++j) {
          if (in[i * Bo.nshell() + j]) continue;
          const ShellView a = Bo.shell(i), b = Bo.shell(j);
          for (int x = 0; x < ndim(a, ang) && ok; ++x)
            for (int y = 0; y < ndim(b, ang) && ok; ++y)
              for (std::size_t P = 0; P < m; ++P)
                if (s1[((a.offset + x) * n + b.offset + y) * m + P] != 0.0) {
                  ok = false;
                  break;
                }
        }
      cx.expect(nm + "-sigpairs", ok, "a pair missing from significant_pairs has non-zero screened blocks");
    }
    std::vector<ShellPair> list;
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j)
        if (r.chance(0.6)) list.push_back(ShellPair{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    if (!list.empty() && r.chance(0.3)) list.push_back(list[0]);
    for (std::size_t i = list.size(); i > 1; --i) std::swap(list[i - 1], list[static_cast<std::size_t>(r.i(0, static_cast<int>(i) - 1))]);
    const std::size_t need = pair_blocks_size(Bo, Ba, list);
    std::vector<double> pl(need + 3, 4321.0);
    if (cls == 0) coulomb_3c_pairs(Bo, Ba, list, pl.data(), exec(nt, ww, scr));
    else overlap_3c_pairs(Bo, Ba, list, pl.data(), exec(nt, ww, scr));
    std::vector<double> plref;
    for (const ShellPair& p : list) {
      const ShellView a = Bo.shell(p.i), b = Bo.shell(p.j);
      for (int x = 0; x < ndim(a, ang); ++x)
        for (int y = 0; y < ndim(b, ang); ++y)
          for (std::size_t P = 0; P < m; ++P) plref.push_back(s1[((a.offset + x) * n + b.offset + y) * m + P]);
    }
    cx.expect(nm + "-pairs-size", plref.size() == need, "pair_blocks_size mismatch");
    if (plref.size() == need) cx.check(nm + "-pairs", L, pl.data(), plref.data(), need, sc, 0.0);
    cx.expect(nm + "-pairs-tail", pl[need] == 4321.0 && pl[need + 2] == 4321.0, "pair-list driver wrote past the end");
    std::vector<int64_t> cpairs;
    for (const ShellPair& p : list) {
      cpairs.push_back(static_cast<int64_t>(p.i));
      cpairs.push_back(static_cast<int64_t>(p.j));
    }
    std::vector<double> plc(need);
    rc = cls == 0 ? bite_coulomb_3c_pairs(orb.cb, aux.cb, cpairs.data(), static_cast<int64_t>(list.size()),
                                            plc.data(), static_cast<int64_t>(need), &co)
                  : bite_overlap_3c_pairs(orb.cb, aux.cb, cpairs.data(), static_cast<int64_t>(list.size()),
                                            plc.data(), static_cast<int64_t>(need), &co);
    cx.expect(nm + "-pairs-capi-rc", rc == 0 || list.empty(), bite_last_error());
    if (rc == 0 && need > 0) cx.check(nm + "-pairs-capi", L, plc.data(), pl.data(), need, sc, 0.0);
  }
}

// ============================================================================================
// (mu nu|la si) dense
// ============================================================================================
void case_drv4c(Ctx& cx, Rng& r) {
  const System sys = random_system(r);
  BasisSet orb;
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  fill_basis(r, orb, sys, r.i(1, 5), std::min(cx.opt->maxl, 2), ang, random_norm(r), 2);
  const double w = r.pick(omega_set());
  tag_erfc(cx, w, orb.sh);
  const Screening scr = random_screening(r);
  const int nt = pick_threads(r);
  std::ostringstream os;
  os << sys.desc << " orb " << basis_desc(orb) << " omega " << w << " thr " << (scr.enabled ? scr.threshold : 0)
     << " nt " << nt;
  cx.desc = os.str();
  cx.cond_tol = conditioning_tol(orb.sh);
  const Basis& B = *orb.b;
  const std::size_t n = B.nbf(), n4 = n * n * n * n;
  if (n4 > 3e6) return;
  const int L = 4 * maxL(orb);
  std::vector<double> off(n4), s1(n4), sk(n4), ref(n4), cv(n4);
  coulomb_4c(B, off.data(), exec(1, w, Screening::off()));
  coulomb_4c(B, s1.data(), exec(1, w, scr));
  coulomb_4c(B, sk.data(), exec(nt, w, scr));
  Engine eng(ang);
  const std::size_t ns = B.nshell();
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j < ns; ++j)
      for (std::size_t k = 0; k < ns; ++k)
        for (std::size_t l = 0; l < ns; ++l) {
          const ShellView a = B.shell(i), b = B.shell(j), c = B.shell(k), d = B.shell(l);
          auto blk = eng.coulomb(a, b, c, d, w);
          const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang), nd = ndim(d, ang);
          for (int x = 0; x < na; ++x)
            for (int y = 0; y < nb; ++y)
              for (int z = 0; z < nc; ++z)
                for (int t = 0; t < nd; ++t)
                  ref[(((a.offset + x) * n + b.offset + y) * n + c.offset + z) * n + d.offset + t] =
                      blk[((static_cast<std::size_t>(x) * nb + y) * nc + z) * nd + t];
        }
  const double sc = max_abs(ref.data(), n4);
  cx.check("4c-dense", L, off.data(), ref.data(), n4, sc);
  check_screened(cx, "4c-screen", L, s1, off, allowed_error(scr));
  cx.check("4c-threads", L, sk.data(), s1.data(), n4, sc, 0.0);
  const bite_exec_options co = cexec(exec(nt, w, scr));
  const int rc = bite_coulomb_4c(orb.cb, cv.data(), static_cast<int64_t>(n4), &co);
  cx.expect("4c-capi-rc", rc == 0, bite_last_error());
  if (rc == 0) cx.check("4c-capi", L, cv.data(), s1.data(), n4, sc, 0.0);
  // exact 8-fold symmetry of the output
  bool sym = true;
  for (std::size_t a = 0; a < n && sym; ++a)
    for (std::size_t b = 0; b < n && sym; ++b)
      for (std::size_t c = 0; c < n && sym; ++c)
        for (std::size_t d = 0; d < n; ++d) {
          const double v = s1[((a * n + b) * n + c) * n + d];
          if (v != s1[((b * n + a) * n + c) * n + d] || v != s1[((c * n + d) * n + a) * n + b] ||
              v != s1[((a * n + b) * n + d) * n + c]) {
            sym = false;
            break;
          }
        }
  cx.expect("4c-exact-symmetry", sym, "4c tensor not exactly 8-fold symmetric");
  // build_jk against the dense tensor (random non-symmetric densities, some zero blocks)
  const std::size_t nd = static_cast<std::size_t>(r.i(1, 3));
  std::vector<double> D(nd * n * n);
  for (double& x : D) x = r.chance(0.2) ? 0.0 : r.u(-1, 1);
  std::vector<double> J(nd * n * n), K(nd * n * n), Jr(nd * n * n, 0.0), Kr(nd * n * n, 0.0), Jk(nd * n * n),
      Kk(nd * n * n);
  build_jk(B, nd, D.data(), J.data(), K.data(), exec(1, w, scr));
  build_jk(B, nd, D.data(), Jk.data(), Kk.data(), exec(nt, w, scr));
  double dmax = 0;
  for (std::size_t d = 0; d < nd; ++d)
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu < n; ++nu) {
        double sj = 0, sk2 = 0;
        for (std::size_t la = 0; la < n; ++la)
          for (std::size_t si = 0; si < n; ++si) {
            const double Ds = 0.5 * (D[(d * n + la) * n + si] + D[(d * n + si) * n + la]);
            dmax = std::max(dmax, std::abs(Ds));
            sj += off[((mu * n + nu) * n + la) * n + si] * Ds;
            sk2 += off[((mu * n + la) * n + nu) * n + si] * Ds;
          }
        Jr[(d * n + mu) * n + nu] = sj;
        Kr[(d * n + mu) * n + nu] = sk2;
      }
  // allowed: rounding of the sums plus nfunc^2 * threshold * max(1, max|D|) per skipped quartet (documented)
  const double jks = std::max(max_abs(Jr.data(), Jr.size()), max_abs(Kr.data(), Kr.size()));
  const double scrall = allowed_error(scr) * static_cast<double>(n * n) * std::max(1.0, dmax) *
                        static_cast<double>(ns * ns * ns * ns);
  cx.check("jk-J", L, J.data(), Jr.data(), J.size(), std::max(jks, 1e-300), (1e-11 * jks + scrall) / std::max(jks, 1e-300));
  cx.check("jk-K", L, K.data(), Kr.data(), K.size(), std::max(jks, 1e-300), (1e-11 * jks + scrall) / std::max(jks, 1e-300));
  cx.check("jk-threads", L, Jk.data(), J.data(), J.size(), 1.0, 0.0);
  cx.check("jk-threads", L, Kk.data(), K.data(), K.size(), 1.0, 0.0);
}

// ============================================================================================
// density-contracted three-index drivers, density fitting
// ============================================================================================
void case_drvcontr(Ctx& cx, Rng& r) {
  const System sys = random_system(r);
  BasisSet orb, aux;
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  fill_basis(r, orb, sys, r.i(1, 6), std::min(cx.opt->maxl, 3), ang, random_norm(r));
  fill_basis(r, aux, sys, r.i(1, 6), std::min(cx.opt->maxl, 4), ang, random_norm(r), 2);
  const double w = r.pick(omega_set());
  {
    std::vector<Shell> tag_sh = orb.sh;
    tag_sh.insert(tag_sh.end(), aux.sh.begin(), aux.sh.end());
    tag_erfc(cx, w, tag_sh);
  }
  const Screening scr = random_screening(r);
  const int nt = pick_threads(r);
  const FitMetric metric = r.chance(0.5) ? FitMetric::Coulomb : FitMetric::Overlap;
  std::ostringstream os;
  os << sys.desc << " orb " << basis_desc(orb) << " aux " << basis_desc(aux) << " omega " << w << " thr "
     << (scr.enabled ? scr.threshold : 0) << " nt " << nt << (metric == FitMetric::Coulomb ? " coulomb" : " overlap");
  cx.desc = os.str();
  {
    std::vector<Shell> all = orb.sh;
    all.insert(all.end(), aux.sh.begin(), aux.sh.end());
    cx.cond_tol = conditioning_tol(all);
  }
  const Basis &Bo = *orb.b, &Ba = *aux.b;
  const std::size_t n = Bo.nbf(), m = Ba.nbf();
  const int L = 2 * maxL(orb) + maxL(aux);
  const double ww = metric == FitMetric::Coulomb ? w : 0.0;
  std::vector<double> T(n * n * m);
  if (metric == FitMetric::Coulomb) coulomb_3c(Bo, Ba, T.data(), exec(1, ww, Screening::off()));
  else overlap_3c(Bo, Ba, T.data(), exec(1, ww, Screening::off()));
  // natural scale of the three-index tensor (Schwarz / sup-norm bound; erfc: its own Schwarz bound)
  double natT = 0.0;
  {
    Engine eng(ang);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j)
        for (std::size_t k = 0; k < Ba.nshell(); ++k) {
          const ShellView a = Bo.shell(i), b = Bo.shell(j), c = Ba.shell(k);
          if (metric == FitMetric::Overlap) {
            natT = std::max(natT, ovl3_scale(a, b, c, ang));
            continue;
          }
          {
            const double wq = ww;
            auto d4 = eng.coulomb(a, b, a, b, wq);
            const std::size_t nr = static_cast<std::size_t>(ndim(a, ang)) * ndim(b, ang);
            double qab = 0.0;
            for (std::size_t x = 0; x < nr; ++x) qab = std::max(qab, std::abs(d4[x * nr + x]));
            auto d2 = eng.coulomb(c, c, wq);
            const int nc = ndim(c, ang);
            double qc = 0.0;
            for (int x = 0; x < nc; ++x) qc = std::max(qc, std::abs(d2[static_cast<std::size_t>(x) * nc + x]));
            natT = std::max(natT, std::sqrt(qab * qc));
          }
        }
  }
  const std::size_t nd = static_cast<std::size_t>(r.i(1, 3));
  std::vector<double> D(nd * n * n);
  for (double& x : D) x = r.chance(0.25) ? 0.0 : r.u(-1, 1);
  if (r.chance(0.2)) std::fill(D.begin(), D.end(), 0.0);  // all-zero density
  double dsum = 0.0;
  for (std::size_t d = 0; d < nd; ++d) {
    double s = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) s += std::abs(D[d * n * n + i]);
    dsum = std::max(dsum, s);
  }
  std::vector<double> g(nd * m), gk(nd * m), gr(nd * m, 0.0);
  contract_3c_density(Bo, Ba, metric, nd, D.data(), g.data(), exec(1, ww, scr));
  contract_3c_density(Bo, Ba, metric, nd, D.data(), gk.data(), exec(nt, ww, scr));
  double gabs = 0, dmax = 0;
  for (std::size_t d = 0; d < nd; ++d)
    for (std::size_t P = 0; P < m; ++P) {
      double s = 0, sa = 0;
      for (std::size_t i = 0; i < n * n; ++i) {
        s += D[d * n * n + i] * T[i * m + P];
        sa += std::abs(D[d * n * n + i] * T[i * m + P]);
        dmax = std::max(dmax, std::abs(D[d * n * n + i]));
      }
      gr[d * m + P] = s;
      gabs = std::max(gabs, sa);
    }
  const double nsh = static_cast<double>(Bo.nshell() * Bo.nshell() * Ba.nshell());
  const double scr_allow = allowed_error(scr) * nsh * 2.0 * static_cast<double>(std::max(n, m)) * std::max(1.0, 2 * dmax);
  gabs = std::max(gabs, dsum * natT);
  const double gs = std::max(gabs, 1e-300);
  cx.check("gamma", L, g.data(), gr.data(), g.size(), gs, (1e-13 * gabs + scr_allow) / gs);
  cx.check("gamma-threads", L, gk.data(), g.data(), g.size(), 1.0, 0.0);
  // J = sum_P c_P T
  std::vector<double> c(nd * m);
  for (double& x : c) x = r.chance(0.25) ? 0.0 : r.u(-1, 1);
  std::vector<double> J(nd * n * n), Jk(nd * n * n), Jr(nd * n * n);
  contract_3c_coefficients(Bo, Ba, metric, nd, c.data(), J.data(), exec(1, ww, scr));
  contract_3c_coefficients(Bo, Ba, metric, nd, c.data(), Jk.data(), exec(nt, ww, scr));
  double jabs = 0, cmax = 0;
  for (std::size_t d = 0; d < nd; ++d)
    for (std::size_t i = 0; i < n * n; ++i) {
      double s = 0, sa = 0;
      for (std::size_t P = 0; P < m; ++P) {
        s += c[d * m + P] * T[i * m + P];
        sa += std::abs(c[d * m + P] * T[i * m + P]);
        cmax = std::max(cmax, std::abs(c[d * m + P]));
      }
      Jr[d * n * n + i] = s;
      jabs = std::max(jabs, sa);
    }
  const double scr_allow2 = allowed_error(scr) * nsh * static_cast<double>(std::max(n, m)) * std::max(1.0, cmax);
  {
    double cs = 0.0;
    for (std::size_t d = 0; d < nd; ++d) {
      double s = 0.0;
      for (std::size_t P = 0; P < m; ++P) s += std::abs(c[d * m + P]);
      cs = std::max(cs, s);
    }
    jabs = std::max(jabs, cs * natT);
  }
  const double js = std::max(jabs, 1e-300);
  cx.check("Jcoef", L, J.data(), Jr.data(), J.size(), js, (1e-13 * jabs + scr_allow2) / js);
  cx.check("Jcoef-threads", L, Jk.data(), J.data(), J.size(), 1.0, 0.0);
  // C ABI equivalence
  {
    const bite_exec_options co = cexec(exec(nt, ww, scr));
    std::vector<double> gc(nd * m), Jc(nd * n * n);
    int rc = bite_contract_3c_density(orb.cb, aux.cb, metric == FitMetric::Coulomb ? BITE_METRIC_COULOMB
                                                                                     : BITE_METRIC_OVERLAP,
                                        static_cast<int64_t>(nd), D.data(), static_cast<int64_t>(D.size()), gc.data(),
                                        static_cast<int64_t>(gc.size()), &co);
    cx.expect("gamma-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check("gamma-capi", L, gc.data(), g.data(), g.size(), 1.0, 0.0);
    rc = bite_contract_3c_coefficients(orb.cb, aux.cb, metric == FitMetric::Coulomb ? BITE_METRIC_COULOMB
                                                                                       : BITE_METRIC_OVERLAP,
                                         static_cast<int64_t>(nd), c.data(), static_cast<int64_t>(c.size()), Jc.data(),
                                         static_cast<int64_t>(Jc.size()), &co);
    cx.expect("Jcoef-capi-rc", rc == 0, bite_last_error());
    if (rc == 0) cx.check("Jcoef-capi", L, Jc.data(), J.data(), J.size(), 1.0, 0.0);
  }
  // density fitter: M c = gamma (Cholesky path when well conditioned)
  try {
    FitOptions fo;
    fo.metric = metric;
    fo.exec = exec(nt, ww, scr);
    fo.solver = FitOptions::Solver::Auto;
    DensityFitter fit(Ba, fo);
    std::vector<double> cf(nd * m);
    std::vector<FitResult> res;
    cf = fit.fit(Bo, D, &res);
    const auto M = fit.metric();
    if (fit.info().method == FitInfo::Method::Cholesky && fit.info().condition < 1e8) {
      std::vector<double> Mc(nd * m, 0.0);
      for (std::size_t d = 0; d < nd; ++d)
        for (std::size_t P = 0; P < m; ++P)
          for (std::size_t Q = 0; Q < m; ++Q) Mc[d * m + P] += M[P * m + Q] * cf[d * m + Q];
      const double gm = std::max(max_abs(g.data(), g.size()), 1e-300);
      cx.check("fit-residual", L, Mc.data(), g.data(), Mc.size(), gm, 1e-14 * std::max(1.0, fit.info().condition) * 10);
    }
  } catch (const std::exception& e) {
    cx.fail_msg("fit-exception", e.what());
  }
  // J-engine kernels directly (the route of the Coulomb-metric drivers above), auxiliary l up to 8: per
  // orbital shell pair, Hermite density / Hermite potential vs the Engine's (ab|c) blocks contracted by hand
  {
    BasisSet hx;
    fill_basis(r, hx, sys, r.i(1, 4), std::min(cx.opt->maxl, 8), ang, random_norm(r), 2);
    const Basis& Bh = *hx.b;
    const std::size_t mh = Bh.nbf();
    const int Lh = 2 * maxL(orb) + maxL(hx);
    {
      std::vector<Shell> all = orb.sh;
      all.insert(all.end(), hx.sh.begin(), hx.sh.end());
      cx.suffix.clear();
      cx.suffix_tol = -1.0;
      tag_erfc(cx, w, all);
      cx.cond_tol = conditioning_tol(all);
    }
    Engine eng(ang);
    double qcmax = 0.0;  // max_c sqrt(max (c|c)): natural scale with the pair's Schwarz factor
    for (std::size_t k = 0; k < Bh.nshell(); ++k) {
      const ShellView c = Bh.shell(k);
      const auto d2 = eng.coulomb(c, c, w);
      const std::size_t nc = static_cast<std::size_t>(ndim(c, ang));
      for (std::size_t x = 0; x < nc; ++x) qcmax = std::max(qcmax, std::sqrt(std::abs(d2[x * nc + x])));
    }
    bite::kernel::Workspace kw;
    std::vector<bite::kernel::ShellPairData> cd;
    std::vector<const bite::kernel::ShellPairData*> list;
    std::vector<std::size_t> off;
    for (std::size_t k = 0; k < Bh.nshell(); ++k) cd.push_back(bite::kernel::make_one_centre_data(Bh.shell(k), ang, kw));
    for (std::size_t k = 0; k < Bh.nshell(); ++k) {
      list.push_back(&cd[k]);
      off.push_back(Bh.shell(k).offset);
    }
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        bite::kernel::Workspace::Scope scope(kw);
        const ShellView a = Bo.shell(i), b = Bo.shell(j);
        const bite::kernel::ShellPairData pd = bite::kernel::make_shell_pair_data(a, b, ang, kw);
        const std::size_t nr = static_cast<std::size_t>(pd.nrows);
        std::vector<double> Dp(nr), cv(mh), gr(mh, 0.0), ga(mh, 0.0), jr(nr, 0.0), ja(nr, 0.0);
        double dsum1 = 0.0, csum1 = 0.0, qab = 0.0;
        for (double& x : Dp) dsum1 += std::abs(x = r.u(-1, 1));
        for (double& x : cv) csum1 += std::abs(x = r.u(-1, 1));
        {
          const auto d4 = eng.coulomb(a, b, a, b, w);
          for (std::size_t x = 0; x < nr; ++x) qab = std::max(qab, std::abs(d4[x * nr + x]));
          qab = std::sqrt(qab);
        }
        for (std::size_t k = 0; k < Bh.nshell(); ++k) {
          const ShellView c = Bh.shell(k);
          const std::size_t nc = static_cast<std::size_t>(ndim(c, ang));
          const auto blk = eng.coulomb(a, b, c, w);
          for (std::size_t x = 0; x < nr; ++x)
            for (std::size_t f = 0; f < nc; ++f) {
              const double v = blk[x * nc + f];
              gr[c.offset + f] += Dp[x] * v;
              ga[c.offset + f] += std::abs(Dp[x] * v);
              jr[x] += v * cv[c.offset + f];
              ja[x] += std::abs(v * cv[c.offset + f]);
            }
        }
        const std::size_t ldh = static_cast<std::size_t>(pd.nprim) * static_cast<std::size_t>(pd.nherm);
        std::vector<double> Dh(ldh + 1), Vh(ldh + 1, 0.0), g(mh, 0.0), J(nr, 0.0);
        bite::kernel::hermite_density(pd, 1, Dp.data(), ldh, Dh.data());
        bite::kernel::coulomb_3c_jdens(pd, 1, Dh.data(), ldh, Dp.data(), list, off.data(), mh, w, kw, g.data());
        bite::kernel::coulomb_3c_jpot(pd, 1, cv.data(), mh, list, off.data(), w, kw, Vh.data(), ldh, J.data());
        bite::kernel::hermite_apply(pd, 1, Vh.data(), ldh, J.data());
        cx.check("jengine-gamma", Lh, g.data(), gr.data(), mh,
                 std::max({max_abs(ga.data(), mh), dsum1 * qab * qcmax, 1e-300}));
        cx.check("jengine-J", Lh, J.data(), jr.data(), nr, std::max({max_abs(ja.data(), nr), csum1 * qab * qcmax, 1e-300}));
      }
  }
}

// ============================================================================================
// derivative drivers and gradient helpers
// ============================================================================================
void case_drvderiv(Ctx& cx, Rng& r) {
  const System sys = random_system(r);
  BasisSet orb, aux;
  const Angular ang = r.chance(0.5) ? Angular::Spherical : Angular::Cartesian;
  fill_basis(r, orb, sys, r.i(1, 5), std::min(cx.opt->maxl, 3), ang, random_norm(r), 2);
  fill_basis(r, aux, sys, r.i(1, 4), std::min(cx.opt->maxl, 3), ang, random_norm(r), 2);
  const double w = r.pick(omega_set());
  {
    std::vector<Shell> tag_sh = orb.sh;
    tag_sh.insert(tag_sh.end(), aux.sh.begin(), aux.sh.end());
    tag_erfc(cx, w, tag_sh);
  }
  const int nt = pick_threads(r);
  std::ostringstream os;
  os << sys.desc << " orb " << basis_desc(orb) << " aux " << basis_desc(aux) << " omega " << w << " nt " << nt;
  cx.desc = os.str();
  {
    std::vector<Shell> all = orb.sh;
    all.insert(all.end(), aux.sh.begin(), aux.sh.end());
    cx.cond_tol = conditioning_tol(all);
  }
  const Basis &Bo = *orb.b, &Ba = *aux.b;
  const std::size_t n = Bo.nbf(), m = Ba.nbf();
  const int natom = static_cast<int>(sys.atoms.size());
  const int L = 2 * maxL(orb) + 1;
  DerivEngine de(ang);
  // The drv_deriv checks compare against an unscreened reference, so the threaded run must not screen either: the default
  // absolute screening (1e-14) legitimately drops elements like 4.7e-18 (seed 1 case 129 maxl 5 failed with rel.err 8e-9).
  const ExecOptions o1 = exec(1, w, {}), ok = exec(nt, w, Screening::off());
  // ---- overlap / kinetic: ip1 drivers vs DerivEngine, and gradients from them
  for (int kind = 0; kind < 2; ++kind) {
    const std::string nm = kind == 0 ? "S" : "T";
    std::vector<double> d1(3 * n * n), dk(3 * n * n), ref(3 * n * n);
    if (kind == 0) {
      overlap_deriv(Bo, d1.data(), o1);
      overlap_deriv(Bo, dk.data(), ok);
    } else {
      kinetic_deriv(Bo, d1.data(), o1);
      kinetic_deriv(Bo, dk.data(), ok);
    }
    // reference from the same unique pair (i >= j) the driver evaluates: A slice, or B slice for the mirror
    double smax = 0, tmax = 0, emax = 0;
    for (std::size_t i = 0; i < Bo.nshell(); ++i) {
      const ShellView a = Bo.shell(i);
      Engine e1(ang);
      auto s = e1.overlap(a, a);
      std::vector<double> sv(s.begin(), s.end());
      auto tk = e1.kinetic(a, a);
      const int na = ndim(a, ang);
      for (int p = 0; p < na; ++p) {
        smax = std::max(smax, std::abs(sv[static_cast<std::size_t>(p) * na + p]));
        tmax = std::max(tmax, std::abs(tk[static_cast<std::size_t>(p) * na + p]));
      }
      for (int p = 0; p < a.nprim; ++p) emax = std::max(emax, a.exps[p]);
    }
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j < Bo.nshell(); ++j) {
        const bool mirror = i < j;
        const ShellView a = Bo.shell(mirror ? j : i), b = Bo.shell(mirror ? i : j);
        auto blk = kind == 0 ? de.overlap(a, b) : de.kinetic(a, b);
        const int na = ndim(a, ang), nb = ndim(b, ang);
        const std::size_t bs = static_cast<std::size_t>(na) * nb;
        for (int x = 0; x < 3; ++x)
          for (int p = 0; p < na; ++p)
            for (int q = 0; q < nb; ++q) {
              const double v = blk[(mirror ? 3 * bs : 0) + x * bs + static_cast<std::size_t>(p) * nb + q];
              if (mirror) ref[(x * n + b.offset + q) * n + a.offset + p] = v;
              else ref[(x * n + a.offset + p) * n + b.offset + q] = v;
            }
      }
    // natural derivative scale: |<d a|b>| <= sqrt(2 T_aa S_bb); kinetic ~ 2 sqrt(emax) T
    const double nat = kind == 0 ? std::sqrt(2 * tmax * smax) : 2 * std::sqrt(emax) * tmax;
    const double sc = std::max(max_abs(ref.data(), ref.size()), nat);
    cx.check(nm + "-deriv", L, d1.data(), ref.data(), ref.size(), sc);
    cx.check(nm + "-deriv-threads", L, dk.data(), d1.data(), ref.size(), sc, 0.0);
    std::vector<double> W(n * n);
    for (double& x : W) x = r.u(-1, 1);
    std::vector<double> g(3 * natom), gr(3 * natom, 0.0);
    if (kind == 0) overlap_gradient(Bo, W.data(), natom, g.data(), ok);
    else kinetic_gradient(Bo, W.data(), natom, g.data(), ok);
    std::vector<int> fatom(n);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (int f = 0; f < Bo.shell(i).nfunc; ++f) fatom[Bo.shell(i).offset + f] = orb.sh[i].atom;
    double ga = 0;
    for (int x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          gr[fatom[mu] * 3 + x] += W[mu * n + nu] * d1[(x * n + mu) * n + nu];
          gr[fatom[nu] * 3 + x] += W[mu * n + nu] * d1[(x * n + nu) * n + mu];
          ga += std::abs(W[mu * n + nu]) * sc;
        }
    cx.check(nm + "-gradient", L, g.data(), gr.data(), g.size(), std::max(ga, 1e-300), 1e-10);
  }
  // ---- (mu nu|P): deriv_orb / deriv_aux vs DerivEngine, RI-J gradient from them
  {
    std::vector<double> dorb(3 * n * n * m), daux(3 * n * n * m), ref(3 * n * n * m), refa(3 * n * n * m);
    coulomb_3c_deriv_orb(Bo, Ba, dorb.data(), ok);
    coulomb_3c_deriv_aux(Bo, Ba, daux.data(), ok);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (std::size_t j = 0; j < Bo.nshell(); ++j)
        for (std::size_t k = 0; k < Ba.nshell(); ++k) {
          const bool mirror = i < j;  // the driver evaluates the unique pair (i >= j)
          const ShellView a = Bo.shell(mirror ? j : i), b = Bo.shell(mirror ? i : j), c = Ba.shell(k);
          auto blk = de.coulomb(a, b, c, w);
          const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang);
          const std::size_t bs = static_cast<std::size_t>(na) * nb * nc;
          for (int x = 0; x < 3; ++x)
            for (int p = 0; p < na; ++p)
              for (int q = 0; q < nb; ++q)
                for (int s = 0; s < nc; ++s) {
                  const std::size_t dst = mirror ? ((x * n + b.offset + q) * n + a.offset + p) * m + c.offset + s
                                                 : ((x * n + a.offset + p) * n + b.offset + q) * m + c.offset + s;
                  const std::size_t src = (static_cast<std::size_t>(p) * nb + q) * nc + s;
                  ref[dst] = blk[(mirror ? 1 : 0) * 3 * bs + x * bs + src];
                  refa[dst] = blk[2 * 3 * bs + x * bs + src];
                }
        }
    const double sc = std::max(max_abs(ref.data(), ref.size()), max_abs(refa.data(), refa.size()));
    // natural scale: the energy tensor times 2 sqrt(max exponent)
    std::vector<double> e3(n * n * m);
    coulomb_3c(Bo, Ba, e3.data(), exec(1, w, Screening::off()));
    double emx = 0;
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (int p = 0; p < Bo.shell(i).nprim; ++p) emx = std::max(emx, Bo.shell(i).exps[p]);
    for (std::size_t i = 0; i < Ba.nshell(); ++i)
      for (int p = 0; p < Ba.shell(i).nprim; ++p) emx = std::max(emx, Ba.shell(i).exps[p]);
    // Schwarz scale sqrt(max (ab|ab) max (P|P)) (the tensor itself can be far below it, e.g. (s s|f) with
    // nearly coincident centres, whose spherical value ~ R^3 is 1e-17 of its cartesian components)
    double qab = 0, qc = 0;
    {
      Engine e1(ang);
      for (std::size_t i = 0; i < Bo.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          auto d4 = e1.coulomb(Bo.shell(i), Bo.shell(j), Bo.shell(i), Bo.shell(j), w);
          const std::size_t nr = static_cast<std::size_t>(ndim(Bo.shell(i), ang)) * ndim(Bo.shell(j), ang);
          for (std::size_t x = 0; x < nr; ++x) qab = std::max(qab, std::abs(d4[x * nr + x]));
        }
      for (std::size_t k = 0; k < Ba.nshell(); ++k) {
        auto d2 = e1.coulomb(Ba.shell(k), Ba.shell(k), w);
        const std::size_t nc = static_cast<std::size_t>(ndim(Ba.shell(k), ang));
        for (std::size_t x = 0; x < nc; ++x) qc = std::max(qc, std::abs(d2[x * nc + x]));
      }
    }
    const double nat3 = 2 * std::sqrt(emx) * std::max(max_abs(e3.data(), e3.size()), std::sqrt(qab * qc));
    cx.check("3c-deriv-orb", L, dorb.data(), ref.data(), ref.size(), std::max(sc, nat3));
    cx.check("3c-deriv-aux", L, daux.data(), refa.data(), refa.size(), std::max(sc, nat3));
    std::vector<double> D(n * n), c(m);
    for (double& x : D) x = r.u(-1, 1);
    for (double& x : c) x = r.u(-1, 1);
    std::vector<double> g(3 * natom), gr(3 * natom, 0.0);
    coulomb_3c_gradient(Bo, Ba, D.data(), c.data(), natom, g.data(), ok);
    std::vector<int> fo(n), fa(m);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (int f = 0; f < Bo.shell(i).nfunc; ++f) fo[Bo.shell(i).offset + f] = orb.sh[i].atom;
    for (std::size_t i = 0; i < Ba.nshell(); ++i)
      for (int f = 0; f < Ba.shell(i).nfunc; ++f) fa[Ba.shell(i).offset + f] = aux.sh[i].atom;
    double ga = 0, fsum = 0;
    for (int x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t P = 0; P < m; ++P) {
            const double f = D[mu * n + nu] * c[P];
            gr[fo[mu] * 3 + x] += f * dorb[((x * n + mu) * n + nu) * m + P];
            gr[fo[nu] * 3 + x] += f * dorb[((x * n + nu) * n + mu) * m + P];
            gr[fa[P] * 3 + x] += f * daux[((x * n + mu) * n + nu) * m + P];
            ga += std::abs(f) * std::max(sc, nat3);
            fsum += std::abs(f);
          }
    // the gradient helpers apply ExecOptions::screening (rigorous derivative Schwarz bound): every skipped
    // derivative integral is below the threshold, so up to 3 tau sum |D c| may be missing per component (fsum
    // already counts every |f| three times); visible when the natural scale approaches tau (erfc, raw shells)
    const double allow3 = ok.screening.enabled ? ok.screening.threshold * fsum / 1e-10 : 0.0;
    cx.check("3c-gradient", L, g.data(), gr.data(), g.size(), std::max({ga, allow3, 1e-300}), 1e-10);
    std::vector<double> g0(3 * natom);
    coulomb_3c_gradient(Bo, Ba, D.data(), c.data(), natom, g0.data(), exec(nt, w, Screening::off()));
    cx.check("3c-gradient-noscreen", L, g0.data(), gr.data(), g.size(), std::max(ga, 1e-300), 1e-10);
    // finite differences of E = sum D c (mn|P) for the component with the largest disagreement (diagnosis)
    {
      std::size_t wi = 0;
      max_diff(g.data(), gr.data(), g.size(), &wi);
      if (std::abs(g[wi] - gr[wi]) > 1e-10 * ga) {
        const int at = static_cast<int>(wi / 3), ax = static_cast<int>(wi % 3);
        double emx = 0;
        for (const Shell& s : orb.sh) for (double e : s.exponents) emx = std::max(emx, e);
        for (const Shell& s : aux.sh) for (double e : s.exponents) emx = std::max(emx, e);
        const double h = 1e-3 / std::sqrt(emx);
        double E[4];
        const double off[4] = {-2 * h, -h, h, 2 * h};
        std::vector<std::vector<double>> Ts(4);
        for (int s = 0; s < 4; ++s) {
          std::vector<Shell> so = orb.sh, sa = aux.sh;
          for (Shell& x : so) if (x.atom == at) x.center[ax] += off[s];
          for (Shell& x : sa) if (x.atom == at) x.center[ax] += off[s];
          const Basis b1(so, ang, orb.norm), b2(sa, ang, aux.norm);
          std::vector<double> T(n * n * m);
          coulomb_3c(b1, b2, T.data(), exec(1, w, Screening::off()));
          double e = 0;
          for (std::size_t i = 0; i < n * n; ++i)
            for (std::size_t P = 0; P < m; ++P) e += D[i] * c[P] * T[i * m + P];
          E[s] = e;
          Ts[s] = T;
        }
        // tensor level: d T / d R_atom from the derivative tensors vs finite differences
        double dmax = 0, fmax = 0;
        std::size_t dwi = 0;
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu)
            for (std::size_t P = 0; P < m; ++P) {
              const std::size_t i = (mu * n + nu) * m + P;
              const double fdt = (Ts[0][i] - 8 * Ts[1][i] + 8 * Ts[2][i] - Ts[3][i]) / (12 * h);
              double an = 0;
              if (fo[mu] == at) an += dorb[((ax * n + mu) * n + nu) * m + P];
              if (fo[nu] == at) an += dorb[((ax * n + nu) * n + mu) * m + P];
              if (fa[P] == at) an += daux[((ax * n + mu) * n + nu) * m + P];
              fmax = std::max(fmax, std::abs(fdt));
              if (std::abs(fdt - an) > dmax) {
                dmax = std::abs(fdt - an);
                dwi = i;
              }
            }
        std::printf("    diag tensor dT/dR: max|fd - analytic| %.3e of max|fd| %.3e at element %zu (P %zu)\n", dmax, fmax,
                    dwi, dwi % m);
        if (!cx.opt->dump.empty()) {  // (mu nu|P) block of that element, derivative w.r.t. the aux centre
          const std::size_t P = dwi % m, mu = dwi / m / n, nu = (dwi / m) % n;
          auto sh_of = [](const Basis& B, std::size_t f) {
            std::size_t s = 0;
            while (s + 1 < B.nshell() && B.shell(s + 1).offset <= f) ++s;
            return s;
          };
          const std::size_t ia = sh_of(Bo, mu), ib = sh_of(Bo, nu);
          for (std::size_t ic = 0; ic < Ba.nshell(); ++ic) {
          const ShellView a = Bo.shell(ia), b = Bo.shell(ib), cc = Ba.shell(ic);
          auto blk = de.coulomb(a, b, cc, w);
          const std::size_t bs = static_cast<std::size_t>(ndim(a, ang)) * ndim(b, ang) * ndim(cc, ang);
          Dump du(cx.opt->dump + ".3c" + std::to_string(ic));
          std::ostringstream os;
          os.precision(17);
          // move every shell of the differentiated atom: aux (index 2) and / or the orbital shells (0, 1)
          os << "class coulomb_3c\nomega " << w << "\nscale " << fmax << "\nderiv " << (aux.sh[ic].atom == at ? 2 : 0) << " "
             << ax << "\nderivgroup";
          if (orb.sh[ia].atom == at) os << " 0";
          if (orb.sh[ib].atom == at) os << " 1";
          if (aux.sh[ic].atom == at) os << " 2";
          du.line(os.str());
          du.shell(a);
          du.shell(b);
          du.shell(cc);
          const char* tag = ang == Angular::Spherical ? "sphblock" : "block";
          // the derivative w.r.t. the atom: sum of the centres located on it
          std::vector<double> sum(bs, 0.0);
          const int cen[3] = {orb.sh[ia].atom, orb.sh[ib].atom, aux.sh[ic].atom};
          for (int ce = 0; ce < 3; ++ce)
            if (cen[ce] == at)
              for (std::size_t e = 0; e < bs; ++e) sum[e] += blk[(static_cast<std::size_t>(ce) * 3 + ax) * bs + e];
          du.block(tag, "engine", sum.data(), bs);
          if (ang == Angular::Spherical) {
            bool done[11] = {};
            for (const ShellView* s : {&a, &b, &cc})
              if (!done[s->l]) {
                done[s->l] = true;
                du.c2s(s->l);
              }
          }
          std::printf("    diag dumped (%zu %zu|%zu), aux on atom %d (differentiated atom %d)\n", ia, ib, ic, aux.sh[ic].atom, at);
          }
          (void)P;
        }
        const double fd = (E[0] - 8 * E[1] + 8 * E[2] - E[3]) / (12 * h);
        // per (pair, aux shell): contracted kernel vs DerivEngine block contracted by hand
        for (std::size_t i = 0; i < Bo.nshell(); ++i)
          for (std::size_t j = 0; j <= i; ++j)
            for (std::size_t k = 0; k < Ba.nshell(); ++k) {
              const ShellView sa = Bo.shell(i), sb = Bo.shell(j), sc = Ba.shell(k);
              bite::kernel::Workspace kw;
              const bite::kernel::DerivPair pd =
                  bite::kernel::make_deriv_pair(sa, sb, ang, bite::kernel::kPairNeedA, kw);
              const std::size_t di = ndim(sa, ang), dj = ndim(sb, ang), dk = ndim(sc, ang);
              std::vector<double> wv(di * dj);
              for (std::size_t x = 0; x < di; ++x)
                for (std::size_t y = 0; y < dj; ++y)
                  wv[x * dj + y] = i == j ? D[(sa.offset + x) * n + sb.offset + y]
                                          : D[(sa.offset + x) * n + sb.offset + y] + D[(sb.offset + y) * n + sa.offset + x];
              const bite::kernel::ContractedBra cbr = bite::kernel::contract_deriv_bra(pd, wv.data(), kw);
              const bite::kernel::ShellPairData c1 = bite::kernel::make_one_centre_data(sc, ang, kw);
              double gk[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
              bite::kernel::coulomb_3c_deriv_contracted(cbr, c1, c.data() + sc.offset, w, kw, gk);
              auto blk = de.coulomb(sa, sb, sc, w);
              const std::size_t bs = di * dj * dk;
              double hand[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
              for (int ce = 0; ce < 3; ++ce)
                for (int xx = 0; xx < 3; ++xx)
                  for (std::size_t r = 0; r < di * dj; ++r)
                    for (std::size_t f = 0; f < dk; ++f)
                      hand[ce][xx] += wv[r] * c[sc.offset + f] * blk[(static_cast<std::size_t>(ce) * 3 + xx) * bs + r * dk + f];
              std::printf("    diag pair (%zu,%zu) aux %zu: A %.10e/%.10e  B %.10e/%.10e  C %.10e/%.10e\n", i, j, k,
                          gk[0][ax], hand[0][ax], gk[1][ax], hand[1][ax], gk[2][ax], hand[2][ax]);
            }
        std::printf("    diag 3c-gradient atom %d axis %d: contracted %.15e  tensors %.15e  finite-diff %.15e\n", at, ax,
                    g[wi], gr[wi], fd);
      }
    }
  }
  // ---- (P|Q) derivative and gradient
  {
    std::vector<double> d2(3 * m * m), ref(3 * m * m);
    coulomb_2c_deriv(Ba, d2.data(), ok);
    for (std::size_t i = 0; i < Ba.nshell(); ++i)
      for (std::size_t j = 0; j < Ba.nshell(); ++j) {
        const bool mirror = i < j;
        const ShellView a = Ba.shell(mirror ? j : i), b = Ba.shell(mirror ? i : j);
        auto blk = de.coulomb(a, b, w);
        const int na = ndim(a, ang), nb = ndim(b, ang);
        const std::size_t bs = static_cast<std::size_t>(na) * nb;
        for (int x = 0; x < 3; ++x)
          for (int p = 0; p < na; ++p)
            for (int q = 0; q < nb; ++q) {
              const double v = blk[(mirror ? 3 * bs : 0) + x * bs + static_cast<std::size_t>(p) * nb + q];
              if (mirror) ref[(x * m + b.offset + q) * m + a.offset + p] = v;
              else ref[(x * m + a.offset + p) * m + b.offset + q] = v;
            }
      }
    cx.check("2c-deriv", L, d2.data(), ref.data(), ref.size(), max_abs(ref.data(), ref.size()));
    std::vector<double> c(m), c2(m);
    for (double& x : c) x = r.u(-1, 1);
    for (double& x : c2) x = r.u(-1, 1);
    std::vector<double> g(3 * natom), gr(3 * natom, 0.0);
    coulomb_2c_gradient(Ba, c.data(), c2.data(), natom, g.data(), ok);
    std::vector<int> fa(m);
    for (std::size_t i = 0; i < Ba.nshell(); ++i)
      for (int f = 0; f < Ba.shell(i).nfunc; ++f) fa[Ba.shell(i).offset + f] = aux.sh[i].atom;
    double ga = 0, fsum = 0;
    for (int x = 0; x < 3; ++x)
      for (std::size_t P = 0; P < m; ++P)
        for (std::size_t Q = 0; Q < m; ++Q) {
          gr[fa[P] * 3 + x] += c[P] * c2[Q] * d2[(x * m + P) * m + Q];
          gr[fa[Q] * 3 + x] += c[P] * c2[Q] * d2[(x * m + Q) * m + P];
          ga += std::abs(c[P] * c2[Q]) * max_abs(ref.data(), ref.size());
          fsum += std::abs(c[P] * c2[Q]);
        }
    const double allow2 = ok.screening.enabled ? ok.screening.threshold * fsum / 1e-10 : 0.0;  // see 3c-gradient
    cx.check("2c-gradient", L, g.data(), gr.data(), g.size(), std::max({ga, allow2, 1e-300}), 1e-10);
  }
  // ---- nuclear: function part + charge part
  {
    std::vector<PointCharge> q;
    std::vector<int> qatom;
    for (int a = 0; a < natom; ++a) {
      q.push_back(PointCharge{r.u(1, 10), sys.atoms[static_cast<std::size_t>(a)]});
      qatom.push_back(r.chance(0.2) ? -1 : a);
    }
    std::vector<double> dv(3 * n * n), D(n * n), qd(3 * q.size());
    nuclear_deriv(Bo, q, dv.data(), ok);
    for (double& x : D) x = r.u(-1, 1);
    nuclear_charge_deriv(Bo, q, D.data(), qd.data(), ok);
    std::vector<double> g(3 * natom), gr(3 * natom, 0.0);
    nuclear_gradient(Bo, q, D.data(), qatom, natom, g.data(), ok);
    // natural scale of a nuclear-attraction derivative: sum|q| * sqrt(emax) * max V-like magnitude ~ sum|q| sqrt(emax)
    double qsum = 0, emx = 0;
    for (const auto& c : q) qsum += std::abs(c.charge);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (int p = 0; p < Bo.shell(i).nprim; ++p) emx = std::max(emx, Bo.shell(i).exps[p]);
    const double qnat = qsum * std::sqrt(emx) * 1e-3;
    std::vector<int> fo(n);
    for (std::size_t i = 0; i < Bo.nshell(); ++i)
      for (int f = 0; f < Bo.shell(i).nfunc; ++f) fo[Bo.shell(i).offset + f] = orb.sh[i].atom;
    double ga = 0;
    for (int x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          gr[fo[mu] * 3 + x] += D[mu * n + nu] * dv[(x * n + mu) * n + nu];
          gr[fo[nu] * 3 + x] += D[mu * n + nu] * dv[(x * n + nu) * n + mu];
          ga += std::abs(D[mu * n + nu]) * std::max(max_abs(dv.data(), dv.size()), qnat);
        }
    for (std::size_t k = 0; k < q.size(); ++k)
      if (qatom[k] >= 0)
        for (int x = 0; x < 3; ++x) gr[qatom[k] * 3 + x] += qd[k * 3 + x];
    cx.check("V-gradient", L, g.data(), gr.data(), g.size(), std::max(ga, 1e-300), 1e-10);
    // invariance of the full gradient when every charge is attached: sum over atoms = 0
  }
  // ---- 4c derivative (tiny bases only)
  if (n <= 12) {
    const std::size_t n4 = n * n * n * n;
    std::vector<double> d4(3 * n4), ref(3 * n4);
    coulomb_4c_deriv(Bo, d4.data(), ok);
    const std::size_t ns = Bo.nshell();
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j < ns; ++j)
        for (std::size_t k = 0; k < ns; ++k)
          for (std::size_t l = 0; l < ns; ++l) {
            const ShellView a = Bo.shell(i), b = Bo.shell(j), c = Bo.shell(k), d = Bo.shell(l);
            auto blk = de.coulomb(a, b, c, d, w);
            const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang), nd = ndim(d, ang);
            const std::size_t bs = static_cast<std::size_t>(na) * nb * nc * nd;
            for (int x = 0; x < 3; ++x)
              for (int p = 0; p < na; ++p)
                for (int qq = 0; qq < nb; ++qq)
                  for (int s = 0; s < nc; ++s)
                    for (int t = 0; t < nd; ++t)
                      ref[(((x * n + a.offset + p) * n + b.offset + qq) * n + c.offset + s) * n + d.offset + t] =
                          blk[x * bs + ((static_cast<std::size_t>(p) * nb + qq) * nc + s) * nd + t];
          }
    // natural scale: the energy tensor times 2 sqrt(max exponent) (derivative of a Gaussian product)
    std::vector<double> e4(n4);
    coulomb_4c(Bo, e4.data(), exec(1, w, Screening::off()));
    double emx = 0;
    for (std::size_t i = 0; i < ns; ++i)
      for (int p = 0; p < Bo.shell(i).nprim; ++p) emx = std::max(emx, Bo.shell(i).exps[p]);
    const double nat4 = std::max(max_abs(ref.data(), ref.size()), 2 * std::sqrt(emx) * max_abs(e4.data(), n4));
    cx.check("4c-deriv", L, d4.data(), ref.data(), ref.size(), nat4);
    // the same derivative with the differentiated function in the LAST slot of DerivEngine (centre D, which
    // the engine derives by translational invariance, D = -(A + B + C))
    std::vector<double> ref2(3 * n4);
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j < ns; ++j)
        for (std::size_t k = 0; k < ns; ++k)
          for (std::size_t l = 0; l < ns; ++l) {
            const ShellView a = Bo.shell(i), b = Bo.shell(j), c = Bo.shell(k), d = Bo.shell(l);
            auto blk = de.coulomb(d, c, b, a, w);  // (dc|ba) = (ab|cd); derivative w.r.t. a = centre 3
            const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang), nd = ndim(d, ang);
            const std::size_t bs = static_cast<std::size_t>(na) * nb * nc * nd;
            for (int x = 0; x < 3; ++x)
              for (int p = 0; p < na; ++p)
                for (int qq = 0; qq < nb; ++qq)
                  for (int s = 0; s < nc; ++s)
                    for (int t = 0; t < nd; ++t)
                      ref2[(((x * n + a.offset + p) * n + b.offset + qq) * n + c.offset + s) * n + d.offset + t] =
                          blk[(3 * 3 + x) * bs + ((static_cast<std::size_t>(t) * nc + s) * nb + qq) * na + p];
          }
    cx.check("4c-deriv-engine-centreD", L, ref2.data(), ref.data(), ref.size(), nat4);
    if (!cx.opt->dump.empty()) {
      // dump the quartet of the worst element in (d c | b a) order with both values for hp_ref.py
      std::size_t wi = 0;
      max_diff(ref2.data(), ref.data(), ref.size(), &wi);
      const std::size_t x = wi / n4, rem = wi % n4;
      const std::size_t mu = rem / (n * n * n), nu = (rem / (n * n)) % n, la = (rem / n) % n, si = rem % n;
      auto shell_of = [&](std::size_t f) {
        std::size_t s = 0;
        while (s + 1 < ns && Bo.shell(s + 1).offset <= f) ++s;
        return s;
      };
      const ShellView a = Bo.shell(shell_of(mu)), b = Bo.shell(shell_of(nu)), c = Bo.shell(shell_of(la)),
                      d = Bo.shell(shell_of(si));
      const int na = ndim(a, ang), nb = ndim(b, ang), nc = ndim(c, ang), nd = ndim(d, ang);
      const std::size_t bs = static_cast<std::size_t>(na) * nb * nc * nd;
      std::vector<double> lib(bs), orc(bs);
      auto bl = de.coulomb(d, c, b, a, w);
      for (std::size_t e = 0; e < bs; ++e) lib[e] = bl[(9 + x) * bs + e];
      auto br = de.coulomb(a, b, c, d, w);  // centre A slice, re-ordered to (d c | b a)
      for (int p = 0; p < na; ++p)
        for (int q2 = 0; q2 < nb; ++q2)
          for (int s = 0; s < nc; ++s)
            for (int t = 0; t < nd; ++t)
              orc[((static_cast<std::size_t>(t) * nc + s) * nb + q2) * na + p] =
                  br[x * bs + ((static_cast<std::size_t>(p) * nb + q2) * nc + s) * nd + t];
      Dump du(cx.opt->dump);
      std::ostringstream os;
      os.precision(17);
      os << "class coulomb_4c\nomega " << w << "\nscale " << max_abs(ref.data(), ref.size()) << "\nderiv 3 " << x;
      du.line(os.str());
      for (const ShellView* s : {&d, &c, &b, &a}) du.shell(*s);
      const char* tag = ang == Angular::Spherical ? "sphblock" : "block";
      du.block(tag, "centreD", lib.data(), bs);
      du.block(tag, "centreA", orc.data(), bs);
      if (ang == Angular::Spherical) {
        bool done[11] = {};
        for (const ShellView* s : {&a, &b, &c, &d})
          if (!done[s->l]) {
            done[s->l] = true;
            du.c2s(s->l);
          }
      }
    }
  }
}

const Register r1("drv_1e", case_drv1e, 2.0);
const Register r2("drv_3c", case_drv3c, 6.0);
const Register r3("drv_4c", case_drv4c, 6.0);
const Register r4("drv_contracted", case_drvcontr, 4.0);
const Register r5("drv_deriv", case_drvderiv, 6.0);

}  // namespace
}  // namespace stress
