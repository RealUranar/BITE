// ECP drivers: whole matrix and density-contracted gradient (API and method in bite/ecp.hpp).
#include "bite/ecp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/result_buffer.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/screening.hpp"
#include "integrals/ecp_kernel.hpp"
#include "math/cart2sph.hpp"

namespace bite {

namespace {

using drv::ThreadState;

void check_terms(const std::vector<EcpTerm>& terms, std::size_t ic) {
  for (const EcpTerm& t : terms)
    if (t.power < 0 || t.power > 2 || !std::isfinite(t.exponent) || !(t.exponent > 0.0) ||
        !std::isfinite(t.coefficient))
      throw std::invalid_argument("bite::ecp: centre " + std::to_string(ic) +
                                  ": every term needs power 0, 1 or 2, a finite exponent > 0 and a finite coefficient");
}

void validate(const Basis& basis, std::span<const EcpCenter> centers) {
  if (basis.max_l() > max_angular_momentum) throw std::invalid_argument("bite::ecp: basis l > 10");
  for (std::size_t ic = 0; ic < centers.size(); ++ic) {
    const EcpCenter& c = centers[ic];
    const EcpPotential& p = c.potential;
    if (p.lmax < 0 || p.lmax > ecpk::kMaxLmax)
      throw std::invalid_argument("bite::ecp: centre " + std::to_string(ic) + ": lmax must be in [0, " +
                                  std::to_string(ecpk::kMaxLmax) + "]");
    if (p.semilocal.size() != static_cast<std::size_t>(p.lmax))
      throw std::invalid_argument("bite::ecp: centre " + std::to_string(ic) + ": semilocal must have lmax entries");
    for (double x : c.position)
      if (!std::isfinite(x)) throw std::invalid_argument("bite::ecp: centre position not finite");
    check_terms(p.local, ic);
    for (const auto& t : p.semilocal) check_terms(t, ic);
  }
}

std::size_t cdim(const ShellView& s) { return static_cast<std::size_t>(s.ncontr) * static_cast<std::size_t>(ncart(s.l)); }

// cartesian block [ka][ca][kb][cb] -> spherical [ka][sa][kb][sb] via tmp [ka][sa][kb][cb]
void to_sph(const ShellView& a, const ShellView& b, const double* in, double* tmp, double* out) {
  const std::size_t ka = static_cast<std::size_t>(a.ncontr), kb = static_cast<std::size_t>(b.ncontr);
  math::cart2sph_transform(a.l, ka, kb * static_cast<std::size_t>(ncart(b.l)), in, tmp);
  math::cart2sph_transform(b.l, ka * static_cast<std::size_t>(nsph(a.l)) * kb, 1, tmp, out);
}

// Shells l+1 (coefficients 2 a c) and l-1 (coefficients c) of a for its centre derivative.
struct DerivShells {
  std::vector<double> cp;
  ShellView plus{}, minus{};
  explicit DerivShells(const ShellView& s) {
    cp.resize(static_cast<std::size_t>(s.ncontr) * static_cast<std::size_t>(s.nprim));
    for (int k = 0; k < s.ncontr; ++k)
      for (int p = 0; p < s.nprim; ++p) cp[static_cast<std::size_t>(k * s.nprim + p)] = 2.0 * s.exps[p] * s.coefs[k * s.nprim + p];
    plus = s;
    plus.l = s.l + 1;
    plus.coefs = cp.data();
    minus = s;
    minus.l = s.l - 1;
  }
};

// ---- screening ------------------------------------------------------------------------------------------------
// Rigorous bound of |<a|U_C|b>| over all functions of two shells (envelopes |f(r)| <= M exp(-alpha |r - P|^2),
// drivers/screening.hpp). On the sphere of radius r about C, |r u - (P - C)| >= |r - d|, d = |P - C|, so
// max_u |f(C + r u)| <= M exp(-alpha (r - d)^2). Local part: |int dOmega U_L f_a f_b| <= 4 pi |U_L| max|f_a| max|f_b|.
// Channel l: sum_m P_a,m P_b,m <= ||P_l f_a|| ||P_l f_b|| <= ||f_a|| ||f_b|| (L2 norms on the sphere, the
// projector has norm 1) <= 4 pi max|f_a| max|f_b|, times |U_l - U_L| summed termwise. With
// r^2 r^(n-2) = r^n and exp(-z r^2 - alpha_a (r - d_a)^2 - alpha_b (r - d_b)^2) = exp(E0 - p (r - r0)^2) (r0 >= 0):
//     |<a|U_C|b>| <= 4 pi M_a M_b sum_terms |c| exp(E0) I_n,
//     I_0 = sqrt(pi/p),  I_1 = r0 sqrt(pi/p) + 1/p,  I_2 = (r0^2 + 1/(2p)) sqrt(pi/p)
// (the integrals over the whole real line of |r|^n exp(-p (r - r0)^2), bounding those over [0, inf)).
double ecp_bound(const drv::Envelope& a, const drv::Envelope& b, const EcpCenter& c) {
  if (a.M == 0.0 || b.M == 0.0) return 0.0;
  constexpr double kPi = 3.14159265358979323846;
  auto dist = [&](const double* P) {
    double s = 0.0;
    for (int k = 0; k < 3; ++k) s += (P[k] - c.position[static_cast<std::size_t>(k)]) * (P[k] - c.position[static_cast<std::size_t>(k)]);
    return std::sqrt(s);
  };
  const double da = dist(a.C), db = dist(b.C), al = a.alpha, be = b.alpha;
  double sum = 0.0;
  auto add = [&](const std::vector<EcpTerm>& ts) {
    for (const EcpTerm& t : ts) {
      const double z = t.exponent, p = z + al + be, r0 = (al * da + be * db) / p;
      const double E0 = -(z * (al * da * da + be * db * db) + al * be * (da - db) * (da - db)) / p;
      const double g = std::sqrt(kPi / p);
      const double I = t.power == 0 ? g : t.power == 1 ? r0 * g + 1.0 / p : (r0 * r0 + 0.5 / p) * g;
      sum += std::abs(t.coefficient) * std::exp(E0) * I;
    }
  };
  add(c.potential.local);
  for (const auto& ts : c.potential.semilocal) add(ts);
  return 4.0 * kPi * a.M * b.M * sum;
}

// Envelopes of the centre derivative of every function of a shell (as deriv_drivers.cpp):
//   |d/dA_x f| <= rs (M+ e^{-a+ |r-A|^2} + l M- e^{-a- |r-A|^2}),
// cartesian l+1 / l-1 shells of DerivShells, rs = max_m sum_c |C_l[m][c]| (1 for cartesian). ecp_bound is linear in
// the envelope height, so the bound of <d/dA a|U|b> is rs (bound(plus, b) + l bound(minus, b)).
struct DerivEnv {
  drv::Envelope plus, minus;
  double rs = 1.0, lm = 0.0;
};

double screen_tau(const ExecOptions& opt) {
  const Screening& s = opt.screening;
  return (s.enabled && s.threshold > 0.0 && std::isfinite(s.threshold)) ? s.threshold : 0.0;
}

double cart2sph_rowsum(int l, Angular ang) {
  if (ang == Angular::Cartesian) return 1.0;
  const double* Cm = math::cart2sph_matrix(l);
  const int nc = ncart(l);
  double m = 0.0;
  for (int r = 0; r < nsph(l); ++r) {
    double s = 0.0;
    for (int c2 = 0; c2 < nc; ++c2) s += std::fabs(Cm[r * nc + c2]);
    m = std::max(m, s);
  }
  return m;
}

// d/dX (X = centre of a if side == 0, of b if side == 1) of the cartesian block from the blocks bp, bm of the l+1 and
// l-1 shells of that side: out[x][ka][ca][kb][cb] (cartesian components of the ORIGINAL shells).
void deriv_combine(const ShellView& a, const ShellView& b, int side, const double* bp, const double* bm, double* out) {
  const ShellView& d = side == 0 ? a : b;
  const int na = ncart(a.l), nb = ncart(b.l), l = d.l;
  const std::size_t blk = cdim(a) * cdim(b);
  for (int x = 0; x < 3; ++x)
    for (int ka = 0; ka < a.ncontr; ++ka)
      for (int ca = 0; ca < na; ++ca)
        for (int kb = 0; kb < b.ncontr; ++kb)
          for (int cb = 0; cb < nb; ++cb) {
            int pw[3];
            cart_powers(l, side == 0 ? ca : cb, pw[0], pw[1], pw[2]);
            // index of the component c +- e_x in the l+1 / l-1 shell
            auto comp = [&](int delta) {
              int q[3] = {pw[0], pw[1], pw[2]};
              q[x] += delta;
              return cart_index(q[0], q[1], q[2]);
            };
            double v;
            if (side == 0) {
              const int np = ncart(l + 1), nm = l > 0 ? ncart(l - 1) : 0;
              v = bp[((static_cast<std::size_t>(ka) * np + comp(1)) * b.ncontr + kb) * nb + cb];
              if (pw[x] > 0) v -= pw[x] * bm[((static_cast<std::size_t>(ka) * nm + comp(-1)) * b.ncontr + kb) * nb + cb];
            } else {
              const int np = ncart(l + 1), nm = l > 0 ? ncart(l - 1) : 0;
              v = bp[((static_cast<std::size_t>(ka) * na + ca) * b.ncontr + kb) * np + comp(1)];
              if (pw[x] > 0) v -= pw[x] * bm[((static_cast<std::size_t>(ka) * na + ca) * b.ncontr + kb) * nm + comp(-1)];
            }
            out[x * blk + ((static_cast<std::size_t>(ka) * na + ca) * b.ncontr + kb) * nb + cb] = v;
          }
}

// The same, with the blocks computed here (one side).
void deriv_block(const ShellView& a, const ShellView& b, int side, const EcpCenter& c, double* out, ecpk::Scratch& s,
                 std::vector<double>& bp, std::vector<double>& bm) {
  const ShellView& d = side == 0 ? a : b;
  DerivShells ds(d);
  const ShellView& ap = side == 0 ? ds.plus : a;
  const ShellView& bpv = side == 0 ? b : ds.plus;
  bp.assign(cdim(ap) * cdim(bpv), 0.0);
  if (d.l > 0) {
    const ShellView& am = side == 0 ? ds.minus : a;
    const ShellView& bmv = side == 0 ? b : ds.minus;
    bm.assign(cdim(am) * cdim(bmv), 0.0);
    ecpk::cart_block_shifted(ap, bpv, ds.minus, side, c.potential, c.position.data(), bp.data(), bm.data(), s);
  } else {
    ecpk::cart_block(ap, bpv, c.potential, c.position.data(), bp.data(), s);
  }
  deriv_combine(a, b, side, bp.data(), bm.data(), out);
}

// Both sides (functions off the ECP atom): blocks of the l+1 / l-1 shells of a and of b from one kernel call
// (ecpk::cart_block_deriv), out[side][x][ka][ca][kb][cb].
void deriv_blocks_both(const ShellView& a, const ShellView& b, const EcpCenter& c, double* out0, double* out1,
                       ecpk::Scratch& s, std::vector<double>* v) {
  const DerivShells da(a), db(b);
  v[0].assign(cdim(da.plus) * cdim(b), 0.0);
  v[1].assign(a.l > 0 ? cdim(da.minus) * cdim(b) : 0, 0.0);
  v[2].assign(cdim(a) * cdim(db.plus), 0.0);
  v[3].assign(b.l > 0 ? cdim(a) * cdim(db.minus) : 0, 0.0);
  double* const o[4] = {v[0].data(), v[1].data(), v[2].data(), v[3].data()};
  ecpk::cart_block_deriv(a, b, da.plus, da.minus, db.plus, db.minus, c.potential, c.position.data(), o, s);
  deriv_combine(a, b, 0, v[0].data(), v[1].data(), out0);
  deriv_combine(a, b, 1, v[2].data(), v[3].data(), out1);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-thread workspace, kept in the thread's ThreadState (ThreadState::ecp) so that release_memory() frees it.
struct EcpWork final : drv::Retained {
  ecpk::Scratch s;
  std::vector<double> bp, bm, dc, tmp, ds, dc1, blk4[4];
  std::size_t doubles() const noexcept override {
    std::size_t n = s.ang_doubles + s.local.capacity() + bp.capacity() + bm.capacity() +
                    dc.capacity() + tmp.capacity() + ds.capacity() + dc1.capacity();
    for (const std::vector<double>& v : blk4) n += v.capacity();
    for (const std::vector<double>& v : s.v) n += v.capacity();
    return n;
  }
};
EcpWork& ecp_work(ThreadState& st) {
  if (!st.ecp) st.ecp = std::make_unique<EcpWork>();
  return static_cast<EcpWork&>(*st.ecp);
}

// cart_block (cached angular tables) and screening per (shell pair, ECP centre): centres are visited in list
// order and centre C is skipped while the running sum of the ecp_bound values of the skipped centres of this shell pair stays below the threshold, so every
// element differs from the unscreened one by less than the threshold (up to the rounding of the bound). The
// decision depends only on the pair, so results stay bit-identical for every thread count.
void ecp_impl(const Basis& basis, std::span<const EcpCenter> centers, double* out, const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::ecp");
  validate(basis, centers);
  const std::size_t n = basis.nbf(), ns = basis.nshell();
  if (n != 0 && out == nullptr) throw std::invalid_argument("bite::ecp: output pointer is null");
  std::fill(out, out + n * n, 0.0);
  if (centers.empty()) return;
  const bool sph = basis.angular() == Angular::Spherical;
  const double tau = screen_tau(opt);
  std::vector<drv::Envelope> env(tau > 0.0 ? ns : 0);
  for (std::size_t i = 0; i < env.size(); ++i) env[i] = drv::shell_envelope(basis.shell(i), basis.angular());
  drv::parallel_tasks(ns, opt.nthreads, [&](std::size_t t, ThreadState& st) {
    ecpk::Scratch& s = ecp_work(st).s;
    const std::size_t i = ns - 1 - t;  // largest rows first
    const ShellView a = basis.shell(i);
    for (std::size_t j = 0; j <= i; ++j) {
      const ShellView b = basis.shell(j);
      std::vector<double>& cart = st.blk;
      cart.assign(cdim(a) * cdim(b), 0.0);
      double skipped = 0.0;
      for (const EcpCenter& c : centers) {
        if (tau > 0.0) {
          const double bound = ecp_bound(env[i], env[j], c);
          if (skipped + bound < tau) {
            skipped += bound;
            continue;
          }
        }
        ecpk::cart_block(a, b, c.potential, c.position.data(), cart.data(), s);
      }
      const double* blk = cart.data();
      if (sph) {
        st.tmp.resize(cart.size());
        st.buf.resize(cart.size());
        to_sph(a, b, cart.data(), st.tmp.data(), st.buf.data());
        blk = st.buf.data();
      }
      const std::size_t da = static_cast<std::size_t>(a.nfunc), db = static_cast<std::size_t>(b.nfunc);
      for (std::size_t x = 0; x < da; ++x)
        for (std::size_t y = 0; y < db; ++y) {
          const std::size_t mu = a.offset + x, nu = b.offset + y;
          double v = blk[x * db + y];
          if (i == j) v = 0.5 * (v + blk[y * db + x]);  // exact symmetry inside diagonal blocks
          out[mu * n + nu] = v;
          out[nu * n + mu] = v;
        }
    }
  });
}

// shortcut: one kernel call per shell pair and centre (ecpk::cart_block_deriv: the l+1, l and l-1 projections of each
// shell in one pass over shared radial nodes; two calls, one per side, when a function sits on the ECP atom); D is not
// folded in early.
// Exact bookkeeping: the derivative gs of one side is added to that function's atom and subtracted from c.atom (the
// ECP atom's term is -(gs[0] + gs[1])). For a function on the ECP atom (same atom index, same position) both indices
// are the same, so its gs cancels exactly (local and semi-local parts alike) and is not computed (gs = 0 for that
// side); a pair with both functions on the ECP atom contributes nothing and is skipped.
// Screening: per shell pair, centre C is skipped while the running sum over the skipped centres of
//     G_C = sum_e |w_e| (bound <dA a|U_C|b> + bound <a|U_C|dB b>)      (w: the density weights of the pair)
// stays below the threshold. G_C bounds |gs[0][x]| + |gs[1][x]|, so the skipped part of one shell pair changes every
// gradient component (function atoms and ECP atom) by less than the threshold; the whole gradient by less than
// (number of shell pairs) x threshold per component.
void ecp_gradient_impl(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                       const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::ecp_gradient");
  validate(basis, centers);
  const std::size_t n = basis.nbf(), ns = basis.nshell();
  if (natom < 0) throw std::invalid_argument("bite::ecp_gradient: natom must be >= 0");
  if (natom > 0 && out == nullptr) throw std::invalid_argument("bite::ecp_gradient: output pointer is null");
  if (n != 0 && D == nullptr) throw std::invalid_argument("bite::ecp_gradient: D is null");
  for (std::size_t i = 0; i < ns; ++i) {
    const int at = basis.shell(i).atom;
    if (at < 0) throw std::invalid_argument("bite::ecp_gradient: shell " + std::to_string(i) + " has no atom (Shell::atom < 0)");
    if (at >= natom) throw std::invalid_argument("bite::ecp_gradient: shell atom index >= natom");
  }
  for (const EcpCenter& c : centers)
    if (c.atom >= natom) throw std::invalid_argument("bite::ecp_gradient: centre atom index >= natom");
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  std::fill(out, out + g, 0.0);
  if (centers.empty() || ns == 0) return;
  const bool sph = basis.angular() == Angular::Spherical;
  const double tau = screen_tau(opt);
  std::vector<drv::Envelope> env(tau > 0.0 ? ns : 0);
  std::vector<DerivEnv> denv(env.size());
  for (std::size_t i = 0; i < env.size(); ++i) {
    const ShellView sv = basis.shell(i);
    env[i] = drv::shell_envelope(sv, basis.angular());
    const DerivShells dsh(sv);
    denv[i].plus = drv::shell_envelope(dsh.plus, Angular::Cartesian);
    if (sv.l > 0) {
      denv[i].minus = drv::shell_envelope(dsh.minus, Angular::Cartesian);
      denv[i].lm = static_cast<double>(sv.l);
    }
    denv[i].rs = cart2sph_rowsum(sv.l, basis.angular());
  }
  auto dbound = [&](const DerivEnv& d, const drv::Envelope& o, const EcpCenter& c) {
    double q = ecp_bound(d.plus, o, c);
    if (d.lm > 0.0) q += d.lm * ecp_bound(d.minus, o, c);
    return d.rs * q;
  };
  std::vector<double> part(ns * g, 0.0);  // one [natom][3] slot per shell row, summed in row order
  drv::parallel_tasks(ns, opt.nthreads, [&](std::size_t t, ThreadState& st) {
    EcpWork& w = ecp_work(st);
    ecpk::Scratch& s = w.s;
    std::vector<double>&bp = w.bp, &bm = w.bm, &dc = w.dc, &tmp = w.tmp, &ds = w.ds;
    const std::size_t i = ns - 1 - t;
    double* gr = part.data() + i * g;
    const ShellView a = basis.shell(i);
    for (std::size_t j = 0; j <= i; ++j) {
      const ShellView b = basis.shell(j);
      const std::size_t blk = cdim(a) * cdim(b), da = static_cast<std::size_t>(a.nfunc),
                        db = static_cast<std::size_t>(b.nfunc);
      // weights: D_mn + D_nm off the diagonal, D_mn on diagonal shell pairs
      st.w.resize(da * db);
      for (std::size_t x = 0; x < da; ++x)
        for (std::size_t y = 0; y < db; ++y) {
          const std::size_t mu = a.offset + x, nu = b.offset + y;
          st.w[x * db + y] = i == j ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
        }
      double wsum = 0.0, skipped = 0.0;
      if (tau > 0.0)
        for (std::size_t e = 0; e < da * db; ++e) wsum += std::abs(st.w[e]);
      for (const EcpCenter& c : centers) {
        if (tau > 0.0) {
          const double bound = wsum * (dbound(denv[i], env[j], c) + dbound(denv[j], env[i], c));
          if (skipped + bound < tau) {
            skipped += bound;
            continue;
          }
        }
        const auto on_centre = [&](const ShellView& sv) {
          return c.atom >= 0 && sv.atom == c.atom && sv.center[0] == c.position[0] && sv.center[1] == c.position[1] &&
                 sv.center[2] == c.position[2];
        };
        const bool on[2] = {on_centre(a), on_centre(b)};
        if (on[0] && on[1]) continue;
        double gs[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        const bool both = !on[0] && !on[1];
        if (both) {
          dc.assign(3 * blk, 0.0);
          w.dc1.assign(3 * blk, 0.0);
          deriv_blocks_both(a, b, c, dc.data(), w.dc1.data(), s, w.blk4);
        }
        for (int side = 0; side < 2; ++side) {
          if (on[side]) continue;
          if (!both) {
            dc.assign(3 * blk, 0.0);
            deriv_block(a, b, side, c, dc.data(), s, bp, bm);
          }
          const double* dside = both && side == 1 ? w.dc1.data() : dc.data();
          for (int x = 0; x < 3; ++x) {
            const double* v = dside + static_cast<std::size_t>(x) * blk;
            if (sph) {
              tmp.resize(blk);
              ds.resize(blk);
              to_sph(a, b, v, tmp.data(), ds.data());
              v = ds.data();
            }
            double acc = 0.0;
            for (std::size_t e = 0; e < da * db; ++e) acc += st.w[e] * v[e];
            gs[side][x] = acc;
          }
        }
        for (int x = 0; x < 3; ++x) {
          gr[3 * static_cast<std::size_t>(a.atom) + static_cast<std::size_t>(x)] += gs[0][x];
          gr[3 * static_cast<std::size_t>(b.atom) + static_cast<std::size_t>(x)] += gs[1][x];
          if (c.atom >= 0) gr[3 * static_cast<std::size_t>(c.atom) + static_cast<std::size_t>(x)] -= gs[0][x] + gs[1][x];
        }
      }
    }
  });
  for (std::size_t r = 0; r < ns; ++r)
    for (std::size_t e = 0; e < g; ++e) out[e] += part[r * g + e];
}

}  // namespace

void ecp(const Basis& basis, std::span<const EcpCenter> centers, double* out, const ExecOptions& opt) {
  ecp_impl(basis, centers, out, opt);
}

std::vector<double> ecp(const Basis& basis, std::span<const EcpCenter> centers, const ExecOptions& opt) {
  auto r = detail::result_buffer({basis.nbf(), basis.nbf()});
  ecp(basis, centers, r.data(), opt);
  return r;
}

void ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                  const ExecOptions& opt) {
  ecp_gradient_impl(basis, centers, D, natom, out, opt);
}

std::vector<double> ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, std::span<const double> D,
                                 const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf()) throw std::invalid_argument("bite::ecp_gradient: D must be nbf x nbf");
  int na = 0;
  for (std::size_t i = 0; i < basis.nshell(); ++i) na = std::max(na, basis.shell(i).atom + 1);
  for (const EcpCenter& c : centers) na = std::max(na, c.atom + 1);
  auto r = detail::result_buffer({3, static_cast<std::size_t>(na)});
  ecp_gradient(basis, centers, D.data(), na, r.data(), opt);
  return r;
}

}  // namespace bite
