// coulomb_3c_hessian (bite/hessians.hpp): sum_{mn P} D_mn c_P d^2 (mn|P) / dR_A dR_B (RI-J term).
//
// Work: orbital shell pairs (i, j <= i) with the symmetrised density block (D_mn + D_nm off the diagonal, as
// coulomb_3c_gradient); accumulator items are the rows i, cut into fixed chunks of about equal estimated cost.
// Per pair the density is contracted into the second-derivative bra once (kernel::contract_hess_bra: DE, DEA,
// DEAA), then one contracted kernel call per auxiliary shell (coefficients contracted into the ket before the
// gather) gives AA, AC and CC; translational invariance gives the rest:
//     AB = -(AA + AC),   BC = -(AC + CC),   BB = AA + AC + AC^T + CC         (A: shell i, B: shell j, C: aux)
// Triples with all three centres on one atom contribute nothing and are skipped. Accumulation: fixed chunks of
// drv::HessianAccumulator, bit-identical for every thread count.
//
// Screening (opt.screening; Estimate is treated as Rigorous; docs/implementation.md part 2, section 5.5): a
// (pair, auxiliary shell) triple is skipped if
//     (Qdd_ab Q_P + 2 Qd_ab Qd_P + Q_ab Qdd_P) sum_r |w_r| sum_f |c_f| < tau.
// Cauchy-Schwarz bounds every element of AA by Qdd_ab Q_P, of AC by Qd_ab Qd_P, of CC by Q_ab Qdd_P, so the sum
// bounds every element of every block (BB = AA + AC + AC^T + CC is the largest), and a triple adds to one
// Hessian element one block or (centres on one atom) a sum of blocks equal to another block: each skipped
// triple changes each element by less than tau. Q_ab, Qd_ab, Qdd_ab: Gaussian-envelope bounds of the pair and of
// its first / second derivative w.r.t. A (shell i); Q_P, Qd_P, Qdd_P: exact (P|P)-type Schwarz factors of the
// auxiliary shell and of the cartesian shells of its derivatives. A pair is dropped before its bra is built if
// the bound with the largest auxiliary factors is below tau (the same decisions as the per-triple test).
// With screening the row costs count only the pairs kept. Screening off (Screening::off(), threshold <= 0 or
// not finite): every triple is computed and the chunks are those of the unscreened cost model.
// Memory: the accumulator's chunk buffers (capped there) and, per thread, the pair's contracted bra
// (nprim x (nherm(L) + 3 nherm(L+1) + 6 nherm(L+2)) doubles) in the existing workspaces.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/hessians_3c_detail.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/pair_data.hpp"
#include "math/cart2sph.hpp"

namespace bite {

using std::size_t;

namespace {

// max over spherical components m of sum_c |C_l[m][c]| (1 for cartesian): |sph function| <= this * max |cart|
double cart2sph_rowsum(int l, Angular ang) {
  if (ang == Angular::Cartesian) return 1.0;
  const double* C = math::cart2sph_matrix(l);
  const int nc = ncart(l);
  double m = 0.0;
  for (int r = 0; r < nsph(l); ++r) {
    double s = 0.0;
    for (int c2 = 0; c2 < nc; ++c2) s += std::fabs(C[r * nc + c2]);
    m = std::max(m, s);
  }
  return m;
}

// Cartesian auxiliary shells of the first and second centre derivatives of a shell (kernel::DerivShell applied
// twice). With f_i = x_A^i e^{-a x_A^2}: d/dA_x f_i = 2a f_{i+1} - i f_{i-1}, hence for a cartesian function
//     d/dA_x       = p_{+x} - i m_{-x}                                     p: l+1, coefficients 2a c; m: l-1, c
//     d2/dA_x dA_x = pp_{+2x} - (2i+1) pm + i(i-1) mm_{-2x}                 pp: l+2, 4a^2 c; pm: l, 2a c; mm: l-2, c
//     d2/dA_x dA_y = pp_{+x+y} - j pm_{+x-y} - i pm_{-x+y} + i j mm_{-x-y}  (x != y)
// and, with i + j <= l, i j <= l^2/4 <= l(l-1) for l >= 2 (i j = 0 for l = 1), every first / second derivative of
// every function is bounded by rs (|p| + l |m|) / rs (|pp| + (2l+1) |pm| + l(l-1) |mm|) componentwise (rs: the
// cart->sph row sum). Every bound used here is linear in the function, so it carries over to Schwarz factors.
struct DerivShells2 {
  ShellView p{}, m{}, pp{}, pm{}, mm{};
  double l1 = 0.0;  ///< weight of m: l (0 for l = 0: m absent)
  double w2 = 0.0;  ///< weight of pm: 2l + 1
  double l2 = 0.0;  ///< weight of mm: l(l-1) (0 for l <= 1: mm absent)
  double rs = 1.0;
};
DerivShells2 deriv_shells2(const ShellView& s, Angular ang, kernel::Workspace& ws) {
  DerivShells2 d;
  const kernel::DerivShell d1 = kernel::make_deriv_shell(s, ws);
  const kernel::DerivShell dp = kernel::make_deriv_shell(d1.plus, ws);
  d.p = d1.plus;
  d.pp = dp.plus;
  d.pm = dp.minus;  // l, coefficients 2a c (plus.l >= 1)
  d.w2 = 2.0 * s.l + 1.0;
  if (d1.has_minus) {
    d.m = d1.minus;
    d.l1 = static_cast<double>(s.l);
    if (s.l >= 2) {
      d.mm = kernel::make_deriv_shell(d1.minus, ws).minus;  // l-2, coefficients c
      d.l2 = static_cast<double>(s.l) * (s.l - 1.0);
    }
  }
  d.rs = cart2sph_rowsum(s.l, ang);
  return d;
}

// envelopes of DerivShells2 (orbital shells)
struct DerivEnv2 {
  drv::Envelope p, m, pp, pm, mm;
  double l1 = 0.0, w2 = 0.0, l2 = 0.0, rs = 1.0;
};
DerivEnv2 deriv_env2(const ShellView& s, Angular ang, kernel::Workspace& ws) {
  kernel::Workspace::Scope sc(ws);
  const DerivShells2 d = deriv_shells2(s, ang, ws);
  DerivEnv2 e;
  e.p = drv::shell_envelope(d.p, Angular::Cartesian);
  e.pp = drv::shell_envelope(d.pp, Angular::Cartesian);
  e.pm = drv::shell_envelope(d.pm, Angular::Cartesian);
  if (d.l1 > 0.0) e.m = drv::shell_envelope(d.m, Angular::Cartesian);
  if (d.l2 > 0.0) e.mm = drv::shell_envelope(d.mm, Angular::Cartesian);
  e.l1 = d.l1;
  e.w2 = d.w2;
  e.l2 = d.l2;
  e.rs = d.rs;
  return e;
}

double env_schwarz(const drv::Envelope& a, const drv::Envelope& b) {
  return drv::schwarz_envelope(drv::pair_envelope(a, b));
}

}  // namespace

namespace {

void coulomb_3c_hessian_impl(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                             double* out, const ExecOptions& opt, detail::Hess3cCount* count) {
  const char* what = "coulomb_3c_hessian";
  drv::check_omega(opt.omega, "bite::coulomb_3c_hessian");
  if (orb.angular() != aux.angular()) drv::hessian_arg_error(what, "orb and aux must have the same Angular type");
  drv::check_hessian_shells(orb, natom, what, "orbital ");
  drv::check_hessian_shells(aux, natom, what, "auxiliary ");
  const size_t n = orb.nbf(), m = aux.nbf(), no = orb.nshell(), nx = aux.nshell(), n3 = 3 * static_cast<size_t>(natom);
  drv::require_hessian_ptr(D, n * n, what, "D");
  drv::require_hessian_ptr(c, m, what, "c");
  drv::require_hessian_ptr(out, n3 * n3, what, "out");
  const Angular ang = orb.angular();
  const Screening& scr = opt.screening;
  const double tau = (scr.enabled && scr.threshold > 0.0 && std::isfinite(scr.threshold)) ? scr.threshold : 0.0;
  std::vector<ShellView> vo(no), vx(nx);
  for (size_t k = 0; k < no; ++k) vo[k] = orb.shell(k);
  for (size_t k = 0; k < nx; ++k) vx[k] = aux.shell(k);

  // one-centre data of every auxiliary shell (one arena per build chunk; thread-count independent content)
  const size_t nbuild = std::min<size_t>(nx, 64);
  std::vector<drv::PooledArena> arena(nbuild);
  std::vector<kernel::ShellPairData> one(nx);
  if (nx > 0 && no > 0)
    drv::parallel_tasks(nbuild, opt.nthreads, [&](size_t t, drv::ThreadState&) {
      for (size_t k = t; k < nx; k += nbuild) one[k] = kernel::make_one_centre_data(vx[k], ang, *arena[t]);
    });

  // screening factors: per auxiliary shell f0 = Q_P |c|_1, f1 = 2 Qd_P |c|_1, f2 = Qdd_P |c|_1 and their maxima;
  // per orbital shell the envelopes of the shell and of its derivatives
  std::vector<double> f0, f1, f2;
  double F0 = 0.0, F1 = 0.0, F2 = 0.0;
  std::vector<drv::Envelope> envO;
  std::vector<DerivEnv2> denvO;
  if (tau > 0.0 && nx > 0 && no > 0) {
    f0.resize(nx);
    f1.resize(nx);
    f2.resize(nx);
    drv::parallel_tasks(nx, opt.nthreads, [&](size_t k, drv::ThreadState& st) {
      kernel::Workspace::Scope sc(st.ws);
      auto q = [&](const ShellView& s) {
        return drv::schwarz_aux(kernel::make_one_centre_data(s, Angular::Cartesian, st.ws), opt.omega, st.ws);
      };
      const DerivShells2 d = deriv_shells2(vx[k], ang, st.ws);
      const double qp = drv::schwarz_aux(one[k], opt.omega, st.ws);
      const double qdp = d.rs * (q(d.p) + (d.l1 > 0.0 ? d.l1 * q(d.m) : 0.0));
      const double qddp = d.rs * (q(d.pp) + d.w2 * q(d.pm) + (d.l2 > 0.0 ? d.l2 * q(d.mm) : 0.0));
      double cs = 0.0;
      for (size_t f = 0; f < static_cast<size_t>(vx[k].nfunc); ++f) cs += std::fabs(c[vx[k].offset + f]);
      f0[k] = qp * cs;
      f1[k] = 2.0 * qdp * cs;
      f2[k] = qddp * cs;
    });
    F0 = *std::max_element(f0.begin(), f0.end());
    F1 = *std::max_element(f1.begin(), f1.end());
    F2 = *std::max_element(f2.begin(), f2.end());
    envO.resize(no);
    denvO.resize(no);
    drv::parallel_tasks(no, opt.nthreads, [&](size_t i, drv::ThreadState& st) {
      envO[i] = drv::shell_envelope(vo[i], ang);
      denvO[i] = deriv_env2(vo[i], ang, st.ws);
    });
  }
  // symmetrised density weights of pair (i, j) into w; returns sum |w| (0: all-zero block, nothing to add)
  auto pair_weights = [&](size_t i, size_t j, std::vector<double>& w) {
    const ShellView& sa = vo[i];
    const ShellView& sb = vo[j];
    const size_t di = static_cast<size_t>(sa.nfunc), dj = static_cast<size_t>(sb.nfunc);
    const bool diag = i == j;
    w.resize(di * dj);
    double s = 0.0;
    for (size_t x = 0; x < di; ++x)
      for (size_t y = 0; y < dj; ++y) {
        const size_t mu = sa.offset + x, nu = sb.offset + y;
        const double v = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
        w[x * dj + y] = v;
        s += std::fabs(v);
      }
    return s;
  };
  // pair factors q0 = Q_ab, q1 = Qd_ab, q2 = Qdd_ab (envelopes, derivatives w.r.t. A = shell i)
  struct PairQ {
    double q0, q1, q2;
  };
  auto pair_q = [&](size_t i, size_t j) {
    const DerivEnv2& e = denvO[i];
    const drv::Envelope& b = envO[j];
    PairQ q;
    q.q0 = env_schwarz(envO[i], b);
    q.q1 = e.rs * (env_schwarz(e.p, b) + (e.l1 > 0.0 ? e.l1 * env_schwarz(e.m, b) : 0.0));
    q.q2 = e.rs * (env_schwarz(e.pp, b) + e.w2 * env_schwarz(e.pm, b) + (e.l2 > 0.0 ? e.l2 * env_schwarz(e.mm, b) : 0.0));
    return q;
  };
  // kept unless the bound is below tau (a NaN bound keeps the pair, as the per-triple test keeps the triple)
  auto pair_kept = [&](const PairQ& q, double wsum) { return !(wsum * (q.q2 * F0 + q.q1 * F1 + q.q0 * F2) < tau); };

  // items: rows i (shell i with every partner j <= i), estimated cost c_i sum_{j <= i} c_j (the aux sum is common);
  // with screening only the kept pairs are counted
  std::vector<double> cost(no, 0.0);
  if (tau > 0.0 && nx > 0) {
    drv::parallel_tasks(no, opt.nthreads, [&](size_t i, drv::ThreadState& st) {
      double s = 0.0;
      for (size_t j = 0; j <= i; ++j) {
        const double wsum = pair_weights(i, j, st.w);
        if (wsum != 0.0 && pair_kept(pair_q(i, j), wsum)) s += drv::shell_cost(vo[j]);
      }
      cost[i] = drv::shell_cost(vo[i]) * s;
    });
  } else {
    double s = 0.0;
    for (size_t i = 0; i < no; ++i) {
      const double ci = drv::shell_cost(vo[i]);
      s += ci;
      cost[i] = ci * s;
    }
  }
  // auxiliary shells per atom (for the visited-triple count only)
  std::vector<size_t> nx_atom;
  if (count) {
    nx_atom.assign(static_cast<size_t>(natom), 0);
    for (size_t k = 0; k < nx; ++k) ++nx_atom[static_cast<size_t>(vx[k].atom)];
  }
  drv::HessianAccumulator acc(natom, cost);
  std::vector<detail::Hess3cCount> cnt(count ? acc.nchunk() : 0);
  if (acc.nchunk() > 0 && nx > 0) {
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ck, drv::ThreadState& st) {
      double* slot = acc.slot(ck);
      detail::Hess3cCount* cc = count ? &cnt[ck] : nullptr;
      for (size_t i = acc.begin(ck); i < acc.end(ck); ++i) {
        const ShellView& sa = vo[i];
        for (size_t j = 0; j <= i; ++j) {
          const ShellView& sb = vo[j];
          const int A = sa.atom, B = sb.atom;
          // symmetrised density weights of the pair block; an all-zero block contributes nothing
          const double wsum = pair_weights(i, j, st.w);
          if (wsum == 0.0) continue;
          if (cc) cc->visited += A == B ? nx - nx_atom[static_cast<size_t>(A)] : nx;
          PairQ q{0.0, 0.0, 0.0};
          if (tau > 0.0) {
            q = pair_q(i, j);
            if (!pair_kept(q, wsum)) continue;
          }
          kernel::Workspace::Scope scope(st.pair_ws);
          const kernel::ShellPairData base =
              kernel::make_shell_pair_data(sa, sb, ang, st.pair_ws, kernel::kPairThreshold, false);
          const kernel::ContractedHessBra cb = kernel::contract_hess_bra(base, sa, sb, st.w.data(), st.pair_ws);
          for (size_t k = 0; k < nx; ++k) {
            const int C = vx[k].atom;
            if (A == B && B == C) continue;  // all centres on one atom: zero by translational invariance
            if (tau > 0.0 && wsum * (q.q2 * f0[k] + q.q1 * f1[k] + q.q0 * f2[k]) < tau) continue;
            if (cc) ++cc->computed;
            double aa[6] = {0, 0, 0, 0, 0, 0}, ac[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, cc6[6] = {0, 0, 0, 0, 0, 0};
            kernel::coulomb_3c_hess_contracted(cb, one[k], c + vx[k].offset, opt.omega, st.ws, aa, ac, cc6);
            const double AA[9] = {aa[0], aa[1], aa[2], aa[1], aa[3], aa[4], aa[2], aa[4], aa[5]};
            const double CC[9] = {cc6[0], cc6[1], cc6[2], cc6[1], cc6[3], cc6[4], cc6[2], cc6[4], cc6[5]};
            double AB[9], BC[9], BB[9];
            for (int x = 0; x < 3; ++x)
              for (int y = 0; y < 3; ++y) {
                const int e = 3 * x + y;
                AB[e] = -(AA[e] + ac[e]);
                BC[e] = -(ac[e] + CC[e]);
                BB[e] = AA[e] + ac[e] + ac[3 * y + x] + CC[e];
              }
            acc.add_self(slot, A, AA);
            acc.add_self(slot, B, BB);
            acc.add_self(slot, C, CC);
            acc.add_pair(slot, A, B, AB);
            acc.add_pair(slot, A, C, ac);
            acc.add_pair(slot, B, C, BC);
          }
        }
      }
    });
  } else if (acc.nchunk() > 0) {
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ck, drv::ThreadState&) { (void)acc.slot(ck); });
  }
  acc.finish(out, opt.nthreads);
  if (count) {
    *count = {};
    for (const detail::Hess3cCount& x : cnt) {
      count->visited += x.visited;
      count->computed += x.computed;
    }
  }
}

}  // namespace

void coulomb_3c_hessian(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom, double* out,
                        const ExecOptions& opt) {
  coulomb_3c_hessian_impl(orb, aux, D, c, natom, out, opt, nullptr);
}

std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, std::span<const double> D,
                                       std::span<const double> c, const ExecOptions& opt) {
  drv::check_omega(opt.omega, "bite::coulomb_3c_hessian");
  if (D.size() != orb.nbf() * orb.nbf() || c.size() != aux.nbf())
    drv::hessian_arg_error("coulomb_3c_hessian", "D / c has the wrong size");
  const int na = drv::hessian_natom({&orb, &aux}, "coulomb_3c_hessian");
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_3c_hessian(orb, aux, D.data(), c.data(), na, r.data(), opt);
  return r;
}

detail::Hess3cCount detail::coulomb_3c_hessian_counted(const Basis& orb, const Basis& aux, const double* D,
                                                       const double* c, int natom, double* out,
                                                       const ExecOptions& opt) {
  Hess3cCount r;
  coulomb_3c_hessian_impl(orb, aux, D, c, natom, out, opt, &r);
  return r;
}

}  // namespace bite
