// 1/2 (d|d) of an orbital density less an auxiliary expansion (bite/density_fitting.hpp, coulomb_energy).
//
// d is a sum of Hermite Gaussian charges, one per primitive pair (its density contracted in) and one per auxiliary
// primitive: d = sum_k sum_h a_k[h] Lambda_h(r; p_k, P_k). The energy is the sum over the pairs of charges
//     e_kl = 2 pi^(5/2) / (p q sqrt(p + q)) sum_hh' (-1)^|h| a_k[h] a_l[h'] R_(h+h')(p q / (p + q), Q - P)
// and no matrix is formed. |e_kl| <= u_k u_l with u_k = sqrt(e_kk) (the operators are positive definite), of the charge as
// it is with its density: that bound leaves out far more than one for a matrix. With erfc a pair also goes whose
// u_k u_l exp(-t R^2) is below the threshold, t the smaller exponent of the two terms of the interaction.
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

#include "bite/density_fitting.hpp"
#include "drivers/contracted_detail.hpp"
#include "md/hermite_batch.hpp"

namespace bite {
namespace {

using namespace drv;
using namespace drv::ctr;
constexpr size_t kLanes = 128, kBlock = 16;
constexpr size_t sz(int i) { return static_cast<size_t>(i); }

struct Charges {  // those of one L, the largest u first
  int L = 0;
  std::vector<double> p, x, y, z, u, h;     // h: [charge][nherm(L)]
  std::vector<float> fp, fx, fy, fz, lu;    // for the screening; lu = log u
  size_t size() const { return p.size(); }
};

// herm_index(h + h') for h of LX, h' of LY in the order of the pair data's E
std::vector<int> sums(int LX, int LY) {
  std::vector<int> idx;
  for (int t = 0; t <= LX; ++t)
    for (int u = 0; u <= LX - t; ++u)
      for (int v = 0; v <= LX - t - u; ++v)
        for (int t2 = 0; t2 <= LY; ++t2)
          for (int u2 = 0; u2 <= LY - t2; ++u2)
            for (int v2 = 0; v2 <= LY - t2 - u2; ++v2) idx.push_back(md::herm_index(t + t2, u + u2, v + v2));
  return idx;
}
// (-1)^|h| in that order
std::vector<double> signs(int L) {
  std::vector<double> s;
  for (int t = 0; t <= L; ++t)
    for (int u = 0; u <= L - t; ++u)
      for (int v = 0; v <= L - t - u; ++v) s.push_back((t + u + v) % 2 ? -1.0 : 1.0);
  return s;
}

// sum over the lanes j[0..n) of B of e with the charge (p, P, a) of LA
struct Lanes {
  double *al, *x, *y, *z, *sc, *q, *b, *R, *scratch;
  Lanes(kernel::Workspace& ws, int L) {  // L: of both charges together
    for (double** v : {&al, &x, &y, &z, &sc, &q, &b}) *v = ws.alloc(kLanes);
    R = ws.alloc(sz(md::nherm(L)) * kLanes), scratch = ws.alloc(md::hermite_r_batch_scratch_size(L));
  }
};
double interaction(int LA, double p, const double* P, const double* a, const Charges& B, const std::uint32_t* j, size_t n,
                   const int* idx, const double* sgn, double omega, const Lanes& w) {
  const int L = LA + B.L;
  const size_t na = sz(md::nherm(LA)), nb = sz(md::nherm(B.L));
  for (size_t s = 0; s < n; ++s) {
    const size_t k = j[s];
    const double q = B.p[k], t = 1.0 / (p + q);
    w.al[s] = p * q * t, w.sc[s] = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q) * std::sqrt(t);
    w.x[s] = B.x[k] - P[0], w.y[s] = B.y[k] - P[1], w.z[s] = B.z[k] - P[2];
  }
  md::hermite_r_batch(L, n, w.al, w.x, w.y, w.z, omega, w.R, kLanes, w.scratch);
  double e = 0.0;
  for (size_t hb = 0; hb < nb; ++hb) {
    std::fill_n(w.q, n, 0.0);
    for (size_t ha = 0; ha < na; ++ha) {
      const double c = sgn[ha] * a[ha], *r = w.R + sz(idx[ha * nb + hb]) * kLanes;
      for (size_t s = 0; s < n; ++s) w.q[s] += c * r[s];
    }
    for (size_t s = 0; s < n; ++s) w.b[s] = B.h[j[s] * nb + hb];
    for (size_t s = 0; s < n; ++s) e += w.sc[s] * w.q[s] * w.b[s];
  }
  return e;
}

}  // namespace

double coulomb_energy(const Basis& orb, const double* D, const Basis* aux, const double* c, const ExecOptions& opt) {
  check_exec(opt, "bite::coulomb_energy");
  const Shells O(orb);
  const size_t n = O.nbf, ns = O.size();
  require_ptr(D, n * n, "density");
  if (aux) require_ptr(c, aux->nbf(), "coefficients");
  if (!aux && c) throw std::invalid_argument("bite::coulomb_energy: coefficients without an auxiliary basis");
  const int nt = opt.nthreads;
  const double tau = screen_threshold_finite(opt, D, n * n), omega = opt.omega;
  // the charges of every shell pair and auxiliary shell, then by L
  std::vector<std::vector<Charges>> part(ns + (aux ? aux->nshell() : 0));
  const auto add = [&](std::vector<Charges>& out, const kernel::ShellPairData& d, const double* row, double scale) {
    if (d.nprim == 0) return;
    Charges& q = out.emplace_back();
    q.L = d.L;
    const size_t np = sz(d.nprim), nh = sz(d.nherm);
    q.p.assign(d.p, d.p + np), q.x.assign(d.Px, d.Px + np), q.y.assign(d.Py, d.Py + np), q.z.assign(d.Pz, d.Pz + np);
    q.h.resize(np * nh);
    kernel::hermite_density(d, 1, row, np * nh, q.h.data());
    for (double& v : q.h) v *= scale;
  };
  const std::optional<Shells> X = aux ? std::optional<Shells>(std::in_place, *aux) : std::nullopt;
  parallel_for(part.size(), nt, [&](size_t I, ThreadState& st) {
    if (I >= ns) {
      const size_t P = I - ns;
      kernel::Workspace::Scope scope(st.pair_ws);
      // E of a single spherical shell has the factor Y_00 of the absent one
      add(part[I], kernel::make_one_centre_data(X->v[P], X->ang, st.pair_ws, true), c + X->v[P].offset,
          X->ang == Angular::Spherical ? -std::sqrt(4.0 * std::numbers::pi) : -1.0);
      return;
    }
    for (size_t J = 0; J <= I; ++J) {
      kernel::Workspace::Scope scope(st.pair_ws);
      const size_t di = O.dim[I], dj = O.dim[J], oi = O.v[I].offset, oj = O.v[J].offset;
      st.fit(st.w, di * dj);
      double m = 0.0;
      for (size_t a = 0; a < di; ++a)
        for (size_t b = 0; b < dj; ++b) {
          const double d = I == J ? D[(oi + a) * n + oj + b] : D[(oi + a) * n + oj + b] + D[(oj + b) * n + oi + a];
          st.w[a * dj + b] = d, m = std::fabs(d) <= m ? m : std::fabs(d);  // keeps a NaN
        }
      if (m != 0.0) add(part[I], kernel::make_shell_pair_data(O.v[I], O.v[J], O.ang, st.pair_ws), st.w.data(), 1.0);
    }
  });
  std::vector<Charges> cls(2 * max_angular_momentum + 1);
  double self = 0.0;
  for (int L = 0; L < static_cast<int>(cls.size()); ++L) {
    Charges all, &q = cls[sz(L)];
    const size_t nh = sz(md::nherm(L));
    for (const auto& pt : part)
      for (const Charges& k : pt)
        if (k.L == L)
          for (size_t i = 0; i < k.size(); ++i) {
            all.p.push_back(k.p[i]), all.x.push_back(k.x[i]), all.y.push_back(k.y[i]), all.z.push_back(k.z[i]);
            all.h.insert(all.h.end(), &k.h[i * nh], &k.h[i * nh] + nh);
          }
    const size_t m = all.size();
    q.L = all.L = L;
    if (m == 0) continue;
    all.u.resize(m);
    const std::vector<int> idx = sums(L, L);
    const std::vector<double> sgn = signs(L);
    parallel_for(m, nt, [&](size_t i, ThreadState& st) {
      kernel::Workspace::Scope scope(st.ws);
      const Lanes w(st.ws, 2 * L);
      const double P[3] = {all.x[i], all.y[i], all.z[i]};
      const std::uint32_t k = static_cast<std::uint32_t>(i);
      all.u[i] = std::sqrt(std::fabs(interaction(L, all.p[i], P, &all.h[i * nh], all, &k, 1, idx.data(), sgn.data(), omega, w)));
    });
    std::vector<std::uint32_t> order(m);
    for (size_t i = 0; i < m; ++i) order[i] = static_cast<std::uint32_t>(i), self += 0.5 * all.u[i] * all.u[i];
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return all.u[a] > all.u[b]; });
    for (std::uint32_t i : order) {
      q.p.push_back(all.p[i]), q.x.push_back(all.x[i]), q.y.push_back(all.y[i]), q.z.push_back(all.z[i]), q.u.push_back(all.u[i]);
      q.h.insert(q.h.end(), &all.h[i * nh], &all.h[i * nh] + nh);
      q.fp.push_back(static_cast<float>(all.p[i])), q.lu.push_back(static_cast<float>(std::log(std::max(all.u[i], 1e-30))));
      q.fx.push_back(static_cast<float>(all.x[i])), q.fy.push_back(static_cast<float>(all.y[i])), q.fz.push_back(static_cast<float>(all.z[i]));
    }
  }
  double e = self;
  const float lt = tau > 0.0 ? static_cast<float>(std::log(tau)) : -1e30f, w2 = omega < 0.0 && tau > 0.0 ? static_cast<float>(omega * omega) : 0.0f;
  for (size_t la = 0; la < cls.size(); ++la)
    for (size_t lb = la; lb < cls.size(); ++lb) {
      const Charges &A = cls[la], &B = cls[lb];
      if (A.size() == 0 || B.size() == 0) continue;
      const std::vector<int> idx = sums(A.L, B.L);
      const std::vector<double> sgn = signs(A.L);
      const size_t nh = sz(md::nherm(A.L)), nblk = (A.size() + kBlock - 1) / kBlock;
      std::vector<double> eb(nblk);
      parallel_for(nblk, nt, [&](size_t ib, ThreadState& st) {
        kernel::Workspace::Scope scope(st.ws);
        const Lanes w(st.ws, A.L + B.L);
        for (size_t i = ib * kBlock; i < std::min(A.size(), (ib + 1) * kBlock); ++i) {
          const double P[3] = {A.x[i], A.y[i], A.z[i]};
          const float p = A.fp[i], x = A.fx[i], y = A.fy[i], z = A.fz[i], li = A.lu[i] - lt;
          const size_t end = static_cast<size_t>(std::partition_point(B.lu.begin(), B.lu.end(), [&](float l) { return l + li >= 0.0f; }) - B.lu.begin());
          std::array<std::uint32_t, kLanes> j;
          size_t nj = 0;
          for (size_t k0 = la == lb ? i + 1 : 0; k0 < end; k0 += 64) {
            const size_t m = std::min<size_t>(64, end - k0);
            unsigned char keep[64];
            const float *q = &B.fp[k0], *bx = &B.fx[k0], *by = &B.fy[k0], *bz = &B.fz[k0], *lu = &B.lu[k0];
            for (size_t s = 0; s < m; ++s) {
              const float dx = bx[s] - x, dy = by[s] - y, dz = bz[s] - z, pq = p * q[s];
              keep[s] = w2 * pq * (dx * dx + dy * dy + dz * dz) <= (li + lu[s]) * (pq + w2 * (p + q[s]));
            }
            for (size_t s = 0; s < m; ++s) {
              j[nj] = static_cast<std::uint32_t>(k0 + s), nj += keep[s];
              if (nj == kLanes) eb[ib] += interaction(A.L, A.p[i], P, &A.h[i * nh], B, j.data(), nj, idx.data(), sgn.data(), omega, w), nj = 0;
            }
          }
          if (nj) eb[ib] += interaction(A.L, A.p[i], P, &A.h[i * nh], B, j.data(), nj, idx.data(), sgn.data(), omega, w);
        }
      });
      for (double v : eb) e += v;
    }
  return e;
}

}  // namespace bite
