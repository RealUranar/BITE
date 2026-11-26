// ECP drivers: whole matrix and density-contracted gradient (API and method in gtoint/ecp.hpp).
#include "gtoint/ecp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "drivers/parallel.hpp"
#include "integrals/ecp_kernel.hpp"
#include "math/cart2sph.hpp"

namespace gtoint {

namespace {

using drv::ThreadState;

void check_terms(const std::vector<EcpTerm>& terms, std::size_t ic) {
  for (const EcpTerm& t : terms)
    if (t.power < 0 || t.power > 2 || !std::isfinite(t.exponent) || !(t.exponent > 0.0) ||
        !std::isfinite(t.coefficient))
      throw std::invalid_argument("gtoint::ecp: centre " + std::to_string(ic) +
                                  ": every term needs power 0, 1 or 2, a finite exponent > 0 and a finite coefficient");
}

void validate(const Basis& basis, std::span<const EcpCenter> centers) {
  if (basis.max_l() > max_angular_momentum) throw std::invalid_argument("gtoint::ecp: basis l > 10");
  for (std::size_t ic = 0; ic < centers.size(); ++ic) {
    const EcpCenter& c = centers[ic];
    const EcpPotential& p = c.potential;
    if (p.lmax < 0 || p.lmax > ecpk::kMaxLmax)
      throw std::invalid_argument("gtoint::ecp: centre " + std::to_string(ic) + ": lmax must be in [0, " +
                                  std::to_string(ecpk::kMaxLmax) + "]");
    if (p.semilocal.size() != static_cast<std::size_t>(p.lmax))
      throw std::invalid_argument("gtoint::ecp: centre " + std::to_string(ic) + ": semilocal must have lmax entries");
    for (double x : c.position)
      if (!std::isfinite(x)) throw std::invalid_argument("gtoint::ecp: centre position not finite");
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

// d/dX (X = centre of a if side == 0, of b if side == 1) of the cartesian block of one centre:
// out[x][ka][ca][kb][cb] (cartesian components of the ORIGINAL shells).
void deriv_block(const ShellView& a, const ShellView& b, int side, const EcpCenter& c, double* out, ecpk::Scratch& s,
                 std::vector<double>& bp, std::vector<double>& bm) {
  const ShellView& d = side == 0 ? a : b;
  DerivShells ds(d);
  const ShellView& ap = side == 0 ? ds.plus : a;
  const ShellView& bpv = side == 0 ? b : ds.plus;
  bp.assign(cdim(ap) * cdim(bpv), 0.0);
  ecpk::cart_block(ap, bpv, c.potential, c.position.data(), bp.data(), s);
  if (d.l > 0) {
    const ShellView& am = side == 0 ? ds.minus : a;
    const ShellView& bmv = side == 0 ? b : ds.minus;
    bm.assign(cdim(am) * cdim(bmv), 0.0);
    ecpk::cart_block(am, bmv, c.potential, c.position.data(), bm.data(), s);
  }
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

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
void ecp(const Basis& basis, std::span<const EcpCenter> centers, double* out, const ExecOptions& opt) {
  validate(basis, centers);
  const std::size_t n = basis.nbf(), ns = basis.nshell();
  if (n != 0 && out == nullptr) throw std::invalid_argument("gtoint::ecp: output pointer is null");
  std::fill(out, out + n * n, 0.0);
  if (centers.empty()) return;
  const bool sph = basis.angular() == Angular::Spherical;
  drv::parallel_tasks(ns, opt.nthreads, [&](std::size_t t, ThreadState& st) {
    thread_local ecpk::Scratch s;
    const std::size_t i = ns - 1 - t;  // largest rows first
    const ShellView a = basis.shell(i);
    for (std::size_t j = 0; j <= i; ++j) {
      const ShellView b = basis.shell(j);
      std::vector<double>& cart = st.blk;
      cart.assign(cdim(a) * cdim(b), 0.0);
      for (const EcpCenter& c : centers) ecpk::cart_block(a, b, c.potential, c.position.data(), cart.data(), s);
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

std::vector<double> ecp(const Basis& basis, std::span<const EcpCenter> centers, const ExecOptions& opt) {
  std::vector<double> r(basis.nbf() * basis.nbf());
  ecp(basis, centers, r.data(), opt);
  return r;
}

// shortcut: 4 full kernel calls (shells l+-1 of both functions) per shell pair and centre; the l+1 and l-1 shells
// share every radial node and angular point and could be done in one pass, and D is not folded in early. Never
// benchmarked.
void ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                  const ExecOptions& opt) {
  validate(basis, centers);
  const std::size_t n = basis.nbf(), ns = basis.nshell();
  if (natom < 0) throw std::invalid_argument("gtoint::ecp_gradient: natom must be >= 0");
  if (natom > 0 && out == nullptr) throw std::invalid_argument("gtoint::ecp_gradient: output pointer is null");
  if (n != 0 && D == nullptr) throw std::invalid_argument("gtoint::ecp_gradient: D is null");
  for (std::size_t i = 0; i < ns; ++i) {
    const int at = basis.shell(i).atom;
    if (at < 0) throw std::invalid_argument("gtoint::ecp_gradient: shell " + std::to_string(i) + " has no atom (Shell::atom < 0)");
    if (at >= natom) throw std::invalid_argument("gtoint::ecp_gradient: shell atom index >= natom");
  }
  for (const EcpCenter& c : centers)
    if (c.atom >= natom) throw std::invalid_argument("gtoint::ecp_gradient: centre atom index >= natom");
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  std::fill(out, out + g, 0.0);
  if (centers.empty() || ns == 0) return;
  const bool sph = basis.angular() == Angular::Spherical;
  std::vector<double> part(ns * g, 0.0);  // one [natom][3] slot per shell row, summed in row order
  drv::parallel_tasks(ns, opt.nthreads, [&](std::size_t t, ThreadState& st) {
    thread_local ecpk::Scratch s;
    thread_local std::vector<double> bp, bm, dc, tmp, ds;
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
      for (const EcpCenter& c : centers) {
        double gs[2][3];
        for (int side = 0; side < 2; ++side) {
          dc.assign(3 * blk, 0.0);
          deriv_block(a, b, side, c, dc.data(), s, bp, bm);
          for (int x = 0; x < 3; ++x) {
            const double* v = dc.data() + static_cast<std::size_t>(x) * blk;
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

std::vector<double> ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, std::span<const double> D,
                                 const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf()) throw std::invalid_argument("gtoint::ecp_gradient: D must be nbf x nbf");
  int na = 0;
  for (std::size_t i = 0; i < basis.nshell(); ++i) na = std::max(na, basis.shell(i).atom + 1);
  for (const EcpCenter& c : centers) na = std::max(na, c.atom + 1);
  std::vector<double> r(3 * static_cast<std::size_t>(na));
  ecp_gradient(basis, centers, D.data(), na, r.data(), opt);
  return r;
}

}  // namespace gtoint
