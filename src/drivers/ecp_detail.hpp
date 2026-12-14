// Helpers shared by the ECP drivers (internal header): ecp.cpp (matrix, gradient) and ecp_hessian.cpp (ecp_hessian,
// ecp_deriv_atoms). API and method in bite/ecp.hpp.
#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "bite/ecp.hpp"
#include "drivers/parallel.hpp"
#include "integrals/ecp_kernel.hpp"
#include "math/cart2sph.hpp"

namespace bite::drv::ecpd {

inline void check_terms(const std::vector<EcpTerm>& terms, std::size_t ic) {
  for (const EcpTerm& t : terms)
    if (t.power < 0 || t.power > 2 || !std::isfinite(t.exponent) || !(t.exponent > 0.0) ||
        !std::isfinite(t.coefficient))
      throw std::invalid_argument("bite::ecp: centre " + std::to_string(ic) +
                                  ": every term needs power 0, 1 or 2, a finite exponent > 0 and a finite coefficient");
}

inline void validate(const Basis& basis, std::span<const EcpCenter> centers) {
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

inline std::size_t cdim(const ShellView& s) {
  return static_cast<std::size_t>(s.ncontr) * static_cast<std::size_t>(ncart(s.l));
}

// cartesian block [ka][ca][kb][cb] -> spherical [ka][sa][kb][sb] via tmp [ka][sa][kb][cb]
inline void to_sph(const ShellView& a, const ShellView& b, const double* in, double* tmp, double* out) {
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

// d/dX (X = centre of a if side == 0, of b if side == 1) of the cartesian block from the blocks bp, bm of the l+1 and
// l-1 shells of that side: out[x][ka][ca][kb][cb] (cartesian components of the ORIGINAL shells).
inline void deriv_combine(const ShellView& a, const ShellView& b, int side, const double* bp, const double* bm,
                          double* out) {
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
inline void deriv_block(const ShellView& a, const ShellView& b, int side, const EcpCenter& c, double* out,
                        ecpk::Scratch& s, std::vector<double>& bp, std::vector<double>& bm) {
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
inline void deriv_blocks_both(const ShellView& a, const ShellView& b, const EcpCenter& c, double* out0, double* out1,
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
// h: buffers of the second-derivative driver (ecp_hessian.cpp).
struct EcpWork final : drv::Retained {
  ecpk::Scratch s;
  std::vector<double> bp, bm, dc, tmp, ds, dc1, blk4[4], h[13];
  std::size_t doubles() const noexcept override {
    std::size_t n = s.ang_doubles + s.local.capacity() + bp.capacity() + bm.capacity() +
                    dc.capacity() + tmp.capacity() + ds.capacity() + dc1.capacity();
    for (const std::vector<double>& v : blk4) n += v.capacity();
    for (const std::vector<double>& v : h) n += v.capacity();
    for (const std::vector<double>& v : s.v) n += v.capacity();
    for (const std::vector<double>& v : s.hv) n += v.capacity();
    return n;
  }
};
inline EcpWork& ecp_work(drv::ThreadState& st) {
  if (!st.ecp) st.ecp = std::make_unique<EcpWork>();
  return static_cast<EcpWork&>(*st.ecp);
}

/// A function centred on the ECP centre that moves with it (same atom, same position): its derivative cancels against
/// the centre's (the convention of ecp_gradient).
inline bool on_centre(const ShellView& sv, const EcpCenter& c) {
  return c.atom >= 0 && sv.atom == c.atom && sv.center[0] == c.position[0] && sv.center[1] == c.position[1] &&
         sv.center[2] == c.position[2];
}

}  // namespace bite::drv::ecpd
