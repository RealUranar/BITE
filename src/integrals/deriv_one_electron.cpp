// Derivatives of the one-electron classes (overlap, kinetic, nuclear attraction, multipoles) with respect to
// the function centres (and point-charge positions), and the test-only reference of the two-centre Coulomb
// derivative. Method: auxiliary l+-1 shells + existing cartesian kernels, see deriv_kernels.hpp.
#include <cstring>
#include <stdexcept>

#include "integrals/deriv_detail.hpp"
#include "integrals/overlap_pair.hpp"

namespace bite::kernel {

namespace {

using deriv::aux;
using deriv::Spec;

Spec spec2(const ShellView& a, const ShellView& b, int ncomp, bool invariant, Angular ang) {
  Spec s;
  s.n = 2;
  s.l[0] = a.l;
  s.l[1] = b.l;
  s.ncontr[0] = a.ncontr;
  s.ncontr[1] = b.ncontr;
  s.ncomp = ncomp;
  s.mask = kDerivA | kDerivB;
  s.invariant = invariant;
  s.ang = ang;
  return s;
}

// Two-index derivative block: f(x, y, o) computes the cartesian block of shells (x, y) into o.
template <class F>
void two_index(const ShellView& a, const ShellView& b, int ncomp, bool invariant, Angular ang, Workspace& ws,
               double* out, F&& f) {
  Workspace::Scope scope(ws);
  const DerivShell da = make_deriv_shell(a, ws);
  const DerivShell db = make_deriv_shell(b, ws);
  const Spec s = spec2(a, b, ncomp, invariant, ang);
  deriv::assemble(s, ws, out, [&](int i, int sg, double* o) {
    if (i == 0)
      f(aux(da, sg), b, o);
    else
      f(a, aux(db, sg), o);
  });
}

}  // namespace

// d/dA directly by Gauss-Hermite quadrature of the differentiated 1-D factors (one pass, no l+-1 shells),
// d/dB = -d/dA (translational invariance)
void overlap_deriv(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  if (a.l > deriv_max_l || b.l > deriv_max_l || a.l < 0 || b.l < 0)
    throw std::invalid_argument("bite::kernel::overlap_deriv: shell l outside [0, deriv_max_l]");
  one_body_gh(3, a, b, nullptr, 0, ang, ws, out);
  const std::size_t n = 3 * static_cast<std::size_t>(block_dim(a, ang)) * static_cast<std::size_t>(block_dim(b, ang));
  for (std::size_t e = 0; e < n; ++e) out[n + e] = -out[e];
}

// second derivatives w.r.t. A by Gauss-Hermite quadrature (one_body_gh.cpp, kinds 4 and 5)
void overlap_hess(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  if (a.l > hess_max_l || b.l > hess_max_l || a.l < 0 || b.l < 0)
    throw std::invalid_argument("bite::kernel::overlap_hess: shell l outside [0, hess_max_l]");
  one_body_gh(4, a, b, nullptr, 0, ang, ws, out);
}

void kinetic_hess(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  if (a.l > hess_max_l || b.l > hess_max_l || a.l < 0 || b.l < 0)
    throw std::invalid_argument("bite::kernel::kinetic_hess: shell l outside [0, hess_max_l]");
  one_body_gh(5, a, b, nullptr, 0, ang, ws, out);
}

void kinetic_deriv(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  two_index(a, b, 1, true, ang, ws, out, [&](const ShellView& x, const ShellView& y, double* o) {
    kinetic(x, y, Angular::Cartesian, ws, o);
  });
}

void nuclear_deriv(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                   Workspace& ws, double* out) {
  two_index(a, b, 1, false, ang, ws, out, [&](const ShellView& x, const ShellView& y, double* o) {
    nuclear(x, y, q, Angular::Cartesian, ws, o);
  });
}

void nuclear_deriv_all(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                       Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const DerivShell da = make_deriv_shell(a, ws);
  const DerivShell db = make_deriv_shell(b, ws);
  const std::size_t nq = q.size();
  const std::size_t blk = static_cast<std::size_t>(kernel::cart_block_dim(a)) *
                          static_cast<std::size_t>(kernel::cart_block_dim(b));  // one xyz component
  const std::size_t ntot = (2 + nq) * 3 * blk;
  double* cart = ang == Angular::Cartesian ? out : ws.alloc(ntot);
  std::memset(cart, 0, ntot * sizeof(double));
  double* tmp = ws.alloc(2 * 3 * blk);
  const Spec s = spec2(a, b, 1, false, Angular::Cartesian);
  for (std::size_t k = 0; k < nq; ++k) {
    const std::span<const PointCharge> qk = q.subspan(k, 1);
    deriv::assemble(s, ws, tmp, [&](int i, int sg, double* o) {
      if (i == 0)
        nuclear(aux(da, sg), b, qk, Angular::Cartesian, ws, o);
      else
        nuclear(a, aux(db, sg), qk, Angular::Cartesian, ws, o);
    });
    double* c = cart + (2 + k) * 3 * blk;
    for (std::size_t e = 0; e < 3 * blk; ++e) {
      cart[e] += tmp[e];
      cart[3 * blk + e] += tmp[3 * blk + e];
      c[e] = -(tmp[e] + tmp[3 * blk + e]);
    }
  }
  if (ang == Angular::Spherical) {
    const int l[2] = {a.l, b.l}, nc[2] = {a.ncontr, b.ncontr};
    cart_to_sph(static_cast<int>((2 + nq) * 3), l, nc, cart, out, ws);
  }
}

void multipole_deriv(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
                     Workspace& ws, double* out) {
  if (order < 0 || order > 4) throw std::invalid_argument("bite::kernel::multipole_deriv: order must be in [0, 4]");
  two_index(a, b, multipole_ncomp(order), false, ang, ws, out, [&](const ShellView& x, const ShellView& y, double* o) {
    multipole(x, y, origin, order, Angular::Cartesian, ws, o);
  });
}

// test-only reference (the Hermite-shift kernel lives in deriv_fast_coulomb.cpp)
void deriv_ref::coulomb_2c_deriv(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws,
                                 double* out) {
  two_index(a, b, 1, true, ang, ws, out, [&](const ShellView& x, const ShellView& y, double* o) {
    coulomb_2c(x, y, omega, Angular::Cartesian, ws, o);
  });
}

}  // namespace bite::kernel
