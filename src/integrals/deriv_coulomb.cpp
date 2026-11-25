// Derivatives of the three- and four-centre classes ((ab|c), int abc, (ab|cd)) with respect to the
// function centres, ShellView and pair-reusing entry points. See deriv_kernels.hpp.
#include <stdexcept>

#include "integrals/deriv_detail.hpp"

namespace gtoint::kernel {

namespace {

using deriv::aux;
using deriv::Spec;

DerivShell plain_shell(const ShellView& s) {
  DerivShell d;
  d.base = s;
  d.plus = s;
  d.minus = s;
  d.has_minus = false;
  return d;
}

ShellPairData build(const ShellView& a, const ShellView& b, Workspace& ws, const ShellPairData*) {
  return make_shell_pair_data(a, b, Angular::Cartesian, ws);
}
OverlapPairData build(const ShellView& a, const ShellView& b, Workspace& ws, const OverlapPairData*) {
  return make_overlap_pair_data(a, b, Angular::Cartesian, ws);
}

template <class PairT>
DerivPairT<PairT> make_pair_t(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws) {
  DerivPairT<PairT> p;
  p.ang = ang;
  p.built = need & kPairNeedAll;
  p.a = (need & kPairNeedA) ? make_deriv_shell(a, ws) : plain_shell(a);
  p.b = (need & kPairNeedB) ? make_deriv_shell(b, ws) : plain_shell(b);
  const PairT* tag = nullptr;
  if (need & kPairNeedBase) p.base = build(a, b, ws, tag);
  if (need & kPairNeedA) {
    p.ap = build(p.a.plus, b, ws, tag);
    if (p.a.has_minus) p.am = build(p.a.minus, b, ws, tag);
  }
  if (need & kPairNeedB) {
    p.bp = build(a, p.b.plus, ws, tag);
    if (p.b.has_minus) p.bm = build(a, p.b.minus, ws, tag);
  }
  return p;
}

template <class PairT>
void require(const DerivPairT<PairT>& p, unsigned what) {
  if ((p.built & what) != what)
    throw std::logic_error("gtoint::kernel: derivative pair data lacks the parts needed for the requested centres");
}

template <class PairT>
const PairT& side(const DerivPairT<PairT>& p, int which, int sg) {  // which 0: a+-, 1: b+-
  if (which == 0) {
    require(p, kPairNeedA);
    return sg > 0 ? p.ap : p.am;
  }
  require(p, kPairNeedB);
  return sg > 0 ? p.bp : p.bm;
}

Spec spec3(const ShellView& a, const ShellView& b, const ShellView& c, unsigned mask, Angular ang) {
  Spec s;
  s.n = 3;
  s.l[0] = a.l;
  s.l[1] = b.l;
  s.l[2] = c.l;
  s.ncontr[0] = a.ncontr;
  s.ncontr[1] = b.ncontr;
  s.ncontr[2] = c.ncontr;
  s.ncomp = 1;
  s.mask = mask & 7u;
  s.invariant = true;
  s.ang = ang;
  return s;
}

// need of the (a, b) pair of a three-centre class
unsigned need3(const Spec& s) {
  unsigned need = 0;
  if (deriv::direct(s, 0)) need |= kPairNeedA;
  if (deriv::direct(s, 1)) need |= kPairNeedB;
  if (deriv::direct(s, 2)) need |= kPairNeedBase;
  return need;
}

template <class PairT, class K3>
void three_centre(const DerivPairT<PairT>& ab, const ShellView& c, unsigned mask, Workspace& ws, double* out,
                  K3&& k3) {
  Workspace::Scope scope(ws);
  const Spec s = spec3(ab.a.base, ab.b.base, c, mask, ab.ang);
  const DerivShell dc = deriv::direct(s, 2) ? make_deriv_shell(c, ws) : plain_shell(c);
  if (deriv::direct(s, 2)) require(ab, kPairNeedBase);
  deriv::assemble(s, ws, out, [&](int i, int sg, double* o) {
    if (i == 2)
      k3(ab.base, aux(dc, sg), o);
    else
      k3(side(ab, i, sg), c, o);
  });
}

}  // namespace

DerivPair make_deriv_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws) {
  return make_pair_t<ShellPairData>(a, b, ang, need, ws);
}

DerivOverlapPair make_deriv_overlap_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need,
                                         Workspace& ws) {
  return make_pair_t<OverlapPairData>(a, b, ang, need, ws);
}

void coulomb_3c_deriv(const DerivPair& ab, const ShellView& c, double omega, unsigned mask, Workspace& ws,
                      double* out) {
  three_centre(ab, c, mask, ws, out, [&](const ShellPairData& p, const ShellView& x, double* o) {
    coulomb_3c(p, x, omega, ws, o);
  });
}

void overlap_3c_deriv(const DerivOverlapPair& ab, const ShellView& c, unsigned mask, Workspace& ws, double* out) {
  three_centre(ab, c, mask, ws, out, [&](const OverlapPairData& p, const ShellView& x, double* o) {
    overlap_3c(p, x, ws, o);
  });
}

void coulomb_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                      unsigned mask, Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const DerivPair ab = make_deriv_pair(a, b, ang, need3(spec3(a, b, c, mask, ang)), ws);
  coulomb_3c_deriv(ab, c, omega, mask, ws, out);
}

void overlap_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, unsigned mask,
                      Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const DerivOverlapPair ab = make_deriv_overlap_pair(a, b, ang, need3(spec3(a, b, c, mask, ang)), ws);
  overlap_3c_deriv(ab, c, mask, ws, out);
}

namespace {

Spec spec4(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, unsigned mask,
           Angular ang) {
  Spec s;
  s.n = 4;
  const ShellView* v[4] = {&a, &b, &c, &d};
  for (int i = 0; i < 4; ++i) {
    s.l[i] = v[i]->l;
    s.ncontr[i] = v[i]->ncontr;
  }
  s.ncomp = 1;
  s.mask = mask & 15u;
  s.invariant = true;
  s.ang = ang;
  return s;
}

}  // namespace

void coulomb_4c_deriv(const DerivPair& ab, const DerivPair& cd, double omega, unsigned mask, Workspace& ws,
                      double* out) {
  if (ab.ang != cd.ang) throw std::invalid_argument("gtoint::kernel: derivative pairs built for different Angular types");
  const Spec s = spec4(ab.a.base, ab.b.base, cd.a.base, cd.b.base, mask, ab.ang);
  if (deriv::direct(s, 0) || deriv::direct(s, 1)) require(cd, kPairNeedBase);
  if (deriv::direct(s, 2) || deriv::direct(s, 3)) require(ab, kPairNeedBase);
  deriv::assemble(s, ws, out, [&](int i, int sg, double* o) {
    if (i < 2)
      coulomb_4c(side(ab, i, sg), cd.base, omega, ws, o);
    else
      coulomb_4c(ab.base, side(cd, i - 2, sg), omega, ws, o);
  });
}

void coulomb_4c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d,
                      double omega, Angular ang, unsigned mask, Workspace& ws, double* out) {
  const Spec s = spec4(a, b, c, d, mask, ang);
  unsigned nab = 0, ncd = 0;
  if (deriv::direct(s, 0)) nab |= kPairNeedA;
  if (deriv::direct(s, 1)) nab |= kPairNeedB;
  if (deriv::direct(s, 2)) ncd |= kPairNeedA;
  if (deriv::direct(s, 3)) ncd |= kPairNeedB;
  if (ncd) nab |= kPairNeedBase;
  if (nab & (kPairNeedA | kPairNeedB)) ncd |= kPairNeedBase;
  Workspace::Scope scope(ws);
  const DerivPair ab = make_deriv_pair(a, b, ang, nab, ws);
  const DerivPair cdp = make_deriv_pair(c, d, ang, ncd, ws);
  coulomb_4c_deriv(ab, cdp, omega, mask, ws, out);
}

}  // namespace gtoint::kernel
