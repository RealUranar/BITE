// C ABI of the derivative drivers, gradient helpers and the derivative engine (gtoint.h, "derivatives"
// section). No exception escapes; errors set the thread-local message of gtoint_last_error().
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "capi/capi_common.hpp"

using namespace gtoint::capi;

namespace {

// Basis with the atom of every shell replaced (shell_atom != NULL), else the basis itself.
struct AtomBasis {
  std::optional<gtoint::Basis> own;
  const gtoint::Basis* b = nullptr;
  AtomBasis(const gtoint::Basis& src, const int64_t* shell_atom, int64_t natom) {
    if (!shell_atom) {
      b = &src;
      return;
    }
    std::vector<gtoint::Shell> s(src.input_shells().begin(), src.input_shells().end());
    for (std::size_t i = 0; i < s.size(); ++i) {
      require(shell_atom[i] >= 0 && shell_atom[i] < natom, "shell_atom entry outside [0, natom)");
      s[i].atom = static_cast<int>(shell_atom[i]);
    }
    own.emplace(std::move(s), src.angular(), src.normalization());
    b = &*own;
  }
};

std::size_t natom_checked(int64_t natom, int64_t nout, const double* out) {
  const std::size_t na = count(natom, "natom");
  require(natom <= std::numeric_limits<int>::max(), "natom too large");
  check_out(out, nout, mul(3, na));
  return na;
}

template <class F>
int three_index(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                const gtoint_exec_options* opts, F&& f) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(o), mul(nbf_of(o), nbf_of(x))));
    f(o, x, op);
  });
}

// ---- derivative engine helpers (same rules as the gtoint_engine_* functions of capi.cpp) ----
gtoint::ShellView dshell(const gtoint_deriv_engine* e, const gtoint_basis* b, int64_t i) {
  require(e != nullptr, "engine handle is NULL");
  const gtoint::Basis& bs = B(b);
  require(i >= 0 && static_cast<std::uint64_t>(i) < bs.nshell(), "shell index out of range");
  require(bs.angular() == e->engine.angular(), "basis angular type (cartesian/spherical) differs from the engine's");
  return bs.shell(static_cast<std::size_t>(i));
}
std::size_t ddim(const gtoint_deriv_engine* e, const gtoint::ShellView& s) {
  return static_cast<std::size_t>(e->engine.dim(s));
}
// capacity check BEFORE computing, then copy
template <class Compute>
void dengine_block(std::size_t needed, double* out, int64_t nout, int64_t* nwritten, Compute&& compute) {
  if (nwritten) *nwritten = static_cast<int64_t>(needed);
  check_out(out, nout, needed);
  const std::span<const double> r = compute();
  if (r.size() != needed) fail(GTOINT_ERR_INTERNAL, "derivative engine block size mismatch");
  if (needed != 0) std::memcpy(out, r.data(), needed * sizeof(double));
}

}  // namespace

extern "C" {

// ---- shell-block derivative engine ---------------------------------------------------------------------
int gtoint_deriv_engine_create(gtoint_deriv_engine** out, int spherical) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    *out = new gtoint_deriv_engine{
        gtoint::DerivEngine(spherical ? gtoint::Angular::Spherical : gtoint::Angular::Cartesian)};
  });
}
int gtoint_deriv_engine_destroy(gtoint_deriv_engine* engine) {
  delete engine;
  return GTOINT_OK;
}
int gtoint_deriv_engine_overlap(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                int64_t ib, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.overlap(a, b); });
  });
}
int gtoint_deriv_engine_kinetic(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                int64_t ib, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.kinetic(a, b); });
  });
}
int gtoint_deriv_engine_nuclear(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                int64_t ib, int64_t ncharge, const double* charge, const double* xyz, double* out,
                                int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.nuclear(a, b, q); });
  });
}
int gtoint_deriv_engine_nuclear_all(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                    int64_t ib, int64_t ncharge, const double* charge, const double* xyz, double* out,
                                    int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    dengine_block(mul(mul(2 + q.size(), 3), mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.nuclear_all(a, b, q); });
  });
}
int gtoint_deriv_engine_multipole(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                  int64_t ib, const double* origin, int order, double* out, int64_t nout,
                                  int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const std::array<double, 3> o{origin[0], origin[1], origin[2]};
    dengine_block(mul(6 * nc, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.multipole(a, b, o, order); });
  });
}
int gtoint_deriv_engine_coulomb_2c(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                   int64_t ib, double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, omega); });
  });
}
int gtoint_deriv_engine_coulomb_3c(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                   int64_t ib, const gtoint_basis* bc, int64_t ic, double omega, double* out,
                                   int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic);
    dengine_block(mul(9, mul(ddim(e, a), ddim(e, b), ddim(e, c))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, c, omega); });
  });
}
int gtoint_deriv_engine_overlap_3c(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                   int64_t ib, const gtoint_basis* bc, int64_t ic, double* out, int64_t nout,
                                   int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic);
    dengine_block(mul(9, mul(ddim(e, a), ddim(e, b), ddim(e, c))), out, nout, nwritten,
                  [&] { return e->engine.overlap(a, b, c); });
  });
}
int gtoint_deriv_engine_coulomb_4c(gtoint_deriv_engine* e, const gtoint_basis* ba, int64_t ia, const gtoint_basis* bb,
                                   int64_t ib, const gtoint_basis* bc, int64_t ic, const gtoint_basis* bd, int64_t id,
                                   double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic), d = dshell(e, bd, id);
    dengine_block(mul(12, mul(mul(ddim(e, a), ddim(e, b), ddim(e, c)), ddim(e, d))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, c, d, omega); });
  });
}

// ---- whole-tensor derivative drivers --------------------------------------------------------------------
int gtoint_overlap_deriv(const gtoint_basis* basis, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const gtoint::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    gtoint::overlap_deriv(b, out, o);
  });
}
int gtoint_kinetic_deriv(const gtoint_basis* basis, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const gtoint::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    gtoint::kinetic_deriv(b, out, o);
  });
}
int gtoint_nuclear_deriv(const gtoint_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                         double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    const gtoint::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    gtoint::nuclear_deriv(b, q, out, o);
  });
}
int gtoint_nuclear_charge_deriv(const gtoint_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                                const double* D, int64_t nD, double* out, int64_t nout,
                                const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    const gtoint::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(b), nbf_of(b)), "D");
    check_out(out, nout, mul(3, q.size()));
    gtoint::nuclear_charge_deriv(b, q, D, out, o);
  });
}
int gtoint_multipole_deriv(const gtoint_basis* basis, const double* origin, int order, double* out, int64_t nout,
                           const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const gtoint::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3 * nc, nbf_of(b), nbf_of(b)));
    gtoint::multipole_deriv(b, {origin[0], origin[1], origin[2]}, order, out, o);
  });
}
int gtoint_coulomb_2c_deriv(const gtoint_basis* aux, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& b = B(aux);
    const gtoint::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    gtoint::coulomb_2c_deriv(b, out, o);
  });
}

int gtoint_coulomb_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                const gtoint_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const gtoint::Basis& o, const gtoint::Basis& x, const gtoint::ExecOptions& op) {
                       gtoint::coulomb_3c_deriv_orb(o, x, out, op);
                     });
}
int gtoint_coulomb_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                const gtoint_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const gtoint::Basis& o, const gtoint::Basis& x, const gtoint::ExecOptions& op) {
                       gtoint::coulomb_3c_deriv_aux(o, x, out, op);
                     });
}
int gtoint_overlap_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                const gtoint_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const gtoint::Basis& o, const gtoint::Basis& x, const gtoint::ExecOptions& op) {
                       gtoint::overlap_3c_deriv_orb(o, x, out, op);
                     });
}
int gtoint_overlap_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                const gtoint_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const gtoint::Basis& o, const gtoint::Basis& x, const gtoint::ExecOptions& op) {
                       gtoint::overlap_3c_deriv_aux(o, x, out, op);
                     });
}
int gtoint_coulomb_4c_deriv(const gtoint_basis* orb, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb);
    const gtoint::ExecOptions op = exec_of(opts);
    const std::size_t n2 = mul(nbf_of(o), nbf_of(o));
    check_out(out, nout, mul(3, n2, n2));
    gtoint::coulomb_4c_deriv(o, out, op);
  });
}

// ---- gradient helpers --------------------------------------------------------------------------------------
int gtoint_overlap_gradient(const gtoint_basis* basis, const int64_t* shell_atom, int64_t natom, const double* W,
                            int64_t nW, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const gtoint::ExecOptions o = exec_of(opts);
    check_in(W, nW, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "W");
    natom_checked(natom, nout, out);
    gtoint::overlap_gradient(*ab.b, W, static_cast<int>(natom), out, o);
  });
}
int gtoint_kinetic_gradient(const gtoint_basis* basis, const int64_t* shell_atom, int64_t natom, const double* D,
                            int64_t nD, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const gtoint::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked(natom, nout, out);
    gtoint::kinetic_gradient(*ab.b, D, static_cast<int>(natom), out, o);
  });
}
int gtoint_nuclear_gradient(const gtoint_basis* basis, const int64_t* shell_atom, int64_t natom, int64_t ncharge,
                            const double* charge, const double* xyz, const int64_t* charge_atom, const double* D,
                            int64_t nD, double* out, int64_t nout, const gtoint_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    const gtoint::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked(natom, nout, out);
    std::vector<int> qa;
    if (charge_atom) {
      qa.resize(q.size());
      for (std::size_t k = 0; k < q.size(); ++k) {
        require(charge_atom[k] >= -1 && charge_atom[k] < natom, "charge_atom entry outside [-1, natom)");
        qa[k] = static_cast<int>(charge_atom[k]);
      }
    }
    gtoint::nuclear_gradient(*ab.b, q, D, qa, static_cast<int>(natom), out, o);
  });
}
int gtoint_coulomb_3c_gradient(const gtoint_basis* orb, const int64_t* orb_shell_atom, const gtoint_basis* aux,
                               const int64_t* aux_shell_atom, int64_t natom, const double* D, int64_t nD,
                               const double* c, int64_t nc, double* out, int64_t nout,
                               const gtoint_exec_options* opts) {
  return guard([&] {
    const AtomBasis o(B(orb, "orb"), orb_shell_atom, natom);
    const AtomBasis x(B(aux, "aux"), aux_shell_atom, natom);
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*o.b), nbf_of(*o.b)), "D");
    check_in(c, nc, nbf_of(*x.b), "c");
    natom_checked(natom, nout, out);
    gtoint::coulomb_3c_gradient(*o.b, *x.b, D, c, static_cast<int>(natom), out, op);
  });
}
int gtoint_coulomb_2c_gradient(const gtoint_basis* aux, const int64_t* shell_atom, int64_t natom, const double* c,
                               int64_t nc, const double* c2, int64_t nc2, double* out, int64_t nout,
                               const gtoint_exec_options* opts) {
  return guard([&] {
    const AtomBasis x(B(aux), shell_atom, natom);
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(c, nc, nbf_of(*x.b), "c");
    check_in(c2, nc2, nbf_of(*x.b), "c2");
    natom_checked(natom, nout, out);
    gtoint::coulomb_2c_gradient(*x.b, c, c2, static_cast<int>(natom), out, op);
  });
}

}  // extern "C"
