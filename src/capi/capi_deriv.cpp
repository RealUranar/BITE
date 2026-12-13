// C ABI of the derivative drivers, gradient helpers and the derivative engine (bite.h, "derivatives"
// section). No exception escapes; errors set the thread-local message of bite_last_error().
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

using namespace bite::capi;

namespace {

// Basis with the atom of every shell replaced (shell_atom != NULL), else the basis itself.
struct AtomBasis {
  std::optional<bite::Basis> own;
  const bite::Basis* b = nullptr;
  AtomBasis(const bite::Basis& src, const int64_t* shell_atom, int64_t natom) {
    if (!shell_atom) {
      b = &src;
      return;
    }
    std::vector<bite::Shell> s(src.input_shells().begin(), src.input_shells().end());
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

// Hessian helpers: out holds 3 natom x 3 natom doubles.
std::size_t natom_checked_hessian(int64_t natom, int64_t nout, const double* out) {
  const std::size_t na = count(natom, "natom");
  require(natom <= std::numeric_limits<int>::max() / 3, "natom too large");
  check_out(out, nout, mul(mul(3, na), mul(3, na)));
  return na;
}

// natom bound of the deriv_atoms functions (as ecp_gradient / nuclear_gradient: shell atom and ECP-centre atom < natom)
void check_shell_atoms(const bite::Basis& b, int64_t natom) {
  for (std::size_t i = 0; i < b.nshell(); ++i) require(b.shell(i).atom < natom, "shell atom index >= natom");
}

// charge_atom[ncharge] (or NULL: empty, i.e. charge k on atom k) as the int vector of the C++ API
std::vector<int> charge_atoms_of(const int64_t* charge_atom, std::size_t ncharge, int64_t natom) {
  std::vector<int> qa;
  if (charge_atom) {
    qa.resize(ncharge);
    for (std::size_t k = 0; k < ncharge; ++k) {
      require(charge_atom[k] >= -1 && charge_atom[k] < natom, "charge_atom entry outside [-1, natom)");
      qa[k] = static_cast<int>(charge_atom[k]);
    }
  }
  return qa;
}

template <class F>
int three_index(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                const bite_exec_options* opts, F&& f) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(o), mul(nbf_of(o), nbf_of(x))));
    f(o, x, op);
  });
}

// ---- derivative engine helpers (same rules as the bite_engine_* functions of capi.cpp) ----
bite::ShellView dshell(const bite_deriv_engine* e, const bite_basis* b, int64_t i) {
  require(e != nullptr, "engine handle is NULL");
  const bite::Basis& bs = B(b);
  require(i >= 0 && static_cast<std::uint64_t>(i) < bs.nshell(), "shell index out of range");
  require(bs.angular() == e->engine.angular(), "basis angular type (cartesian/spherical) differs from the engine's");
  return bs.shell(static_cast<std::size_t>(i));
}
std::size_t ddim(const bite_deriv_engine* e, const bite::ShellView& s) {
  return static_cast<std::size_t>(e->engine.dim(s));
}
// capacity check BEFORE computing, then copy
template <class Compute>
void dengine_block(std::size_t needed, double* out, int64_t nout, int64_t* nwritten, Compute&& compute) {
  if (nwritten) *nwritten = static_cast<int64_t>(needed);
  check_out(out, nout, needed);
  const std::span<const double> r = compute();
  if (r.size() != needed) fail(BITE_ERR_INTERNAL, "derivative engine block size mismatch");
  if (needed != 0) std::memcpy(out, r.data(), needed * sizeof(double));
}

}  // namespace

extern "C" {

// ---- shell-block derivative engine ---------------------------------------------------------------------
int bite_deriv_engine_create(bite_deriv_engine** out, int spherical) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    *out = new bite_deriv_engine{
        bite::DerivEngine(spherical ? bite::Angular::Spherical : bite::Angular::Cartesian)};
  });
}
int bite_deriv_engine_destroy(bite_deriv_engine* engine) {
  delete engine;
  return BITE_OK;
}
int bite_deriv_engine_overlap(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                int64_t ib, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.overlap(a, b); });
  });
}
int bite_deriv_engine_kinetic(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                int64_t ib, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.kinetic(a, b); });
  });
}
int bite_deriv_engine_nuclear(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                int64_t ib, int64_t ncharge, const double* charge, const double* xyz, double* out,
                                int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten, [&] { return e->engine.nuclear(a, b, q); });
  });
}
int bite_deriv_engine_nuclear_all(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                    int64_t ib, int64_t ncharge, const double* charge, const double* xyz, double* out,
                                    int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    dengine_block(mul(mul(2 + q.size(), 3), mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.nuclear_all(a, b, q); });
  });
}
int bite_deriv_engine_multipole(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                  int64_t ib, const double* origin, int order, double* out, int64_t nout,
                                  int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const std::array<double, 3> o{origin[0], origin[1], origin[2]};
    dengine_block(mul(6 * nc, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.multipole(a, b, o, order); });
  });
}
int bite_deriv_engine_coulomb_2c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                   int64_t ib, double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib);
    dengine_block(mul(6, mul(ddim(e, a), ddim(e, b))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, omega); });
  });
}
int bite_deriv_engine_coulomb_3c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                   int64_t ib, const bite_basis* bc, int64_t ic, double omega, double* out,
                                   int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic);
    dengine_block(mul(9, mul(ddim(e, a), ddim(e, b), ddim(e, c))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, c, omega); });
  });
}
int bite_deriv_engine_overlap_3c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                   int64_t ib, const bite_basis* bc, int64_t ic, double* out, int64_t nout,
                                   int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic);
    dengine_block(mul(9, mul(ddim(e, a), ddim(e, b), ddim(e, c))), out, nout, nwritten,
                  [&] { return e->engine.overlap_3c(a, b, c); });
  });
}
int bite_deriv_engine_coulomb_4c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                   int64_t ib, const bite_basis* bc, int64_t ic, const bite_basis* bd, int64_t id,
                                   double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = dshell(e, ba, ia), b = dshell(e, bb, ib), c = dshell(e, bc, ic), d = dshell(e, bd, id);
    dengine_block(mul(12, mul(mul(ddim(e, a), ddim(e, b), ddim(e, c)), ddim(e, d))), out, nout, nwritten,
                  [&] { return e->engine.coulomb(a, b, c, d, omega); });
  });
}

// ---- whole-tensor derivative drivers --------------------------------------------------------------------
int bite_overlap_deriv(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    bite::overlap_deriv(b, out, o);
  });
}
int bite_kinetic_deriv(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    bite::kinetic_deriv(b, out, o);
  });
}
int bite_nuclear_deriv(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                         double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    bite::nuclear_deriv(b, q, out, o);
  });
}
int bite_nuclear_charge_deriv(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                                const double* D, int64_t nD, double* out, int64_t nout,
                                const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(b), nbf_of(b)), "D");
    check_out(out, nout, mul(3, q.size()));
    bite::nuclear_charge_deriv(b, q, D, out, o);
  });
}
int bite_multipole_deriv(const bite_basis* basis, const double* origin, int order, double* out, int64_t nout,
                           const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3 * nc, nbf_of(b), nbf_of(b)));
    bite::multipole_deriv(b, {origin[0], origin[1], origin[2]}, order, out, o);
  });
}
int bite_coulomb_2c_deriv(const bite_basis* aux, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(aux);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(3, nbf_of(b), nbf_of(b)));
    bite::coulomb_2c_deriv(b, out, o);
  });
}

int bite_coulomb_3c_deriv_orb(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                const bite_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const bite::Basis& o, const bite::Basis& x, const bite::ExecOptions& op) {
                       bite::coulomb_3c_deriv_orb(o, x, out, op);
                     });
}
int bite_coulomb_3c_deriv_aux(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                const bite_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const bite::Basis& o, const bite::Basis& x, const bite::ExecOptions& op) {
                       bite::coulomb_3c_deriv_aux(o, x, out, op);
                     });
}
int bite_overlap_3c_deriv_orb(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                const bite_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const bite::Basis& o, const bite::Basis& x, const bite::ExecOptions& op) {
                       bite::overlap_3c_deriv_orb(o, x, out, op);
                     });
}
int bite_overlap_3c_deriv_aux(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                const bite_exec_options* opts) {
  return three_index(orb, aux, out, nout, opts,
                     [&](const bite::Basis& o, const bite::Basis& x, const bite::ExecOptions& op) {
                       bite::overlap_3c_deriv_aux(o, x, out, op);
                     });
}
int bite_coulomb_4c_deriv(const bite_basis* orb, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb);
    const bite::ExecOptions op = exec_of(opts);
    const std::size_t n2 = mul(nbf_of(o), nbf_of(o));
    check_out(out, nout, mul(3, n2, n2));
    bite::coulomb_4c_deriv(o, out, op);
  });
}

// ---- gradient helpers --------------------------------------------------------------------------------------
int bite_overlap_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, const double* W,
                            int64_t nW, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const bite::ExecOptions o = exec_of(opts);
    check_in(W, nW, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "W");
    natom_checked(natom, nout, out);
    bite::overlap_gradient(*ab.b, W, static_cast<int>(natom), out, o);
  });
}
int bite_kinetic_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, const double* D,
                            int64_t nD, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const bite::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked(natom, nout, out);
    bite::kinetic_gradient(*ab.b, D, static_cast<int>(natom), out, o);
  });
}
int bite_nuclear_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, int64_t ncharge,
                            const double* charge, const double* xyz, const int64_t* charge_atom, const double* D,
                            int64_t nD, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked(natom, nout, out);
    const std::vector<int> qa = charge_atoms_of(charge_atom, q.size(), natom);
    bite::nuclear_gradient(*ab.b, q, D, qa, static_cast<int>(natom), out, o);
  });
}
int bite_coulomb_3c_gradient(const bite_basis* orb, const int64_t* orb_shell_atom, const bite_basis* aux,
                               const int64_t* aux_shell_atom, int64_t natom, const double* D, int64_t nD,
                               const double* c, int64_t nc, double* out, int64_t nout,
                               const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis o(B(orb, "orb"), orb_shell_atom, natom);
    const AtomBasis x(B(aux, "aux"), aux_shell_atom, natom);
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*o.b), nbf_of(*o.b)), "D");
    check_in(c, nc, nbf_of(*x.b), "c");
    natom_checked(natom, nout, out);
    bite::coulomb_3c_gradient(*o.b, *x.b, D, c, static_cast<int>(natom), out, op);
  });
}
int bite_coulomb_2c_gradient(const bite_basis* aux, const int64_t* shell_atom, int64_t natom, const double* c,
                               int64_t nc, const double* c2, int64_t nc2, double* out, int64_t nout,
                               const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis x(B(aux), shell_atom, natom);
    const bite::ExecOptions op = exec_of(opts);
    check_in(c, nc, nbf_of(*x.b), "c");
    check_in(c2, nc2, nbf_of(*x.b), "c2");
    natom_checked(natom, nout, out);
    bite::coulomb_2c_gradient(*x.b, c, c2, static_cast<int>(natom), out, op);
  });
}
int bite_coulomb_2c_hessian(const bite_basis* aux, const int64_t* shell_atom, int64_t natom, const double* c,
                            int64_t nc, const double* c2, int64_t nc2, double* out, int64_t nout,
                            const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis x(B(aux), shell_atom, natom);
    const bite::ExecOptions op = exec_of(opts);
    check_in(c, nc, nbf_of(*x.b), "c");
    check_in(c2, nc2, nbf_of(*x.b), "c2");
    natom_checked_hessian(natom, nout, out);
    bite::coulomb_2c_hessian(*x.b, c, c2, static_cast<int>(natom), out, op);
  });
}
int bite_coulomb_3c_hessian(const bite_basis* orb, const int64_t* orb_shell_atom, const bite_basis* aux,
                            const int64_t* aux_shell_atom, int64_t natom, const double* D, int64_t nD, const double* c,
                            int64_t nc, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis o(B(orb, "orb"), orb_shell_atom, natom);
    const AtomBasis x(B(aux, "aux"), aux_shell_atom, natom);
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*o.b), nbf_of(*o.b)), "D");
    check_in(c, nc, nbf_of(*x.b), "c");
    natom_checked_hessian(natom, nout, out);
    bite::coulomb_3c_hessian(*o.b, *x.b, D, c, static_cast<int>(natom), out, op);
  });
}
int bite_overlap_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, const double* W,
                         int64_t nW, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const bite::ExecOptions o = exec_of(opts);
    check_in(W, nW, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "W");
    natom_checked_hessian(natom, nout, out);
    bite::overlap_hessian(*ab.b, W, static_cast<int>(natom), out, o);
  });
}
int bite_kinetic_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, const double* D,
                         int64_t nD, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const bite::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked_hessian(natom, nout, out);
    bite::kinetic_hessian(*ab.b, D, static_cast<int>(natom), out, o);
  });
}
int bite_nuclear_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, int64_t ncharge,
                         const double* charge, const double* xyz, const int64_t* charge_atom, const double* D,
                         int64_t nD, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    check_in(D, nD, mul(nbf_of(*ab.b), nbf_of(*ab.b)), "D");
    natom_checked_hessian(natom, nout, out);
    const std::vector<int> qa = charge_atoms_of(charge_atom, q.size(), natom);
    bite::nuclear_hessian(*ab.b, q, D, qa, static_cast<int>(natom), out, o);
  });
}
int bite_nuclear_deriv_atoms(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, int64_t ncharge,
                             const double* charge, const double* xyz, const int64_t* charge_atom,
                             const int64_t* atoms, int64_t natoms_list, double* out, int64_t nout,
                             const bite_exec_options* opts) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom, natom);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    (void)count(natom, "natom");
    require(natom <= std::numeric_limits<int>::max(), "natom too large");
    const std::size_t nl = count(natoms_list, "natoms_list");
    require(nl == 0 || atoms != nullptr, "atoms is NULL");
    std::vector<int> at(nl);
    for (std::size_t k = 0; k < nl; ++k) {
      require(atoms[k] >= 0 && atoms[k] < natom, "atoms entry outside [0, natom)");
      at[k] = static_cast<int>(atoms[k]);
    }
    check_shell_atoms(*ab.b, natom);
    const std::size_t n = nbf_of(*ab.b);
    check_out(out, nout, mul(mul(3, nl), mul(n, n)));
    const std::vector<int> qa = charge_atoms_of(charge_atom, q.size(), natom);
    bite::nuclear_deriv_atoms(*ab.b, q, qa, at, out, o);
  });
}

int bite_ecp_gradient(const bite_basis* basis, const bite_ecp_centers* centers,
                      const int64_t* shell_atom, int64_t natom, const double* D, int64_t nD,
                      double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const auto& c = ecp_centers_of(centers);
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(b.nbf(), b.nbf()), "D");
    natom_checked(natom, nout, out);
    const AtomBasis ab(b, shell_atom, natom);
    bite::ecp_gradient(*ab.b, c, D, static_cast<int>(natom), out, op);
  });
}
int bite_ecp_hessian(const bite_basis* basis, const bite_ecp_centers* centers, const int64_t* shell_atom, int64_t natom,
                     const double* D, int64_t nD, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const auto& c = ecp_centers_of(centers);
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(b.nbf(), b.nbf()), "D");
    natom_checked_hessian(natom, nout, out);
    const AtomBasis ab(b, shell_atom, natom);
    bite::ecp_hessian(*ab.b, c, D, static_cast<int>(natom), out, op);
  });
}
int bite_ecp_deriv_atoms(const bite_basis* basis, const bite_ecp_centers* centers, const int64_t* shell_atom,
                         int64_t natom, const int64_t* atoms, int64_t natoms_list, double* out, int64_t nout,
                         const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const auto& c = ecp_centers_of(centers);
    const bite::ExecOptions op = exec_of(opts);
    (void)count(natom, "natom");
    require(natom <= std::numeric_limits<int>::max(), "natom too large");
    const AtomBasis ab(b, shell_atom, natom);
    const std::size_t nl = count(natoms_list, "natoms_list");
    require(nl == 0 || atoms != nullptr, "atoms is NULL");
    std::vector<int> at(nl);
    for (std::size_t k = 0; k < nl; ++k) {
      require(atoms[k] >= 0 && atoms[k] < natom, "atoms entry outside [0, natom)");
      at[k] = static_cast<int>(atoms[k]);
    }
    check_shell_atoms(*ab.b, natom);
    for (const auto& ce : c) require(ce.atom < natom, "ECP centre atom index >= natom");
    const std::size_t n = nbf_of(*ab.b);
    check_out(out, nout, mul(mul(3, nl), mul(n, n)));
    bite::ecp_deriv_atoms(*ab.b, c, at, out, op);
  });
}

int bite_coulomb_4c_gradient(const bite_basis* orb, const int64_t* shell_atom, int64_t natom,
                            int64_t nterm, const double* Da, int64_t nDa, const double* Db, int64_t nDb,
                            const double* cj, int64_t ncj, const double* ck, int64_t nck,
                            double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(orb);
    const bite::ExecOptions op = exec_of(opts);
    const std::size_t nt = count(nterm, "nterm"), needed = mul(nt, b.nbf(), b.nbf());
    check_in(Da, nDa, needed, "Da");
    check_in(Db, nDb, needed, "Db");
    check_in(cj, ncj, cj ? nt : 0, "cj");
    check_in(ck, nck, ck ? nt : 0, "ck");
    natom_checked(natom, nout, out);
    const AtomBasis ab(b, shell_atom, natom);
    bite::coulomb_4c_gradient(*ab.b, nt, Da, Db, cj, ck, static_cast<int>(natom), out, op);
  });
}

int bite_coulomb_4c_hessian(const bite_basis* orb, const int64_t* shell_atom, int64_t natom, int64_t nterm,
                            const double* Da, int64_t nDa, const double* Db, int64_t nDb, const double* cj,
                            int64_t ncj, const double* ck, int64_t nck, double* out, int64_t nout,
                            const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(orb);
    const bite::ExecOptions op = exec_of(opts);
    const std::size_t nt = count(nterm, "nterm"), needed = mul(nt, b.nbf(), b.nbf());
    check_in(Da, nDa, needed, "Da");
    check_in(Db, nDb, needed, "Db");
    check_in(cj, ncj, cj ? nt : 0, "cj");
    check_in(ck, nck, ck ? nt : 0, "ck");
    natom_checked_hessian(natom, nout, out);
    const AtomBasis ab(b, shell_atom, natom);
    bite::coulomb_4c_hessian(*ab.b, nt, Da, Db, cj, ck, static_cast<int>(natom), out, op);
  });
}

// ---- element bounds for a caller's bite_deriv_engine_coulomb_3c loop (bite::coulomb_3c_deriv_bounds) ----------
int bite_coulomb_3c_deriv_bounds(const bite_basis* orb, const int64_t* pairs, int64_t npair, const bite_basis* aux,
                                 double* pair_q, double* pair_qd, int64_t pair_capacity, double* aux_q, double* aux_qd,
                                 int64_t aux_capacity, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    const std::size_t np = count(npair, "npair");
    check_out(pair_q, pair_capacity, np, "pair_q buffer");
    check_out(pair_qd, pair_capacity, np, "pair_qd buffer");
    if (mul(np, 2) != 0) require(pairs != nullptr, "pairs is NULL");
    std::vector<bite::ShellPair> list;
    list.reserve(np);
    for (std::size_t k = 0; k < np; ++k) {  // either index order (pairs_of would require j <= i)
      const int64_t i = pairs[2 * k], j = pairs[2 * k + 1];
      require(i >= 0 && j >= 0 && static_cast<std::uint64_t>(i) < o.nshell() &&
                  static_cast<std::uint64_t>(j) < o.nshell(),
              "pair list entry needs 0 <= i, j < nshell(orb)");
      require(i <= std::numeric_limits<std::uint32_t>::max() && j <= std::numeric_limits<std::uint32_t>::max(),
              "shell index exceeds the supported range");
      list.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    }
    check_out(aux_q, aux_capacity, x.nshell(), "aux_q buffer");
    check_out(aux_qd, aux_capacity, x.nshell(), "aux_qd buffer");
    const bite::Coulomb3cDerivBounds b = bite::coulomb_3c_deriv_bounds(o, list, x, op);
    if (b.pair_q.size() != np || b.pair_qd.size() != np || b.aux_q.size() != x.nshell() ||
        b.aux_qd.size() != x.nshell())
      fail(BITE_ERR_INTERNAL, "coulomb_3c_deriv_bounds size mismatch");
    if (np != 0) {
      std::memcpy(pair_q, b.pair_q.data(), np * sizeof(double));
      std::memcpy(pair_qd, b.pair_qd.data(), np * sizeof(double));
    }
    if (x.nshell() != 0) {
      std::memcpy(aux_q, b.aux_q.data(), x.nshell() * sizeof(double));
      std::memcpy(aux_qd, b.aux_qd.data(), x.nshell() * sizeof(double));
    }
  });
}

}  // extern "C"
