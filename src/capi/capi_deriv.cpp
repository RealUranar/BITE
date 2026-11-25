// C ABI of the derivative drivers and gradient helpers (gtoint.h, "derivatives" section). No exception
// escapes; errors set the thread-local message of gtoint_last_error (same rules as capi.cpp).
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtoint/derivatives.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

// Same definition as in capi.cpp (the handle wraps a Basis).
struct gtoint_basis {
  gtoint::Basis basis;
};

// Error messages: capi.cpp keeps the message of gtoint_last_error() in an internal thread_local that this
// translation unit cannot reach (capi.cpp is owned elsewhere); the derivative functions therefore keep their
// own thread-local message, returned by gtoint_deriv_last_error() (documented in gtoint.h).

namespace {

thread_local std::string g_deriv_error;

struct DerivError {
  int code;
  std::string msg;
};

[[noreturn]] void fail(int code, std::string msg) { throw DerivError{code, std::move(msg)}; }
void require(bool ok, const char* msg) {
  if (!ok) fail(GTOINT_ERR_INVALID_ARGUMENT, msg);
}

template <class F>
int guard(F&& f) noexcept {
  try {
    f();
    return GTOINT_OK;
  } catch (const DerivError& e) {
    g_deriv_error = e.msg;
    return e.code;
  } catch (const std::bad_alloc&) {
    g_deriv_error = "out of memory";
    return GTOINT_ERR_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& e) {
    g_deriv_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::out_of_range& e) {
    g_deriv_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    g_deriv_error = e.what();
    return GTOINT_ERR_INTERNAL;
  } catch (...) {
    g_deriv_error = "unknown error";
    return GTOINT_ERR_INTERNAL;
  }
}

const gtoint::Basis& B(const gtoint_basis* b, const char* what = "basis") {
  if (!b) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " handle is NULL");
  return b->basis;
}

std::size_t mul(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) fail(GTOINT_ERR_INVALID_ARGUMENT, "tensor too large");
  return a * b;
}

void check_capacity(const double* out, int64_t nout, std::size_t needed) {
  if (needed != 0 && !out) fail(GTOINT_ERR_INVALID_ARGUMENT, "output buffer is NULL");
  if (nout < 0 || static_cast<std::uint64_t>(nout) < needed)
    fail(GTOINT_ERR_BUFFER_TOO_SMALL, "output buffer too small: " + std::to_string(needed) +
                                          " doubles required, capacity is " + std::to_string(nout));
}

void check_input(const void* p, std::size_t n, const char* what) {
  if (n != 0 && !p) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
}

gtoint::ExecOptions opts(int nthreads, double omega = 0.0) {
  gtoint::ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  return o;
}

std::vector<gtoint::PointCharge> charges_of(int n, const double* q, const double* xyz) {
  require(n >= 0, "ncharge must be >= 0");
  if (n > 0) require(q && xyz, "charge / xyz array is NULL");
  std::vector<gtoint::PointCharge> v;
  v.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v.push_back({q[i], {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}});
  return v;
}

std::size_t nb(const gtoint::Basis& b) { return b.nbf(); }

// Basis with the atom of every shell replaced (shell_atom != NULL), else the basis itself.
struct AtomBasis {
  std::optional<gtoint::Basis> own;
  const gtoint::Basis* b = nullptr;
  AtomBasis(const gtoint::Basis& src, const int* shell_atom) {
    if (!shell_atom) {
      b = &src;
      return;
    }
    std::vector<gtoint::Shell> s(src.input_shells().begin(), src.input_shells().end());
    for (std::size_t i = 0; i < s.size(); ++i) s[i].atom = shell_atom[i];
    own.emplace(std::move(s), src.angular(), src.normalization());
    b = &*own;
  }
};

void check_natom(int natom, int64_t nout, const double* out) {
  require(natom >= 0, "natom must be >= 0");
  check_capacity(out, nout, mul(3, static_cast<std::size_t>(natom)));
}

template <class F>
int three_index(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout, F&& f) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    check_capacity(out, nout, mul(3, mul(mul(nb(o), nb(o)), nb(x))));
    f(o, x);
  });
}

}  // namespace

extern "C" {

const char* gtoint_deriv_last_error(void) { return g_deriv_error.c_str(); }

// ---- whole-tensor derivative drivers --------------------------------------------------------------------
int gtoint_overlap_deriv(const gtoint_basis* basis, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_capacity(out, nout, mul(3, mul(nb(b), nb(b))));
    gtoint::overlap_deriv(b, out, opts(nthreads));
  });
}
int gtoint_kinetic_deriv(const gtoint_basis* basis, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_capacity(out, nout, mul(3, mul(nb(b), nb(b))));
    gtoint::kinetic_deriv(b, out, opts(nthreads));
  });
}
int gtoint_nuclear_deriv(const gtoint_basis* basis, int ncharge, const double* charge, const double* xyz, double* out,
                         int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    check_capacity(out, nout, mul(3, mul(nb(b), nb(b))));
    gtoint::nuclear_deriv(b, q, out, opts(nthreads));
  });
}
int gtoint_nuclear_charge_deriv(const gtoint_basis* basis, int ncharge, const double* charge, const double* xyz,
                                const double* D, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    check_input(D, mul(nb(b), nb(b)), "D");
    check_capacity(out, nout, mul(3, q.size()));
    gtoint::nuclear_charge_deriv(b, q, D, out, opts(nthreads));
  });
}
int gtoint_multipole_deriv(const gtoint_basis* basis, const double* origin, int order, double* out, int64_t nout,
                           int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    require(origin != nullptr, "origin is NULL");
    require(order >= 0 && order <= 4, "multipole order must be in [0, 4]");
    const std::size_t nc = static_cast<std::size_t>((order + 1) * (order + 2) / 2);
    check_capacity(out, nout, mul(3 * nc, mul(nb(b), nb(b))));
    gtoint::multipole_deriv(b, {origin[0], origin[1], origin[2]}, order, out, opts(nthreads));
  });
}
int gtoint_coulomb_2c_deriv(const gtoint_basis* aux, double omega, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(aux);
    check_capacity(out, nout, mul(3, mul(nb(b), nb(b))));
    gtoint::coulomb_2c_deriv(b, out, opts(nthreads, omega));
  });
}

int gtoint_coulomb_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double omega, double* out,
                                int64_t nout, int nthreads) {
  return three_index(orb, aux, out, nout, [&](const gtoint::Basis& o, const gtoint::Basis& x) {
    gtoint::coulomb_3c_deriv_orb(o, x, out, opts(nthreads, omega));
  });
}
int gtoint_coulomb_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double omega, double* out,
                                int64_t nout, int nthreads) {
  return three_index(orb, aux, out, nout, [&](const gtoint::Basis& o, const gtoint::Basis& x) {
    gtoint::coulomb_3c_deriv_aux(o, x, out, opts(nthreads, omega));
  });
}
int gtoint_overlap_3c_deriv_orb(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                int nthreads) {
  return three_index(orb, aux, out, nout, [&](const gtoint::Basis& o, const gtoint::Basis& x) {
    gtoint::overlap_3c_deriv_orb(o, x, out, opts(nthreads));
  });
}
int gtoint_overlap_3c_deriv_aux(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout,
                                int nthreads) {
  return three_index(orb, aux, out, nout, [&](const gtoint::Basis& o, const gtoint::Basis& x) {
    gtoint::overlap_3c_deriv_aux(o, x, out, opts(nthreads));
  });
}
int gtoint_coulomb_4c_deriv(const gtoint_basis* orb, double omega, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& o = B(orb);
    const std::size_t n2 = mul(nb(o), nb(o));
    check_capacity(out, nout, mul(3, mul(n2, n2)));
    gtoint::coulomb_4c_deriv(o, out, opts(nthreads, omega));
  });
}

// ---- gradient helpers --------------------------------------------------------------------------------------
int gtoint_overlap_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, const double* W, double* out,
                            int64_t nout, int nthreads) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom);
    check_input(W, mul(nb(*ab.b), nb(*ab.b)), "W");
    check_natom(natom, nout, out);
    gtoint::overlap_gradient(*ab.b, W, natom, out, opts(nthreads));
  });
}
int gtoint_kinetic_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, const double* D, double* out,
                            int64_t nout, int nthreads) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom);
    check_input(D, mul(nb(*ab.b), nb(*ab.b)), "D");
    check_natom(natom, nout, out);
    gtoint::kinetic_gradient(*ab.b, D, natom, out, opts(nthreads));
  });
}
int gtoint_nuclear_gradient(const gtoint_basis* basis, const int* shell_atom, int natom, int ncharge,
                            const double* charge, const double* xyz, const int* charge_atom, const double* D,
                            double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const AtomBasis ab(B(basis), shell_atom);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    check_input(D, mul(nb(*ab.b), nb(*ab.b)), "D");
    check_natom(natom, nout, out);
    const std::span<const int> qa = charge_atom ? std::span<const int>(charge_atom, q.size()) : std::span<const int>();
    gtoint::nuclear_gradient(*ab.b, q, D, qa, natom, out, opts(nthreads));
  });
}
int gtoint_coulomb_3c_gradient(const gtoint_basis* orb, const int* orb_shell_atom, const gtoint_basis* aux,
                               const int* aux_shell_atom, int natom, double omega, const double* D, const double* c,
                               double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const AtomBasis o(B(orb, "orb"), orb_shell_atom);
    const AtomBasis x(B(aux, "aux"), aux_shell_atom);
    check_input(D, mul(nb(*o.b), nb(*o.b)), "D");
    check_input(c, nb(*x.b), "c");
    check_natom(natom, nout, out);
    gtoint::coulomb_3c_gradient(*o.b, *x.b, D, c, natom, out, opts(nthreads, omega));
  });
}
int gtoint_coulomb_2c_gradient(const gtoint_basis* aux, const int* shell_atom, int natom, double omega, const double* c,
                               const double* c2, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const AtomBasis x(B(aux), shell_atom);
    check_input(c, nb(*x.b), "c");
    check_input(c2, nb(*x.b), "c2");
    check_natom(natom, nout, out);
    gtoint::coulomb_2c_gradient(*x.b, c, c2, natom, out, opts(nthreads, omega));
  });
}

}  // extern "C"
