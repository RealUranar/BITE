// C ABI over the C++ Engine / drivers. No exception escapes; errors set a thread-local message.
#include "gtoint/gtoint.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtoint/gtoint.hpp"
#include "capi/deriv_capi_error.hpp"

struct gtoint_basis {
  gtoint::Basis basis;
};
struct gtoint_engine {
  gtoint::Engine engine;
};

namespace {

thread_local std::string g_last_error;

struct CapiError {
  int code;
  std::string msg;
};

[[noreturn]] void fail(int code, std::string msg) { throw CapiError{code, std::move(msg)}; }
void require(bool ok, const char* msg) {
  if (!ok) fail(GTOINT_ERR_INVALID_ARGUMENT, msg);
}

template <class F>
int guard(F&& f) noexcept {
  try {
    f();
    return GTOINT_OK;
  } catch (const CapiError& e) {
    g_last_error = e.msg;
    return e.code;
  } catch (const std::bad_alloc&) {
    g_last_error = "out of memory";
    return GTOINT_ERR_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& e) {
    g_last_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::out_of_range& e) {
    g_last_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    g_last_error = e.what();
    return GTOINT_ERR_INTERNAL;
  } catch (...) {
    g_last_error = "unknown error";
    return GTOINT_ERR_INTERNAL;
  }
}

gtoint::Angular angular_of(int spherical) {
  return spherical ? gtoint::Angular::Spherical : gtoint::Angular::Cartesian;
}

gtoint::Normalization norm_of(int n) {
  switch (n) {
    case GTOINT_NORM_UNIT: return gtoint::Normalization::Unit;
    case GTOINT_NORM_PRIMITIVE: return gtoint::Normalization::Primitive;
    case GTOINT_NORM_RAW: return gtoint::Normalization::Raw;
    default: fail(GTOINT_ERR_INVALID_ARGUMENT, "invalid normalization enum value");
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

gtoint::ExecOptions opts(int nthreads, double omega = 0.0) {
  gtoint::ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  return o;
}

gtoint::ExecOptions opts_ex(const gtoint_exec_options* o) {
  gtoint::ExecOptions r;
  if (!o) return r;
  r.nthreads = o->nthreads;
  r.omega = o->omega;
  switch (o->screening) {
    case GTOINT_SCREEN_OFF: r.screening = gtoint::Screening::off(); break;
    case GTOINT_SCREEN_RIGOROUS: r.screening.mode = gtoint::Screening::Mode::Rigorous; break;
    case GTOINT_SCREEN_ESTIMATE: r.screening.mode = gtoint::Screening::Mode::Estimate; break;
    default: fail(GTOINT_ERR_INVALID_ARGUMENT, "invalid screening mode");
  }
  if (o->screening != GTOINT_SCREEN_OFF) r.screening.threshold = o->threshold;
  return r;
}

std::vector<gtoint::ShellPair> pairs_of(const gtoint::Basis& orb, const int* pairs, int64_t npair) {
  require(npair >= 0, "npair must be >= 0");
  if (npair > 0) require(pairs != nullptr, "pairs is NULL");
  std::vector<gtoint::ShellPair> v;
  v.reserve(static_cast<std::size_t>(npair));
  for (int64_t p = 0; p < npair; ++p) {
    const int i = pairs[2 * p], j = pairs[2 * p + 1];
    require(i >= 0 && j >= 0 && j <= i && static_cast<std::size_t>(i) < orb.nshell(),
            "pair list entry needs 0 <= j <= i < nshell");
    v.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
  }
  return v;
}

std::vector<gtoint::PointCharge> charges_of(int n, const double* q, const double* xyz) {
  require(n >= 0, "ncharge must be >= 0");
  if (n > 0) require(q && xyz, "charge / xyz array is NULL");
  std::vector<gtoint::PointCharge> v;
  v.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    v.push_back({q[i], {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}});
  return v;
}

std::size_t nb(const gtoint::Basis& b) { return b.nbf(); }

// ---- engine helpers ---------------------------------------------------------------------------------

gtoint::ShellView shell_of(const gtoint_engine* e, const gtoint_basis* b, int i) {
  require(e != nullptr, "engine handle is NULL");
  const gtoint::Basis& bs = B(b);
  require(i >= 0 && static_cast<std::size_t>(i) < bs.nshell(), "shell index out of range");
  require(bs.angular() == e->engine.angular(), "basis angular type (cartesian/spherical) differs from the engine's");
  return bs.shell(static_cast<std::size_t>(i));
}

// Common tail of every engine call: capacity check BEFORE computing, then copy.
template <class Compute>
void engine_block(const gtoint_engine* e, std::size_t needed, double* out, int64_t nout, int64_t* nwritten,
                  Compute&& compute) {
  if (nwritten) *nwritten = static_cast<int64_t>(needed);
  check_capacity(out, nout, needed);
  const std::span<const double> r = compute();
  (void)e;
  if (needed != 0) std::memcpy(out, r.data(), needed * sizeof(double));
}

}  // namespace

// one thread-local message for every C-API translation unit (capi/deriv_capi_error.hpp)
void gtoint::capi::set_last_error(std::string msg) { g_last_error = std::move(msg); }

extern "C" {

// ---- info ---------------------------------------------------------------------------------------
int gtoint_version(int* major, int* minor, int* patch) {
  return guard([&] {
    const gtoint::Version v = gtoint::version();
    if (major) *major = v.major;
    if (minor) *minor = v.minor;
    if (patch) *patch = v.patch;
  });
}
const char* gtoint_version_string(void) { return gtoint::version_string(); }
const char* gtoint_build_info(void) { return gtoint::build_info(); }
const char* gtoint_last_error(void) { return g_last_error.c_str(); }

// ---- basis --------------------------------------------------------------------------------------
int gtoint_basis_create(gtoint_basis** out, int nshell, const int* l, const double* centers, const int* nprim,
                        const int* ncontr, const double* exponents, const double* coefficients, int spherical,
                        int normalization) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(nshell >= 0, "nshell must be >= 0");
    if (nshell > 0) require(l && centers && nprim && ncontr && exponents && coefficients, "NULL input array");
    const gtoint::Normalization norm = norm_of(normalization);
    std::vector<gtoint::Shell> shells(static_cast<std::size_t>(nshell));
    std::size_t eo = 0, co = 0;
    for (int s = 0; s < nshell; ++s) {
      const std::string where = "shell " + std::to_string(s) + ": ";
      if (l[s] < 0 || l[s] > gtoint::max_angular_momentum)
        fail(GTOINT_ERR_INVALID_ARGUMENT, where + "l = " + std::to_string(l[s]) + " outside [0, " +
                                              std::to_string(gtoint::max_angular_momentum) + "]");
      if (nprim[s] < 1 || ncontr[s] < 1) fail(GTOINT_ERR_INVALID_ARGUMENT, where + "nprim and ncontr must be >= 1");
      gtoint::Shell& sh = shells[static_cast<std::size_t>(s)];
      const std::size_t np = static_cast<std::size_t>(nprim[s]), nc = static_cast<std::size_t>(ncontr[s]);
      sh.l = l[s];
      sh.center = {centers[3 * s], centers[3 * s + 1], centers[3 * s + 2]};
      sh.ncontr = ncontr[s];
      sh.exponents.assign(exponents + eo, exponents + eo + np);
      sh.coefficients.assign(coefficients + co, coefficients + co + np * nc);
      eo += np;
      co += np * nc;
    }
    *out = new gtoint_basis{gtoint::Basis(std::move(shells), angular_of(spherical), norm)};
  });
}

int gtoint_basis_from_gaussian94(gtoint_basis** out, const char* path, int natom, const int* Z, const double* xyz,
                                 int spherical, int normalization) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    require(natom >= 0, "natom must be >= 0");
    if (natom > 0) require(Z && xyz, "Z / xyz array is NULL");
    const gtoint::Normalization norm = norm_of(normalization);
    std::vector<gtoint::Atom> atoms;
    for (int a = 0; a < natom; ++a) atoms.push_back({Z[a], {xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]}});
    // translate I/O and lookup errors outside the handlers: throwing a new exception from inside a
    // catch block is legal but crashes the clang-cl + AddressSanitizer runtime on Windows
    bool io_failed = false;
    std::string io_message;
    try {
      const gtoint::BasisSet set = gtoint::load_gaussian94(path);
      *out = new gtoint_basis{gtoint::make_basis(atoms, set, angular_of(spherical), norm)};
    } catch (const std::runtime_error& e) {
      io_failed = true;
      io_message = e.what();
    } catch (const std::out_of_range& e) {
      io_failed = true;
      io_message = e.what();
    }
    if (io_failed) fail(GTOINT_ERR_IO, std::move(io_message));
  });
}

int gtoint_basis_destroy(gtoint_basis* basis) {
  delete basis;
  return GTOINT_OK;
}

int gtoint_basis_nbf(const gtoint_basis* basis, int64_t* nbf) {
  return guard([&] {
    require(nbf != nullptr, "nbf is NULL");
    *nbf = static_cast<int64_t>(B(basis).nbf());
  });
}
int gtoint_basis_nshell(const gtoint_basis* basis, int* nshell) {
  return guard([&] {
    require(nshell != nullptr, "nshell is NULL");
    *nshell = static_cast<int>(B(basis).nshell());
  });
}
int gtoint_basis_is_spherical(const gtoint_basis* basis, int* spherical) {
  return guard([&] {
    require(spherical != nullptr, "spherical is NULL");
    *spherical = B(basis).angular() == gtoint::Angular::Spherical ? 1 : 0;
  });
}

static gtoint::ShellView shell_checked(const gtoint_basis* basis, int ishell) {
  const gtoint::Basis& b = B(basis);
  require(ishell >= 0 && static_cast<std::size_t>(ishell) < b.nshell(), "shell index out of range");
  return b.shell(static_cast<std::size_t>(ishell));
}
int gtoint_basis_shell_offset(const gtoint_basis* basis, int ishell, int64_t* offset) {
  return guard([&] {
    require(offset != nullptr, "offset is NULL");
    *offset = static_cast<int64_t>(shell_checked(basis, ishell).offset);
  });
}
int gtoint_basis_shell_size(const gtoint_basis* basis, int ishell, int* size) {
  return guard([&] {
    require(size != nullptr, "size is NULL");
    *size = shell_checked(basis, ishell).nfunc;
  });
}
int gtoint_basis_shell_l(const gtoint_basis* basis, int ishell, int* l) {
  return guard([&] {
    require(l != nullptr, "l is NULL");
    *l = shell_checked(basis, ishell).l;
  });
}

// ---- drivers ------------------------------------------------------------------------------------
int gtoint_overlap(const gtoint_basis* basis, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_capacity(out, nout, mul(nb(b), nb(b)));
    gtoint::overlap(b, out, opts(nthreads));
  });
}
int gtoint_overlap_mixed(const gtoint_basis* bra, const gtoint_basis* ket, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& a = B(bra, "bra");
    const gtoint::Basis& b = B(ket, "ket");
    check_capacity(out, nout, mul(nb(a), nb(b)));
    gtoint::overlap(a, b, out, opts(nthreads));
  });
}
int gtoint_kinetic(const gtoint_basis* basis, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_capacity(out, nout, mul(nb(b), nb(b)));
    gtoint::kinetic(b, out, opts(nthreads));
  });
}
int gtoint_nuclear(const gtoint_basis* basis, int ncharge, const double* charge, const double* xyz, double* out,
                   int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    check_capacity(out, nout, mul(nb(b), nb(b)));
    gtoint::nuclear(b, q, out, opts(nthreads));
  });
}
int gtoint_multipole(const gtoint_basis* basis, const double* origin, int order, double* out, int64_t nout,
                     int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    require(origin != nullptr, "origin is NULL");
    require(order >= 0 && order <= 4, "multipole order must be in [0, 4]");
    const std::size_t nc = static_cast<std::size_t>((order + 1) * (order + 2) / 2);
    check_capacity(out, nout, mul(nc, mul(nb(b), nb(b))));
    gtoint::multipole(b, {origin[0], origin[1], origin[2]}, order, out, opts(nthreads));
  });
}
int gtoint_coulomb_2c(const gtoint_basis* aux, double omega, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& b = B(aux);
    check_capacity(out, nout, mul(nb(b), nb(b)));
    gtoint::coulomb_2c(b, out, opts(nthreads, omega));
  });
}
int gtoint_coulomb_2c_mixed(const gtoint_basis* bra, const gtoint_basis* ket, double omega, double* out,
                            int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& a = B(bra, "bra");
    const gtoint::Basis& b = B(ket, "ket");
    check_capacity(out, nout, mul(nb(a), nb(b)));
    gtoint::coulomb_2c(a, b, out, opts(nthreads, omega));
  });
}
int gtoint_coulomb_3c(const gtoint_basis* orb, const gtoint_basis* aux, double omega, double* out, int64_t nout,
                      int nthreads) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    check_capacity(out, nout, mul(mul(nb(o), nb(o)), nb(x)));
    gtoint::coulomb_3c(o, x, out, opts(nthreads, omega));
  });
}
int gtoint_overlap_3c(const gtoint_basis* orb, const gtoint_basis* aux, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    check_capacity(out, nout, mul(mul(nb(o), nb(o)), nb(x)));
    gtoint::overlap_3c(o, x, out, opts(nthreads));
  });
}
int gtoint_coulomb_4c(const gtoint_basis* orb, double omega, double* out, int64_t nout, int nthreads) {
  return guard([&] {
    const gtoint::Basis& o = B(orb);
    const std::size_t n2 = mul(nb(o), nb(o));
    check_capacity(out, nout, mul(n2, n2));
    gtoint::coulomb_4c(o, out, opts(nthreads, omega));
  });
}

// ---- screening options, packed / pair-list three-centre ------------------------------------------
int gtoint_exec_options_init(gtoint_exec_options* opt) {
  return guard([&] {
    require(opt != nullptr, "opt is NULL");
    const gtoint::ExecOptions d;
    opt->nthreads = d.nthreads;
    opt->omega = d.omega;
    opt->screening = GTOINT_SCREEN_RIGOROUS;
    opt->threshold = d.screening.threshold;
  });
}
int gtoint_coulomb_2c_ex(const gtoint_basis* aux, const gtoint_exec_options* opt, double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& b = B(aux);
    const gtoint::ExecOptions o = opts_ex(opt);
    check_capacity(out, nout, mul(nb(b), nb(b)));
    gtoint::coulomb_2c(b, out, o);
  });
}
int gtoint_coulomb_3c_ex(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt, double* out,
                         int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = opts_ex(opt);
    check_capacity(out, nout, mul(mul(nb(o), nb(o)), nb(x)));
    gtoint::coulomb_3c(o, x, out, op);
  });
}
int gtoint_overlap_3c_ex(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt, double* out,
                         int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = opts_ex(opt);
    check_capacity(out, nout, mul(mul(nb(o), nb(o)), nb(x)));
    gtoint::overlap_3c(o, x, out, op);
  });
}
int gtoint_coulomb_4c_ex(const gtoint_basis* orb, const gtoint_exec_options* opt, double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb);
    const gtoint::ExecOptions op = opts_ex(opt);
    const std::size_t n2 = mul(nb(o), nb(o));
    check_capacity(out, nout, mul(n2, n2));
    gtoint::coulomb_4c(o, out, op);
  });
}
int gtoint_coulomb_3c_packed(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                             double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = opts_ex(opt);
    check_capacity(out, nout, mul(mul(nb(o), nb(o) + 1) / 2, nb(x)));
    gtoint::coulomb_3c_packed(o, x, out, op);
  });
}
int gtoint_overlap_3c_packed(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                             double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = opts_ex(opt);
    check_capacity(out, nout, mul(mul(nb(o), nb(o) + 1) / 2, nb(x)));
    gtoint::overlap_3c_packed(o, x, out, op);
  });
}
static int significant_pairs_c(bool coulomb, const gtoint_basis* orb, const gtoint_basis* aux,
                               const gtoint_exec_options* opt, int* pairs, int64_t capacity, int64_t* npair) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    require(npair != nullptr, "npair is NULL");
    const gtoint::ExecOptions op = opts_ex(opt);
    const std::vector<gtoint::ShellPair> v =
        coulomb ? gtoint::coulomb_3c_significant_pairs(o, x, op) : gtoint::overlap_3c_significant_pairs(o, x, op);
    *npair = static_cast<int64_t>(v.size());
    if (!pairs) return;
    if (capacity < 0 || static_cast<std::uint64_t>(capacity) < v.size())
      fail(GTOINT_ERR_BUFFER_TOO_SMALL, "pair buffer too small: " + std::to_string(v.size()) + " pairs required");
    for (std::size_t p = 0; p < v.size(); ++p) {
      pairs[2 * p] = static_cast<int>(v[p].i);
      pairs[2 * p + 1] = static_cast<int>(v[p].j);
    }
  });
}
int gtoint_coulomb_3c_significant_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                        int* pairs, int64_t capacity, int64_t* npair) {
  return significant_pairs_c(true, orb, aux, opt, pairs, capacity, npair);
}
int gtoint_overlap_3c_significant_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                                        int* pairs, int64_t capacity, int64_t* npair) {
  return significant_pairs_c(false, orb, aux, opt, pairs, capacity, npair);
}
int gtoint_pair_blocks_size(const gtoint_basis* orb, const gtoint_basis* aux, const int* pairs, int64_t npair,
                            int64_t* ndoubles) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    require(ndoubles != nullptr, "ndoubles is NULL");
    const std::vector<gtoint::ShellPair> v = pairs_of(o, pairs, npair);
    *ndoubles = static_cast<int64_t>(gtoint::pair_blocks_size(o, x, v));
  });
}
static int pairs_c(bool coulomb, const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                   const int* pairs, int64_t npair, double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const gtoint::ExecOptions op = opts_ex(opt);
    const std::vector<gtoint::ShellPair> v = pairs_of(o, pairs, npair);
    check_capacity(out, nout, gtoint::pair_blocks_size(o, x, v));
    if (coulomb)
      gtoint::coulomb_3c_pairs(o, x, v, out, op);
    else
      gtoint::overlap_3c_pairs(o, x, v, out, op);
  });
}
int gtoint_coulomb_3c_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                            const int* pairs, int64_t npair, double* out, int64_t nout) {
  return pairs_c(true, orb, aux, opt, pairs, npair, out, nout);
}
int gtoint_overlap_3c_pairs(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                            const int* pairs, int64_t npair, double* out, int64_t nout) {
  return pairs_c(false, orb, aux, opt, pairs, npair, out, nout);
}

// ---- engine -------------------------------------------------------------------------------------
int gtoint_engine_create(gtoint_engine** out, int spherical) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    *out = new gtoint_engine{gtoint::Engine(angular_of(spherical))};
  });
}
int gtoint_engine_destroy(gtoint_engine* engine) {
  delete engine;
  return GTOINT_OK;
}

int gtoint_engine_overlap(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                          double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    const std::size_t need = mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.overlap(a, b); });
  });
}
int gtoint_engine_kinetic(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                          double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    const std::size_t need = mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.kinetic(a, b); });
  });
}
int gtoint_engine_nuclear(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                          int ncharge, const double* charge, const double* xyz, double* out, int64_t nout,
                          int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    const std::vector<gtoint::PointCharge> q = charges_of(ncharge, charge, xyz);
    const std::size_t need = mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.nuclear(a, b, q); });
  });
}
int gtoint_engine_multipole(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                            const double* origin, int order, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    require(origin != nullptr, "origin is NULL");
    require(order >= 0 && order <= 4, "multipole order must be in [0, 4]");
    const std::size_t nc = static_cast<std::size_t>((order + 1) * (order + 2) / 2);
    const std::size_t need =
        mul(nc, mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b))));
    const std::array<double, 3> o{origin[0], origin[1], origin[2]};
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.multipole(a, b, o, order); });
  });
}
int gtoint_engine_coulomb_2c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                             double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    const std::size_t need = mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.coulomb(a, b, omega); });
  });
}
int gtoint_engine_coulomb_3c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                             const gtoint_basis* bc, int ic, double omega, double* out, int64_t nout,
                             int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic);
    const std::size_t need =
        mul(mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b))),
            static_cast<std::size_t>(e->engine.dim(c)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.coulomb(a, b, c, omega); });
  });
}
int gtoint_engine_overlap_3c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                             const gtoint_basis* bc, int ic, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic);
    const std::size_t need =
        mul(mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b))),
            static_cast<std::size_t>(e->engine.dim(c)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.overlap(a, b, c); });
  });
}
int gtoint_engine_coulomb_4c(gtoint_engine* e, const gtoint_basis* ba, int ia, const gtoint_basis* bb, int ib,
                             const gtoint_basis* bc, int ic, const gtoint_basis* bd, int id, double omega,
                             double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const gtoint::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic),
                            d = shell_of(e, bd, id);
    const std::size_t need =
        mul(mul(mul(static_cast<std::size_t>(e->engine.dim(a)), static_cast<std::size_t>(e->engine.dim(b))),
                static_cast<std::size_t>(e->engine.dim(c))),
            static_cast<std::size_t>(e->engine.dim(d)));
    engine_block(e, need, out, nout, nwritten, [&] { return e->engine.coulomb(a, b, c, d, omega); });
  });
}

}  // extern "C"
