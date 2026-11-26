// C ABI over the C++ Engine / drivers: info, basis, whole-tensor drivers, shell-block engine.
// No exception escapes; errors set the thread-local message of bite_last_error() (capi_common.hpp).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "capi/capi_common.hpp"

using namespace bite::capi;

namespace {

bite::Angular angular_of(int spherical) {
  return spherical ? bite::Angular::Spherical : bite::Angular::Cartesian;
}

bite::Normalization norm_of(int n) {
  switch (n) {
    case BITE_NORM_UNIT: return bite::Normalization::Unit;
    case BITE_NORM_PRIMITIVE: return bite::Normalization::Primitive;
    case BITE_NORM_RAW: return bite::Normalization::Raw;
    default: fail(BITE_ERR_INVALID_ARGUMENT, "invalid normalization enum value");
  }
}

std::vector<bite::ShellPair> pairs_of(const bite::Basis& orb, const int64_t* pairs, int64_t npair) {
  const std::size_t np = count(npair, "npair");
  if (np > 0) require(pairs != nullptr, "pairs is NULL");
  std::vector<bite::ShellPair> v;
  v.reserve(np);
  for (std::size_t p = 0; p < np; ++p) {
    const int64_t i = pairs[2 * p], j = pairs[2 * p + 1];
    require(i >= 0 && j >= 0 && j <= i && static_cast<std::uint64_t>(i) < orb.nshell(),
            "pair list entry needs 0 <= j <= i < nshell");
    v.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
  }
  return v;
}

// ---- engine helpers ---------------------------------------------------------------------------------

bite::ShellView shell_at(const bite::Basis& b, int64_t i) {
  require(i >= 0 && static_cast<std::uint64_t>(i) < b.nshell(), "shell index out of range");
  return b.shell(static_cast<std::size_t>(i));
}

bite::ShellView shell_of(const bite_engine* e, const bite_basis* b, int64_t i) {
  require(e != nullptr, "engine handle is NULL");
  const bite::Basis& bs = B(b);
  const bite::ShellView s = shell_at(bs, i);
  require(bs.angular() == e->engine.angular(), "basis angular type (cartesian/spherical) differs from the engine's");
  return s;
}

std::size_t dim_of(const bite_engine* e, const bite::ShellView& s) {
  return static_cast<std::size_t>(e->engine.dim(s));
}

// Common tail of every engine call: capacity check BEFORE computing, then copy.
template <class Compute>
void engine_block(std::size_t needed, double* out, int64_t nout, int64_t* nwritten, Compute&& compute) {
  if (nwritten) *nwritten = static_cast<int64_t>(needed);
  check_out(out, nout, needed);
  const std::span<const double> r = compute();
  if (r.size() != needed) fail(BITE_ERR_INTERNAL, "engine block size mismatch");
  if (needed != 0) std::memcpy(out, r.data(), needed * sizeof(double));
}

}  // namespace

extern "C" {

// ---- info ---------------------------------------------------------------------------------------
int bite_version(int* major, int* minor, int* patch) {
  return guard([&] {
    const bite::Version v = bite::version();
    if (major) *major = v.major;
    if (minor) *minor = v.minor;
    if (patch) *patch = v.patch;
  });
}
const char* bite_version_string(void) { return bite::version_string(); }
const char* bite_build_info(void) { return bite::build_info(); }
const char* bite_last_error(void) { return last_error().c_str(); }
int bite_release_memory(void) {
  return guard([&] { bite::release_memory(); });
}

int bite_exec_options_init(bite_exec_options* opts) {
  return guard([&] {
    require(opts != nullptr, "opts is NULL");
    const bite::ExecOptions d;
    opts->nthreads = d.nthreads;
    opts->omega = d.omega;
    opts->screening = BITE_SCREEN_RIGOROUS;
    opts->threshold = d.screening.threshold;
    opts->buffer_bytes = static_cast<int64_t>(d.buffer_bytes);
  });
}

// ---- basis --------------------------------------------------------------------------------------
int bite_basis_create(bite_basis** out, int64_t nshell, const int* l, const double* centers, const int* nprim,
                        const int* ncontr, const double* exponents, int64_t nexponents, const double* coefficients,
                        int64_t ncoefficients, int spherical, int normalization) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    const std::size_t ns = count(nshell, "nshell");
    if (ns > 0) require(l && centers && nprim && ncontr, "NULL input array");
    const bite::Normalization norm = norm_of(normalization);
    // validate the per-shell counts first: the array lengths follow from them
    std::size_t nexp = 0, ncoef = 0;
    for (std::size_t s = 0; s < ns; ++s) {
      const std::string where = "shell " + std::to_string(s) + ": ";
      if (l[s] < 0 || l[s] > bite::max_angular_momentum)
        fail(BITE_ERR_INVALID_ARGUMENT, where + "l = " + std::to_string(l[s]) + " outside [0, " +
                                              std::to_string(bite::max_angular_momentum) + "]");
      if (nprim[s] < 1 || ncontr[s] < 1) fail(BITE_ERR_INVALID_ARGUMENT, where + "nprim and ncontr must be >= 1");
      nexp += static_cast<std::size_t>(nprim[s]);
      ncoef += static_cast<std::size_t>(nprim[s]) * static_cast<std::size_t>(ncontr[s]);
    }
    check_in(exponents, nexponents, nexp, "exponents");
    check_in(coefficients, ncoefficients, ncoef, "coefficients");
    std::vector<bite::Shell> shells(ns);
    std::size_t eo = 0, co = 0;
    for (std::size_t s = 0; s < ns; ++s) {
      bite::Shell& sh = shells[s];
      const std::size_t np = static_cast<std::size_t>(nprim[s]), nc = static_cast<std::size_t>(ncontr[s]);
      sh.l = l[s];
      sh.center = {centers[3 * s], centers[3 * s + 1], centers[3 * s + 2]};
      sh.ncontr = ncontr[s];
      sh.exponents.assign(exponents + eo, exponents + eo + np);
      sh.coefficients.assign(coefficients + co, coefficients + co + np * nc);
      eo += np;
      co += np * nc;
    }
    *out = new bite_basis{bite::Basis(std::move(shells), angular_of(spherical), norm)};
  });
}

int bite_basis_from_gaussian94(bite_basis** out, const char* path, int64_t natom, const int* Z, const double* xyz,
                                 int spherical, int normalization) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    const std::size_t na = count(natom, "natom");
    if (na > 0) require(Z && xyz, "Z / xyz array is NULL");
    const bite::Normalization norm = norm_of(normalization);
    std::vector<bite::Atom> atoms;
    for (std::size_t a = 0; a < na; ++a) atoms.push_back({Z[a], {xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]}});
    // translate I/O and lookup errors outside the handlers: throwing a new exception from inside a
    // catch block is legal but crashes the clang-cl + AddressSanitizer runtime on Windows
    bool io_failed = false;
    std::string io_message;
    try {
      const bite::BasisSet set = bite::load_gaussian94(path);
      *out = new bite_basis{bite::make_basis(atoms, set, angular_of(spherical), norm)};
    } catch (const std::runtime_error& e) {
      io_failed = true;
      io_message = e.what();
    } catch (const std::out_of_range& e) {
      io_failed = true;
      io_message = e.what();
    }
    if (io_failed) fail(BITE_ERR_IO, std::move(io_message));
  });
}

int bite_basis_destroy(bite_basis* basis) {
  delete basis;
  return BITE_OK;
}

int bite_basis_nbf(const bite_basis* basis, int64_t* nbf) {
  return guard([&] {
    require(nbf != nullptr, "nbf is NULL");
    *nbf = static_cast<int64_t>(B(basis).nbf());
  });
}
int bite_basis_nshell(const bite_basis* basis, int64_t* nshell) {
  return guard([&] {
    require(nshell != nullptr, "nshell is NULL");
    *nshell = static_cast<int64_t>(B(basis).nshell());
  });
}
int bite_basis_is_spherical(const bite_basis* basis, int* spherical) {
  return guard([&] {
    require(spherical != nullptr, "spherical is NULL");
    *spherical = B(basis).angular() == bite::Angular::Spherical ? 1 : 0;
  });
}
int bite_basis_shell_offset(const bite_basis* basis, int64_t ishell, int64_t* offset) {
  return guard([&] {
    require(offset != nullptr, "offset is NULL");
    *offset = static_cast<int64_t>(shell_at(B(basis), ishell).offset);
  });
}
int bite_basis_shell_size(const bite_basis* basis, int64_t ishell, int64_t* size) {
  return guard([&] {
    require(size != nullptr, "size is NULL");
    *size = shell_at(B(basis), ishell).nfunc;
  });
}
int bite_basis_shell_l(const bite_basis* basis, int64_t ishell, int* l) {
  return guard([&] {
    require(l != nullptr, "l is NULL");
    *l = shell_at(B(basis), ishell).l;
  });
}
int bite_multipole_ncomp(int order, int64_t* ncomp) {
  return guard([&] {
    require(ncomp != nullptr, "ncomp is NULL");
    *ncomp = static_cast<int64_t>(multipole_ncomp(order));
  });
}

// ---- whole-tensor drivers -----------------------------------------------------------------------
int bite_overlap(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(b), nbf_of(b)));
    bite::overlap(b, out, o);
  });
}
int bite_overlap_mixed(const bite_basis* bra, const bite_basis* ket, double* out, int64_t nout,
                         const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& a = B(bra, "bra");
    const bite::Basis& b = B(ket, "ket");
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(a), nbf_of(b)));
    bite::overlap(a, b, out, o);
  });
}
int bite_kinetic(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(b), nbf_of(b)));
    bite::kinetic(b, out, o);
  });
}
int bite_nuclear(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz, double* out,
                   int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(b), nbf_of(b)));
    bite::nuclear(b, q, out, o);
  });
}
int bite_multipole(const bite_basis* basis, const double* origin, int order, double* out, int64_t nout,
                     const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nc, nbf_of(b), nbf_of(b)));
    bite::multipole(b, {origin[0], origin[1], origin[2]}, order, out, o);
  });
}
int bite_coulomb_2c(const bite_basis* aux, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(aux);
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(b), nbf_of(b)));
    bite::coulomb_2c(b, out, o);
  });
}
int bite_coulomb_2c_mixed(const bite_basis* bra, const bite_basis* ket, double* out, int64_t nout,
                            const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& a = B(bra, "bra");
    const bite::Basis& b = B(ket, "ket");
    const bite::ExecOptions o = exec_of(opts);
    check_out(out, nout, mul(nbf_of(a), nbf_of(b)));
    bite::coulomb_2c(a, b, out, o);
  });
}
int bite_coulomb_3c(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                      const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(nbf_of(o), nbf_of(o), nbf_of(x)));
    bite::coulomb_3c(o, x, out, op);
  });
}
int bite_overlap_3c(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                      const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(nbf_of(o), nbf_of(o), nbf_of(x)));
    bite::overlap_3c(o, x, out, op);
  });
}
int bite_coulomb_4c(const bite_basis* orb, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb);
    const bite::ExecOptions op = exec_of(opts);
    const std::size_t n2 = mul(nbf_of(o), nbf_of(o));
    check_out(out, nout, mul(n2, n2));
    bite::coulomb_4c(o, out, op);
  });
}

// ---- packed / pair-list three-centre ------------------------------------------------------------
int bite_coulomb_3c_packed(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                             const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(mul(nbf_of(o), nbf_of(o) + 1) / 2, nbf_of(x)));
    bite::coulomb_3c_packed(o, x, out, op);
  });
}
int bite_overlap_3c_packed(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                             const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(mul(nbf_of(o), nbf_of(o) + 1) / 2, nbf_of(x)));
    bite::overlap_3c_packed(o, x, out, op);
  });
}
static int significant_pairs_c(bool coulomb, const bite_basis* orb, const bite_basis* aux, int64_t* pairs,
                               int64_t capacity, int64_t* npair, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    require(npair != nullptr, "npair is NULL");
    const bite::ExecOptions op = exec_of(opts);
    const std::vector<bite::ShellPair> v =
        coulomb ? bite::coulomb_3c_significant_pairs(o, x, op) : bite::overlap_3c_significant_pairs(o, x, op);
    *npair = static_cast<int64_t>(v.size());
    if (!pairs) return;
    if (capacity < 0 || static_cast<std::uint64_t>(capacity) < v.size())
      fail(BITE_ERR_BUFFER_TOO_SMALL, "pair buffer too small: " + std::to_string(v.size()) +
                                            " pairs required, capacity is " + std::to_string(capacity));
    for (std::size_t p = 0; p < v.size(); ++p) {
      pairs[2 * p] = static_cast<int64_t>(v[p].i);
      pairs[2 * p + 1] = static_cast<int64_t>(v[p].j);
    }
  });
}
int bite_coulomb_3c_significant_pairs(const bite_basis* orb, const bite_basis* aux, int64_t* pairs,
                                        int64_t capacity, int64_t* npair, const bite_exec_options* opts) {
  return significant_pairs_c(true, orb, aux, pairs, capacity, npair, opts);
}
int bite_overlap_3c_significant_pairs(const bite_basis* orb, const bite_basis* aux, int64_t* pairs,
                                        int64_t capacity, int64_t* npair, const bite_exec_options* opts) {
  return significant_pairs_c(false, orb, aux, pairs, capacity, npair, opts);
}
int bite_pair_blocks_size(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs, int64_t npair,
                            int64_t* ndoubles) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    require(ndoubles != nullptr, "ndoubles is NULL");
    const std::vector<bite::ShellPair> v = pairs_of(o, pairs, npair);
    *ndoubles = static_cast<int64_t>(bite::pair_blocks_size(o, x, v));
  });
}
static int pairs_c(bool coulomb, const bite_basis* orb, const bite_basis* aux, const int64_t* pairs,
                   int64_t npair, double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const bite::ExecOptions op = exec_of(opts);
    const std::vector<bite::ShellPair> v = pairs_of(o, pairs, npair);
    check_out(out, nout, bite::pair_blocks_size(o, x, v));
    if (coulomb)
      bite::coulomb_3c_pairs(o, x, v, out, op);
    else
      bite::overlap_3c_pairs(o, x, v, out, op);
  });
}
int bite_coulomb_3c_pairs(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs, int64_t npair,
                            double* out, int64_t nout, const bite_exec_options* opts) {
  return pairs_c(true, orb, aux, pairs, npair, out, nout, opts);
}
int bite_overlap_3c_pairs(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs, int64_t npair,
                            double* out, int64_t nout, const bite_exec_options* opts) {
  return pairs_c(false, orb, aux, pairs, npair, out, nout, opts);
}

// ---- engine -------------------------------------------------------------------------------------
int bite_engine_create(bite_engine** out, int spherical) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    *out = new bite_engine{bite::Engine(angular_of(spherical))};
  });
}
int bite_engine_destroy(bite_engine* engine) {
  delete engine;
  return BITE_OK;
}

int bite_engine_overlap(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                          double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    engine_block(mul(dim_of(e, a), dim_of(e, b)), out, nout, nwritten, [&] { return e->engine.overlap(a, b); });
  });
}
int bite_engine_kinetic(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                          double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    engine_block(mul(dim_of(e, a), dim_of(e, b)), out, nout, nwritten, [&] { return e->engine.kinetic(a, b); });
  });
}
int bite_engine_nuclear(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                          int64_t ncharge, const double* charge, const double* xyz, double* out, int64_t nout,
                          int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    const std::vector<bite::PointCharge> q = charges_of(ncharge, charge, xyz);
    engine_block(mul(dim_of(e, a), dim_of(e, b)), out, nout, nwritten, [&] { return e->engine.nuclear(a, b, q); });
  });
}
int bite_engine_multipole(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                            const double* origin, int order, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    require(origin != nullptr, "origin is NULL");
    const std::size_t nc = multipole_ncomp(order);
    const std::array<double, 3> o{origin[0], origin[1], origin[2]};
    engine_block(mul(nc, dim_of(e, a), dim_of(e, b)), out, nout, nwritten,
                 [&] { return e->engine.multipole(a, b, o, order); });
  });
}
int bite_engine_coulomb_2c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                             double omega, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib);
    engine_block(mul(dim_of(e, a), dim_of(e, b)), out, nout, nwritten,
                 [&] { return e->engine.coulomb(a, b, omega); });
  });
}
int bite_engine_coulomb_3c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                             const bite_basis* bc, int64_t ic, double omega, double* out, int64_t nout,
                             int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic);
    engine_block(mul(dim_of(e, a), dim_of(e, b), dim_of(e, c)), out, nout, nwritten,
                 [&] { return e->engine.coulomb(a, b, c, omega); });
  });
}
int bite_engine_overlap_3c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                             const bite_basis* bc, int64_t ic, double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic);
    engine_block(mul(dim_of(e, a), dim_of(e, b), dim_of(e, c)), out, nout, nwritten,
                 [&] { return e->engine.overlap(a, b, c); });
  });
}
int bite_engine_coulomb_4c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb, int64_t ib,
                             const bite_basis* bc, int64_t ic, const bite_basis* bd, int64_t id, double omega,
                             double* out, int64_t nout, int64_t* nwritten) {
  return guard([&] {
    const bite::ShellView a = shell_of(e, ba, ia), b = shell_of(e, bb, ib), c = shell_of(e, bc, ic),
                            d = shell_of(e, bd, id);
    engine_block(mul(mul(dim_of(e, a), dim_of(e, b), dim_of(e, c)), dim_of(e, d)), out, nout, nwritten,
                 [&] { return e->engine.coulomb(a, b, c, d, omega); });
  });
}

}  // extern "C"
