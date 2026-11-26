// Shared internals of the C API translation units (capi.cpp, capi_deriv.cpp, capi_contracted.cpp):
// handle definitions, the single thread-local error message returned by gtoint_last_error(), the status-code
// guard and the argument-checking helpers. Internal header, not installed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtoint/density_fitting.hpp"
#include "gtoint/derivatives.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

struct gtoint_basis {
  gtoint::Basis basis;
};
struct gtoint_engine {
  gtoint::Engine engine;
};
struct gtoint_deriv_engine {
  gtoint::DerivEngine engine;
};
struct gtoint_fitter {
  gtoint::DensityFitter fitter;
};

namespace gtoint::capi {

/// The one error message of the C API (per thread); gtoint_last_error() returns it.
inline std::string& last_error() {
  static thread_local std::string msg;
  return msg;
}

struct Error {
  int code;
  std::string msg;
};

[[noreturn]] inline void fail(int code, std::string msg) { throw Error{code, std::move(msg)}; }
inline void require(bool ok, const char* msg) {
  if (!ok) fail(GTOINT_ERR_INVALID_ARGUMENT, msg);
}

/// Runs f; maps every exception to a status code and the message of gtoint_last_error().
template <class F>
int guard(F&& f) noexcept {
  try {
    f();
    return GTOINT_OK;
  } catch (const Error& e) {
    last_error() = e.msg;
    return e.code;
  } catch (const std::bad_alloc&) {
    last_error() = "out of memory";
    return GTOINT_ERR_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& e) {
    last_error() = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::out_of_range& e) {
    last_error() = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    last_error() = e.what();
    return GTOINT_ERR_INTERNAL;
  } catch (...) {
    last_error() = "unknown error";
    return GTOINT_ERR_INTERNAL;
  }
}

inline const gtoint::Basis& B(const gtoint_basis* b, const char* what = "basis") {
  if (!b) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " handle is NULL");
  return b->basis;
}

inline std::size_t mul(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) fail(GTOINT_ERR_INVALID_ARGUMENT, "tensor too large");
  return a * b;
}
inline std::size_t mul(std::size_t a, std::size_t b, std::size_t c) { return mul(mul(a, b), c); }

/// A count / dimension argument: negative values are rejected.
inline std::size_t count(int64_t n, const char* what) {
  if (n < 0) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " must be >= 0");
  return static_cast<std::size_t>(n);
}

inline std::size_t nbf_of(const gtoint::Basis& b) { return b.nbf(); }

/// Output buffer of `nout` doubles that must hold `needed`. Capacity is checked first (so that
/// out = NULL, nout = 0 is a size query that reports GTOINT_ERR_BUFFER_TOO_SMALL), then the pointer.
inline void check_out(const double* out, int64_t nout, std::size_t needed, const char* what = "output buffer") {
  if (nout < 0 || static_cast<std::uint64_t>(nout) < needed)
    fail(GTOINT_ERR_BUFFER_TOO_SMALL, std::string(what) + " too small: " + std::to_string(needed) +
                                          " doubles required, capacity is " + std::to_string(nout));
  if (needed != 0 && !out) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
}

/// Input array of `n` doubles whose required length is exactly `needed`.
inline void check_in(const double* p, int64_t n, std::size_t needed, const char* what) {
  if (n < 0 || static_cast<std::uint64_t>(n) != needed)
    fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " has the wrong length: " + std::to_string(needed) +
                                          " doubles required, length is " + std::to_string(n));
  if (needed != 0 && !p) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
}

/// Optional result array (`results` may be NULL): capacity in entries.
inline void check_results(const void* results, int64_t nresults, std::size_t needed) {
  if (!results) return;
  if (nresults < 0 || static_cast<std::uint64_t>(nresults) < needed)
    fail(GTOINT_ERR_BUFFER_TOO_SMALL, "results array too small: " + std::to_string(needed) +
                                          " entries required, capacity is " + std::to_string(nresults));
}

inline gtoint::ExecOptions exec_of(const gtoint_exec_options* o) {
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
  if (o->buffer_bytes < 0) fail(GTOINT_ERR_INVALID_ARGUMENT, "buffer_bytes must be >= 0");
  r.buffer_bytes = static_cast<std::size_t>(o->buffer_bytes);
  return r;
}

inline std::vector<gtoint::PointCharge> charges_of(int64_t n, const double* q, const double* xyz) {
  const std::size_t nq = count(n, "ncharge");
  if (nq > 0) require(q && xyz, "charge / xyz array is NULL");
  std::vector<gtoint::PointCharge> v;
  v.reserve(nq);
  for (std::size_t i = 0; i < nq; ++i) v.push_back({q[i], {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}});
  return v;
}

inline std::size_t multipole_ncomp(int order) {
  require(order >= 0 && order <= 4, "multipole order must be in [0, 4]");
  return static_cast<std::size_t>((order + 1) * (order + 2) / 2);
}

}  // namespace gtoint::capi
