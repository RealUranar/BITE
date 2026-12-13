// Shared internals of the C API translation units (capi.cpp, capi_deriv.cpp, capi_contracted.cpp, capi_ecp.cpp,
// capi_grid.cpp, capi_stored_jk.cpp):
// handle definitions, the single thread-local error message returned by bite_last_error(), the status-code
// guard and the argument-checking helpers. Internal header, not installed.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"

struct bite_basis {
  bite::Basis basis;
};
struct bite_engine {
  bite::Engine engine;
};
struct bite_deriv_engine {
  bite::DerivEngine engine;
};
struct bite_fitter {
  bite::DensityFitter fitter;
};
struct bite_ecp_centers {
  std::vector<bite::EcpCenter> centers;
};

namespace bite::capi {

/// The one error message of the C API (per thread); bite_last_error() returns it.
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
  if (!ok) fail(BITE_ERR_INVALID_ARGUMENT, msg);
}

/// Runs f; maps every exception to a status code and the message of bite_last_error(). Sizes that cannot be
/// represented (std::length_error, e.g. a vector beyond max_size() or a dimension beyond the 32-bit BLAS range, and
/// std::bad_array_new_length) are argument errors; any other std::bad_alloc is BITE_ERR_OUT_OF_MEMORY.
template <class F>
int guard(F&& f) noexcept {
  try {
    f();
    return BITE_OK;
  } catch (const Error& e) {
    last_error() = e.msg;
    return e.code;
  } catch (const std::bad_array_new_length&) {  // derived from bad_alloc: a size that cannot exist, not low memory
    last_error() = "size too large: array length not representable";
    return BITE_ERR_INVALID_ARGUMENT;
  } catch (const std::length_error& e) {  // a count or size beyond the representable / BLAS range
    last_error() = std::string("size too large: ") + e.what();
    return BITE_ERR_INVALID_ARGUMENT;
  } catch (const std::bad_alloc&) {
    last_error() = "out of memory";
    return BITE_ERR_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& e) {
    last_error() = e.what();
    return BITE_ERR_INVALID_ARGUMENT;
  } catch (const std::out_of_range& e) {
    last_error() = e.what();
    return BITE_ERR_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    last_error() = e.what();
    return BITE_ERR_INTERNAL;
  } catch (...) {
    last_error() = "unknown error";
    return BITE_ERR_INTERNAL;
  }
}

inline const bite::Basis& B(const bite_basis* b, const char* what = "basis") {
  if (!b) fail(BITE_ERR_INVALID_ARGUMENT, std::string(what) + " handle is NULL");
  return b->basis;
}

inline const std::vector<bite::EcpCenter>& ecp_centers_of(const bite_ecp_centers* c) {
  require(c != nullptr, "ECP centres handle is NULL");
  return c->centers;
}

inline std::size_t mul(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) fail(BITE_ERR_INVALID_ARGUMENT, "tensor too large");
  return a * b;
}
inline std::size_t mul(std::size_t a, std::size_t b, std::size_t c) { return mul(mul(a, b), c); }

/// A count / dimension argument: negative values are rejected.
inline std::size_t count(int64_t n, const char* what) {
  if (n < 0) fail(BITE_ERR_INVALID_ARGUMENT, std::string(what) + " must be >= 0");
  return static_cast<std::size_t>(n);
}

inline std::vector<bite::ShellPair> pairs_of(const bite::Basis& orb, const int64_t* pairs, int64_t npair) {
  const std::size_t np = count(npair, "npair");
  if (mul(np, 2) != 0) require(pairs != nullptr, "pairs is NULL");
  std::vector<bite::ShellPair> v;
  v.reserve(np);
  for (std::size_t p = 0; p < np; ++p) {
    const int64_t i = pairs[2 * p], j = pairs[2 * p + 1];
    require(i >= 0 && j >= 0 && j <= i && static_cast<std::uint64_t>(i) < orb.nshell(),
            "pair list entry needs 0 <= j <= i < nshell");
    require(i <= std::numeric_limits<std::uint32_t>::max(), "shell index exceeds the supported range");
    v.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
  }
  return v;
}

inline std::size_t nbf_of(const bite::Basis& b) { return b.nbf(); }

/// Output buffer of `nout` doubles that must hold `needed`. Capacity is checked first (so that
/// out = NULL, nout = 0 is a size query that reports BITE_ERR_BUFFER_TOO_SMALL), then the pointer.
inline void check_out(const double* out, int64_t nout, std::size_t needed, const char* what = "output buffer") {
  if (nout < 0 || static_cast<std::uint64_t>(nout) < needed)
    fail(BITE_ERR_BUFFER_TOO_SMALL, std::string(what) + " too small: " + std::to_string(needed) +
                                          " doubles required, capacity is " + std::to_string(nout));
  if (needed != 0 && !out) fail(BITE_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
}

/// Input array of `n` doubles whose required length is exactly `needed`.
inline void check_in(const double* p, int64_t n, std::size_t needed, const char* what) {
  if (n < 0 || static_cast<std::uint64_t>(n) != needed)
    fail(BITE_ERR_INVALID_ARGUMENT, std::string(what) + " has the wrong length: " + std::to_string(needed) +
                                          " doubles required, length is " + std::to_string(n));
  if (needed != 0 && !p) fail(BITE_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
}

/// Optional result array (`results` may be NULL): capacity in entries.
inline void check_results(const void* results, int64_t nresults, std::size_t needed) {
  if (!results) return;
  if (nresults < 0 || static_cast<std::uint64_t>(nresults) < needed)
    fail(BITE_ERR_BUFFER_TOO_SMALL, "results array too small: " + std::to_string(needed) +
                                          " entries required, capacity is " + std::to_string(nresults));
}

inline bite::ExecOptions exec_of(const bite_exec_options* o) {
  bite::ExecOptions r;
  if (!o) return r;
  r.nthreads = o->nthreads;
  r.omega = o->omega;
  switch (o->screening) {
    case BITE_SCREEN_OFF: r.screening = bite::Screening::off(); break;
    case BITE_SCREEN_RIGOROUS: r.screening.mode = bite::Screening::Mode::Rigorous; break;
    case BITE_SCREEN_ESTIMATE: r.screening.mode = bite::Screening::Mode::Estimate; break;
    default: fail(BITE_ERR_INVALID_ARGUMENT, "invalid screening mode");
  }
  if (o->screening != BITE_SCREEN_OFF) {
    if (!std::isfinite(o->threshold)) fail(BITE_ERR_INVALID_ARGUMENT, "screening threshold must be finite");
    r.screening.threshold = o->threshold;
  }
  if (o->buffer_bytes < 0) fail(BITE_ERR_INVALID_ARGUMENT, "buffer_bytes must be >= 0");
  r.buffer_bytes = static_cast<std::size_t>(o->buffer_bytes);
  return r;
}

inline std::vector<bite::PointCharge> charges_of(int64_t n, const double* q, const double* xyz) {
  const std::size_t nq = count(n, "ncharge");
  if (nq > 0) require(q && xyz, "charge / xyz array is NULL");
  std::vector<bite::PointCharge> v;
  v.reserve(nq);
  for (std::size_t i = 0; i < nq; ++i) v.push_back({q[i], {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}});
  return v;
}

inline std::size_t multipole_ncomp(int order) {
  require(order >= 0 && order <= 4, "multipole order must be in [0, 4]");
  return static_cast<std::size_t>((order + 1) * (order + 2) / 2);
}

}  // namespace bite::capi
