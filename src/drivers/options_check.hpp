// Validation of the ExecOptions fields a driver consumes (internal header).
//
// Every public entry point that uses ExecOptions::omega or ExecOptions::screening calls one of these once, before
// any work (cost: a compare and a branch per call). The rules are documented at ExecOptions and Screening
// (bite/drivers.hpp):
//   omega      finite and |omega| <= bite::max_abs_omega, else std::invalid_argument (NaN, +-inf and overflowing
//              values used to give all-zero Coulomb integrals without an error)
//   threshold  NaN rejected when screening is enabled; <= 0 and +inf keep their documented meaning "screening off"
//   far_field  < 1 and not NaN where the far field can be used (1 or more is no accuracy); <= 0 means "off"
//   nthreads   <= bite::max_nthreads, else std::invalid_argument (libomp aborts the process when it cannot create
//              the threads); also checked in drv::resolve_threads, which every threaded loop passes
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "bite/drivers.hpp"

namespace bite::drv {

/// True if no element of p[0, n) is NaN or infinite (used to switch value screening off, see
/// ctr::screen_threshold_finite).
inline bool all_finite(const double* p, std::size_t n) {
  bool ok = true;
  for (std::size_t i = 0; i < n; ++i) ok &= std::fabs(p[i]) <= std::numeric_limits<double>::max();
  return ok;
}

[[noreturn]] inline void throw_bad_omega(const char* where, double omega) {
  char v[32];
  std::snprintf(v, sizeof v, "%.17g", omega);
  char lim[32];
  std::snprintf(lim, sizeof lim, "%g", max_abs_omega);
  throw std::invalid_argument(std::string(where) + ": omega = " + v + " is invalid; it must be finite with |omega| <= " +
                              lim + " (0: 1/r, > 0: erf(omega r)/r, < 0: erfc(|omega| r)/r)");
}

[[noreturn]] inline void throw_bad_threshold(const char* where) {
  throw std::invalid_argument(std::string(where) +
                              ": screening threshold is NaN; pass a finite cutoff, or Screening::off() / a threshold "
                              "<= 0 to disable screening");
}

[[noreturn]] inline void throw_bad_nthreads(const char* where, int nthreads) {
  throw std::invalid_argument(std::string(where) + ": nthreads = " + std::to_string(nthreads) +
                              " is invalid; it must be <= bite::max_nthreads = " + std::to_string(max_nthreads) +
                              " (<= 0: the OpenMP default)");
}

/// ExecOptions::nthreads (or another thread count of the public interface, e.g. DensityFitter metric_threads).
inline void check_nthreads(int nthreads, const char* where) {
  if (nthreads > max_nthreads) [[unlikely]]
    throw_bad_nthreads(where, nthreads);
}

/// omega of a Coulomb-class call (ExecOptions::omega or the per-call omega of the engines).
inline void check_omega(double omega, const char* where) {
  if (!(std::fabs(omega) <= max_abs_omega)) [[unlikely]]
    throw_bad_omega(where, omega);
}

/// Screening of a call that screens (threshold read only when enabled, as screen_threshold does).
inline void check_screening(const Screening& s, const char* where) {
  if (s.enabled && std::isnan(s.threshold)) [[unlikely]]
    throw_bad_threshold(where);
}

/// ExecOptions::far_field of the density-fitted Coulomb drivers.
inline void check_far_field(double far_field, const char* where) {
  if (!(far_field < 1)) [[unlikely]]
    throw std::invalid_argument(std::string(where) + ": far_field = " + std::to_string(far_field) +
                                " is invalid; it is a relative accuracy below 1 (<= 0: off)");
}

/// ExecOptions::full_part and omega_part of contract_point_potential.
inline void check_parts(const ExecOptions& opt, const char* where) {
  if (!(std::fabs(opt.full_part) <= 1e10 && std::fabs(opt.omega_part) <= 1e10)) [[unlikely]]
    throw std::invalid_argument(std::string(where) + ": full_part = " + std::to_string(opt.full_part) + ", omega_part = " +
                                std::to_string(opt.omega_part) + " are invalid; they must be finite, at most 1e10");
}

/// omega, screening and nthreads: a Coulomb-class driver that screens.
inline void check_exec(const ExecOptions& opt, const char* where) {
  check_omega(opt.omega, where);
  check_screening(opt.screening, where);
  check_nthreads(opt.nthreads, where);
}

}  // namespace bite::drv
