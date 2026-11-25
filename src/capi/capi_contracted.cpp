// C ABI of the density-contracted drivers (gtoint.h, "contracted drivers" section). No exception escapes;
// errors set a thread-local message returned by gtoint_contracted_last_error() (same scheme as
// capi_deriv.cpp: capi.cpp's message storage is internal to that translation unit).
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtoint/density_fitting.hpp"
#include "gtoint/fock.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

// Same definition as in capi.cpp (the handle wraps a Basis).
struct gtoint_basis {
  gtoint::Basis basis;
};

struct gtoint_fitter {
  gtoint::DensityFitter fitter;
};

namespace {

thread_local std::string g_contracted_error;

struct CtrError {
  int code;
  std::string msg;
};

[[noreturn]] void fail(int code, std::string msg) { throw CtrError{code, std::move(msg)}; }
void require(bool ok, const char* msg) {
  if (!ok) fail(GTOINT_ERR_INVALID_ARGUMENT, msg);
}

template <class F>
int guard(F&& f) noexcept {
  try {
    f();
    return GTOINT_OK;
  } catch (const CtrError& e) {
    g_contracted_error = e.msg;
    return e.code;
  } catch (const std::bad_alloc&) {
    g_contracted_error = "out of memory";
    return GTOINT_ERR_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& e) {
    g_contracted_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::out_of_range& e) {
    g_contracted_error = e.what();
    return GTOINT_ERR_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    g_contracted_error = e.what();
    return GTOINT_ERR_INTERNAL;
  } catch (...) {
    g_contracted_error = "unknown error";
    return GTOINT_ERR_INTERNAL;
  }
}

const gtoint::Basis& B(const gtoint_basis* b, const char* what = "basis") {
  if (!b) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " handle is NULL");
  return b->basis;
}

const gtoint::DensityFitter& F(const gtoint_fitter* f) {
  if (!f) fail(GTOINT_ERR_INVALID_ARGUMENT, "fitter handle is NULL");
  return f->fitter;
}

std::size_t mul(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) fail(GTOINT_ERR_INVALID_ARGUMENT, "array too large");
  return a * b;
}

std::size_t count(int64_t n, const char* what) {
  if (n < 0) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " must be >= 0");
  return static_cast<std::size_t>(n);
}

void check_input(const double* p, int64_t n, std::size_t needed, const char* what) {
  if (needed != 0 && !p) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
  if (n < 0 || static_cast<std::uint64_t>(n) < needed)
    fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " too short: " + std::to_string(needed) +
                                          " doubles required, length is " + std::to_string(n));
}

void check_capacity(const double* out, int64_t nout, std::size_t needed, const char* what = "output buffer") {
  if (needed != 0 && !out) fail(GTOINT_ERR_INVALID_ARGUMENT, std::string(what) + " is NULL");
  if (nout < 0 || static_cast<std::uint64_t>(nout) < needed)
    fail(GTOINT_ERR_BUFFER_TOO_SMALL, std::string(what) + " too small: " + std::to_string(needed) +
                                          " doubles required, capacity is " + std::to_string(nout));
}

gtoint::ExecOptions exec_of(const gtoint_exec_options* o) {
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

gtoint::FitMetric metric_of(int m) {
  switch (m) {
    case GTOINT_METRIC_COULOMB: return gtoint::FitMetric::Coulomb;
    case GTOINT_METRIC_OVERLAP: return gtoint::FitMetric::Overlap;
    default: fail(GTOINT_ERR_INVALID_ARGUMENT, "invalid metric enum value");
  }
}

gtoint::FitOptions fit_of(const gtoint_fit_options* o) {
  gtoint::FitOptions r;
  if (!o) return r;
  r.exec = exec_of(&o->exec);
  r.metric = metric_of(o->metric);
  r.conserve_charge = o->conserve_charge != 0;
  switch (o->solver) {
    case GTOINT_FIT_SOLVER_AUTO: r.solver = gtoint::FitOptions::Solver::Auto; break;
    case GTOINT_FIT_SOLVER_CHOLESKY: r.solver = gtoint::FitOptions::Solver::Cholesky; break;
    case GTOINT_FIT_SOLVER_EIGEN: r.solver = gtoint::FitOptions::Solver::Eigen; break;
    default: fail(GTOINT_ERR_INVALID_ARGUMENT, "invalid solver enum value");
  }
  r.max_condition = o->max_condition;
  return r;
}

void to_c(const gtoint::FitResult& r, gtoint_fit_result* o) {
  o->charge_target = r.charge_target;
  o->charge_fit = r.charge_fit;
  o->lagrange = r.lagrange;
  o->projection = r.projection;
  o->metric_norm = r.metric_norm;
  o->residual = r.residual;
}

void fit_into(const gtoint::DensityFitter& f, const gtoint::Basis& orb, int ndens, const double* D, int64_t nD, double* c,
              int64_t nc, gtoint_fit_result* results) {
  const std::size_t nd = count(ndens, "ndens"), n2 = mul(orb.nbf(), orb.nbf());
  check_input(D, nD, mul(nd, n2), "D");
  check_capacity(c, nc, mul(nd, f.naux()), "coefficient buffer");
  std::vector<gtoint::FitResult> res(results ? nd : 0);
  f.fit(orb, nd, D, c, results ? res.data() : nullptr);
  for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
}

}  // namespace

extern "C" {

const char* gtoint_contracted_last_error(void) { return g_contracted_error.c_str(); }

int gtoint_fit_options_init(gtoint_fit_options* opt) {
  return guard([&] {
    require(opt != nullptr, "options pointer is NULL");
    opt->exec.nthreads = 0;
    opt->exec.omega = 0.0;
    opt->exec.screening = GTOINT_SCREEN_RIGOROUS;
    opt->exec.threshold = 1e-14;
    opt->metric = GTOINT_METRIC_COULOMB;
    opt->conserve_charge = 0;
    opt->solver = GTOINT_FIT_SOLVER_AUTO;
    opt->max_condition = gtoint::FitOptions{}.max_condition;
  });
}

int gtoint_contract_3c_density(const gtoint_basis* orb, const gtoint_basis* aux, int metric,
                               const gtoint_exec_options* opt, int ndens, const double* D, int64_t nD, double* gamma,
                               int64_t ngamma) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens");
    check_input(D, nD, mul(nd, mul(o.nbf(), o.nbf())), "D");
    check_capacity(gamma, ngamma, mul(nd, x.nbf()));
    gtoint::contract_3c_density(o, x, metric_of(metric), nd, D, gamma, exec_of(opt));
  });
}

int gtoint_contract_3c_coefficients(const gtoint_basis* orb, const gtoint_basis* aux, int metric,
                                    const gtoint_exec_options* opt, int nvec, const double* c, int64_t nc, double* J,
                                    int64_t nJ) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nv = count(nvec, "nvec");
    check_input(c, nc, mul(nv, x.nbf()), "c");
    check_capacity(J, nJ, mul(nv, mul(o.nbf(), o.nbf())));
    gtoint::contract_3c_coefficients(o, x, metric_of(metric), nv, c, J, exec_of(opt));
  });
}

int gtoint_function_integrals(const gtoint_basis* basis, double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_capacity(out, nout, b.nbf());
    gtoint::function_integrals(b, out);
  });
}

int gtoint_fitter_create(gtoint_fitter** out, const gtoint_basis* aux, const gtoint_fit_options* opt) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "output handle pointer is NULL");
    const gtoint::Basis& x = B(aux, "aux");
    *out = new gtoint_fitter{gtoint::DensityFitter(x, fit_of(opt))};
  });
}

int gtoint_fitter_destroy(gtoint_fitter* f) {
  delete f;
  return GTOINT_OK;
}

int gtoint_fitter_naux(const gtoint_fitter* f, int64_t* naux) {
  return guard([&] {
    require(naux != nullptr, "naux pointer is NULL");
    *naux = static_cast<int64_t>(F(f).naux());
  });
}

int gtoint_fitter_info(const gtoint_fitter* f, gtoint_fit_info* info) {
  return guard([&] {
    require(info != nullptr, "info pointer is NULL");
    const gtoint::FitInfo& i = F(f).info();
    info->method = i.method == gtoint::FitInfo::Method::Cholesky ? GTOINT_FIT_CHOLESKY : GTOINT_FIT_EIGEN_PSEUDOINVERSE;
    info->condition = i.condition;
    info->lambda_min = i.lambda_min;
    info->lambda_max = i.lambda_max;
    info->ndropped = static_cast<int64_t>(i.ndropped);
  });
}

int gtoint_fitter_fit(const gtoint_fitter* f, const gtoint_basis* orb, int ndens, const double* D, int64_t nD, double* c,
                      int64_t nc, gtoint_fit_result* results) {
  return guard([&] { fit_into(F(f), B(orb, "orb"), ndens, D, nD, c, nc, results); });
}

int gtoint_fitter_solve(const gtoint_fitter* f, int nvec, const double* gamma, int64_t ngamma, const double* charges,
                        double* c, int64_t nc, gtoint_fit_result* results) {
  return guard([&] {
    const gtoint::DensityFitter& ft = F(f);
    const std::size_t nv = count(nvec, "nvec");
    check_input(gamma, ngamma, mul(nv, ft.naux()), "gamma");
    check_capacity(c, nc, mul(nv, ft.naux()), "coefficient buffer");
    std::vector<gtoint::FitResult> res(results ? nv : 0);
    ft.solve(nv, gamma, c, charges, results ? res.data() : nullptr);
    for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
  });
}

int gtoint_fitter_coulomb_matrix(const gtoint_fitter* f, const gtoint_basis* orb, int ndens, const double* D,
                                 int64_t nD, double* J, int64_t nJ) {
  return guard([&] {
    const gtoint::DensityFitter& ft = F(f);
    const gtoint::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    check_input(D, nD, mul(nd, n2), "D");
    check_capacity(J, nJ, mul(nd, n2));
    ft.coulomb_matrix(o, nd, D, J);
  });
}

int gtoint_fit_density(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_fit_options* opt, int ndens,
                       const double* D, int64_t nD, double* c, int64_t nc, gtoint_fit_result* results) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::DensityFitter ft(B(aux, "aux"), fit_of(opt));
    fit_into(ft, o, ndens, D, nD, c, nc, results);
  });
}

int gtoint_coulomb_matrix_ri(const gtoint_basis* orb, const gtoint_basis* aux, const gtoint_exec_options* opt,
                             int ndens, const double* D, int64_t nD, double* J, int64_t nJ) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    check_input(D, nD, mul(nd, n2), "D");
    check_capacity(J, nJ, mul(nd, n2));
    gtoint::coulomb_matrix_ri(o, x, nd, D, J, exec_of(opt));
  });
}

int gtoint_build_jk(const gtoint_basis* orb, const gtoint_exec_options* opt, int ndens, const double* D, int64_t nD,
                    double* J, int64_t nJ, double* K, int64_t nK) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    check_input(D, nD, mul(nd, n2), "D");
    if (J) check_capacity(J, nJ, mul(nd, n2), "J buffer");
    if (K) check_capacity(K, nK, mul(nd, n2), "K buffer");
    gtoint::build_jk(o, nd, D, J, K, exec_of(opt));
  });
}

}  // extern "C"
