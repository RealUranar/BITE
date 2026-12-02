// C ABI of the density-contracted drivers (bite.h, "contracted drivers" section). No exception escapes;
// errors set the thread-local message of bite_last_error() (capi_common.hpp).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "capi/capi_common.hpp"

using namespace bite::capi;

namespace {

const bite::DensityFitter& F(const bite_fitter* f) {
  if (!f) fail(BITE_ERR_INVALID_ARGUMENT, "fitter handle is NULL");
  return f->fitter;
}

bite::FitMetric metric_of(int m) {
  switch (m) {
    case BITE_METRIC_COULOMB: return bite::FitMetric::Coulomb;
    case BITE_METRIC_OVERLAP: return bite::FitMetric::Overlap;
    default: fail(BITE_ERR_INVALID_ARGUMENT, "invalid metric enum value");
  }
}

bite::FitOptions fit_of(const bite_fit_options* o) {
  bite::FitOptions r;
  if (!o) return r;
  r.exec = exec_of(&o->exec);
  r.metric = metric_of(o->metric);
  r.conserve_charge = o->conserve_charge != 0;
  switch (o->solver) {
    case BITE_FIT_SOLVER_AUTO: r.solver = bite::FitOptions::Solver::Auto; break;
    case BITE_FIT_SOLVER_CHOLESKY: r.solver = bite::FitOptions::Solver::Cholesky; break;
    case BITE_FIT_SOLVER_EIGEN: r.solver = bite::FitOptions::Solver::Eigen; break;
    default: fail(BITE_ERR_INVALID_ARGUMENT, "invalid solver enum value");
  }
  r.max_condition = o->max_condition;
  return r;
}

void to_c(const bite::FitResult& r, bite_fit_result* o) {
  o->charge_target = r.charge_target;
  o->charge_fit = r.charge_fit;
  o->lagrange = r.lagrange;
  o->projection = r.projection;
  o->metric_norm = r.metric_norm;
  o->residual = r.residual;
}

void fit_into(const bite::DensityFitter& f, const bite::Basis& orb, int64_t ndens, const double* D, int64_t nD,
              double* c, int64_t nc, bite_fit_result* results, int64_t nresults) {
  const std::size_t nd = count(ndens, "ndens"), n2 = mul(orb.nbf(), orb.nbf());
  check_in(D, nD, mul(nd, n2), "D");
  check_out(c, nc, mul(nd, f.naux()), "coefficient buffer");
  check_results(results, nresults, nd);
  std::vector<bite::FitResult> res(results ? nd : 0);
  f.fit(orb, nd, D, c, results ? res.data() : nullptr);
  for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
}

}  // namespace

extern "C" {

int bite_fit_options_init(bite_fit_options* opts) {
  return guard([&] {
    require(opts != nullptr, "opts is NULL");
    bite_fit_options d{};
    bite_exec_options_init(&d.exec);
    d.metric = BITE_METRIC_COULOMB;
    d.conserve_charge = 0;
    d.solver = BITE_FIT_SOLVER_AUTO;
    d.max_condition = bite::FitOptions{}.max_condition;
    *opts = d;
  });
}

int bite_contract_3c_density(const bite_basis* orb, const bite_basis* aux, int metric, int64_t ndens,
                               const double* D, int64_t nD, double* gamma, int64_t ngamma,
                               const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens");
    const bite::FitMetric m = metric_of(metric);
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, o.nbf(), o.nbf()), "D");
    check_out(gamma, ngamma, mul(nd, x.nbf()), "gamma buffer");
    bite::contract_3c_density(o, x, m, nd, D, gamma, op);
  });
}

int bite_contract_3c_coefficients(const bite_basis* orb, const bite_basis* aux, int metric, int64_t nvec,
                                    const double* c, int64_t nc, double* J, int64_t nJ,
                                    const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const std::size_t nv = count(nvec, "nvec");
    const bite::FitMetric m = metric_of(metric);
    const bite::ExecOptions op = exec_of(opts);
    check_in(c, nc, mul(nv, x.nbf()), "c");
    check_out(J, nJ, mul(nv, o.nbf(), o.nbf()), "J buffer");
    bite::contract_3c_coefficients(o, x, m, nv, c, J, op);
  });
}

int bite_function_integrals(const bite_basis* basis, double* out, int64_t nout) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    check_out(out, nout, b.nbf());
    bite::function_integrals(b, out);
  });
}

int bite_fitter_create(bite_fitter** out, const bite_basis* aux, const bite_fit_options* opts) {
  return bite_fitter_create_with_metric_threads(out, aux, opts, 0);
}

int bite_fitter_create_with_metric_threads(bite_fitter** out, const bite_basis* aux, const bite_fit_options* opts,
                                           int metric_threads) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "output handle pointer is NULL");
    const bite::Basis& x = B(aux, "aux");
    *out = new bite_fitter{bite::DensityFitter(x, fit_of(opts), metric_threads)};
  });
}

int bite_fitter_destroy(bite_fitter* f) {
  delete f;
  return BITE_OK;
}

int bite_fitter_naux(const bite_fitter* f, int64_t* naux) {
  return guard([&] {
    require(naux != nullptr, "naux pointer is NULL");
    *naux = static_cast<int64_t>(F(f).naux());
  });
}

int bite_fitter_info(const bite_fitter* f, bite_fit_info* info) {
  return guard([&] {
    require(info != nullptr, "info pointer is NULL");
    const bite::FitInfo& i = F(f).info();
    info->method = i.method == bite::FitInfo::Method::Cholesky ? BITE_FIT_CHOLESKY : BITE_FIT_EIGEN_PSEUDOINVERSE;
    info->condition = i.condition;
    info->lambda_min = i.lambda_min;
    info->lambda_max = i.lambda_max;
    info->ndropped = static_cast<int64_t>(i.ndropped);
    std::memset(info->note, 0, sizeof info->note);
    std::strncpy(info->note, i.note.c_str(), sizeof info->note - 1);
  });
}

int bite_fitter_fit(const bite_fitter* f, const bite_basis* orb, int64_t ndens, const double* D, int64_t nD,
                      double* c, int64_t nc, bite_fit_result* results, int64_t nresults) {
  return guard([&] { fit_into(F(f), B(orb, "orb"), ndens, D, nD, c, nc, results, nresults); });
}

int bite_fitter_solve(const bite_fitter* f, int64_t nvec, const double* gamma, int64_t ngamma,
                        const double* charges, int64_t ncharges, double* c, int64_t nc, bite_fit_result* results,
                        int64_t nresults) {
  return guard([&] {
    const bite::DensityFitter& ft = F(f);
    const std::size_t nv = count(nvec, "nvec");
    check_in(gamma, ngamma, mul(nv, ft.naux()), "gamma");
    if (charges) check_in(charges, ncharges, nv, "charges");
    check_out(c, nc, mul(nv, ft.naux()), "coefficient buffer");
    check_results(results, nresults, nv);
    std::vector<bite::FitResult> res(results ? nv : 0);
    ft.solve(nv, gamma, c, charges, results ? res.data() : nullptr);
    for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
  });
}

int bite_fitter_coulomb_matrix(const bite_fitter* f, const bite_basis* orb, int64_t ndens, const double* D,
                                 int64_t nD, double* J, int64_t nJ) {
  return guard([&] {
    const bite::DensityFitter& ft = F(f);
    const bite::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    check_in(D, nD, mul(nd, n2), "D");
    check_out(J, nJ, mul(nd, n2), "J buffer");
    ft.coulomb_matrix(o, nd, D, J);
  });
}

int bite_fitter_b_tensor_packed(const bite_fitter* fitter, const bite_basis* orb, double* out, int64_t nout) {
  return guard([&] {
    const bite::DensityFitter& f = F(fitter);
    const bite::Basis& o = B(orb, "orb");
    const std::size_t n = o.nbf();
    check_out(out, nout, mul(mul(n, n + 1) / 2, f.naux()));
    f.b_tensor_packed(o, out);
  });
}

int bite_fitter_b_tensor_pairs(const bite_fitter* fitter, const bite_basis* orb, const int64_t* pairs,
                              int64_t npair, double* out, int64_t nout) {
  return guard([&] {
    const bite::DensityFitter& f = F(fitter);
    const bite::Basis& o = B(orb, "orb");
    const auto list = pairs_of(o, pairs, npair);
    check_out(out, nout, bite::pair_blocks_size(o, f.aux(), list));
    f.b_tensor_pairs(o, list, out);
  });
}

int bite_fitter_b_tensor_pairs_range(const bite_fitter* fitter, const bite_basis* orb, const int64_t* pairs,
                                    int64_t npair, int64_t q0, int64_t q1, double* out, int64_t nout) {
  return guard([&] {
    const bite::DensityFitter& f = F(fitter);
    const bite::Basis& o = B(orb, "orb");
    const std::size_t first = count(q0, "q0"), last = count(q1, "q1");
    const std::size_t naux = f.naux();
    require(first <= last && last <= naux, "expected q0 <= q1 <= naux");
    const auto list = pairs_of(o, pairs, npair);
    const std::size_t len = bite::pair_blocks_size(o, f.aux(), list);
    check_out(out, nout, naux == 0 ? 0 : mul(len / naux, last - first));
    f.b_tensor_pairs(o, list, first, last, out);
  });
}

int bite_fit_density(const bite_basis* orb, const bite_basis* aux, int64_t ndens, const double* D, int64_t nD,
                       double* c, int64_t nc, bite_fit_result* results, int64_t nresults,
                       const bite_fit_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::DensityFitter ft(B(aux, "aux"), fit_of(opts));
    fit_into(ft, o, ndens, D, nD, c, nc, results, nresults);
  });
}

int bite_coulomb_matrix_ri(const bite_basis* orb, const bite_basis* aux, int64_t ndens, const double* D,
                             int64_t nD, double* J, int64_t nJ, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const bite::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, n2), "D");
    check_out(J, nJ, mul(nd, n2), "J buffer");
    bite::coulomb_matrix_ri(o, x, nd, D, J, op);
  });
}

int bite_build_jk(const bite_basis* orb, int64_t ndens, const double* D, int64_t nD, double* J, int64_t nJ,
                    double* K, int64_t nK, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, n2), "D");
    if (J) check_out(J, nJ, mul(nd, n2), "J buffer");
    if (K) check_out(K, nK, mul(nd, n2), "K buffer");
    bite::build_jk(o, nd, D, J, K, op);
  });
}

}  // extern "C"
