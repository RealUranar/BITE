// C ABI of the density-contracted drivers (gtoint.h, "contracted drivers" section). No exception escapes;
// errors set the thread-local message of gtoint_last_error() (capi_common.hpp).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "capi/capi_common.hpp"

using namespace gtoint::capi;

namespace {

const gtoint::DensityFitter& F(const gtoint_fitter* f) {
  if (!f) fail(GTOINT_ERR_INVALID_ARGUMENT, "fitter handle is NULL");
  return f->fitter;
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

void fit_into(const gtoint::DensityFitter& f, const gtoint::Basis& orb, int64_t ndens, const double* D, int64_t nD,
              double* c, int64_t nc, gtoint_fit_result* results, int64_t nresults) {
  const std::size_t nd = count(ndens, "ndens"), n2 = mul(orb.nbf(), orb.nbf());
  check_in(D, nD, mul(nd, n2), "D");
  check_out(c, nc, mul(nd, f.naux()), "coefficient buffer");
  check_results(results, nresults, nd);
  std::vector<gtoint::FitResult> res(results ? nd : 0);
  f.fit(orb, nd, D, c, results ? res.data() : nullptr);
  for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
}

}  // namespace

extern "C" {

int gtoint_fit_options_init(gtoint_fit_options* opts) {
  return guard([&] {
    require(opts != nullptr, "opts is NULL");
    gtoint_fit_options d{};
    gtoint_exec_options_init(&d.exec);
    d.metric = GTOINT_METRIC_COULOMB;
    d.conserve_charge = 0;
    d.solver = GTOINT_FIT_SOLVER_AUTO;
    d.max_condition = gtoint::FitOptions{}.max_condition;
    *opts = d;
  });
}

int gtoint_contract_3c_density(const gtoint_basis* orb, const gtoint_basis* aux, int metric, int64_t ndens,
                               const double* D, int64_t nD, double* gamma, int64_t ngamma,
                               const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens");
    const gtoint::FitMetric m = metric_of(metric);
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, o.nbf(), o.nbf()), "D");
    check_out(gamma, ngamma, mul(nd, x.nbf()), "gamma buffer");
    gtoint::contract_3c_density(o, x, m, nd, D, gamma, op);
  });
}

int gtoint_contract_3c_coefficients(const gtoint_basis* orb, const gtoint_basis* aux, int metric, int64_t nvec,
                                    const double* c, int64_t nc, double* J, int64_t nJ,
                                    const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nv = count(nvec, "nvec");
    const gtoint::FitMetric m = metric_of(metric);
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(c, nc, mul(nv, x.nbf()), "c");
    check_out(J, nJ, mul(nv, o.nbf(), o.nbf()), "J buffer");
    gtoint::contract_3c_coefficients(o, x, m, nv, c, J, op);
  });
}

int gtoint_function_integrals(const gtoint_basis* basis, double* out, int64_t nout) {
  return guard([&] {
    const gtoint::Basis& b = B(basis);
    check_out(out, nout, b.nbf());
    gtoint::function_integrals(b, out);
  });
}

int gtoint_fitter_create(gtoint_fitter** out, const gtoint_basis* aux, const gtoint_fit_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "output handle pointer is NULL");
    const gtoint::Basis& x = B(aux, "aux");
    *out = new gtoint_fitter{gtoint::DensityFitter(x, fit_of(opts))};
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
    std::memset(info->note, 0, sizeof info->note);
    std::strncpy(info->note, i.note.c_str(), sizeof info->note - 1);
  });
}

int gtoint_fitter_fit(const gtoint_fitter* f, const gtoint_basis* orb, int64_t ndens, const double* D, int64_t nD,
                      double* c, int64_t nc, gtoint_fit_result* results, int64_t nresults) {
  return guard([&] { fit_into(F(f), B(orb, "orb"), ndens, D, nD, c, nc, results, nresults); });
}

int gtoint_fitter_solve(const gtoint_fitter* f, int64_t nvec, const double* gamma, int64_t ngamma,
                        const double* charges, int64_t ncharges, double* c, int64_t nc, gtoint_fit_result* results,
                        int64_t nresults) {
  return guard([&] {
    const gtoint::DensityFitter& ft = F(f);
    const std::size_t nv = count(nvec, "nvec");
    check_in(gamma, ngamma, mul(nv, ft.naux()), "gamma");
    if (charges) check_in(charges, ncharges, nv, "charges");
    check_out(c, nc, mul(nv, ft.naux()), "coefficient buffer");
    check_results(results, nresults, nv);
    std::vector<gtoint::FitResult> res(results ? nv : 0);
    ft.solve(nv, gamma, c, charges, results ? res.data() : nullptr);
    for (std::size_t d = 0; d < res.size(); ++d) to_c(res[d], results + d);
  });
}

int gtoint_fitter_coulomb_matrix(const gtoint_fitter* f, const gtoint_basis* orb, int64_t ndens, const double* D,
                                 int64_t nD, double* J, int64_t nJ) {
  return guard([&] {
    const gtoint::DensityFitter& ft = F(f);
    const gtoint::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    check_in(D, nD, mul(nd, n2), "D");
    check_out(J, nJ, mul(nd, n2), "J buffer");
    ft.coulomb_matrix(o, nd, D, J);
  });
}

int gtoint_fit_density(const gtoint_basis* orb, const gtoint_basis* aux, int64_t ndens, const double* D, int64_t nD,
                       double* c, int64_t nc, gtoint_fit_result* results, int64_t nresults,
                       const gtoint_fit_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::DensityFitter ft(B(aux, "aux"), fit_of(opts));
    fit_into(ft, o, ndens, D, nD, c, nc, results, nresults);
  });
}

int gtoint_coulomb_matrix_ri(const gtoint_basis* orb, const gtoint_basis* aux, int64_t ndens, const double* D,
                             int64_t nD, double* J, int64_t nJ, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const gtoint::Basis& x = B(aux, "aux");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, n2), "D");
    check_out(J, nJ, mul(nd, n2), "J buffer");
    gtoint::coulomb_matrix_ri(o, x, nd, D, J, op);
  });
}

int gtoint_build_jk(const gtoint_basis* orb, int64_t ndens, const double* D, int64_t nD, double* J, int64_t nJ,
                    double* K, int64_t nK, const gtoint_exec_options* opts) {
  return guard([&] {
    const gtoint::Basis& o = B(orb, "orb");
    const std::size_t nd = count(ndens, "ndens"), n2 = mul(o.nbf(), o.nbf());
    const gtoint::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nd, n2), "D");
    if (J) check_out(J, nJ, mul(nd, n2), "J buffer");
    if (K) check_out(K, nK, mul(nd, n2), "K buffer");
    gtoint::build_jk(o, nd, D, J, K, op);
  });
}

}  // extern "C"
