#include "capi/capi_common.hpp"

#include <algorithm>

struct bite_point_potential_plan {
  bite::PointPotentialPlan plan;
};

using namespace bite::capi;

namespace {

const bite::PointPotentialPlan& plan_of(const bite_point_potential_plan* handle) {
  require(handle != nullptr, "point-potential plan handle is NULL");
  return handle->plan;
}

std::size_t grid_size(int64_t npts, const double* xyz) {
  const std::size_t n = count(npts, "npts");
  if (mul(n, 3) != 0) require(xyz != nullptr, "xyz is NULL");
  return n;
}

std::size_t grid_components(int deriv) {
  require(deriv >= 0 && deriv <= 3, "deriv must be in [0, 3]");
  return static_cast<std::size_t>(bite::ao_ncomp(deriv));
}

}  // namespace

extern "C" {

int bite_ao_values(const bite_basis* basis, int64_t npts, const double* xyz, int deriv,
                   double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t n = grid_size(npts, xyz), nc = grid_components(deriv);
    (void)exec_of(opts);
    check_out(out, nout, mul(nc, n, b.nbf()));
    bite::ao_values(b, n, xyz, deriv, out);
  });
}

int bite_ao_values_subset(const bite_basis* basis, int64_t nshell, const int64_t* shells,
                          int64_t npts, const double* xyz, int deriv, double* out, int64_t nout,
                          const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t ns = count(nshell, "nshell"), n = grid_size(npts, xyz), nc = grid_components(deriv);
    if (ns != 0) require(shells != nullptr, "shells is NULL");
    (void)exec_of(opts);
    std::vector<std::size_t> indices;
    indices.reserve(ns);
    for (std::size_t s = 0; s < ns; ++s) {
      require(shells[s] >= 0 && static_cast<std::uint64_t>(shells[s]) < b.nshell(), "shell index out of range");
      indices.push_back(static_cast<std::size_t>(shells[s]));
    }
    check_out(out, nout, mul(nc, n, bite::ao_nbf(b, indices)));
    bite::ao_values(b, indices, n, xyz, deriv, out);
  });
}

int bite_ao_shell_radii(const bite_basis* basis, double threshold, int deriv,
                        double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    (void)grid_components(deriv);
    (void)exec_of(opts);
    check_out(out, nout, b.nshell());
    const auto radii = bite::ao_shell_radii(b, threshold, deriv);
    if (!radii.empty()) std::copy(radii.begin(), radii.end(), out);
  });
}

int bite_point_potential(const bite_basis* basis, int64_t npts, const double* xyz,
                         double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t n = grid_size(npts, xyz), nbf = b.nbf();
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(n, nbf, nbf));
    if (n != 0 && nbf != 0) bite::point_potential(b, n, xyz, out, op);
  });
}

int bite_point_potential_hessian(const bite_basis* basis, int64_t npts, const double* xyz,
                                 double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t n = grid_size(npts, xyz), nbf = b.nbf();
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(mul(n, 6), nbf, nbf));
    if (n != 0 && nbf != 0) bite::point_potential_hessian(b, n, xyz, out, op);
  });
}

int bite_contract_point_potential_hessian(const bite_basis* basis, int64_t npts, const double* xyz,
                                           const double* D, int64_t nD, double* out, int64_t nout,
                                           const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t n = grid_size(npts, xyz), nbf = b.nbf();
    const bite::ExecOptions op = exec_of(opts);
    check_in(D, nD, mul(nbf, nbf), "density");
    check_out(out, nout, mul(n, 6));
    bite::contract_point_potential_hessian(b, n, xyz, D, out, op);
  });
}

int bite_contract_point_potential(const bite_basis* basis, int64_t npts, const double* xyz,
                                  const double* F, int64_t nF, double* G, int64_t nG,
                                  const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const std::size_t n = grid_size(npts, xyz), needed = mul(n, b.nbf());
    const bite::ExecOptions op = exec_of(opts);
    check_in(F, nF, needed, "F");
    check_out(G, nG, needed, "G buffer");
    if (needed != 0) bite::contract_point_potential(b, n, xyz, F, G, op);
  });
}

}  // extern "C"

// Outside extern "C" on purpose: with /EHsc (clang-cl, MSVC) a C-linkage function is assumed never to throw,
// so guard's handlers around a call to it were dropped and the exception escaped the C ABI.
namespace {
int plan_create(bite_point_potential_plan** out, const bite_basis* basis, const bite_exec_options* opts,
                std::size_t budget) {
  const bite::Basis& b = B(basis);
  const bite::ExecOptions op = exec_of(opts);
  require(op.nthreads <= bite::max_nthreads, "nthreads exceeds bite::max_nthreads");
  *out = new bite_point_potential_plan{bite::PointPotentialPlan(b, false, op, budget)};
  return BITE_OK;
}
}  // namespace

extern "C" {

int bite_point_potential_plan_create(bite_point_potential_plan** out, const bite_basis* basis,
                                     const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    plan_create(out, basis, opts, std::numeric_limits<std::size_t>::max());
  });
}

int bite_point_potential_plan_create_with_budget(bite_point_potential_plan** out, const bite_basis* basis,
                                                 int64_t budget_bytes, const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(budget_bytes >= 0, "budget_bytes is negative");
    plan_create(out, basis, opts, static_cast<std::size_t>(budget_bytes));
  });
}

int bite_point_potential_plan_destroy(bite_point_potential_plan* plan) {
  delete plan;
  return BITE_OK;
}

int bite_point_potential_plan_nbf(const bite_point_potential_plan* plan, int64_t* nbf) {
  return guard([&] {
    require(nbf != nullptr, "nbf is NULL");
    *nbf = static_cast<int64_t>(plan_of(plan).basis().nbf());
  });
}

int bite_point_potential_plan_memory_bytes(const bite_point_potential_plan* plan, int64_t* bytes) {
  return guard([&] {
    require(bytes != nullptr, "bytes is NULL");
    const std::size_t n = plan_of(plan).memory_bytes();
    require(n <= static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()), "byte count exceeds int64_t");
    *bytes = static_cast<int64_t>(n);
  });
}

int bite_point_potential_plan_evaluate(const bite_point_potential_plan* plan, int64_t npts, const double* xyz,
                                       double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::PointPotentialPlan& p = plan_of(plan);
    const std::size_t n = grid_size(npts, xyz), nbf = p.basis().nbf();
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(n, nbf, nbf));
    if (n != 0 && nbf != 0) bite::point_potential(p, n, xyz, out, op);
  });
}

int bite_point_potential_plan_contract(const bite_point_potential_plan* plan, int64_t npts, const double* xyz,
                                       const double* F, int64_t nF, double* G, int64_t nG,
                                       const bite_exec_options* opts) {
  return guard([&] {
    const bite::PointPotentialPlan& p = plan_of(plan);
    const std::size_t n = grid_size(npts, xyz), needed = mul(n, p.basis().nbf());
    const bite::ExecOptions op = exec_of(opts);
    check_in(F, nF, needed, "F");
    check_out(G, nG, needed, "G buffer");
    if (needed != 0) bite::contract_point_potential(p, n, xyz, F, G, op);
  });
}

int bite_pnucp(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
               double* out, int64_t nout, const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(b.nbf(), b.nbf()));
    bite::pnucp(b, charges_of(ncharge, charge, xyz), out, op);
  });
}

}  // extern "C"
