#include "capi/capi_common.hpp"

#include <algorithm>

using namespace bite::capi;

namespace {

std::size_t grid_size(int64_t npts, const double* xyz) {
  const std::size_t n = count(npts, "npts");
  if (mul(n, 3) != 0) require(xyz != nullptr, "xyz is NULL");
  return n;
}

std::size_t grid_components(int deriv) {
  require(deriv >= 0 && deriv <= 2, "deriv must be in [0, 2]");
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
