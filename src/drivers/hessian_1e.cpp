// overlap_hessian / kinetic_hessian (bite/hessians.hpp): second derivatives of sum_mn W_mn S_mn and
// sum_mn D_mn T_mn with respect to atom positions. Per shell pair on two different atoms one kernel call gives
// the six AA components (kernel::overlap_hess / kinetic_hess); the weights are contracted at once and the
// atom-pair accumulator (hessian_2c.hpp) places h, -h by translational invariance.
#include "bite/hessians.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/hessian_2c.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"

namespace bite {
namespace {

using std::size_t;

void check_hessian_input(const Basis& basis, int natom, const void* M, const void* out, const char* what) {
  if (natom < 0) throw std::invalid_argument(std::string("bite::") + what + ": natom must be >= 0");
  for (size_t i = 0; i < basis.nshell(); ++i) {
    const ShellView v = basis.shell(i);
    if (v.atom < 0 || v.atom >= natom)
      throw std::invalid_argument(std::string("bite::") + what + ": shell " + std::to_string(i) + " atom index " +
                                  std::to_string(v.atom) + " outside [0, natom)");
    if (v.l > kernel::hess_max_l)
      throw std::invalid_argument(std::string("bite::") + what + ": second derivatives need shells with l <= " +
                                  std::to_string(kernel::hess_max_l));
  }
  const size_t n = basis.nbf();
  if (n != 0 && M == nullptr) throw std::invalid_argument(std::string("bite::") + what + ": weight matrix is null");
  if (natom != 0 && out == nullptr) throw std::invalid_argument(std::string("bite::") + what + ": out is null");
}

// Kern(a, b, ang, ws, blk) fills blk[6][a][b] = d2X/dA_u dA_v
template <class Kern>
void hessian_1e(const Basis& basis, const double* M, int natom, double* out, const ExecOptions& opt,
                const char* what, Kern&& kern) {
  check_hessian_input(basis, natom, M, out, what);
  const size_t n = basis.nbf();
  const Angular ang = basis.angular();
  drv::hessian_2c_invariant(basis, natom, out, opt, [&](size_t i, size_t j, drv::ThreadState& st, double* h) {
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    st.blk.resize(7 * blk);
    double* d2 = st.blk.data();
    double* w = d2 + 6 * blk;
    kern(a, b, ang, st.ws, d2);
    for (size_t x = 0; x < di; ++x)  // a and b sit on different atoms: never the same shell
      for (size_t y = 0; y < dj; ++y) {
        const size_t mu = a.offset + x, nu = b.offset + y;
        w[x * dj + y] = M[mu * n + nu] + M[nu * n + mu];
      }
    for (size_t c = 0; c < 6; ++c) {
      const double* g = d2 + c * blk;
      double s = 0.0;
      for (size_t e = 0; e < blk; ++e) s += w[e] * g[e];
      h[c] += s;
    }
  });
}

int natom_of(const Basis& b, const char* what) {
  int m = -1;
  for (size_t i = 0; i < b.nshell(); ++i) {
    const int a = b.shell(i).atom;
    if (a < 0)
      throw std::invalid_argument(std::string("bite::") + what + ": shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    m = std::max(m, a);
  }
  return m + 1;
}

std::vector<double> vector_call(const Basis& b, std::span<const double> M, const ExecOptions& opt, const char* what,
                                void (*f)(const Basis&, const double*, int, double*, const ExecOptions&)) {
  if (M.size() != b.nbf() * b.nbf())
    throw std::invalid_argument(std::string("bite::") + what + ": weight matrix must have nbf x nbf elements");
  const int na = natom_of(b, what);
  auto r = detail::result_buffer({static_cast<size_t>(3 * na), static_cast<size_t>(3 * na)});
  f(b, M.data(), na, r.data(), opt);
  return r;
}

}  // namespace

void overlap_hessian(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt) {
  hessian_1e(basis, W, natom, out, opt, "overlap_hessian",
             [](const ShellView& a, const ShellView& b, Angular ang, kernel::Workspace& ws, double* o) {
               kernel::overlap_hess(a, b, ang, ws, o);
             });
}

void kinetic_hessian(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt) {
  hessian_1e(basis, D, natom, out, opt, "kinetic_hessian",
             [](const ShellView& a, const ShellView& b, Angular ang, kernel::Workspace& ws, double* o) {
               kernel::kinetic_hess(a, b, ang, ws, o);
             });
}

std::vector<double> overlap_hessian(const Basis& basis, std::span<const double> W, const ExecOptions& opt) {
  return vector_call(basis, W, opt, "overlap_hessian",
                     static_cast<void (*)(const Basis&, const double*, int, double*, const ExecOptions&)>(overlap_hessian));
}
std::vector<double> kinetic_hessian(const Basis& basis, std::span<const double> D, const ExecOptions& opt) {
  return vector_call(basis, D, opt, "kinetic_hessian",
                     static_cast<void (*)(const Basis&, const double*, int, double*, const ExecOptions&)>(kinetic_hessian));
}

}  // namespace bite
