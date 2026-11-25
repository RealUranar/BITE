// Derivative auxiliary shells and the cartesian combination step (see deriv_kernels.hpp).
#include <array>
#include <stdexcept>
#include <string>

#include "integrals/deriv_detail.hpp"

namespace gtoint::kernel {

namespace deriv {

namespace {
struct ShiftTables {
  std::array<CartShift, deriv_max_l + 1> t{};
  ShiftTables() {
    for (int l = 0; l <= deriv_max_l; ++l) {
      CartShift& s = t[static_cast<std::size_t>(l)];
      s.n = ncart(l);
      for (int c = 0; c < s.n; ++c) {
        int p[3];
        cart_powers(l, c, p[0], p[1], p[2]);
        for (int x = 0; x < 3; ++x) {
          int q[3] = {p[0], p[1], p[2]};
          q[x] += 1;
          s.plus[x][c] = static_cast<unsigned char>(cart_index(q[0], q[1], q[2]));
          s.pw[x][c] = static_cast<unsigned char>(p[x]);
          if (p[x] > 0) {
            q[x] -= 2;
            s.minus[x][c] = static_cast<unsigned char>(cart_index(q[0], q[1], q[2]));
          } else {
            s.minus[x][c] = 0;
          }
        }
      }
    }
  }
};
}  // namespace

const CartShift& cart_shift(int l) noexcept {
  static const ShiftTables tables;
  return tables.t[static_cast<std::size_t>(l)];
}

void combine(int l, int ncontr, std::size_t pre, std::size_t post, const double* P, const double* M, double* dst,
             std::size_t xstride) noexcept {
  const CartShift& t = cart_shift(l);
  const std::size_t nc = static_cast<std::size_t>(ncart(l));
  const std::size_t np = static_cast<std::size_t>(ncart(l + 1));
  const std::size_t nm = l > 0 ? static_cast<std::size_t>(ncart(l - 1)) : 0;
  const std::size_t nk = static_cast<std::size_t>(ncontr);
  for (int x = 0; x < 3; ++x) {
    double* d = dst + static_cast<std::size_t>(x) * xstride;
    for (std::size_t pr = 0; pr < pre; ++pr)
      for (std::size_t k = 0; k < nk; ++k) {
        const std::size_t row = pr * nk + k;
        const double* Pk = P + row * np * post;
        const double* Mk = M ? M + row * nm * post : nullptr;
        double* dk = d + row * nc * post;
        for (std::size_t c = 0; c < nc; ++c) {
          const double* ps = Pk + static_cast<std::size_t>(t.plus[x][c]) * post;
          double* dd = dk + c * post;
          const int w = t.pw[x][c];
          if (w == 0) {
            for (std::size_t q = 0; q < post; ++q) dd[q] = ps[q];
          } else {
            const double* ms = Mk + static_cast<std::size_t>(t.minus[x][c]) * post;
            const double fw = static_cast<double>(w);
            for (std::size_t q = 0; q < post; ++q) dd[q] = ps[q] - fw * ms[q];
          }
        }
      }
  }
}

std::size_t out_size(const Spec& s) noexcept {
  std::size_t n = static_cast<std::size_t>(deriv_count(s.mask)) * 3 * static_cast<std::size_t>(s.ncomp);
  for (int i = 0; i < s.n; ++i)
    n *= static_cast<std::size_t>(s.ncontr[i]) *
         static_cast<std::size_t>(s.ang == Angular::Spherical ? nsph(s.l[i]) : ncart(s.l[i]));
  return n;
}

}  // namespace deriv

DerivShell make_deriv_shell(const ShellView& s, Workspace& ws) {
  if (s.l < 0 || s.l > deriv_max_l)
    throw std::invalid_argument("gtoint::kernel: differentiated shell has l = " + std::to_string(s.l) +
                                " outside [0, " + std::to_string(deriv_max_l) + "]");
  if (s.nprim < 1 || s.ncontr < 1 || !s.exps || !s.coefs || !s.center)
    throw std::invalid_argument("gtoint::kernel: malformed ShellView");
  DerivShell d;
  d.base = s;
  const std::size_t np = static_cast<std::size_t>(s.nprim), nc = static_cast<std::size_t>(s.ncontr);
  double* c = ws.alloc(np * nc);
  for (std::size_t k = 0; k < nc; ++k)
    for (std::size_t p = 0; p < np; ++p) c[k * np + p] = 2.0 * s.exps[p] * s.coefs[k * np + p];
  d.plus = s;
  d.plus.l = s.l + 1;
  d.plus.coefs = c;
  d.plus.nfunc_per_contr = ncart(s.l + 1);
  d.plus.nfunc = s.ncontr * d.plus.nfunc_per_contr;
  d.has_minus = s.l > 0;
  d.minus = s;
  if (d.has_minus) {
    d.minus.l = s.l - 1;
    d.minus.nfunc_per_contr = ncart(s.l - 1);
    d.minus.nfunc = s.ncontr * d.minus.nfunc_per_contr;
  }
  return d;
}

}  // namespace gtoint::kernel
