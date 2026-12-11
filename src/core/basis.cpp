#include "bite/basis.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/indexing.hpp"

namespace bite {

int cart_index(int i, int j, int k) {
  (void)i;
  const int n = j + k;  // l - i
  return n * (n + 1) / 2 + k;
}

void cart_powers(int l, int idx, int& i, int& j, int& k) {
  int n = 0;
  while ((n + 1) * (n + 2) / 2 <= idx) ++n;
  i = l - n;
  k = idx - n * (n + 1) / 2;
  j = n - k;
}

namespace {
[[noreturn]] void fail(std::size_t s, const std::string& what) {
  throw std::invalid_argument("bite::Basis: shell " + std::to_string(s) + ": " + what);
}
}  // namespace

Basis::Basis(std::vector<Shell> shells, Angular angular, Normalization norm)
    : input_(std::move(shells)), angular_(angular), norm_(norm) {
  meta_.reserve(input_.size());
  for (std::size_t s = 0; s < input_.size(); ++s) {
    const Shell& sh = input_[s];
    if (sh.l < 0 || sh.l > max_angular_momentum)
      fail(s, "angular momentum l=" + std::to_string(sh.l) + " outside [0, " +
                  std::to_string(max_angular_momentum) + "]");
    if (sh.exponents.empty()) fail(s, "nprim must be >= 1 (no exponents)");
    if (sh.ncontr < 1) fail(s, "ncontr must be >= 1");
    // every size is stored as int (ShellView::nprim, nfunc, kernel block extents): reject what cannot be
    if (sh.exponents.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        static_cast<long long>(sh.ncontr) * ncart(sh.l) > std::numeric_limits<int>::max())
      fail(s, "too many primitives or contracted functions (sizes must fit in int)");
    const std::size_t nprim = sh.exponents.size();
    const std::size_t ncontr = static_cast<std::size_t>(sh.ncontr);
    if (sh.coefficients.size() != ncontr * nprim)
      fail(s, "coefficients.size()=" + std::to_string(sh.coefficients.size()) +
                  " != ncontr*nprim=" + std::to_string(ncontr * nprim));
    for (double a : sh.exponents) {
      if (!(a > 0.0) || !std::isfinite(a)) fail(s, "exponents must be finite and > 0");
      if (a > max_exponent(sh.l)) {
        char msg[160];
        std::snprintf(msg, sizeof msg, "exponent %.17g exceeds the supported maximum %g for l = %d (max_exponent)", a,
                      max_exponent(sh.l), sh.l);
        fail(s, msg);
      }
    }
    for (double c : sh.coefficients)
      if (!std::isfinite(c)) fail(s, "coefficients must be finite");
    for (double x : sh.center)
      if (!std::isfinite(x)) fail(s, "center must be finite");

    Meta m{};
    m.l = sh.l;
    m.nprim = static_cast<int>(nprim);
    m.ncontr = sh.ncontr;
    m.atom = sh.atom;
    m.nfunc_per_contr = (angular == Angular::Spherical) ? nsph(sh.l) : ncart(sh.l);
    m.bf_offset = nbf_;
    m.exp_offset = exps_.size();
    m.coef_offset = coefs_.size();
    meta_.push_back(m);

    centers_.insert(centers_.end(), sh.center.begin(), sh.center.end());
    exps_.insert(exps_.end(), sh.exponents.begin(), sh.exponents.end());

    // primitive normalisation
    std::vector<double> nprm(nprim, 1.0);
    if (norm != Normalization::Raw)
      for (std::size_t p = 0; p < nprim; ++p)
        nprm[p] = (angular == Angular::Spherical) ? detail::n_rad(sh.l, sh.exponents[p])
                                                  : detail::n_cart(sh.l, sh.exponents[p]);

    for (std::size_t k = 0; k < ncontr; ++k) {
      const double* d = sh.coefficients.data() + k * nprim;
      double nc = 1.0;
      if (norm == Normalization::Unit) {
        double sum = 0.0;
        for (std::size_t p = 0; p < nprim; ++p)
          for (std::size_t q = 0; q < nprim; ++q) {
            const double ap = sh.exponents[p], aq = sh.exponents[q];
            sum += d[p] * d[q] * std::pow(2.0 * std::sqrt(ap * aq) / (ap + aq), sh.l + 1.5);
          }
        if (!(sum > 0.0) || !std::isfinite(sum))
          fail(s, "contracted function " + std::to_string(k) +
                      " has zero (or non-positive) norm");
        nc = 1.0 / std::sqrt(sum);
      }
      for (std::size_t p = 0; p < nprim; ++p) coefs_.push_back(d[p] * nprm[p] * nc);
    }

    const int nf = m.nfunc_per_contr * sh.ncontr;
    nbf_ += static_cast<std::size_t>(nf);
    if (sh.l > max_l_) max_l_ = sh.l;
    if (m.nprim > max_nprim_) max_nprim_ = m.nprim;
    if (sh.ncontr > max_ncontr_) max_ncontr_ = sh.ncontr;
    if (nf > max_nfunc_) max_nfunc_ = nf;
  }
}

ShellView Basis::shell(std::size_t i) const {
  assert(i < meta_.size());
  const Meta& m = meta_[i];
  ShellView v;
  v.l = m.l;
  v.nprim = m.nprim;
  v.ncontr = m.ncontr;
  v.atom = m.atom;
  v.center = centers_.data() + 3 * i;
  v.exps = exps_.data() + m.exp_offset;
  v.coefs = coefs_.data() + m.coef_offset;
  v.offset = m.bf_offset;
  v.nfunc_per_contr = m.nfunc_per_contr;
  v.nfunc = m.nfunc_per_contr * m.ncontr;
  return v;
}

std::size_t Basis::offset(std::size_t i) const {
  assert(i < meta_.size());
  return meta_[i].bf_offset;
}

}  // namespace bite
