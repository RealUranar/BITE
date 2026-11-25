#include "math/cart2sph.hpp"

#include <vector>

namespace gtoint::math {
namespace {

constexpr double kDense[] = {
#include "math/cart2sph_tables.inc"
};

constexpr double kInvSqrt4Pi = 0.28209479177387814347;  // sqrt(1/(4 pi))

struct Tables {
  std::size_t dense_off[cart2sph_max_l + 2]{};
  std::vector<Cart2SphRow> rows[cart2sph_max_l + 1];
  std::vector<int> idx;
  std::vector<double> val;
  Tables() {
    std::size_t off = 0;
    std::size_t nnz = 0;
    for (int l = 0; l <= cart2sph_max_l; ++l) {
      dense_off[l] = off;
      off += static_cast<std::size_t>(nsph(l)) * static_cast<std::size_t>(ncart(l));
    }
    dense_off[cart2sph_max_l + 1] = off;
    for (std::size_t i = 0; i < off; ++i) nnz += (kDense[i] != 0.0);
    idx.reserve(nnz);
    val.reserve(nnz);
    std::vector<std::size_t> starts;
    for (int l = 0; l <= cart2sph_max_l; ++l) {
      const int nc = ncart(l);
      for (int m = 0; m < nsph(l); ++m) {
        starts.push_back(idx.size());
        const double* r = kDense + dense_off[l] + static_cast<std::size_t>(m) * nc;
        for (int c = 0; c < nc; ++c)
          if (r[c] != 0.0) { idx.push_back(c); val.push_back(r[c]); }
      }
    }
    starts.push_back(idx.size());
    std::size_t k = 0;
    for (int l = 0; l <= cart2sph_max_l; ++l)
      for (int m = 0; m < nsph(l); ++m, ++k)
        rows[l].push_back({static_cast<int>(starts[k + 1] - starts[k]), idx.data() + starts[k], val.data() + starts[k]});
  }
};

const Tables& tables() {
  static const Tables t;
  return t;
}

}  // namespace

const double* cart2sph_matrix(int l) noexcept {
  if (l < 0 || l > cart2sph_max_l) return nullptr;
  return kDense + tables().dense_off[l];
}

const Cart2SphRow* cart2sph_sparse(int l) noexcept {
  if (l < 0 || l > cart2sph_max_l) return nullptr;
  return tables().rows[l].data();
}

void cart2sph_transform(int l, std::size_t n_outer, std::size_t n_inner, const double* in, double* out) noexcept {
  const std::size_t nc = static_cast<std::size_t>(ncart(l));
  const std::size_t ns = static_cast<std::size_t>(nsph(l));
  if (l == 0) {
    const std::size_t n = n_outer * n_inner;
    for (std::size_t i = 0; i < n; ++i) out[i] = kInvSqrt4Pi * in[i];
    return;
  }
  const Cart2SphRow* rows = cart2sph_sparse(l);
  for (std::size_t o = 0; o < n_outer; ++o) {
    const double* __restrict src = in + o * nc * n_inner;
    double* __restrict dst = out + o * ns * n_inner;
    for (std::size_t m = 0; m < ns; ++m) {
      double* __restrict d = dst + m * n_inner;
      const Cart2SphRow& r = rows[m];
      {
        const double v = r.val[0];
        const double* __restrict s = src + static_cast<std::size_t>(r.idx[0]) * n_inner;
        for (std::size_t i = 0; i < n_inner; ++i) d[i] = v * s[i];
      }
      for (int k = 1; k < r.count; ++k) {
        const double v = r.val[k];
        const double* __restrict s = src + static_cast<std::size_t>(r.idx[k]) * n_inner;
        for (std::size_t i = 0; i < n_inner; ++i) d[i] += v * s[i];
      }
    }
  }
}

void cart2sph_transform_last(int l, std::size_t n_outer, const double* in, double* out) noexcept {
  const std::size_t nc = static_cast<std::size_t>(ncart(l));
  const std::size_t ns = static_cast<std::size_t>(nsph(l));
  if (l == 0) {
    for (std::size_t o = 0; o < n_outer; ++o) out[o] = kInvSqrt4Pi * in[o];
    return;
  }
  const Cart2SphRow* rows = cart2sph_sparse(l);
  for (std::size_t o = 0; o < n_outer; ++o) {
    const double* src = in + o * nc;
    double* dst = out + o * ns;
    for (std::size_t m = 0; m < ns; ++m) {
      const Cart2SphRow& r = rows[m];
      double s = 0.0;
      for (int k = 0; k < r.count; ++k) s += r.val[k] * src[r.idx[k]];
      dst[m] = s;
    }
  }
}

void cart2sph_block(int la, int lb, const double* in, double* out, double* scratch) noexcept {
  cart2sph_transform(la, 1, static_cast<std::size_t>(ncart(lb)), in, scratch);
  cart2sph_transform_last(lb, static_cast<std::size_t>(nsph(la)), scratch, out);
}

}  // namespace gtoint::math
