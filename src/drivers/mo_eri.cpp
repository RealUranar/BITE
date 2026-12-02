#include "bite/drivers.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/linalg.hpp"

namespace bite {
namespace {

using std::size_t;
using drv::ThreadState;
using drv::ctr::PairTable;
using drv::ctr::Shells;

size_t product(size_t a, size_t b) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
    throw std::length_error("bite::mo_eri: tensor size overflow");
  return a * b;
}

int blas_size(size_t n) {
  if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("bite::mo_eri: dimension exceeds the BLAS integer range; pass fewer MO columns");
  return static_cast<int>(n);
}

// Accumulate the fourth-index transform into [a][b][all AO c][MO s] for one ordered bra shell pair.
// The kernel receives canonical pairs, so screening and symmetry use the same representatives as coulomb_4c.
void transform_fourth(const Shells& shells, const std::vector<drv::ctr::PairIJ>& pairs, const PairTable& table,
                      size_t a, size_t b, MOCoefficients c4, double omega, double threshold, ThreadState& st) {
  const size_t na = shells.dim[a], nb = shells.dim[b], n = shells.nbf, ns = c4.nmo;
  const size_t p = packed_pair_index(std::max(a, b), std::min(a, b));
  const size_t bra_size = product(na, nb);
  st.tmp.assign(product(product(bra_size, n), ns), 0.0);
  if (table.d[p].nprim == 0) return;

  for (size_t q = 0; q < pairs.size(); ++q) {
    if (table.d[q].nprim == 0 || (threshold > 0.0 && table.q[p] * table.q[q] < threshold)) continue;
    const auto [c, d] = pairs[q];
    const size_t nc = shells.dim[c], nd = shells.dim[d], ket_size = product(nc, nd);
    const size_t c0 = shells.v[c].offset, d0 = shells.v[d].offset;
    st.blk.resize(product(bra_size, ket_size));
    kernel::coulomb_4c(table.d[std::max(p, q)], table.d[std::min(p, q)], omega, st.ws, st.blk.data());

    for (size_t ia = 0; ia < na; ++ia)
      for (size_t ib = 0; ib < nb; ++ib) {
        size_t row = ia * nb + ib;
        if (a < b || (a == b && ia < ib)) row = ib * na + ia;
        double* const sums = st.tmp.data() + (ia * nb + ib) * n * ns;
        for (size_t ic = 0; ic < nc; ++ic)
          for (size_t id = 0; id < nd; ++id) {
            const size_t col = c == d && ic < id ? id * nc + ic : ic * nd + id;
            const bool transpose = p < q || (p == q && row < col);
            const double value = st.blk[transpose ? col * bra_size + row : row * ket_size + col];
            const size_t cg = c0 + ic, dg = d0 + id;
            const double* coeff = c4.values.data() + dg * ns;
            double* dst = sums + cg * ns;
            for (size_t s = 0; s < ns; ++s) dst[s] += value * coeff[s];
            if (c != d) {
              coeff = c4.values.data() + cg * ns;
              dst = sums + dg * ns;
              for (size_t s = 0; s < ns; ++s) dst[s] += value * coeff[s];
            }
          }
      }
  }
}

void check_coefficients(size_t n, MOCoefficients c) {
  if (c.values.size() != product(n, c.nmo))
    throw std::invalid_argument("bite::mo_eri: coefficient matrix size must be nbf * nmo");
}

}  // namespace

void mo_eri_half(const Basis& orb, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
                 const std::function<void(size_t, size_t, std::span<const double>)>& sink,
                 const ExecOptions& opt) {
  const size_t n = orb.nbf();
  for (const MOCoefficients& c : {c2, c3, c4}) check_coefficients(n, c);
  const Shells shells(orb);
  const bool empty = c2.nmo == 0 || c3.nmo == 0 || c4.nmo == 0;
  if (empty) {
    for (size_t a = 0; a < shells.size(); ++a) sink(shells.v[a].offset, shells.dim[a], {});
    return;
  }
  const size_t n34 = product(c3.nmo, c4.nmo), n234 = product(c2.nmo, n34);

  const int ao = blas_size(n);
  const int m2 = blas_size(c2.nmo), m3 = blas_size(c3.nmo), m4 = blas_size(c4.nmo);
  const int m34 = blas_size(n34);
  std::vector<drv::ctr::PairIJ> pairs;
  for (size_t i = 0; i < shells.size(); ++i)
    for (size_t j = 0; j <= i; ++j) pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
  const double threshold = drv::ctr::screen_threshold(opt);
  const PairTable table(shells, pairs, opt.nthreads, threshold > 0.0, opt.omega);
  auto transformed_ket = detail::result_buffer({shells.maxdim, n, n34});
  auto transformed_second = detail::result_buffer({shells.maxdim, n234});
  // per-thread fourth-index scratch of transform_fourth, maxdim^2 * nbf * nmo4 doubles per thread
  detail::guard_double_allocation(product(product(product(shells.maxdim, shells.maxdim), product(n, c4.nmo)),
                                         static_cast<size_t>(drv::resolve_threads(opt.nthreads))));
  // shortcut: every ordered bra pair (a,b) runs against every canonical ket pair, so each canonical quartet is
  // computed about 4 times; use the bra and bra-ket symmetry if mo_eri shows up in a profile.
  for (size_t a = 0; a < shells.size(); ++a) {
    const size_t na = shells.dim[a];
    drv::parallel_tasks(shells.size(), opt.nthreads, [&](size_t b, ThreadState& st) {
      transform_fourth(shells, pairs, table, a, b, c4, opt.omega, threshold, st);
      const size_t nb = shells.dim[b], b0 = shells.v[b].offset;
      for (size_t ia = 0; ia < na; ++ia)
        for (size_t ib = 0; ib < nb; ++ib) {
          const double* src = st.tmp.data() + (ia * nb + ib) * n * c4.nmo;
          double* dst = transformed_ket.data() + (ia * n + b0 + ib) * n34;
          la::gemm(true, false, m3, m4, ao, 1.0, c3.values.data(), m3, src, m4, 0.0, dst, m4, 1);
        }
    });
    drv::parallel_tasks(na, opt.nthreads, [&](size_t ia, ThreadState&) {
      const double* src = transformed_ket.data() + ia * n * n34;
      double* dst = transformed_second.data() + ia * n234;
      la::gemm(true, false, m2, m34, ao, 1.0, c2.values.data(), m2, src, m34, 0.0, dst, m34, 1);
    });
    sink(shells.v[a].offset, na, std::span<const double>(transformed_second.data(), na * n234));
  }
}

void mo_eri(const Basis& orb, MOCoefficients c1, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
            std::span<double> out, const ExecOptions& opt) {
  const size_t n = orb.nbf();
  for (const MOCoefficients& c : {c1, c2, c3, c4}) check_coefficients(n, c);
  const bool empty = c1.nmo == 0 || c2.nmo == 0 || c3.nmo == 0 || c4.nmo == 0;
  const size_t n34 = empty ? 0 : product(c3.nmo, c4.nmo), n234 = product(c2.nmo, n34);
  if (out.size() != product(c1.nmo, n234))
    throw std::invalid_argument("bite::mo_eri: output size must equal the product of MO dimensions");
  if (out.empty()) return;
  std::fill(out.begin(), out.end(), 0.0);
  if (n == 0) return;

  const int m1 = blas_size(c1.nmo), m234 = blas_size(n234);
  mo_eri_half(orb, c2, c3, c4, [&](size_t a0, size_t na, std::span<const double> block) {
    // Each group owns disjoint MO rows. AO shells enter every row in the same order, independent of the team.
    constexpr size_t rows = 8;
    drv::parallel_tasks((c1.nmo + rows - 1) / rows, opt.nthreads, [&](size_t group, ThreadState&) {
      const size_t start = group * rows;
      const double* src = c1.values.data() + a0 * c1.nmo + start;
      la::gemm(true, false, static_cast<int>(std::min(rows, c1.nmo - start)), m234, static_cast<int>(na),
               1.0, src, m1, block.data(), m234, 1.0, out.data() + start * n234, m234, 1);
    });
  }, opt);
}

}  // namespace bite
