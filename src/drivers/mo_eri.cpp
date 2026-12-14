#include "bite/drivers.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/linalg.hpp"
#include "drivers/options_check.hpp"
#include "drivers/mo_eri_plan.hpp"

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
// Ket pairs are taken per second shell d: the blocks (ab|c d) of the canonical pairs (c >= d) are gathered into a
// slab S[ab][AO c][d] (screened pairs stay zero), then per bra row two single-threaded gemms add
//   rows c (shells >= d):  T[c][s] += sum_{id} S[c][id] c4[d0+id][s]
//   rows d:                T[d0+id][s] += sum_{c in shells > d} S[c][id] c4[c][s]
// (same terms as the element-wise scatter this replaced, summed in the gemm's order). The slab is cut into groups
// of c shells (drv::mo_eri_slab_functions), so it stays within max(maxdim^4, 1/8 of the maxdim^2 nbf nmo4 bound of
// T); Setup's allocation guard counts both.
void transform_fourth(const Shells& shells, const PairTable& table, size_t a, size_t b, MOCoefficients c4, double omega,
                      double threshold, ThreadState& st) {
  const size_t na = shells.dim[a], nb = shells.dim[b], n = shells.nbf, ns = c4.nmo, nsh = shells.size();
  const size_t p = packed_pair_index(std::max(a, b), std::min(a, b));
  const size_t bra_size = product(na, nb);
  st.tmp.assign(product(product(bra_size, n), ns), 0.0);
  if (table.d[p].nprim == 0) return;
  const int m4 = blas_size(ns);
  const double* const C4 = c4.values.data();

  for (size_t dsh = 0; dsh < nsh; ++dsh) {
    const size_t nd = shells.dim[dsh], d0 = shells.v[dsh].offset;
    const size_t cap = drv::mo_eri_slab_functions(shells.maxdim, n, ns, nd);  // functions per slab group
    for (size_t cs = dsh; cs < nsh;) {
      // group of c shells [cs, ce) with nf functions from AO offset f0
      const size_t f0 = shells.v[cs].offset;
      size_t ce = cs, nf = 0;
      while (ce < nsh && (ce == cs || nf + shells.dim[ce] <= cap)) nf += shells.dim[ce++];
      const size_t slab_row = product(nf, nd);
      bool any = false;
      for (size_t c = cs; c < ce; ++c) {
        const size_t q = packed_pair_index(c, dsh);
        if (table.d[q].nprim == 0 || (threshold > 0.0 && table.q[p] * table.q[q] < threshold)) continue;
        if (!any) st.buf.assign(product(bra_size, slab_row), 0.0);
        any = true;
        const size_t nc = shells.dim[c], ket_size = product(nc, nd), c0 = shells.v[c].offset;
        st.blk.resize(product(bra_size, ket_size));
        kernel::coulomb_4c(table.d[std::max(p, q)], table.d[std::min(p, q)], omega, st.ws, st.blk.data());
        for (size_t ia = 0; ia < na; ++ia)
          for (size_t ib = 0; ib < nb; ++ib) {
            size_t row = ia * nb + ib;
            if (a < b || (a == b && ia < ib)) row = ib * na + ia;
            double* const srow = st.buf.data() + (ia * nb + ib) * slab_row + (c0 - f0) * nd;
            for (size_t ic = 0; ic < nc; ++ic)
              for (size_t id = 0; id < nd; ++id) {
                const size_t col = c == dsh && ic < id ? id * nc + ic : ic * nd + id;
                const bool transpose = p < q || (p == q && row < col);
                srow[ic * nd + id] = st.blk[transpose ? col * bra_size + row : row * ket_size + col];
              }
          }
      }
      if (any) {
        // the pair (d, d) is in the first group only; rows d take the c != d part
        const size_t skip = cs == dsh ? nd : 0, kf = nf - skip;
        for (size_t r = 0; r < bra_size; ++r) {
          const double* const S = st.buf.data() + r * slab_row;
          double* const T = st.tmp.data() + r * n * ns;
          la::gemm(false, false, blas_size(nf), m4, static_cast<int>(nd), 1.0, S, static_cast<int>(nd), C4 + d0 * ns,
                   m4, 1.0, T + f0 * ns, m4, 1);
          if (kf > 0)
            la::gemm(true, false, static_cast<int>(nd), m4, blas_size(kf), 1.0, S + skip * nd, static_cast<int>(nd),
                     C4 + (f0 + skip) * ns, m4, 1.0, T + d0 * ns, m4, 1);
        }
      }
      cs = ce;
    }
  }
}

void check_coefficients(size_t n, MOCoefficients c) {
  if (c.values.size() != product(n, c.nmo))
    throw std::invalid_argument("bite::mo_eri: coefficient matrix size must be nbf * nmo");
}

// Shell data, canonical ket pairs and the screening table shared by mo_eri and mo_eri_half.
struct Setup {
  Shells shells;
  std::vector<drv::ctr::PairIJ> pairs;
  double threshold;
  PairTable table;

  Setup(const Basis& orb, MOCoefficients c4, const ExecOptions& opt)
      : shells(orb), pairs(canonical_pairs(shells)), threshold(drv::ctr::screen_threshold(opt)),
        table(shells, pairs, opt.nthreads, threshold > 0.0, opt.omega) {
    // per-thread scratch of transform_fourth: maxdim^2 * nbf * nmo4 doubles plus the slab bound
    const size_t scratch = product(product(shells.maxdim, shells.maxdim), product(shells.nbf, c4.nmo));
    const size_t slab = drv::mo_eri_slab_bound(shells.maxdim, shells.nbf, c4.nmo);
    if (slab > std::numeric_limits<size_t>::max() - scratch)
      throw std::length_error("bite::mo_eri: tensor size overflow");
    detail::guard_double_allocation(
        product(scratch + slab, static_cast<size_t>(drv::resolve_threads(opt.nthreads))));
  }

  static std::vector<drv::ctr::PairIJ> canonical_pairs(const Shells& shells) {
    std::vector<drv::ctr::PairIJ> p;
    for (size_t i = 0; i < shells.size(); ++i)
      for (size_t j = 0; j <= i; ++j) p.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    return p;
  }
};

// ket[ia][nu][r][s] = sum_{la si} (mu_{a0+ia} nu | la si) c3[la][r] c4[si][s] for every nu in shells 0 .. b_end-1
// (rows of later shells are left untouched). One task per bra shell b; each writes only its own rows.
void transform_ket(const Setup& s, size_t a, size_t b_end, MOCoefficients c3, MOCoefficients c4,
                   const ExecOptions& opt, double* ket) {
  const size_t n = s.shells.nbf, na = s.shells.dim[a], n34 = product(c3.nmo, c4.nmo);
  const int ao = blas_size(n), m3 = blas_size(c3.nmo), m4 = blas_size(c4.nmo);
  drv::parallel_tasks(b_end, opt.nthreads, [&](size_t b, ThreadState& st) {
    transform_fourth(s.shells, s.table, a, b, c4, opt.omega, s.threshold, st);
    const size_t nb = s.shells.dim[b], b0 = s.shells.v[b].offset;
    for (size_t ia = 0; ia < na; ++ia)
      for (size_t ib = 0; ib < nb; ++ib) {
        const double* src = st.tmp.data() + (ia * nb + ib) * n * c4.nmo;
        double* dst = ket + (ia * n + b0 + ib) * n34;
        la::gemm(true, false, m3, m4, ao, 1.0, c3.values.data(), m3, src, m4, 0.0, dst, m4, 1);
      }
  });
}

}  // namespace

void mo_eri_half(const Basis& orb, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
                 const std::function<void(size_t, size_t, std::span<const double>)>& sink,
                 const ExecOptions& opt) {
  drv::check_exec(opt, "bite::mo_eri_half");
  const size_t n = orb.nbf();
  for (const MOCoefficients& c : {c2, c3, c4}) check_coefficients(n, c);
  const bool empty = c2.nmo == 0 || c3.nmo == 0 || c4.nmo == 0;
  if (empty) {
    const Shells shells(orb);
    for (size_t a = 0; a < shells.size(); ++a) sink(shells.v[a].offset, shells.dim[a], {});
    return;
  }
  const size_t n34 = product(c3.nmo, c4.nmo), n234 = product(c2.nmo, n34);

  const int ao = blas_size(n);
  const int m2 = blas_size(c2.nmo);
  const int m34 = blas_size(n34);
  const Setup setup(orb, c4, opt);
  const Shells& shells = setup.shells;
  auto transformed_ket = detail::result_buffer({shells.maxdim, n, n34});
  auto transformed_second = detail::result_buffer({shells.maxdim, n234});
  // shortcut: every ordered bra pair (a,b) runs against every canonical ket pair, so each canonical quartet is
  // computed about 4 times. The bra symmetry would need the blocks of later shells held until they are streamed
  // (nbf * nmo2 * nmo3 * nmo4 doubles); mo_eri, which has c1, uses it without that memory (2 times).
  for (size_t a = 0; a < shells.size(); ++a) {
    const size_t na = shells.dim[a];
    transform_ket(setup, a, shells.size(), c3, c4, opt, transformed_ket.data());
    drv::parallel_tasks(na, opt.nthreads, [&](size_t ia, ThreadState&) {
      const double* src = transformed_ket.data() + ia * n * n34;
      double* dst = transformed_second.data() + ia * n234;
      la::gemm(true, false, m2, m34, ao, 1.0, c2.values.data(), m2, src, m34, 0.0, dst, m34, 1);
    });
    sink(shells.v[a].offset, na, std::span<const double>(transformed_second.data(), na * n234));
  }
}

// One pass over the canonical bra shell pairs (a >= b): for bra shell a the ket-transformed rows K[mu in a][nu][rs]
// are computed for nu in shells 0..a only, and every such row serves both orderings of the bra pair:
//   low:  out[p][q] += sum_{mu in a} c1[mu][p] sum_{nu < end of a}   c2[nu][q] K[mu nu]   (nu in shells b <= a)
//   high: out[p][q] += sum_{mu in a} c2[mu][q] sum_{nu < start of a} c1[nu][p] K[mu nu]   (nu in shells b < a,
//         (nu mu| = (mu nu|, i.e. the bra pair (b, a) of the full sum)
// Both parts of shell a are final after step a. They are added to out for a batch of consecutive shells at once
// (up to batch_rows AO rows), so that out is streamed once per batch and part, not once per shell: the update
// is a rank-(rows) product and memory-bound for small rows. When the high buffer would be too large or exceed
// the BLAS int range (drivers/mo_eri_plan.hpp), mo_eri is mo_eri_half plus the first-index product instead.
void mo_eri(const Basis& orb, MOCoefficients c1, MOCoefficients c2, MOCoefficients c3, MOCoefficients c4,
            std::span<double> out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::mo_eri");
  const size_t n = orb.nbf();
  for (const MOCoefficients& c : {c1, c2, c3, c4}) check_coefficients(n, c);
  const bool empty = c1.nmo == 0 || c2.nmo == 0 || c3.nmo == 0 || c4.nmo == 0;
  const size_t n34 = empty ? 0 : product(c3.nmo, c4.nmo), n234 = product(c2.nmo, n34);
  if (out.size() != product(c1.nmo, n234))
    throw std::invalid_argument("bite::mo_eri: output size must equal the product of MO dimensions");
  if (out.empty()) return;
  std::fill(out.begin(), out.end(), 0.0);
  if (n == 0) return;

  const size_t n134 = product(c1.nmo, n34);
  const int m1 = blas_size(c1.nmo), m2 = blas_size(c2.nmo), m34 = blas_size(n34), m234 = blas_size(n234);
  // Batch of AO rows for the update of out: at most 64, within max(out / 2, 2^22) doubles, at least one shell.
  const drv::MoEriPlan plan = drv::mo_eri_plan(Shells(orb).maxdim, n234, n134, out.size());
  if (!plan.symmetric) {
    // shortcut: the high buffer of the symmetric pass would exceed its bound (nmo1 much larger than nmo2) or
    // the BLAS int range, so this runs the shell-ordered pass of f3438fc, about 4 quartet evaluations per
    // unique one. A symmetric pass with the high part in MO-row slices would keep the factor 2 here.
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
    return;
  }
  const int ld_high = blas_size(n134);
  const Setup setup(orb, c4, opt);
  const Shells& shells = setup.shells;
  const size_t batch_rows = plan.batch_rows;
  auto ket = detail::result_buffer({shells.maxdim, n, n34});
  auto low = detail::result_buffer({batch_rows, n234});   // [row][q][rs]
  auto high = detail::result_buffer({batch_rows, n134});  // [row][p][rs]
  // shortcut: the bra-ket symmetry is not used, so each canonical quartet is computed about twice; using it in a
  // direct transform needs the fourth-index intermediates of all bra pairs at once (nbf^3 * nmo4 doubles).
  size_t r0 = 0;  // first AO row of the open batch
  for (size_t a = 0; a < shells.size(); ++a) {
    const size_t na = shells.dim[a], a0 = shells.v[a].offset, a1 = a0 + na;
    transform_ket(setup, a, a + 1, c3, c4, opt, ket.data());
    drv::parallel_tasks(na, opt.nthreads, [&](size_t ia, ThreadState&) {
      const double* src = ket.data() + ia * n * n34;
      la::gemm(true, false, m2, m34, static_cast<int>(a1), 1.0, c2.values.data(), m2, src, m34, 0.0,
               low.data() + (a0 - r0 + ia) * n234, m34, 1);
      double* const dst = high.data() + (a0 - r0 + ia) * n134;
      if (a0 > 0)
        la::gemm(true, false, m1, m34, static_cast<int>(a0), 1.0, c1.values.data(), m1, src, m34, 0.0, dst, m34, 1);
      else
        std::fill(dst, dst + n134, 0.0);
    });
    if (a + 1 < shells.size() && shells.v[a + 1].offset + shells.dim[a + 1] - r0 <= batch_rows) continue;
    // Each group owns disjoint MO rows p; within a row the batches and the low / high parts enter in a fixed
    // order, independent of the team.
    const int k = static_cast<int>(a1 - r0);
    constexpr size_t rows = 8;
    drv::parallel_tasks((c1.nmo + rows - 1) / rows, opt.nthreads, [&](size_t group, ThreadState&) {
      const size_t start = group * rows, count = std::min(rows, c1.nmo - start);
      la::gemm(true, false, static_cast<int>(count), m234, k, 1.0, c1.values.data() + r0 * c1.nmo + start, m1,
               low.data(), m234, 1.0, out.data() + start * n234, m234, 1);
      for (size_t p = start; p < start + count; ++p)
        la::gemm(true, false, m2, m34, k, 1.0, c2.values.data() + r0 * c2.nmo, m2, high.data() + p * n34, ld_high,
                 1.0, out.data() + p * n234, m34, 1);
    });
    r0 = a1;
  }
}

}  // namespace bite
