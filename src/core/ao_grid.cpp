// Basis-function values and derivatives on grid points (bite/grid.hpp).
//
// chi = S(x,y,z) g(r^2): S = angular polynomial (monomial or solid harmonic), g = sum_p c_p exp(-a_p r^2).
// With R0 = g, R1 = sum_p c_p (-2 a_p) e_p, R2 = sum_p c_p (4 a_p^2) e_p (so dg/dx = x R1):
//   d_x chi  = S_x R0 + S x R1
//   d_xy chi = S_xy R0 + (S_x y + S_y x) R1 + S x y R2
//   d_xx chi = S_xx R0 + 2 S_x x R1 + S (R1 + x^2 R2)
// Third derivatives (deriv 3) also use R3 = sum_p c_p (-8 a_p^3) e_p; for axes i, j, k (u = x, y, z, d = Kronecker):
//   d_ijk chi = S_ijk R0 + (S_ij u_k + S_ik u_j + S_jk u_i + S_i d_jk + S_j d_ik + S_k d_ij) R1
//             + (S_i u_j u_k + S_j u_i u_k + S_k u_i u_j + S (d_ij u_k + d_ik u_j + d_jk u_i)) R2 + S u_i u_j u_k R3
// (d3_out in ao_grid_kernels.hpp). The polynomial and its derivatives are transformed to spherical once per point and shell; the
// contractions then only differ in R0 .. R3. Orders 0 to 2 are compiled without any of the deriv-3 code
// (if constexpr; the radial sums keep three entries per contraction there), so their results and code are
// those of before deriv 3 existed.
//
// Vectorised over points: batches of simd::width points in the outer loop (the output rows of a batch are
// written front to back), shells inner, exp by the vector exp of simd_exp.hpp. Every output element is the
// same sequence of operations as the scalar formulas above (no contraction, same association), so results
// differ from a scalar evaluation only through exp (<= 2 ulp), and component c does not depend on the
// derivative order requested. A tail batch repeats the last point in its unused lanes (computed, not
// stored). The values of a batch are written straight into a per-thread [comp][column] buffer of vectors
// and leave it once per batch, row by row, through 4 x 4 register transposes (store_block). Writing the
// per-shell results to a stack array and extracting them lane by lane into the rows was half the run time
// at deriv 1 and 2 (sections switched off in turn, 2026-11-28); the transposes alone, without writing
// straight into the buffer, were neutral (2026-11-26 and 2026-11-28). Also measured neutral: skipping
// primitives whose exponential underflows in every lane.
// ANGULAR PART, l <= kLt = 6 (shell_ang<D, L>): compiled per l, so the cartesian polynomial and its
// derivatives are straight-line code (exponents i, j, k known at compile time, no branches), and cart->sph is
// unrolled from compile-time sparse rows of math/cart2sph_tables.inc (sph_ct: the non-zeros of each row in
// column order, accumulated left to right). Same operations in the same order as the runtime-l loop
// (shell_ang_rt), so every value equals it up to the sign of zero (the runtime loop starts its sums at 0.0).
// The runtime loop was the l >= 4 path until 2026-12-10 (hard-coded cart->sph existed for l <= 3 only); with
// it, g functions cost about twice as much per function as f functions.
// EXPONENTIALS: one vector exp per (centre, exponent) and batch. Basis sets written as separate segmented
// shells that repeat primitives (Dunning's cc-pVXZ in Gaussian94 files: cc-pVQZ benzene has 816 primitives per
// point but 216 distinct (centre, exponent) pairs) evaluated the same exp several times. Per call, plan_exp
// maps every primitive of the shell list to its first occurrence (same centre and exponent bit for bit, so the
// same x, y, z, r^2 and a r^2): the first one computes and keeps it, the later ones load it. Bit-identical to
// computing it again; a list without any repeat runs the plain loop. Profile before (2026-12-11, gperftools,
// 1 thread, deriv 2): exp 19 % (benzene def2-TZVP, no repeats) and 27 % (benzene cc-pVQZ) of the ao_values
// time; stores 39 / 33 %, shell_out 19 / 16 %, the other radial work about 15 %, cart->sph 4.5 / 5.8 %,
// cartesian polynomial 3 / 4 %.
// shortcut: l > 6 (k functions and up) keeps the runtime-l loop; cart->sph at deriv 2 (about 5 %) is not
// specialised further (no skipping of the known-zero cartesian derivative components).
// shortcut: deriv 3 (third derivatives, 2026-12-12, for a GGA XC Hessian) shares the d0-d2 machinery and had no
// speed pass of its own: known-zero cartesian third derivatives (l < 3) are multiplied out, cart->sph runs over all
// 20 components, d3_out recomputes the Kronecker sums per function.
// FILES. The kernels (angular part, shell_out, the batch loop) are in ao_grid_kernels.hpp; deriv 3 is evaluated in
// its own translation unit, ao_grid_d3.cpp, entered from the public functions below for deriv > 2 (not from the
// dispatcher eval). In this file, with the deriv-3 path inlined into the dispatcher or referenced from it as an
// internal function, the d0-d2 functions of this object moved by 15.7 KB (48 bytes modulo 64; the compiler places
// internal functions in the order of first reference) and the dispatcher's d0/d1 code changed its block layout;
// the d0-d2 bench cases then measured 1 to 3 % slower (Skylake-SP, AKL008/AKL011, 2026-12-12, same instructions
// for d2). As it is now, every d0-d2 function of this object is the instruction sequence of before deriv 3 (checked
// by disassembly), 16 bytes further on. Such placement effects come and go with any change elsewhere in the binary.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "bite/grid.hpp"
#include "drivers/parallel.hpp"
#include "integrals/simd_exp.hpp"
#include "math/cart2sph.hpp"
#include "math/simd.hpp"
#include "core/ao_grid_kernels.hpp"

namespace bite {
namespace {

// The buffers of eval, kept in the calling thread's ThreadState so that release_memory() frees them.
struct AoWork final : drv::Retained {
  struct ExpKey {
    std::uint64_t k[4];  // centre x, y, z and exponent, bit patterns
    std::uint32_t pos, stamp;
  };
  std::vector<vd> radial, obuf, ecache;
  std::vector<int> eplan;             // per primitive of the shell list, see plan_exp
  std::vector<unsigned char> sreuse;  // per shell of the list: 1 if eplan has a non-zero entry for it
  std::vector<ExpKey> etab;           // open-addressing hash table of plan_exp, entries valid when stamp matches
  std::uint32_t stamp = 0;
  std::size_t doubles() const noexcept override {
    return (radial.capacity() + obuf.capacity() + ecache.capacity()) * W +
           (eplan.capacity() * sizeof(int) + sreuse.capacity() + etab.capacity() * sizeof(ExpKey) + sizeof(double) -
            1) / sizeof(double);
  }
};

/// Reuse plan of the exponentials of one shell list: w.eplan[q] for primitive q (shells in list order, primitives
/// in order) is 0 (compute), 2 * (slot + 1) (compute and keep in ecache[slot]) or 2 * (slot + 1) + 1 (load
/// ecache[slot]: an earlier primitive of the list has the same centre and exponent, bit for bit). Returns the
/// number of slots; if > 0, w.sreuse[s] tells whether shell s of the list has any non-zero entry. One pass over the
/// shells, O(primitives) per call; the hash table only grows (and the pass restarts) when a list is longer than any
/// before on this thread.
std::size_t plan_exp(const Basis& basis, const std::size_t* shells, std::size_t nsh, AoWork& w) {
  if (w.etab.empty()) w.etab.assign(256, AoWork::ExpKey{});
  if (++w.stamp == 0) {  // wrapped: clear the stale stamps
    for (AoWork::ExpKey& e : w.etab) e.stamp = 0;
    w.stamp = 1;
  }
  const std::size_t mask = w.etab.size() - 1;
  std::size_t nslot = 0, q = 0;
  w.eplan.clear();
  for (std::size_t s = 0; s < nsh; ++s) {
    const ShellView sh = basis.shell(shells ? shells[s] : s);
    if (2 * (q + static_cast<std::size_t>(sh.nprim)) > w.etab.size()) {  // load factor 1/2: grow, start again
      w.etab.assign(2 * w.etab.size(), AoWork::ExpKey{});
      w.stamp = 0;
      return plan_exp(basis, shells, nsh, w);
    }
    w.eplan.resize(q + static_cast<std::size_t>(sh.nprim), 0);
    const std::uint64_t c0 = std::bit_cast<std::uint64_t>(sh.center[0]);
    const std::uint64_t c1 = std::bit_cast<std::uint64_t>(sh.center[1]);
    const std::uint64_t c2 = std::bit_cast<std::uint64_t>(sh.center[2]);
    const std::uint64_t hc = (c0 * 0x9E3779B97F4A7C15ull) ^ (c1 * 0xC2B2AE3D27D4EB4Full) ^ (c2 * 0x165667B19E3779F9ull);
    for (int p = 0; p < sh.nprim; ++p, ++q) {
      const std::uint64_t a = std::bit_cast<std::uint64_t>(sh.exps[p]);
      std::uint64_t h = hc ^ (a * 0xFF51AFD7ED558CCDull);
      h ^= h >> 29;
      for (std::size_t i = static_cast<std::size_t>(h) & mask;; i = (i + 1) & mask) {
        AoWork::ExpKey& e = w.etab[i];
        if (e.stamp != w.stamp) {
          e = AoWork::ExpKey{{c0, c1, c2, a}, static_cast<std::uint32_t>(q), w.stamp};
          break;
        }
        if (e.k[0] == c0 && e.k[1] == c1 && e.k[2] == c2 && e.k[3] == a) {
          int& first = w.eplan[e.pos];
          if (first == 0) first = 2 * static_cast<int>(++nslot);
          w.eplan[q] = first + 1;
          break;
        }
      }
    }
  }
  if (nslot > 0) {  // the plain loop does not read sreuse
    w.sreuse.assign(nsh, 0);
    q = 0;
    for (std::size_t s = 0; s < nsh; ++s) {
      const int np_s = basis.shell(shells ? shells[s] : s).nprim;
      for (int p = 0; p < np_s; ++p, ++q) w.sreuse[s] |= w.eplan[q] != 0 ? 1 : 0;
    }
  }
  return nslot;
}

/// The batch loop with exponential reuse, out of line: inlining it next to the plain loop changed what clang
/// inlines into eval<D> (shell_ang<D, L> no longer inlined) and made basis sets without repeats up to 3 %
/// slower at deriv 0.
template <int D>
[[gnu::noinline]] void batch_loop_reuse(const Basis& basis, const std::size_t* shells, std::size_t nsh,
                                        std::size_t nbf_out, std::size_t npts, const double* pts, double* out,
                                        AoWork& work) {
  batch_loop<D, true>(basis, shells, nsh, nbf_out, npts, pts, out, work);
}

template <int D>
void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, double* out) {
  constexpr int nc = ao_ncomp(D);
  drv::detail::StateLease lease;  // the calling thread's kept state (a fresh one inside a driver task)
  drv::ThreadState& st = lease.get();
  if (!st.ao) st.ao = std::make_unique<AoWork>();
  AoWork& work = static_cast<AoWork&>(*st.ao);
  work.radial.resize(kNr<D> * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  work.obuf.resize(nc * nbf_out);
  const std::size_t nslot = plan_exp(basis, shells, nsh, work);
  if (nslot > 0) {
    work.ecache.resize(nslot);
    batch_loop_reuse<D>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  } else {
    batch_loop<D, false>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  }
}

void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, int deriv, double* out) {
  switch (deriv) {
    case 0: return eval<0>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 1: return eval<1>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 2: return eval<2>(basis, shells, nsh, nbf_out, npts, pts, out);
    default: throw std::invalid_argument("bite::ao_values: deriv must be 0, 1, 2 or 3");
  }
}

}  // namespace

std::size_t ao_nbf(const Basis& basis, std::span<const std::size_t> shells) {
  std::size_t n = 0;
  for (std::size_t s : shells) {
    if (s >= basis.nshell()) throw std::out_of_range("bite::ao_nbf: shell index out of range");
    n += static_cast<std::size_t>(basis.shell(s).nfunc);
  }
  return n;
}

void ao_values(const Basis& basis, std::size_t npts, const double* points, int deriv, double* out) {
  if (deriv > 2) return ao_detail::eval_d3(basis, nullptr, basis.nshell(), basis.nbf(), npts, points, deriv, out);
  eval(basis, nullptr, basis.nshell(), basis.nbf(), npts, points, deriv, out);
}

void ao_values(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
               int deriv, double* out) {
  if (deriv > 2)
    return ao_detail::eval_d3(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
  eval(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
}

// Radius bound. chi = S g with g = sum_p c_p G_p, G_p = exp(-a_p r^2), S homogeneous of degree l. For a
// derivative alpha of order n (Leibniz, sum over beta <= alpha of C(alpha,beta) = C(n,k) for |beta| = k):
//   |d^alpha chi| <= sum_p |c_p| G_p sum_k C(n,k) Sb_k r^(l-k) q_(n-k)(a_p, r),
// where Sb_0 = angular factor of the value bound, Sb_k = Cabs l!/(l-k)! (k <= l; a monomial differentiated k times
// has a coefficient of at most l!/(l-k)! and is at most r^(l-k); Cabs = 1 cartesian, the largest row sum of |C| of
// the cart->sph table spherical), and q_m bounds every |d^gamma G / G|, |gamma| = m, with |x_i| <= r: the
// derivative of exp(-a x^2) is (-sqrt a)^k H_k(sqrt a x) G, and |H_k| is below the polynomial with absolute
// coefficients, giving q_0 = 1, q_1 = 2 a r, q_2 = 4 a^2 r^2 + 2 a, q_3 = 8 a^3 r^3 + 12 a^2 r (H_3 = 8t^3 - 12t; the
// mixed orders give products of lower ones, (4 a^2 r^2 + 2 a) 2 a r and (2 a r)^3, both below q_3). All terms are
// c a^j r^m G_p, which decrease beyond sqrt(m / 2a) <= sqrt((l + deriv) / 2 amin), and are at most
// c a^j (m/2a)^(m/2) e^(-m/2) everywhere. The terms of orders 0..2 are those of before deriv 3 (same radii).
std::vector<double> ao_shell_radii(const Basis& basis, double threshold, int deriv) {
  if (deriv < 0 || deriv > 3) throw std::invalid_argument("bite::ao_shell_radii: deriv must be 0, 1, 2 or 3");
  // the outward search below only ends once the bound drops under threshold
  if (!(threshold > 0.0) || !std::isfinite(threshold))
    throw std::invalid_argument("bite::ao_shell_radii: threshold must be finite and > 0");
  constexpr double four_pi = 12.566370614359172954;
  struct Term {
    double coef;
    int j, m;  // coef * a^j * r^m * G
  };
  std::vector<double> radii(basis.nshell());
  std::vector<double> cmax;
  std::vector<Term> terms[4];
  for (std::size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView sh = basis.shell(s);
    cmax.assign(static_cast<std::size_t>(sh.nprim), 0.0);
    double amin = sh.exps[0];
    for (int p = 0; p < sh.nprim; ++p) {
      amin = std::min(amin, sh.exps[p]);
      for (int k = 0; k < sh.ncontr; ++k) cmax[p] = std::max(cmax[p], std::abs(sh.coefs[k * sh.nprim + p]));
    }
    // |Y_lm| <= sqrt((2l+1)/4pi); a cartesian monomial is at most r^l
    const bool sph = basis.angular() == Angular::Spherical;
    const double ang = sph ? std::sqrt((2 * sh.l + 1) / four_pi) : 1.0;
    double cabs = 1.0;
    if (sph) {
      const math::Cart2SphRow* rows = math::cart2sph_sparse(sh.l);
      cabs = 0.0;
      for (int m = 0; m < sh.nfunc_per_contr; ++m) {
        double sum = 0.0;
        for (int t = 0; t < rows[m].count; ++t) sum += std::abs(rows[m].val[t]);
        cabs = std::max(cabs, sum);
      }
    }
    for (int n = 0; n <= deriv; ++n) {
      terms[n].clear();
      double binom = 1.0, fall = 1.0;  // C(n,k), l!/(l-k)!
      for (int k = 0; k <= std::min(n, sh.l); ++k) {
        if (k > 0) {
          binom = binom * (n - k + 1) / k;
          fall *= sh.l - k + 1;
        }
        const double sk = k == 0 ? ang : cabs * fall;
        const int mq = n - k;  // order of the Gaussian derivative
        if (mq == 0) terms[n].push_back({binom * sk, 0, sh.l - k});
        else if (mq == 1) terms[n].push_back({binom * sk * 2.0, 1, sh.l - k + 1});
        else if (mq == 2) {
          terms[n].push_back({binom * sk * 4.0, 2, sh.l - k + 2});
          terms[n].push_back({binom * sk * 2.0, 1, sh.l - k});
        } else {
          terms[n].push_back({binom * sk * 8.0, 3, sh.l - k + 3});
          terms[n].push_back({binom * sk * 12.0, 2, sh.l - k + 1});
        }
      }
    }
    const auto bound = [&](double r) {
      double V[4] = {0.0, 0.0, 0.0, 0.0};  // sum_p cmax a^j exp(-a r^2)
      for (int p = 0; p < sh.nprim; ++p) {
        const double e = std::exp(-sh.exps[p] * r * r), a = sh.exps[p], pa[4] = {1.0, a, a * a, a * a * a};
        for (int j = 0; j <= 3; ++j) V[j] += cmax[p] * pa[j] * e;
      }
      double best = 0.0;
      for (int n = 0; n <= deriv; ++n) {
        double acc = 0.0;
        for (const Term& t : terms[n]) acc += t.coef * std::pow(r, t.m) * V[t.j];
        best = std::max(best, acc);
      }
      return best;
    };
    // every term decreases beyond sqrt(m/2a), so the bound decreases beyond r0
    const double r0 = std::sqrt((sh.l + deriv) / (2.0 * amin));
    if (!(bound(r0) >= threshold)) {
      // below threshold from r0 on; inside r0 each term is at most its value at its own maximum
      double peak = 0.0;
      for (int n = 0; n <= deriv; ++n) {
        double acc = 0.0;
        for (const Term& t : terms[n]) {
          double v = 0.0;
          for (int p = 0; p < sh.nprim; ++p) {
            const double a = sh.exps[p], pa[4] = {1.0, a, a * a, a * a * a};
            v += cmax[p] * pa[t.j] * std::pow(std::sqrt(t.m / (2.0 * a)), t.m) * std::exp(-0.5 * t.m);
          }
          acc += t.coef * v;
        }
        peak = std::max(peak, acc);
      }
      radii[s] = peak < threshold ? 0.0 : r0;
      continue;
    }
    double lo = r0, hi = std::max(2.0 * r0, 1.0);
    while (bound(hi) >= threshold) { lo = hi; hi *= 2.0; }
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      (bound(mid) >= threshold ? lo : hi) = mid;
    }
    radii[s] = hi;
  }
  return radii;
}

ao_detail::Work ao_detail::prepare(drv::ThreadState& st, const Basis& basis, const std::size_t* shells, std::size_t nsh,
                                   std::size_t nbf_out, int ncomp, int nr) {
  if (!st.ao) st.ao = std::make_unique<AoWork>();
  AoWork& work = static_cast<AoWork&>(*st.ao);
  work.radial.resize(static_cast<std::size_t>(nr) * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  work.obuf.resize(static_cast<std::size_t>(ncomp) * nbf_out);
  const std::size_t nslot = plan_exp(basis, shells, nsh, work);
  if (nslot > 0) work.ecache.resize(nslot);
  return {{work.radial.data()}, {work.obuf.data()}, {work.ecache.data()}, {work.eplan.data()}, {work.sreuse.data()},
          nslot};
}

}  // namespace bite
