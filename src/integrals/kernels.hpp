// Contracted shell-block integral kernels (internal header).
//
// ============================================================================================
// Common contract of every kernel
// ============================================================================================
//  * Computes the complete contracted shell block and OVERWRITES `out`.
//  * Layout: row-major in argument order, last index fastest, operator components first:
//        out[comp][a][b]            (two-index kernels)
//        out[a][b][c]               (three-index kernels)
//        out[a][b][c][d]            (coulomb_4c)
//    The extent of each shell index is block_dim(shell, ang) = ncontr * nang with
//    nang = 2l+1 (Spherical) or (l+1)(l+2)/2 (Cartesian); inside it the contraction index is the
//    slowest and the angular component the fastest (as in bite/basis.hpp).
//  * `ang` selects cartesian or real-spherical output for ALL indices. It must match the Angular
//    of the Basis the views come from (ShellView::coefs carry the normalisation of that type);
//    the kernels size their output from `ang`, not from ShellView::nfunc.
//  * Kernels integrate the unnormalised cartesian primitives x^i y^j z^k exp(-a r_A^2) weighted
//    by ShellView::coefs[k*nprim + p]; spherical output applies math::cart2sph to each index.
//  * Thread-safe given one Workspace per thread; no heap allocation once the Workspace is warm.
//  * Range-separation parameter omega (libcint convention):
//        omega = 0: 1/r;   omega > 0: erf(omega r)/r;   omega < 0: erfc(|omega| r)/r.
//  * Supported l <= 10 per shell (spherical transformation limit); the Boys function limits the
//    total angular momentum of a Coulomb class to <= 40.
//
// Implementations: one_electron.cpp (overlap, kinetic, nuclear, multipole and the helpers below);
// the Coulomb / three-centre kernels live in other translation units and use md/hermite.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "integrals/overlap_pair.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

// ---- kernels ----------------------------------------------------------------------------------

/// <a|b>                                               out[a][b]
void overlap(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);

/// <a| -1/2 nabla^2 |b>                                out[a][b]
void kinetic(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);

/// <a| -sum_C q_C / |r - R_C| |b>                      out[a][b]
/// (nuclear attraction for q_C = +Z_C; an empty span gives a zero block)
void nuclear(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
             Workspace& ws, double* out);

/// <a| (x-Ox)^i (y-Oy)^j (z-Oz)^k |b>, i+j+k = order   out[comp][a][b]
/// Components: all monomials of degree `order` in lexicographic order (order 1: x, y, z;
/// order 2: xx, xy, xz, yy, yz, zz; ...), ncomp = (order+1)(order+2)/2. 0 <= order <= 4
/// (order 0 = overlap). Throws std::invalid_argument for other orders.
void multipole(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
               Workspace& ws, double* out);

/// (a|b) two-centre Coulomb                            out[a][b]
void coulomb_2c(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws, double* out);

/// (ab|c) three-centre Coulomb                         out[a][b][c]
void coulomb_3c(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                Workspace& ws, double* out);

/// int a(r) b(r) c(r) dr three-centre overlap          out[a][b][c]
void overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, Workspace& ws,
                double* out);

/// (ab|cd) four-centre Coulomb                         out[a][b][c][d]
void coulomb_4c(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
                Angular ang, Workspace& ws, double* out);

// ---- pair-reusing Coulomb entry points (integrals/pair_data.hpp, coulomb_2c3c.cpp) -----------
// Same results and output layout as the ShellView kernels above; Angular comes from the pair data
// (all arguments must have been built for the same Angular). The pair / one-centre data are built
// once (make_shell_pair_data / make_one_centre_data) and reused across many calls.

/// (ab|c) for a prebuilt two-centre pair (a,b)            out[a][b][c]
void coulomb_3c(const ShellPairData& ab, const ShellView& c, double omega, Workspace& ws, double* out);
/// (ab|c) for a prebuilt pair and a prebuilt one-centre auxiliary shell   out[a][b][c]
void coulomb_3c(const ShellPairData& ab, const ShellPairData& c, double omega, Workspace& ws, double* out);
/// (a|b) for two prebuilt one-centre shells               out[a][b]
void coulomb_2c(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out);
/// (ab|c_i) for a prebuilt pair and a LIST of prebuilt one-centre auxiliary shells, batched across the
/// shells (coulomb_3c_batch.cpp; SIMD over auxiliary primitives, one product per chunk of shells).
/// Block i is written with row stride ldo at column offset col_off[i]:
///     out[row * ldo + col_off[i] + col] = (ab|c_i)[row][col],  row < dim(a) dim(b), col < dim(c_i)
/// (other elements untouched). Same values as the single-shell entry up to rounding (not bit-identical);
/// every block is independent of the other shells in the list (bit-identical for any list composition).
void coulomb_3c(const ShellPairData& ab, std::span<const ShellPairData* const> cs, const std::size_t* col_off,
                std::size_t ldo, double omega, Workspace& ws, double* out);

// ---- J-engine: (ab|c) contracted in the Hermite basis (coulomb_3c_batch.cpp) -----------------------
// The bra pair enters only through its Hermite expansion rho_row = sum_{k,h} E[k][h][row] Lambda_h(P_k):
//   density side    Dh[k][h] = sum_row E[k][h][row] Dp[row]     (hermite_density)
//                   gamma_c[f] = sum_row Dp[row] (ab|c)[row][f] = sum_{k,h} Dh[k][h] (Lambda_{k,h}|c_f)
//   potential side  Vh[k][h] = sum_{c,f} (Lambda_{k,h}|c_f) coef_c[f]
//                   J[row] = sum_{c,f} (ab|c)[row][f] coef_c[f] = sum_{k,h} E[k][h][row] Vh[k][h] (hermite_apply)
// (Lambda_{k,h}|c_f) = pref (-1)^lc sum_{g} Int[f][g] R_{h + h'_g}: only the R tables and one Hermite
// contraction per lane are evaluated; no AO-basis block, no bra transformation per auxiliary shell.
// nd densities / coefficient vectors at once (the R tables are shared). Layouts: Dh / Vh [d*ldh + k*nherm + h]
// (ldh >= nprim*nherm), Dp / Jrow [d*nrows + row]. Auxiliary shells outside the batched scheme (general
// contractions, contracted cartesian shells with several degree groups) take the AO-block route through
// Dp / Jrow. Every gamma element depends only on its own shell (bit-identical for any list composition);
// Vh / Jrow accumulate in list order (deterministic for a given list).

/// Dh[d*ldh + k*nherm + h] = sum_row E[k][h][row] Dp[d*nrows + row]   (OVERWRITTEN)
void hermite_density(const ShellPairData& ab, std::size_t nd, const double* Dp, std::size_t ldh, double* Dh);
/// Jrow[d*nrows + row] += sum_{k,h} E[k][h][row] Vh[d*ldh + k*nherm + h]
void hermite_apply(const ShellPairData& ab, std::size_t nd, const double* Vh, std::size_t ldh, double* Jrow);
/// gamma[d*ldg + col_off[i] + f] += sum_row Dp[d*nrows + row] (ab|c_i)[row][f]
void coulomb_3c_jdens(const ShellPairData& ab, std::size_t nd, const double* Dh, std::size_t ldh, const double* Dp,
                      std::span<const ShellPairData* const> cs, const std::size_t* col_off, std::size_t ldg, double omega,
                      Workspace& ws, double* gamma);
/// Vh[d*ldh + k*nherm + h] += sum_i sum_f (Lambda_{k,h}|c_i,f) coef[d*ldc + col_off[i] + f]
/// (non-batchable shells: Jrow[d*nrows + row] += sum_f (ab|c_i)[row][f] coef[...])
void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc,
                     std::span<const ShellPairData* const> cs, const std::size_t* col_off, double omega, Workspace& ws,
                     double* Vh, std::size_t ldh, double* Jrow);

/// The auxiliary shells of many J-engine calls in compact form, built once (make_jaux_set): the overloads
/// below read the per-shell and per-primitive data of the auxiliary shells from contiguous arrays instead of
/// following a pointer to every shell's pair data for every bra pair. All shells must be one-centre data of
/// one Angular type; they keep the given order (index t; col[t] = offset of shell t in gamma / coef). The
/// pair data pointed to must outlive the set.
struct JAuxSet {
  Angular ang = Angular::Spherical;
  std::vector<const ShellPairData*> cs;
  std::vector<std::size_t> col;
  std::vector<int> l, kind;  ///< kind: 0 no primitives, 1 batched scheme, 2 AO-block route
  std::vector<int> so;       ///< first primitive slot of shell t (batched shells only; so[size()] = all slots)
  std::vector<double> q, cx, cy, cz, wq;  ///< per slot: exponent, centre, wj / p (+ 8 finite padding slots)
  std::vector<double> q0;                 ///< p[0] of every shell
  std::size_t size() const noexcept { return cs.size(); }
};
JAuxSet make_jaux_set(std::span<const ShellPairData* const> cs, std::span<const std::size_t> col_off);
/// coulomb_3c_jdens / coulomb_3c_jpot for the shells sel[0..n) of set (indices into it): the same results as the
/// list overloads with the list set.cs[sel[i]] and offsets set.col[sel[i]] (bit-identical).
void coulomb_3c_jdens(const ShellPairData& ab, std::size_t nd, const double* Dh, std::size_t ldh, const double* Dp,
                      const JAuxSet& set, std::span<const std::uint32_t> sel, std::size_t ldg, double omega,
                      Workspace& ws, double* gamma);
void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc, const JAuxSet& set,
                     std::span<const std::uint32_t> sel, double omega, Workspace& ws, double* Vh, std::size_t ldh,
                     double* Jrow);
/// The coefficients of coulomb_3c_jpot folded into the ket-table groups of every batched shell of a JAuxSet,
/// once per coefficient set instead of once per (bra pair, auxiliary shell): v[d*ld + off[t] + g] =
/// sum_e Int_e coef[d*ldc + set.col[t] + f_e] over the entries of degree group g (all j, table order) of
/// ket_table(set.l[t], set.ang), the per-pair sum in the same order.
struct JCoefFold {
  std::size_t nd = 0, ld = 0;
  std::vector<std::size_t> off;  ///< set.size() + 1 entries
  std::vector<double> v;
};
JCoefFold fold_jcoef(const JAuxSet& set, std::size_t nd, const double* coef, std::size_t ldc);
/// coulomb_3c_jpot (JAuxSet overload) reading the batched shells' coefficients from fold (built by fold_jcoef
/// from the same set, coef and ldc, nd <= fold.nd): bit-identical to it; coef is still read by the AO-block route.
void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc, const JAuxSet& set,
                     const JCoefFold& fold, std::span<const std::uint32_t> sel, double omega, Workspace& ws, double* Vh,
                     std::size_t ldh, double* Jrow);

// ---- pair-reusing three-centre overlap (integrals/overlap_pair.hpp, overlap_3c.cpp) ----------
// Same results (bit-identical: the ShellView kernel is implemented through it) and output layout as
// overlap_3c(a, b, c, ...); Angular comes from the pair data. Build the pair once
// (make_overlap_pair_data) and reuse it for every third shell.

/// int a b c for a prebuilt overlap pair (a,b)           out[a][b][c]
void overlap_3c(const OverlapPairData& ab, const ShellView& c, Workspace& ws, double* out);
/// int a b c for a list of third shells: the blocks [a][b][c_i] are written one after another
/// (block i starts at out + sum_{i' < i} dim(a) dim(b) dim(c_i')).
void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, Workspace& ws, double* out);
/// List form with auxiliary shell columns packed in order, written into out[a*b][ld].
void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, std::size_t ld, Workspace& ws, double* out);

/// Default relative primitive-quartet screening threshold of coulomb_4c (see coulomb_4c.cpp): quartet
/// (k, l) is skipped if bound_k bound_l sqrt(alpha_kl) < threshold * max over all (k, l).
inline constexpr double kQuartetThreshold = 1e-18;
/// (ab|cd) for two prebuilt two-centre pairs (make_shell_pair_data)   out[a][b][c][d]
/// threshold: relative primitive-quartet screening threshold (0 = no quartet screening).
/// scale: out = scale * (ab|cd) (one multiplication per element after the integral; exact for powers of two).
void coulomb_4c(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws, double* out,
                double threshold = kQuartetThreshold, double scale = 1.0);
/// Reduce a derivative quartet against the undifferentiated Cartesian or spherical pair weights [ab][cd].
/// Exactly one pair has component-expanded rows: [component][ab] for the bra or [component][cd] for the ket.
/// Writes one scalar per component, without copying the full quartet out of the kernel.
void contract_coulomb_4c_deriv(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                              const double* weights, int ncomp, bool bra, double* out);
/// Both pairs component-expanded (second derivatives, one centre in the bra and one in the ket; hess_4c.hpp):
/// rows [cb][ab] of the bra (ncomp_bra components) and [ck][cd] of the ket (ncomp_ket). Writes
///   out[cb * ncomp_ket + ck] = sum_{ab, cd} weights[ab][cd] (ab|cd)[cb ab][ck cd].
/// std::invalid_argument if the rows are not multiples of the component counts.
void contract_coulomb_4c_deriv2(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                                const double* weights, int ncomp_bra, int ncomp_ket, double* out);
/// Diagonal of (ab|ab) for a prebuilt pair (Schwarz factors):  diag[r] = (ab|ab)[r][r],  r < dim(a) dim(b)
/// (coulomb_4c.cpp; exploits bra = ket: half the primitive quartets and no outer product; no primitive-
/// quartet screening). Equal to the diagonal of coulomb_4c(ab, ab, omega, ws, out, 0.0) up to rounding.
void coulomb_4c_diag(const ShellPairData& ab, double omega, Workspace& ws, double* diag);

/// Number of multipole components of a given order: (order+1)(order+2)/2.
constexpr int multipole_ncomp(int order) noexcept { return (order + 1) * (order + 2) / 2; }

// ---- shared helpers (implemented in one_electron.cpp) ---------------------------------------

/// Extent of one shell index of an output block: ncontr * (2l+1 or ncart(l)).
constexpr int block_dim(const ShellView& s, Angular ang) noexcept {
  return s.ncontr * (ang == Angular::Spherical ? nsph(s.l) : ncart(s.l));
}
/// Extent of one shell index of a CARTESIAN contracted block: ncontr * ncart(l).
constexpr int cart_block_dim(const ShellView& s) noexcept { return s.ncontr * ncart(s.l); }

/// One shell index of a primitive block: its contraction weights for the current primitive.
///   ncart : cartesian components (ncart(l))
///   ncontr: contracted functions
///   w     : weight of this primitive in contraction k is w[k * stride]
///           (for primitive p of shell s: w = s.coefs + p, stride = s.nprim)
struct ContractionIndex {
  int ncart;
  int ncontr;
  const double* w;
  int stride;
};
/// ContractionIndex of primitive p of shell s.
inline ContractionIndex contraction_index(const ShellView& s, int p) noexcept {
  return ContractionIndex{ncart(s.l), s.ncontr, s.coefs + p, s.nprim};
}

/// General-contraction accumulation for n = idx.size() shell indices (n = 1..4):
///   contr[comp][k0][c0][k1][c1]...[k_{n-1}][c_{n-1}] +=
///       scale * prod_d idx[d].w[k_d * stride_d] * prim[comp][c0][c1]...[c_{n-1}]
/// prim is a primitive cartesian block, contr the contracted cartesian block (extent
/// ncontr_d * ncart_d per index). Tuples with a zero weight product are skipped.
void accumulate_primitive(int ncomp, std::span<const ContractionIndex> idx, double scale, const double* prim,
                          double* contr) noexcept;

/// Transforms EVERY shell index of a contracted cartesian block to real spherical harmonics:
///   in [comp][k0][cart(l0)][k1][cart(l1)]...  ->  out [comp][k0][sph(l0)][k1][sph(l1)]...
/// n = l.size() = ncontr.size() indices (n = 1..4). in and out must not alias; temporaries come from ws
/// (released before return). Uses math::cart2sph_transform, one index at a time.
void cart_to_sph(int ncomp, std::span<const int> l, std::span<const int> ncontr, const double* in, double* out,
                 Workspace& ws);

/// Convenience wrappers over cart_to_sph for 2-, 3-, 4-index blocks of the given shells.
void cart_to_sph_2(int ncomp, const ShellView& a, const ShellView& b, const double* in, double* out, Workspace& ws);
void cart_to_sph_3(int ncomp, const ShellView& a, const ShellView& b, const ShellView& c, const double* in,
                   double* out, Workspace& ws);
void cart_to_sph_4(int ncomp, const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d,
                   const double* in, double* out, Workspace& ws);

/// Typical kernel tail: if ang == Cartesian copies the contracted cartesian block `cart`
/// (size ncomp * prod cart_block_dim) to out, else cart_to_sph into out. `cart` may equal `out`
/// only for Cartesian.
void finish_block(int ncomp, std::span<const ShellView* const> shells, Angular ang, const double* cart,
                  double* out, Workspace& ws);

}  // namespace bite::kernel
