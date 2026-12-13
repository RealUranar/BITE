// RI-J/K nuclear gradient at fixed densities, any omega (bite/density_fitting.hpp, ri_jk_gradient).
//
// Energy per term t (D symmetrised, M = (P|Q) and (mn|P) with the operator of omega, M^-1 the fitter's inverse
// or pseudo-inverse X X^T):
//   E_J = Tr(D J[D]) = gamma^T M^-1 gamma,            gamma_P = sum_mn D_mn (mn|P)
//   E_K = Tr(D K[D]) = sum_ij s_i s_j (ij|.) M^-1 (.|ij),   D = sum_i s_i C_i C_i^T (eigen-decomposition)
// Gradient at fixed D:
//   dE_J = 2 sum_mnP D_mn c_P d(mn|P) - sum_PQ c_P c_Q d(P|Q),   c = M^-1 gamma
//       -> the existing coulomb_3c_gradient / coulomb_2c_gradient (bit-identical to calling them directly)
//   dE_K = 2 sum_mnP Gamma_mnP d(mn|P) - sum_PQ G_PQ d(P|Q),
//       Z_ij,P = sum_Q (ij|Q) [M^-1]_QP,   Y_i,nu,P = sum_j s_j C_nu j Z_ij,P,
//       Gamma_mu nu,P = sum_(t,i) ck_t s_i C_mu i Y_i,nu,P,   G = sum_t ck_t sum_ij s_i s_j Z_ij Z_ij^T
// Steps of the K part: (1) half transform H[i][nu][P] = sum_mu C_mu i (mu nu|P) from coulomb_3c_pairs in batches
// of shell pairs, each batch scattered by output shell (one task per shell, blocks in list order:
// deterministic); (2) per term (ij|P) = C^T H, Z = (ij|.) X X^T, G, then Y overwrites H; (3) one three-index
// derivative pass with Gamma built per shell pair (detail::coulomb_3c_gradient_weighted); (4) one two-index
// derivative pass with G (detail::coulomb_2c_gradient_matrix).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/deriv_detail.hpp"
#include "drivers/linalg.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/drivers.hpp"

namespace bite {
namespace {

using std::size_t;

// shortcut: eigenvalues of D below this fraction of max|lambda| are dropped from the K factorisation (densities
// of orbitals have exact zeros there; the dropped part changes E_K by about this fraction).
constexpr double kRankCut = 1e-12;
// shortcut: three-index integral blocks of the half transform are computed in batches of at most this many
// doubles (128 MB); a memory budget in ExecOptions does not exist yet.
constexpr size_t kBatchDoubles = size_t{1} << 24;
// row block of the dense products (fixed: the results do not depend on the thread count)
constexpr size_t kRowBlock = 64;

[[noreturn]] void fail(const std::string& m) { throw std::invalid_argument("bite::ri_jk_gradient: " + m); }

struct Factor {
  size_t col0 = 0, rank = 0;  // columns [col0, col0 + rank) of the combined factor
  double ck = 0.0;
  std::vector<double> s;      // signs of the kept eigenvalues
};

}  // namespace

// The K part hands these sizes to the 32-bit BLAS: nbf, naux, the row stride nbf * naux of H, the combined rank
// R <= nk * nbf (each term's rank <= nbf) as a leading dimension and rank^2 <= nbf^2 as an inner dimension. Their
// upper bounds are checked before any work, so a problem too large throws instead of wrapping to a wrong int.
void detail::ri_jk_check_blas_sizes(size_t n, size_t na, size_t nk) {
  if (nk == 0) return;
  la::blas_int(n, na, "bite::ri_jk_gradient: nbf * naux");
  la::blas_int(n, n, "bite::ri_jk_gradient: nbf^2 (bound of rank^2)");
  la::blas_int(nk, n, "bite::ri_jk_gradient: (terms with ck != 0) * nbf (bound of the combined rank)");
}

void ri_jk_gradient(const Basis& orb, const DensityFitter& fit, std::size_t nterm, const double* D, const double* cj,
                    const double* ck, int natom, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::ri_jk_gradient");
  const FitOptions& fo = fit.options();
  if (fo.metric != FitMetric::Coulomb) fail("the fitter must use FitMetric::Coulomb");
  if (fo.conserve_charge) fail("fitters with conserve_charge are not supported (different energy functional)");
  if (!(opt.omega == fo.exec.omega))
    fail("opt.omega (" + std::to_string(opt.omega) + ") differs from the fitter's exec.omega (" +
         std::to_string(fo.exec.omega) + ")");
  const Basis& aux = fit.aux();
  if (orb.angular() != aux.angular()) fail("orbital and auxiliary basis must have the same Angular");
  if (natom < 0) fail("natom < 0");
  detail::check_gradient_atoms(orb, natom, "ri_jk");
  detail::check_gradient_atoms(aux, natom, "ri_jk");
  const size_t n = orb.nbf(), na = fit.naux(), nn = n * n, ng = 3 * static_cast<size_t>(natom);
  if (ng != 0 && out == nullptr) fail("out is null");
  if (nterm != 0 && nn != 0 && D == nullptr) fail("D is null");
  std::fill(out, out + ng, 0.0);
  if (nterm == 0 || n == 0 || na == 0 || ng == 0) return;
  if (ck != nullptr)
    detail::ri_jk_check_blas_sizes(n, na, static_cast<size_t>(std::count_if(ck, ck + nterm, [](double v) {
                                     return v != 0.0;
                                   })));
  std::vector<double> t(ng);
  auto add = [&](double f) {
    for (size_t e = 0; e < ng; ++e) out[e] += f * t[e];
  };

  // ---- J: the existing helpers
  if (cj != nullptr) {
    std::vector<double> c(na);
    for (size_t k = 0; k < nterm; ++k) {
      if (cj[k] == 0.0) continue;
      const double* Dk = D + k * nn;
      fit.fit(orb, 1, Dk, c.data());
      coulomb_3c_gradient(orb, aux, Dk, c.data(), natom, t.data(), opt);
      add(2.0 * cj[k]);
      coulomb_2c_gradient(aux, c.data(), c.data(), natom, t.data(), opt);
      add(-cj[k]);
    }
  }
  if (ck == nullptr) return;

  // ---- K: factor every density, D = C diag(s) C^T
  std::vector<Factor> fac;
  std::vector<std::vector<double>> cols;  // per term: n x rank
  size_t R = 0;
  {
    std::vector<double> A(nn), lam(n);
    for (size_t k = 0; k < nterm; ++k) {
      if (ck[k] == 0.0) continue;
      const double* Dk = D + k * nn;
      for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b) A[a * n + b] = 0.5 * (Dk[a * n + b] + Dk[b * n + a]);
      // shortcut: single-threaded eigen-decomposition (n^3, small next to the derivative passes; keeps the
      // result independent of the thread count)
      if (la::eigh(static_cast<int>(n), A.data(), lam.data(), 1) != 0)
        throw std::runtime_error("bite::ri_jk_gradient: eigen-decomposition of a density failed");
      double lmax = 0.0;
      for (double l : lam) lmax = std::max(lmax, std::fabs(l));
      Factor f;
      f.ck = ck[k];
      std::vector<size_t> keep;
      for (size_t e = 0; e < n; ++e)
        if (std::fabs(lam[e]) > kRankCut * lmax) keep.push_back(e);
      if (keep.empty()) continue;
      f.col0 = R;
      f.rank = keep.size();
      std::vector<double> C(n * f.rank);
      for (size_t c = 0; c < f.rank; ++c) {
        const double l = lam[keep[c]];
        f.s.push_back(l < 0.0 ? -1.0 : 1.0);
        const double sq = std::sqrt(std::fabs(l));
        for (size_t a = 0; a < n; ++a) C[a * f.rank + c] = A[a * n + keep[c]] * sq;
      }
      R += f.rank;
      fac.push_back(std::move(f));
      cols.push_back(std::move(C));
    }
  }
  if (R == 0) return;
  // combined factor Call (n x R) and left weights Wl = ck s C (n x R)
  std::vector<double> Call(n * R), Wl(n * R);
  for (size_t f = 0; f < fac.size(); ++f)
    for (size_t a = 0; a < n; ++a)
      for (size_t c = 0; c < fac[f].rank; ++c) {
        Call[a * R + fac[f].col0 + c] = cols[f][a * fac[f].rank + c];
        Wl[a * R + fac[f].col0 + c] = fac[f].ck * fac[f].s[c] * cols[f][a * fac[f].rank + c];
      }
  cols.clear();

  // ---- (1) half transform H[r][nu][P] = sum_mu Call[mu][r] (mu nu|P)
  // shortcut: H (R n naux doubles) is held whole, like DUSK's Y; a P-sliced variant would bound it.
  std::vector<double> H(R * n * na, 0.0);
  {
    const size_t nsh = orb.nshell();
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(orb, aux, opt);
    std::vector<double> buf;
    std::vector<size_t> boff;
    std::vector<std::vector<std::pair<size_t, int>>> owner(nsh);  // (pair in batch, role 0: nu in s, 1: mu in s)
    for (size_t p0 = 0; p0 < pairs.size();) {
      size_t p1 = p0, len = 0;
      boff.clear();
      while (p1 < pairs.size()) {
        const size_t sz = static_cast<size_t>(orb.shell(pairs[p1].i).nfunc) * orb.shell(pairs[p1].j).nfunc * na;
        if (p1 > p0 && len + sz > kBatchDoubles) break;
        boff.push_back(len);
        len += sz;
        ++p1;
      }
      buf.resize(len);
      const std::span<const ShellPair> batch(pairs.data() + p0, p1 - p0);
      coulomb_3c_pairs(orb, aux, batch, buf.data(), opt);
      for (auto& o : owner) o.clear();
      for (size_t q = 0; q < batch.size(); ++q) {
        owner[batch[q].j].push_back({q, 0});
        if (batch[q].i != batch[q].j) owner[batch[q].i].push_back({q, 1});
      }
      drv::parallel_tasks(nsh, opt.nthreads, [&](size_t s, drv::ThreadState&) {
        for (const auto& [q, role] : owner[s]) {
          const ShellView si = orb.shell(batch[q].i), sj = orb.shell(batch[q].j);
          const int di = si.nfunc, dj = sj.nfunc;
          const double* blk = buf.data() + boff[q];  // [mu in i][nu in j][P]
          if (role == 0) {  // H[r][nu in j][P] += sum_mu Call[mu][r] blk[mu][nu][P]
            la::gemm(true, false, static_cast<int>(R), dj * static_cast<int>(na), di, 1.0, Call.data() + si.offset * R,
                     static_cast<int>(R), blk, dj * static_cast<int>(na), 1.0, H.data() + sj.offset * na,
                     static_cast<int>(n * na), 1);
          } else {  // H[r][mu in i][P] += sum_nu Call[nu][r] blk[mu][nu][P]
            for (int u = 0; u < di; ++u)
              la::gemm(true, false, static_cast<int>(R), static_cast<int>(na), dj, 1.0, Call.data() + sj.offset * R,
                       static_cast<int>(R), blk + static_cast<size_t>(u) * dj * na, static_cast<int>(na), 1.0,
                       H.data() + (si.offset + static_cast<size_t>(u)) * na, static_cast<int>(n * na), 1);
          }
        }
      });
      p0 = p1;
    }
  }

  // ---- (2) per term: (ij|P), Z = (ij|.) X X^T, G, then Y into H. Every product is cut into fixed row blocks,
  // one single-threaded gemm each, so the result does not depend on the thread count.
  const std::span<const double> X = fit.inverse_root();
  const int ia = static_cast<int>(na), in = static_cast<int>(n), iR = static_cast<int>(R);
  auto blocks = [&](size_t rows, auto&& f) {  // f(r0, r1) for fixed blocks of kRowBlock rows
    const size_t nb = (rows + kRowBlock - 1) / kRowBlock;
    drv::parallel_tasks(nb, opt.nthreads, [&](size_t b, drv::ThreadState&) {
      f(b * kRowBlock, std::min(rows, (b + 1) * kRowBlock));
    });
  };
  std::vector<double> G(na * na, 0.0), E, Z, Cs;
  for (const Factor& f : fac) {
    const size_t r = f.rank, r2 = r * r;
    const int ir = static_cast<int>(r);
    E.assign(r2 * na, 0.0);
    drv::parallel_tasks(r, opt.nthreads, [&](size_t i, drv::ThreadState&) {
      // E[i][j][P] = sum_nu Call[nu][col0 + j] H[col0 + i][nu][P]
      la::gemm(true, false, ir, ia, in, 1.0, Call.data() + f.col0, iR, H.data() + (f.col0 + i) * n * na, ia, 0.0,
               E.data() + i * r * na, ia, 1);
    });
    Z.assign(r2 * na, 0.0);
    blocks(r2, [&](size_t a, size_t b) {  // (ij|.) X
      la::gemm(false, false, static_cast<int>(b - a), ia, ia, 1.0, E.data() + a * na, ia, X.data(), ia, 0.0,
               Z.data() + a * na, ia, 1);
    });
    blocks(r2, [&](size_t a, size_t b) {  // ((ij|.) X) X^T into E
      la::gemm(false, true, static_cast<int>(b - a), ia, ia, 1.0, Z.data() + a * na, ia, X.data(), ia, 0.0,
               E.data() + a * na, ia, 1);
    });
    std::swap(E, Z);  // Z = (ij|.) M^-1; E is scratch
    // G += ck sum_ij s_i s_j Z_ij Z_ij^T   (E: the scaled rows)
    for (size_t i = 0; i < r; ++i)
      for (size_t j = 0; j < r; ++j) {
        const double sc = f.ck * f.s[i] * f.s[j];
        const double* z = Z.data() + (i * r + j) * na;
        double* e = E.data() + (i * r + j) * na;
        for (size_t P = 0; P < na; ++P) e[P] = sc * z[P];
      }
    blocks(na, [&](size_t a, size_t b) {  // rows [a, b) of G
      la::gemm(true, false, static_cast<int>(b - a), ia, static_cast<int>(r2), 1.0, E.data() + a, ia, Z.data(), ia, 1.0,
               G.data() + a * na, ia, 1);
    });
    // Y[i][nu][P] = sum_j s_j C[nu][j] Z[i][j][P] -> H[col0 + i]
    Cs.assign(n * r, 0.0);
    for (size_t a = 0; a < n; ++a)
      for (size_t j = 0; j < r; ++j) Cs[a * r + j] = f.s[j] * Call[a * R + f.col0 + j];
    drv::parallel_tasks(r, opt.nthreads, [&](size_t i, drv::ThreadState&) {
      la::gemm(false, false, in, ia, ir, 1.0, Cs.data(), ir, Z.data() + i * r * na, ia, 0.0,
               H.data() + (f.col0 + i) * n * na, ia, 1);
    });
  }
  E.clear();
  E.shrink_to_fit();
  Z.clear();
  Z.shrink_to_fit();

  // ---- (3) three-index pass: w = 2 (x2 off-diagonal) Gamma block = alpha Wl[mu in a] Y[:, nu in b, :]
  detail::coulomb_3c_gradient_weighted(orb, aux, natom, t.data(), opt, [&](size_t i, size_t j, double* w) {
    const ShellView sa = orb.shell(i), sb = orb.shell(j);
    const double alpha = i == j ? 2.0 : 4.0;
    la::gemm(false, false, sa.nfunc, sb.nfunc * ia, iR, alpha, Wl.data() + sa.offset * R, iR,
             H.data() + sb.offset * na, static_cast<int>(n * na), 0.0, w, sb.nfunc * ia, 1);
    return true;
  });
  add(1.0);
  // ---- (4) two-index pass
  detail::coulomb_2c_gradient_matrix(aux, G.data(), natom, t.data(), opt);
  add(-1.0);
}

std::vector<double> ri_jk_gradient(const Basis& orb, const DensityFitter& fit, std::span<const double> D,
                                   std::span<const double> cj, std::span<const double> ck, const ExecOptions& opt) {
  const size_t nn = orb.nbf() * orb.nbf();
  if (nn == 0 ? !D.empty() : D.size() % nn != 0) fail("D.size() is not a multiple of nbf^2");
  const size_t nterm = nn == 0 ? 0 : D.size() / nn;
  if (!cj.empty() && cj.size() != nterm) fail("cj must be empty or have one entry per term");
  if (!ck.empty() && ck.size() != nterm) fail("ck must be empty or have one entry per term");
  int natom = 0;
  for (const Basis* b : {&orb, &fit.aux()})
    for (size_t s = 0; s < b->nshell(); ++s) {
      const int a = b->shell(s).atom;
      if (a < 0) fail("every shell needs Shell::atom >= 0");
      natom = std::max(natom, a + 1);
    }
  auto r = detail::result_buffer({3, static_cast<size_t>(natom)});
  ri_jk_gradient(orb, fit, nterm, D.data(), cj.empty() ? nullptr : cj.data(), ck.empty() ? nullptr : ck.data(), natom,
                 r.data(), opt);
  return r;
}

}  // namespace bite
