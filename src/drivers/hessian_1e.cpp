// overlap_hessian / kinetic_hessian (bite/hessians.hpp): second derivatives of sum_mn W_mn S_mn and
// sum_mn D_mn T_mn with respect to atom positions. Per shell pair on two different atoms one kernel call gives
// the six AA components (kernel::overlap_hess / kinetic_hess); the weights are contracted at once and the
// atom-pair accumulator (hessian_2c.hpp) places h, -h by translational invariance.
// nuclear_hessian: three centres (A, B and every charge), so contributions land on arbitrary atom pairs; shell pairs
// are cut into fixed chunks with one Hessian buffer each (hessian_accum.hpp), kernel::nuclear_hess_contracted gives
// AA (all charges), AC_k and CC_k, and translational invariance per charge (A + B + C_k = 0) the rest:
//     BC_k = -(AC_k + CC_k),   AB = -(AA + sum_k AC_k),   BB = AA + sum_k (AC_k + AC_k^T + CC_k).
// Pairs on one atom a (A and B move together): H[a a] += CC_k, H[c c] += CC_k, H[a c] = H[c a]^T -= CC_k for the
// atom c of charge k (nothing if c == a).
#include "bite/hessians.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/hessian_2c.hpp"
#include "drivers/hessian_accum.hpp"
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

void nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                     std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt) {
  const char* what = "nuclear_hessian";
  check_hessian_input(basis, natom, D, out, what);
  const size_t nq = charges.size();
  if (!charge_atom.empty() && charge_atom.size() != nq)
    throw std::invalid_argument("bite::nuclear_hessian: charge_atom must be empty or have one entry per charge");
  std::vector<int> qa(nq);
  for (size_t k = 0; k < nq; ++k) {
    qa[k] = charge_atom.empty() ? static_cast<int>(k) : charge_atom[k];
    if (qa[k] < -1 || qa[k] >= natom)
      throw std::invalid_argument("bite::nuclear_hessian: charge atom index of charge " + std::to_string(k) +
                                  " outside [-1, natom)");
  }
  const size_t n = basis.nbf(), ns = basis.nshell();
  const Angular ang = basis.angular();
  size_t nqz = 0;
  for (const PointCharge& c : charges) nqz += c.charge != 0.0 ? 1 : 0;
  // work items: shell pairs i >= j in basis order; estimated cost ~ primitive pairs x Hermite size x charges
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  if (nqz > 0) {
    items.reserve(ns * (ns + 1) / 2);
    cost.reserve(ns * (ns + 1) / 2);
    for (size_t i = 0; i < ns; ++i)
      for (size_t j = 0; j <= i; ++j) {
        const ShellView a = basis.shell(i), b = basis.shell(j);
        const int L = a.l + b.l + 2;
        const double nh = (L + 1) * (L + 2) * (L + 3) / 6.0;
        items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
        cost.push_back(a.nprim * b.nprim * nh * static_cast<double>(nqz) * (a.atom != b.atom ? 3.0 : 1.0));
      }
  }
  drv::HessianAccumulator acc(natom, cost);
  drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ch, drv::ThreadState& st) {
    double* s = acc.slot(ch);
    for (size_t it = acc.begin(ch); it < acc.end(ch); ++it) {
      const size_t i = items[it].first, j = items[it].second;
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc);
      const bool diag = i == j;
      std::vector<double>& w = st.w;
      w.resize(di * dj);
      double wmax = 0.0;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = a.offset + x, nu = b.offset + y;
          const double v = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
          w[x * dj + y] = v;
          wmax = std::max(wmax, std::abs(v));
        }
      if (wmax == 0.0) continue;
      const bool full = a.atom != b.atom;
      st.blk.resize(15 * nq);
      double* ac = st.blk.data();
      double* cc = ac + 9 * nq;
      double aa[6];
      kernel::nuclear_hess_contracted(a, b, ang, w.data(), charges, full, st.ws, aa, ac, cc);
      auto sym = [](const double* c6, double m, double* b9) {
        for (int u = 0; u < 3; ++u)
          for (int v = 0; v < 3; ++v) b9[3 * u + v] = m * c6[drv::kHessSym[u][v]];
      };
      double blk[9], neg[9];
      if (!full) {
        for (size_t k = 0; k < nq; ++k) {
          if (charges[k].charge == 0.0 || qa[k] == a.atom) continue;
          sym(cc + 6 * k, 1.0, blk);
          acc.add_self(s, a.atom, blk);
          if (qa[k] < 0) continue;
          acc.add_self(s, qa[k], blk);
          sym(cc + 6 * k, -1.0, neg);
          acc.add_pair(s, a.atom, qa[k], neg);
        }
        continue;
      }
      double sac[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, scc[6] = {0, 0, 0, 0, 0, 0};
      for (size_t k = 0; k < nq; ++k) {
        for (int e = 0; e < 9; ++e) sac[e] += ac[9 * k + static_cast<size_t>(e)];
        for (int e = 0; e < 6; ++e) scc[e] += cc[6 * k + static_cast<size_t>(e)];
      }
      double AA[9], CC[9], AB[9], BB[9];
      sym(aa, 1.0, AA);
      sym(scc, 1.0, CC);
      for (int u = 0; u < 3; ++u)
        for (int v = 0; v < 3; ++v) {
          AB[3 * u + v] = -(AA[3 * u + v] + sac[3 * u + v]);
          BB[3 * u + v] = AA[3 * u + v] + sac[3 * u + v] + sac[3 * v + u] + CC[3 * u + v];
        }
      acc.add_self(s, a.atom, AA);
      acc.add_self(s, b.atom, BB);
      acc.add_pair(s, a.atom, b.atom, AB);
      for (size_t k = 0; k < nq; ++k) {
        if (charges[k].charge == 0.0 || qa[k] < 0) continue;
        const double* AC = ac + 9 * k;
        sym(cc + 6 * k, 1.0, blk);
        for (int e = 0; e < 9; ++e) neg[e] = -(AC[e] + blk[e]);  // BC_k
        acc.add_pair(s, a.atom, qa[k], AC);
        acc.add_pair(s, b.atom, qa[k], neg);
        acc.add_self(s, qa[k], blk);
      }
    }
  });
  acc.finish(out, opt.nthreads);
}

std::vector<double> nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges,
                                    std::span<const double> D, std::span<const int> charge_atom,
                                    const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf())
    throw std::invalid_argument("bite::nuclear_hessian: D must have nbf x nbf elements");
  int na = natom_of(basis, "nuclear_hessian");
  if (charge_atom.empty())
    na = std::max(na, static_cast<int>(charges.size()));
  else
    for (int a : charge_atom) na = std::max(na, a + 1);
  auto r = detail::result_buffer({static_cast<size_t>(3 * na), static_cast<size_t>(3 * na)});
  nuclear_hessian(basis, charges, D.data(), charge_atom, na, r.data(), opt);
  return r;
}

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
