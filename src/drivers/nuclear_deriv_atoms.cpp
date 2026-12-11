// nuclear_deriv_atoms (bite/hessians.hpp): per-atom first-derivative matrices of the nuclear attraction,
//     out[k][x][mu][nu] = d V_mn / dR_{atoms[k], x},   V = -sum_c q_c / |r - C_c|,
// with every centre on the atom moving (function centres through Shell::atom, charge c through charge_atom[c]).
// Per shell pair (i >= j) one kernel call (kernel::nuclear_deriv_groups) gives dV/dA (all charges) and, for every
// listed atom with charges, the summed charge derivative dV/dC of the charges on that atom (one group each). A pair
// with no shell on a listed atom needs only the charges on listed atoms (no dA): calls with few atoms are cheap.
// The B derivative follows from translational invariance, dB = -(dA + dC_all), with dC_all the charge derivative
// summed over every charge (one more column, computed when a shell of the pair sits on a listed atom). Pairs on one
// atom T (A and B move together): V^T = dC_T - dC_all; V^U = dC_U for every other listed atom U.
// Every output element belongs to exactly one shell pair and is written once (no reduction): bit-identical for
// every thread count. Each block depends only on its own atom (never on which other atoms are listed): a subset
// gives the same doubles as the full list. Diagonal shell blocks are symmetrised, off-diagonal ones written to both
// triangles.
#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"

namespace bite {

using std::size_t;

void nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges, std::span<const int> charge_atom,
                         std::span<const int> atoms, double* out, const ExecOptions& opt) {
  const size_t n = basis.nbf(), ns = basis.nshell(), nq = charges.size(), K = atoms.size();
  for (size_t i = 0; i < ns; ++i) {
    const ShellView v = basis.shell(i);
    if (v.atom < 0)
      throw std::invalid_argument("bite::nuclear_deriv_atoms: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (v.l > kernel::deriv_max_l)
      throw std::invalid_argument("bite::nuclear_deriv_atoms: derivatives need shells with l <= " +
                                  std::to_string(kernel::deriv_max_l));
  }
  if (!charge_atom.empty() && charge_atom.size() != nq)
    throw std::invalid_argument("bite::nuclear_deriv_atoms: charge_atom must be empty or have one entry per charge");
  std::vector<int> qa(nq);
  for (size_t c = 0; c < nq; ++c) {
    qa[c] = charge_atom.empty() ? static_cast<int>(c) : charge_atom[c];
    if (qa[c] < -1)
      throw std::invalid_argument("bite::nuclear_deriv_atoms: charge atom index of charge " + std::to_string(c) +
                                  " below -1");
  }
  for (size_t k = 0; k < K; ++k)
    if (atoms[k] < 0)
      throw std::invalid_argument("bite::nuclear_deriv_atoms: atoms[" + std::to_string(k) + "] is negative");
  if (K == 0 || n == 0) return;
  if (out == nullptr) throw std::invalid_argument("bite::nuclear_deriv_atoms: out is null");

  // distinct listed atoms (slots); slot of each output index k
  std::vector<int> uat(atoms.begin(), atoms.end());
  std::sort(uat.begin(), uat.end());
  uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
  const int U = static_cast<int>(uat.size());
  auto slot_of = [&](int atom) -> int {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  };
  std::vector<int> kslot(K);
  for (size_t k = 0; k < K; ++k) kslot[k] = slot_of(atoms[k]);
  // charge groups: one per listed atom that carries a non-zero charge (group[c] = -1: in no group)
  std::vector<int> ugroup(static_cast<size_t>(U), -1);
  std::vector<int> group(nq, -1);
  int ng = 0;
  bool have_charge = false;
  for (size_t c = 0; c < nq; ++c) {
    if (charges[c].charge == 0.0) continue;
    have_charge = true;
    const int u = qa[c] >= 0 ? slot_of(qa[c]) : -1;
    if (u < 0) continue;
    if (ugroup[static_cast<size_t>(u)] < 0) ugroup[static_cast<size_t>(u)] = ng++;
    group[c] = ugroup[static_cast<size_t>(u)];
  }

  // work items: shell pairs i >= j, largest estimated cost first
  const Angular ang = basis.angular();
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  cost.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const int L = a.l + b.l + 1;
      const double nh = (L + 1) * (L + 2) * (L + 3) / 6.0;
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      cost.push_back(a.nprim * b.nprim * nh * (static_cast<double>(nq) + 3.0 * a.nfunc * b.nfunc * (ng + 1)));
    }
  std::vector<size_t> order(items.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return cost[x] > cost[y]; });

  const size_t nn = n * n;
  drv::parallel_tasks(order.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = items[order[t]].first, j = items[order[t]].second;
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    const int ua = slot_of(a.atom), ub = slot_of(b.atom);
    const bool same = a.atom == b.atom;
    // X[u][x][f][f']: block of listed atom u
    st.buf.assign(static_cast<size_t>(U) * 3 * blk, 0.0);
    double* X = st.buf.data();
    const bool with_all = ua >= 0 || ub >= 0;
    if (have_charge && (ng > 0 || with_all)) {
      const int ncol = ng + (with_all ? 1 : 0);
      st.blk.resize(3 * blk * static_cast<size_t>(1 + ncol));
      double* dA = st.blk.data();
      double* dC = dA + 3 * blk;
      const double* dCall = dC + static_cast<size_t>(ng) * 3 * blk;  // valid if with_all
      kernel::Workspace::Scope scope(st.pair_ws);
      const kernel::DerivPair pd = kernel::make_deriv_pair(a, b, ang, kernel::kPairNeedA, st.pair_ws);
      kernel::nuclear_deriv_groups(pd, charges, group.data(), ng, with_all, st.ws, dA, dC);
      for (int u = 0; u < U; ++u) {
        const int g = ugroup[static_cast<size_t>(u)];
        if (g < 0) continue;
        const double* s = dC + static_cast<size_t>(g) * 3 * blk;
        std::copy(s, s + 3 * blk, X + static_cast<size_t>(u) * 3 * blk);
      }
      if (same) {
        if (ua >= 0) {  // V^T = dA + dB + dC_T = dC_T - dC_all  (x holds dC_T or zeros)
          double* x = X + static_cast<size_t>(ua) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] -= dCall[e];
        }
      } else {
        if (ua >= 0) {
          double* x = X + static_cast<size_t>(ua) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] += dA[e];
        }
        if (ub >= 0) {  // dB = -(dA + dC_all)
          double* x = X + static_cast<size_t>(ub) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] -= dA[e] + dCall[e];
        }
      }
    }
    const bool diag = i == j;
    for (size_t k = 0; k < K; ++k) {
      const double* xk = X + static_cast<size_t>(kslot[k]) * 3 * blk;
      for (size_t c = 0; c < 3; ++c) {
        double* o = out + (3 * k + c) * nn;
        const double* xb = xk + c * blk;
        for (size_t f = 0; f < di; ++f) {
          const size_t mu = a.offset + f;
          for (size_t h = 0; h < dj; ++h) {
            const size_t nu = b.offset + h;
            const double v = diag ? 0.5 * (xb[f * dj + h] + xb[h * dj + f]) : xb[f * dj + h];
            o[mu * n + nu] = v;
            o[nu * n + mu] = v;
          }
        }
      }
    }
  });
}

std::vector<double> nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges,
                                        std::span<const int> charge_atom, std::span<const int> atoms,
                                        const ExecOptions& opt) {
  auto r = detail::result_buffer({atoms.size(), 3, basis.nbf(), basis.nbf()});
  nuclear_deriv_atoms(basis, charges, charge_atom, atoms, r.data(), opt);
  return r;
}

}  // namespace bite
