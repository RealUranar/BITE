// coulomb_3c_hessian (bite/hessians.hpp): sum_{mn P} D_mn c_P d^2 (mn|P) / dR_A dR_B (RI-J term).
//
// Work: orbital shell pairs (i, j <= i) with the symmetrised density block (D_mn + D_nm off the diagonal, as
// coulomb_3c_gradient); accumulator items are the rows i, cut into fixed chunks of about equal estimated cost.
// Per pair the density is contracted into the second-derivative bra once (kernel::contract_hess_bra: DE, DEA,
// DEAA), then one contracted kernel call per auxiliary shell (coefficients contracted into the ket before the
// gather) gives AA, AC and CC; translational invariance gives the rest:
//     AB = -(AA + AC),   BC = -(AC + CC),   BB = AA + AC + AC^T + CC         (A: shell i, B: shell j, C: aux)
// Triples with all three centres on one atom contribute nothing and are skipped. No screening (every triple is
// computed; opt.screening is ignored as in every Hessian helper). Accumulation: fixed chunks of
// drv::HessianAccumulator, bit-identical for every thread count.
// Memory: the accumulator's chunk buffers (capped there) and, per thread, the pair's contracted bra
// (nprim x (nherm(L) + 3 nherm(L+1) + 6 nherm(L+2)) doubles) in the existing workspaces.
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/parallel.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/pair_data.hpp"

namespace bite {
namespace {

using std::size_t;

void require_ptr(const void* p, size_t n, const char* what) {
  if (n != 0 && p == nullptr) throw std::invalid_argument(std::string("bite::coulomb_3c_hessian: ") + what + " is null");
}

void check_shells(const Basis& b, int natom, const char* which) {
  if (natom < 0) throw std::invalid_argument("bite: natom must be >= 0");
  for (size_t i = 0; i < b.nshell(); ++i) {
    const ShellView v = b.shell(i);
    if (v.atom < 0)
      throw std::invalid_argument(std::string("bite: coulomb_3c hessian: ") + which + " shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (v.atom >= natom)
      throw std::invalid_argument(std::string("bite: coulomb_3c hessian: ") + which + " shell " + std::to_string(i) +
                                  " atom index " + std::to_string(v.atom) + " >= natom");
    if (v.l > kernel::hess_max_l)
      throw std::invalid_argument("bite: second derivatives need shells with l <= " +
                                  std::to_string(kernel::hess_max_l));
  }
}

}  // namespace

void coulomb_3c_hessian(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom, double* out,
                        const ExecOptions& opt) {
  if (orb.angular() != aux.angular())
    throw std::invalid_argument("bite::coulomb_3c_hessian: orb and aux must have the same Angular type");
  check_shells(orb, natom, "orbital");
  check_shells(aux, natom, "auxiliary");
  const size_t n = orb.nbf(), m = aux.nbf(), no = orb.nshell(), nx = aux.nshell(), n3 = 3 * static_cast<size_t>(natom);
  require_ptr(D, n * n, "D");
  require_ptr(c, m, "c");
  require_ptr(out, n3 * n3, "out");
  const Angular ang = orb.angular();
  std::vector<ShellView> vo(no), vx(nx);
  for (size_t k = 0; k < no; ++k) vo[k] = orb.shell(k);
  for (size_t k = 0; k < nx; ++k) vx[k] = aux.shell(k);
  // items: rows i (shell i with every partner j <= i), estimated cost c_i sum_{j <= i} c_j (the aux sum is common)
  std::vector<double> cost(no, 0.0);
  {
    double s = 0.0;
    for (size_t i = 0; i < no; ++i) {
      const double ci = drv::shell_cost(vo[i]);
      s += ci;
      cost[i] = ci * s;
    }
  }
  drv::HessianAccumulator acc(natom, cost);
  if (acc.nchunk() > 0 && nx > 0) {
    // one-centre data of every auxiliary shell (one arena per build chunk; thread-count independent content)
    const size_t nbuild = std::min<size_t>(nx, 64);
    std::vector<drv::PooledArena> arena(nbuild);
    std::vector<kernel::ShellPairData> one(nx);
    drv::parallel_tasks(nbuild, opt.nthreads, [&](size_t t, drv::ThreadState&) {
      for (size_t k = t; k < nx; k += nbuild) one[k] = kernel::make_one_centre_data(vx[k], ang, *arena[t]);
    });
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ck, drv::ThreadState& st) {
      double* slot = acc.slot(ck);
      for (size_t i = acc.begin(ck); i < acc.end(ck); ++i) {
        const ShellView& sa = vo[i];
        const size_t di = static_cast<size_t>(sa.nfunc);
        for (size_t j = 0; j <= i; ++j) {
          const ShellView& sb = vo[j];
          const size_t dj = static_cast<size_t>(sb.nfunc);
          const bool diag = i == j;
          // symmetrised density weights of the pair block; an all-zero block contributes nothing
          st.w.resize(di * dj);
          bool any = false;
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) {
              const size_t mu = sa.offset + x, nu = sb.offset + y;
              const double w = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
              st.w[x * dj + y] = w;
              any = any || w != 0.0;
            }
          if (!any) continue;
          kernel::Workspace::Scope scope(st.pair_ws);
          const kernel::ShellPairData base =
              kernel::make_shell_pair_data(sa, sb, ang, st.pair_ws, kernel::kPairThreshold, false);
          const kernel::ContractedHessBra cb = kernel::contract_hess_bra(base, sa, sb, st.w.data(), st.pair_ws);
          const int A = sa.atom, B = sb.atom;
          for (size_t k = 0; k < nx; ++k) {
            const int C = vx[k].atom;
            if (A == B && B == C) continue;  // all centres on one atom: zero by translational invariance
            double aa[6] = {0, 0, 0, 0, 0, 0}, ac[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, cc[6] = {0, 0, 0, 0, 0, 0};
            kernel::coulomb_3c_hess_contracted(cb, one[k], c + vx[k].offset, opt.omega, st.ws, aa, ac, cc);
            const double AA[9] = {aa[0], aa[1], aa[2], aa[1], aa[3], aa[4], aa[2], aa[4], aa[5]};
            const double CC[9] = {cc[0], cc[1], cc[2], cc[1], cc[3], cc[4], cc[2], cc[4], cc[5]};
            double AB[9], BC[9], BB[9];
            for (int x = 0; x < 3; ++x)
              for (int y = 0; y < 3; ++y) {
                const int e = 3 * x + y;
                AB[e] = -(AA[e] + ac[e]);
                BC[e] = -(ac[e] + CC[e]);
                BB[e] = AA[e] + ac[e] + ac[3 * y + x] + CC[e];
              }
            acc.add_self(slot, A, AA);
            acc.add_self(slot, B, BB);
            acc.add_self(slot, C, CC);
            acc.add_pair(slot, A, B, AB);
            acc.add_pair(slot, A, C, ac);
            acc.add_pair(slot, B, C, BC);
          }
        }
      }
    });
  } else if (acc.nchunk() > 0) {
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ck, drv::ThreadState&) { (void)acc.slot(ck); });
  }
  acc.finish(out, opt.nthreads);
}

std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, std::span<const double> D,
                                       std::span<const double> c, const ExecOptions& opt) {
  if (D.size() != orb.nbf() * orb.nbf() || c.size() != aux.nbf())
    throw std::invalid_argument("bite: coulomb_3c_hessian: D / c has the wrong size");
  int na = 0;
  for (const Basis* b : {&orb, &aux})
    for (size_t i = 0; i < b->nshell(); ++i) {
      const int a = b->shell(i).atom;
      if (a < 0) throw std::invalid_argument("bite: hessian helpers need Shell::atom >= 0 on every shell");
      na = std::max(na, a + 1);
    }
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_3c_hessian(orb, aux, D.data(), c.data(), na, r.data(), opt);
  return r;
}

}  // namespace bite
