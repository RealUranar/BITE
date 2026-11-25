// Permutational symmetries of the kernels on distinct random shells (different l, nprim, ncontr):
//   S, T, V, multipoles, (a|b):  block(a,b) = block(b,a)^T (per operator component)
//   (ab|c) = (ba|c);  <abc> invariant under all 6 permutations;  (ab|cd) 8-fold.
// Tolerance: 1e-12 relative to the block maximum (the exchanged evaluation uses the same primitives in
// a different order, so only rounding differences remain).
#include <doctest.h>

#include <random>
#include <string>
#include <vector>

#include "common/geometry.hpp"
#include "integrals/kernels.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

struct Spec {
  int l, np, nc;
};

std::vector<Shell> make(std::mt19937_64& rng, const std::vector<Spec>& sp) {
  std::vector<Shell> v;
  for (const Spec& s : sp) v.push_back(random_shell(rng, s.l, s.np, s.nc, 2.0));
  return v;
}

std::string label(const OpSpec& op, const std::vector<Spec>& sp, Angular ang) {
  std::string s = op.name() + " (l,np,nc)=";
  for (const Spec& x : sp) s += "(" + std::to_string(x.l) + "," + std::to_string(x.np) + "," + std::to_string(x.nc) + ")";
  return s + " " + ang_name(ang);
}

OpSpec mk(Op op, int order = 0, double omega = 0.0) {
  OpSpec s;
  s.op = op;
  s.order = order;
  s.omega = omega;
  return s;
}

// Compares evaluate(op, shells permuted by `perm`) with the axis-permuted base block.
// perm refers to the shell positions (0..n-1); operator components (multipole) stay first.
void check_perm(kernel::Workspace& ws, const OpSpec& op, const Basis& b, const std::vector<int>& perm, Angular ang,
                const std::string& lab, const char* group) {
  const std::size_t n = static_cast<std::size_t>(op.nshells());
  std::vector<ShellView> base, pv;
  for (std::size_t i = 0; i < n; ++i) base.push_back(b.shell(i));
  for (int p : perm) pv.push_back(b.shell(static_cast<std::size_t>(p)));
  const DVec r0 = evaluate(ws, op, base, ang), r1 = evaluate(ws, op, pv, ang);
  std::vector<int> full;
  if (op.op == Op::Multipole) full.push_back(0);
  for (int p : perm) full.push_back(p + (op.op == Op::Multipole ? 1 : 0));
  // r1[y] = r0[x] with y[k] = x[full[k]]: permute r0 and compare
  const DVec expect = permute_axes(r0, op_dims(op, base, ang), full);
  expect_close(group, lab, r1, expect, 1e-12);
}

}  // namespace

TEST_CASE("symmetry: two-index operators (S, T, V, multipoles, (a|b))") {
  std::mt19937_64 rng(777);
  kernel::Workspace ws;
  const std::vector<std::vector<Spec>> classes = {{{1, 2, 2}, {3, 3, 1}}, {{0, 3, 2}, {2, 1, 3}}, {{6, 2, 1}, {4, 2, 2}},
                                                  {{5, 1, 2}, {0, 2, 1}}, {{8, 1, 1}, {2, 2, 2}}, {{2, 2, 2}, {2, 2, 2}}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& cls : classes) {
      std::vector<OpSpec> ops = {mk(Op::Overlap), mk(Op::Kinetic), mk(Op::Nuclear)};
      ops[2].charges = {{1.5, {0.3, -0.2, 0.9}}, {-0.7, {1.0, 1.2, -0.4}}, {2.0, {-1.0, 0.1, 0.2}}};
      for (int o = 0; o <= 4; ++o) {
        OpSpec m = mk(Op::Multipole, o);
        m.origin = {0.4, -0.3, 0.7};
        ops.push_back(m);
      }
      for (double w : {0.0, 0.25, -0.25}) ops.push_back(mk(Op::Coulomb2c, 0, w));
      const Basis b(make(rng, cls), ang);
      for (const OpSpec& op : ops) check_perm(ws, op, b, {1, 0}, ang, label(op, cls, ang), "symmetry 2-index");
    }
}

TEST_CASE("symmetry: three-index operators (ab|c) = (ba|c), <abc> 6-fold") {
  std::mt19937_64 rng(778);
  kernel::Workspace ws;
  const std::vector<std::vector<Spec>> classes = {{{1, 2, 2}, {3, 1, 1}, {2, 2, 3}}, {{0, 3, 2}, {2, 1, 3}, {5, 1, 1}},
                                                  {{6, 1, 1}, {4, 1, 2}, {0, 2, 2}}, {{2, 2, 1}, {0, 1, 2}, {8, 1, 1}},
                                                  {{3, 2, 2}, {3, 2, 2}, {1, 2, 2}}};
  const std::vector<std::vector<int>> perms6 = {{0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& cls : classes) {
      const Basis b(make(rng, cls), ang);
      for (double w : {0.0, 0.25, -0.25}) {
        const OpSpec op = mk(Op::Coulomb3c, 0, w);
        check_perm(ws, op, b, {1, 0, 2}, ang, label(op, cls, ang), "symmetry (ab|c)");
      }
      const OpSpec o3 = mk(Op::Overlap3c);
      for (const auto& p : perms6) check_perm(ws, o3, b, p, ang, label(o3, cls, ang), "symmetry <abc>");
    }
}

TEST_CASE("symmetry: (ab|cd) 8-fold, distinct and repeated shells") {
  std::mt19937_64 rng(779);
  kernel::Workspace ws;
  const std::vector<std::vector<Spec>> classes = {{{1, 2, 2}, {3, 1, 1}, {2, 2, 1}, {0, 2, 3}},
                                                  {{0, 3, 2}, {2, 1, 2}, {1, 1, 1}, {4, 2, 1}},
                                                  {{5, 1, 1}, {0, 2, 2}, {3, 1, 2}, {1, 2, 1}},
                                                  {{2, 2, 2}, {2, 1, 1}, {0, 1, 2}, {2, 2, 1}},
                                                  {{6, 1, 1}, {1, 1, 2}, {0, 1, 1}, {4, 1, 1}}};
  const std::vector<std::vector<int>> perms8 = {{1, 0, 2, 3}, {0, 1, 3, 2}, {1, 0, 3, 2},
                                                {2, 3, 0, 1}, {3, 2, 0, 1}, {2, 3, 1, 0}, {3, 2, 1, 0}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const auto& cls : classes) {
      const Basis b(make(rng, cls), ang);
      for (double w : {0.0, 0.25, -0.25}) {
        const OpSpec op = mk(Op::Coulomb4c, 0, w);
        for (const auto& p : perms8) check_perm(ws, op, b, p, ang, label(op, cls, ang), "symmetry (ab|cd)");
      }
    }
  // identical shells in several slots: (aa|bb) = (bb|aa), (ab|ab) = (ba|ba) = (ab|ba)^... all within the 8-fold group,
  // exercised through a basis in which two or more slots refer to the same shell.
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b(make(rng, {{2, 2, 2}, {3, 1, 1}}), ang);
    const OpSpec op = mk(Op::Coulomb4c);
    std::vector<ShellView> v = {b.shell(0), b.shell(1), b.shell(0), b.shell(1)};  // (ab|ab)
    const DVec r = evaluate(ws, op, v, ang);
    const std::size_t da = bdim(v[0], ang), db = bdim(v[1], ang);
    // pair-symmetry: (ij|kl) = (kl|ij) with the pair (ab) = (ab): element (i,j,k,l) = (k,l,i,j)
    double dev = 0.0;
    for (std::size_t i = 0; i < da; ++i)
      for (std::size_t j = 0; j < db; ++j)
        for (std::size_t k = 0; k < da; ++k)
          for (std::size_t l = 0; l < db; ++l)
            dev = std::max(dev, std::abs(r[((i * db + j) * da + k) * db + l] - r[((k * db + l) * da + i) * db + j]));
    note_worst("symmetry (ab|ab) pair exchange", dev / max_abs(r));
    CHECK(dev <= 1e-12 * max_abs(r));
  }
}

TEST_CASE("symmetry: report tolerances") {
  report_worst("symmetry");
  CHECK(true);
}
