// Translation and rotation invariance of every kernel (no libcint; pure mathematical identities).
//
//  * Translation: shifting all centres, all point charges and the multipole origin by one vector leaves
//    every block unchanged (relative 1e-11 of the block maximum).
//  * Rotation (spherical output): within a shell the 2l+1 components mix orthogonally, so the Frobenius
//    norm of the block (for multipole operators: the rotation-invariant norm of the symmetric Cartesian
//    tensor, weighting every component by its multinomial multiplicity) is invariant under a common
//    rotation of centres, charges and multipole origin.
//  * Rotation of blocks of s shells: the values themselves are invariant (multipole order 0 / scalars).
//  * Full transformation law for s and p shells with the explicit (y,z,x) ordering of real Y_1m:
//    block(rotated geometry) = (U_1 (x) U_2 (x) ...) block(original), U = R in (x,y,z) order for
//    cartesian shells / multipole components, R permuted to (y,z,x) for spherical p shells.
#include <doctest.h>

#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/geometry.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

struct Setup {
  OpSpec op;
  std::vector<int> ls;
};

std::vector<PointCharge> random_charges(std::mt19937_64& rng, int n) {
  bite::testing::uniform_real_distribution<double> uq(-2.0, 3.0);
  std::vector<PointCharge> q;
  for (int i = 0; i < n; ++i) q.push_back({uq(rng), random_vec(rng, 3.0)});
  return q;
}

OpSpec make_op(std::mt19937_64& rng, Op op, int order = 0, double omega = 0.0) {
  OpSpec s;
  s.op = op;
  s.order = order;
  s.omega = omega;
  if (op == Op::Nuclear) s.charges = random_charges(rng, 3);
  if (op == Op::Multipole) s.origin = random_vec(rng, 2.0);
  return s;
}

std::vector<Shell> make_shells(std::mt19937_64& rng, const std::vector<int>& ls, double box = 2.0) {
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  std::vector<Shell> sh;
  for (int l : ls) sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}, box));
  return sh;
}

// l-tuples per class (l up to 6 everywhere, a few up to 8)
const std::vector<std::vector<int>> kLs2 = {{0, 0}, {1, 0}, {1, 2}, {3, 5}, {6, 4}, {6, 6}, {8, 2}, {0, 8}};
const std::vector<std::vector<int>> kLs3 = {{0, 0, 0}, {1, 2, 3}, {0, 1, 2}, {4, 3, 6}, {2, 6, 1}, {8, 1, 0}, {0, 0, 8}};
const std::vector<std::vector<int>> kLs4 = {{0, 0, 0, 0}, {1, 0, 2, 1}, {1, 2, 3, 1}, {2, 2, 4, 3}, {6, 0, 1, 2},
                                            {6, 6, 0, 0}, {0, 0, 6, 6}, {8, 0, 1, 0}, {3, 4, 4, 3}};

std::vector<OpSpec> all_ops(std::mt19937_64& rng, bool full_multipole) {
  std::vector<OpSpec> v;
  v.push_back(make_op(rng, Op::Overlap));
  v.push_back(make_op(rng, Op::Kinetic));
  v.push_back(make_op(rng, Op::Nuclear));
  for (int o = 0; o <= (full_multipole ? 4 : 2); ++o) v.push_back(make_op(rng, Op::Multipole, o));
  for (double w : {0.0, 0.3, -0.3}) {
    v.push_back(make_op(rng, Op::Coulomb2c, 0, w));
    v.push_back(make_op(rng, Op::Coulomb3c, 0, w));
    v.push_back(make_op(rng, Op::Coulomb4c, 0, w));
  }
  v.push_back(make_op(rng, Op::Overlap3c));
  return v;
}

const std::vector<std::vector<int>>& ls_for(const OpSpec& op) {
  switch (op.nshells()) {
    case 2: return kLs2;
    case 3: return kLs3;
    default: return kLs4;
  }
}

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

std::string label(const OpSpec& op, const std::vector<int>& ls, Angular ang) {
  std::string s = op.name() + " l=(";
  for (std::size_t i = 0; i < ls.size(); ++i) s += (i ? "," : "") + std::to_string(ls[i]);
  return s + ") " + ang_name(ang);
}

// rotation-invariant norm^2: sum over multipole components with multinomial multiplicity
double invariant_norm(const OpSpec& op, const DVec& out) {
  const std::size_t nc = static_cast<std::size_t>(op.ncomp());
  const std::size_t per = out.size() / nc;
  double s = 0.0;
  for (std::size_t c = 0; c < nc; ++c) {
    double w = 1.0;
    if (op.op == Op::Multipole) {
      int i, j, k;
      cart_powers(op.order, static_cast<int>(c), i, j, k);
      const auto fact = [](int n) { double f = 1; for (int x = 2; x <= n; ++x) f *= x; return f; };
      w = fact(op.order) / (fact(i) * fact(j) * fact(k));
    }
    for (std::size_t x = 0; x < per; ++x) s += w * out[c * per + x] * out[c * per + x];
  }
  return std::sqrt(s);
}

}  // namespace

TEST_CASE("translation invariance: all kernels, both angular types") {
  std::mt19937_64 rng(20240101);
  kernel::Workspace ws;
  int ncase = 0;
  for (const OpSpec& op : all_ops(rng, true))
    for (const auto& ls : ls_for(op))
      for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
        // keep the costly cartesian 4c / very high-l blocks out; spherical covers them
        int L = 0;
        for (int l : ls) L += l;
        if (ang == Angular::Cartesian && op.nshells() == 4 && L > 8) continue;
        const std::vector<Shell> sh = make_shells(rng, ls);
        const Vec3 t = random_vec(rng, 5.0);
        const OpSpec op2 = transformed(op, identity3(), t);
        const Basis b1(sh, ang), b2(transformed(sh, identity3(), t), ang);
        std::vector<std::size_t> idx;
        for (std::size_t i = 0; i < sh.size(); ++i) idx.push_back(i);
        std::vector<ShellView> v1, v2;
        for (std::size_t i : idx) { v1.push_back(b1.shell(i)); v2.push_back(b2.shell(i)); }
        const DVec r1 = evaluate(ws, op, v1, ang), r2 = evaluate(ws, op2, v2, ang);
        expect_close("translation", label(op, ls, ang), r2, r1, 1e-11);
        ++ncase;
      }
  CHECK(ncase > 100);
}

TEST_CASE("rotation invariance: Frobenius norm of spherical blocks (l up to 6/8)") {
  std::mt19937_64 rng(20240102);
  kernel::Workspace ws;
  for (const OpSpec& op : all_ops(rng, true))
    for (const auto& ls : ls_for(op)) {
      const std::vector<Shell> sh = make_shells(rng, ls);
      const Mat3 R = random_rotation(rng);
      REQUIRE(orthogonality_error(R) < 1e-14);
      REQUIRE(std::abs(determinant(R) - 1.0) < 1e-14);
      const Vec3 t = random_vec(rng, 2.0);
      const Basis b1(sh, Angular::Spherical), b2(transformed(sh, R, t), Angular::Spherical);
      std::vector<ShellView> v1, v2;
      for (std::size_t i = 0; i < sh.size(); ++i) { v1.push_back(b1.shell(i)); v2.push_back(b2.shell(i)); }
      const DVec r1 = evaluate(ws, op, v1, Angular::Spherical);
      const DVec r2 = evaluate(ws, transformed(op, R, t), v2, Angular::Spherical);
      const double n1 = invariant_norm(op, r1), n2 = invariant_norm(op, r2);
      expect_close_scalar("rotation Frobenius", label(op, ls, Angular::Spherical), n2, n1, 1e-11, 1e-13);
    }
}

TEST_CASE("rotation invariance: blocks of s shells are invariant (values, not only norms)") {
  std::mt19937_64 rng(20240103);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const OpSpec& op : all_ops(rng, false)) {
      if (op.op == Op::Multipole && op.order > 0) continue;  // moments are tensors, not scalars
      const std::vector<int> ls(static_cast<std::size_t>(op.nshells()), 0);
      for (int rep = 0; rep < 3; ++rep) {
        const std::vector<Shell> sh = make_shells(rng, ls);
        const Mat3 R = random_rotation(rng);
        const Vec3 t = random_vec(rng, 2.0);
        const Basis b1(sh, ang), b2(transformed(sh, R, t), ang);
        std::vector<ShellView> v1, v2;
        for (std::size_t i = 0; i < sh.size(); ++i) { v1.push_back(b1.shell(i)); v2.push_back(b2.shell(i)); }
        const DVec r1 = evaluate(ws, op, v1, ang), r2 = evaluate(ws, transformed(op, R, t), v2, ang);
        expect_close("rotation s-values", label(op, ls, ang), r2, r1, 1e-12);
      }
    }
}

TEST_CASE("rotation: full tensor transformation law for s/p shells ((y,z,x) ordering), all kernels") {
  std::mt19937_64 rng(20240104);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> ul(0, 1);
  int ncase = 0;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const OpSpec& op : all_ops(rng, false))
      for (int rep = 0; rep < 6; ++rep) {
        std::vector<int> ls(static_cast<std::size_t>(op.nshells()));
        for (int& l : ls) l = ul(rng);
        if (rep == 0) std::fill(ls.begin(), ls.end(), 1);  // all-p class always present
        const std::vector<Shell> sh = make_shells(rng, ls);
        const Mat3 R = random_rotation(rng);
        const Vec3 t = random_vec(rng, 2.0);
        const Basis b1(sh, ang), b2(transformed(sh, R, t), ang);
        std::vector<ShellView> v1, v2;
        for (std::size_t i = 0; i < sh.size(); ++i) { v1.push_back(b1.shell(i)); v2.push_back(b2.shell(i)); }
        const DVec r1 = evaluate(ws, op, v1, ang);
        const DVec r2 = evaluate(ws, transformed(op, R, t), v2, ang);
        // original block transformed along every axis; the translation t does not enter the law
        // except through the (already translated) operator data
        DVec pred = r1;
        const std::vector<std::size_t> dims = op_dims(op, v1, ang);
        const std::vector<DVec> U = rotation_factors(op, v1, ang, R);
        REQUIRE(U.size() == dims.size());
        for (std::size_t ax = 0; ax < dims.size(); ++ax) pred = apply_along_axis(pred, dims, ax, U[ax]);
        expect_close("rotation tensor law", label(op, ls, ang), r2, pred, 1e-11);
        ++ncase;
      }
  CHECK(ncase > 100);
}

TEST_CASE("invariance: report tolerances") {
  report_worst("invariance");
  CHECK(true);
}
