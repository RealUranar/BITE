// Positivity and bounds that the screening machinery will rely on.
//
//  * overlap and kinetic matrices of a linearly independent random basis are positive definite;
//  * the two-centre Coulomb matrix (P|Q) is positive definite; so is the matrix of the erf-attenuated
//    (long-range, Fourier transform 4 pi e^{-k^2/4w^2}/k^2 > 0) and the erfc-attenuated (short-range,
//    4 pi (1 - e^{-k^2/4w^2})/k^2 > 0) operator -- all three kernels are positive definite operators;
//  * the (ab|cd) supermatrix over all basis-function pairs (a Gram matrix of pair densities) is positive
//    semidefinite for the same three operators (eigenvalues >= -1e-10 max eigenvalue);
//  * Cauchy-Schwarz inequalities |(ab|cd)|^2 <= (ab|ab)(cd|cd) and |(ab|P)|^2 <= (ab|ab)(P|P),
//    element-wise, hold for every positive-definite operator, i.e. for 1/r as well as for the
//    erf-attenuated (long-range) and the erfc-attenuated (short-range) operators.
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

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

struct Spec {
  int l, np, nc;
};

Basis make_basis(std::mt19937_64& rng, const std::vector<Spec>& sp, Angular ang, double box = 2.0) {
  std::vector<Shell> v;
  for (const Spec& s : sp) v.push_back(random_shell(rng, s.l, s.np, s.nc, box));
  return Basis(std::move(v), ang);
}

// n x n matrix of a two-index operator over all basis functions
DVec assemble2(kernel::Workspace& ws, const Basis& b, Op op, double omega = 0.0) {
  const Angular ang = b.angular();
  const std::size_t n = b.nbf();
  DVec M(n * n, 0.0);
  OpSpec spec;
  spec.op = op;
  spec.omega = omega;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const DVec blk = evaluate(ws, spec, b, {i, j});
      const ShellView si = b.shell(i), sj = b.shell(j);
      const std::size_t di = bdim(si, ang), dj = bdim(sj, ang);
      for (std::size_t x = 0; x < di; ++x)
        for (std::size_t y = 0; y < dj; ++y) M[(si.offset + x) * n + sj.offset + y] = blk[x * dj + y];
    }
  return M;
}

// (n^2) x (n^2) supermatrix S[(ij),(kl)] = (ij|kl)
DVec assemble_super(kernel::Workspace& ws, const Basis& b, double omega) {
  const Angular ang = b.angular();
  const std::size_t n = b.nbf(), N = n * n;
  DVec M(N * N, 0.0);
  OpSpec spec;
  spec.op = Op::Coulomb4c;
  spec.omega = omega;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j)
      for (std::size_t k = 0; k < b.nshell(); ++k)
        for (std::size_t l = 0; l < b.nshell(); ++l) {
          const DVec blk = evaluate(ws, spec, b, {i, j, k, l});
          const ShellView s[4] = {b.shell(i), b.shell(j), b.shell(k), b.shell(l)};
          const std::size_t d[4] = {bdim(s[0], ang), bdim(s[1], ang), bdim(s[2], ang), bdim(s[3], ang)};
          for (std::size_t a = 0; a < d[0]; ++a)
            for (std::size_t bb = 0; bb < d[1]; ++bb)
              for (std::size_t c = 0; c < d[2]; ++c)
                for (std::size_t e = 0; e < d[3]; ++e)
                  M[((s[0].offset + a) * n + s[1].offset + bb) * N + (s[2].offset + c) * n + s[3].offset + e] =
                      blk[((a * d[1] + bb) * d[2] + c) * d[3] + e];
        }
  return M;
}

void check_symmetric(const std::string& what, const DVec& M, int n) {
  double d = 0.0;
  const std::size_t N = static_cast<std::size_t>(n);
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < i; ++j) d = std::max(d, std::abs(M[i * N + j] - M[j * N + i]));
  note_worst("matrix symmetry", d / max_abs(M));
  INFO(what << ": asymmetry " << d);
  CHECK(d <= 1e-12 * max_abs(M));
}

void check_pd(const std::string& what, const DVec& M, int n, double omega_info = 0.0) {
  (void)omega_info;
  double minpiv = 0.0;
  const bool ok = cholesky_pd(M, n, &minpiv);
  const DVec ev = sym_eigenvalues(M, n);
  INFO(what << ": Cholesky ok=" << ok << ", min pivot ratio " << minpiv << ", lambda_min " << ev.front() << ", lambda_max "
            << ev.back());
  CHECK(ok);
  CHECK(ev.front() > 0.0);
}

}  // namespace

TEST_CASE("positivity: overlap and kinetic matrices of random bases are positive definite") {
  std::mt19937_64 rng(90001);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int rep = 0; rep < 3; ++rep) {
      // nprim >= ncontr keeps every shell's contracted functions linearly independent
      const Basis b = make_basis(rng, {{0, 3, 2}, {0, 2, 1}, {1, 3, 2}, {1, 2, 1}, {2, 3, 2}, {3, 2, 2}, {4, 2, 1}, {6, 2, 1}}, ang, 2.5);
      const int n = static_cast<int>(b.nbf());
      const DVec S = assemble2(ws, b, Op::Overlap), T = assemble2(ws, b, Op::Kinetic);
      const std::string lab = std::string(ang_name(ang)) + " rep " + std::to_string(rep);
      check_symmetric("S " + lab, S, n);
      check_symmetric("T " + lab, T, n);
      check_pd("S " + lab, S, n);
      check_pd("T " + lab, T, n);
      // unit-normalised shells: all diagonal overlaps of spherical bases are exactly 1
      if (ang == Angular::Spherical)
        for (int i = 0; i < n; ++i) expect_close_scalar("unit self-overlap", lab, S[static_cast<std::size_t>(i * n + i)], 1.0, 1e-12);
    }
}

TEST_CASE("positivity: (P|Q) is positive definite for 1/r, erf and erfc operators") {
  std::mt19937_64 rng(90002);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.0, 0.4, -0.4, 3.0, -3.0}) {
      // (cartesian shells of high l are numerically ill-conditioned as a set: keep them to l <= 4)
      const Basis b = ang == Angular::Spherical
                          ? make_basis(rng, {{0, 2, 2}, {0, 1, 1}, {1, 2, 1}, {2, 2, 2}, {3, 1, 1}, {4, 2, 1}, {5, 1, 1}, {6, 2, 2}}, ang, 2.5)
                          : make_basis(rng, {{0, 2, 2}, {0, 1, 1}, {1, 2, 1}, {2, 2, 2}, {3, 1, 1}, {4, 2, 1}}, ang, 2.5);
      const int n = static_cast<int>(b.nbf());
      const DVec M = assemble2(ws, b, Op::Coulomb2c, w);
      const std::string lab = std::string(ang_name(ang)) + " w=" + std::to_string(w);
      check_symmetric("(P|Q) " + lab, M, n);
      check_pd("(P|Q) " + lab, M, n);
    }
}

TEST_CASE("positivity: (ab|cd) supermatrix is positive semidefinite for 1/r, erf and erfc") {
  std::mt19937_64 rng(90003);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.0, 0.4, -0.4}) {
      if (ang == Angular::Cartesian && w != 0.0) continue;
      const Basis b = make_basis(rng, {{0, 3, 2}, {1, 2, 1}, {2, 1, 1}, {1, 2, 1}}, ang, 1.5);
      const int N = static_cast<int>(b.nbf() * b.nbf());
      const DVec M = assemble_super(ws, b, w);
      check_symmetric(std::string("supermatrix ") + ang_name(ang), M, N);
      const DVec ev = sym_eigenvalues(M, N);
      const std::string lab = std::string(ang_name(ang)) + " w=" + std::to_string(w);
      INFO("supermatrix " << lab << ": N=" << N << " lambda_min " << ev.front() << " lambda_max " << ev.back());
      note_worst("supermatrix lambda_min/lambda_max (negative part)", std::max(0.0, -ev.front() / ev.back()));
      CHECK(ev.front() >= -1e-10 * ev.back());
    }
}

TEST_CASE("bounds: Cauchy-Schwarz |(ab|cd)|^2 <= (ab|ab)(cd|cd), 1/r and erf/erfc attenuated") {
  std::mt19937_64 rng(90004);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2);
  const std::vector<std::vector<int>> classes = {{0, 0, 0, 0}, {1, 0, 2, 1}, {2, 2, 1, 3}, {3, 1, 4, 0}, {4, 3, 2, 2},
                                                 {6, 0, 1, 2}, {0, 5, 3, 3}, {2, 1, 2, 1}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.0, 0.5, -0.5, 4.0, -4.0})
      for (const auto& ls : classes) {
        std::vector<Shell> sh;
        for (int l : ls) sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}, 1.5));
        const Basis b(sh, ang);
        OpSpec op;
        op.op = Op::Coulomb4c;
        op.omega = w;
        const DVec X = evaluate(ws, op, b, {0, 1, 2, 3}), AB = evaluate(ws, op, b, {0, 1, 0, 1}),
                   CD = evaluate(ws, op, b, {2, 3, 2, 3});
        const std::size_t da = bdim(b.shell(0), ang), db = bdim(b.shell(1), ang), dc = bdim(b.shell(2), ang),
                          dd = bdim(b.shell(3), ang);
        double abmax = 0, cdmax = 0, worst = 0;
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < db; ++j) abmax = std::max(abmax, AB[((i * db + j) * da + i) * db + j]);
        for (std::size_t k = 0; k < dc; ++k)
          for (std::size_t l = 0; l < dd; ++l) cdmax = std::max(cdmax, CD[((k * dd + l) * dc + k) * dd + l]);
        const double slack = 1e-26 * abmax * cdmax;
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < db; ++j) {
            const double xab = AB[((i * db + j) * da + i) * db + j];
            CHECK(xab >= 0.0);
            for (std::size_t k = 0; k < dc; ++k)
              for (std::size_t l = 0; l < dd; ++l) {
                const double xcd = CD[((k * dd + l) * dc + k) * dd + l];
                const double v = X[((i * db + j) * dc + k) * dd + l];
                const double bound = xab * xcd;
                worst = std::max(worst, (v * v - bound) / (abmax * cdmax));
                INFO(ang_name(ang) << " w=" << w << " ijkl=" << i << j << k << l << " v=" << v << " bound^2=" << bound);
                CHECK(v * v <= bound * (1.0 + 1e-8) + slack);
              }
          }
        note_worst("Schwarz 4c (violation/(max X max Y))", std::max(0.0, worst));
      }
}

TEST_CASE("bounds: Cauchy-Schwarz |(ab|P)|^2 <= (ab|ab)(P|P), 1/r and erf/erfc attenuated") {
  std::mt19937_64 rng(90005);
  kernel::Workspace ws;
  bite::testing::uniform_int_distribution<int> unp(1, 2), unc(1, 2);
  const std::vector<std::vector<int>> classes = {{0, 0, 0}, {1, 0, 2}, {2, 2, 1}, {3, 1, 4}, {4, 3, 6}, {0, 5, 3}, {8, 1, 0}, {2, 6, 2}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.0, 0.5, -0.5, 4.0, -4.0})
      for (const auto& ls : classes) {
        std::vector<Shell> sh;
        for (int l : ls) sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}, 1.5));
        const Basis b(sh, ang);
        OpSpec o3, o4, o2;
        o3.op = Op::Coulomb3c;
        o4.op = Op::Coulomb4c;
        o2.op = Op::Coulomb2c;
        o3.omega = o4.omega = o2.omega = w;
        const DVec X = evaluate(ws, o3, b, {0, 1, 2}), AB = evaluate(ws, o4, b, {0, 1, 0, 1}), PP = evaluate(ws, o2, b, {2, 2});
        const std::size_t da = bdim(b.shell(0), ang), db = bdim(b.shell(1), ang), dp = bdim(b.shell(2), ang);
        double abmax = 0, ppmax = 0, worst = 0;
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < db; ++j) abmax = std::max(abmax, AB[((i * db + j) * da + i) * db + j]);
        for (std::size_t p = 0; p < dp; ++p) ppmax = std::max(ppmax, PP[p * dp + p]);
        const double slack = 1e-26 * abmax * ppmax;
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < db; ++j)
            for (std::size_t p = 0; p < dp; ++p) {
              const double bound = AB[((i * db + j) * da + i) * db + j] * PP[p * dp + p];
              const double v = X[(i * db + j) * dp + p];
              worst = std::max(worst, (v * v - bound) / (abmax * ppmax));
              INFO(ang_name(ang) << " w=" << w << " ijp=" << i << j << p << " v=" << v << " bound^2=" << bound);
              CHECK(v * v <= bound * (1.0 + 1e-8) + slack);
            }
        note_worst("Schwarz 3c (violation/(max X max Y))", std::max(0.0, worst));
      }
}

TEST_CASE("bounds: report tolerances") {
  report_worst("bounds");
  CHECK(true);
}
