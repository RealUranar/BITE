// Tests of the libcint reference adapter: coefficient mapping, layout conversion, operator
// definitions. These are the facts every later "ours vs reference" kernel test relies on.
#include <doctest.h>

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "common/compare.hpp"
#include "common/random_shells.hpp"
#include "libcint_adapter.hpp"
#include "libcint_api.hpp"

using namespace gtoint;
using namespace gtoint::testing;
using gtoint::ref::CintEnv;
using gtoint::ref::RefOp;

namespace {

constexpr double kPi = 3.14159265358979323846;
using Vec = std::vector<double>;

void check_close(const Vec& ours, const Vec& ref_, double abs_tol, double rel_tol) {
  const CompareResult r = compare(ours, ref_, abs_tol, rel_tol);
  CHECK_MESSAGE(r.ok, describe(r, ours, ref_));
}

double dfact(int n) {  // (2n-1)!!, with (-1)!! = 1
  double r = 1.0;
  for (int k = 1; k <= n; ++k) r *= (2 * k - 1);
  return r;
}

Shell raw_shell(int l, std::array<double, 3> c, double a, double d = 1.0) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = {a};
  s.coefficients = {d};
  return s;
}

const std::vector<ShellSpec> kMixed = {{0, 2, 1}, {1, 3, 2}, {2, 2, 3}, {3, 2, 1}, {1, 1, 2}};

}  // namespace

TEST_CASE("adapter (a): spherical Unit bases have unit overlap diagonal, l = 0..8") {
  std::mt19937_64 rng(12345);
  for (int l = 0; l <= 8; ++l) {
    const Basis b = random_basis(rng, {{l, 3, 1}, {l, 5, 3}, {l, 1, 2}}, Angular::Spherical);
    const Vec s = ref::overlap(b);
    const std::size_t n = b.nbf();
    REQUIRE(s.size() == n * n);
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(s[i * n + i] - 1.0));
    CAPTURE(l);
    CHECK(worst < 1e-12);
  }
}

TEST_CASE("adapter (b): cartesian Unit bases, diagonal = (2i-1)!!(2j-1)!!(2k-1)!!/(2l-1)!!") {
  std::mt19937_64 rng(777);
  for (int l = 0; l <= 6; ++l) {
    const Basis b = random_basis(rng, {{l, 3, 1}, {l, 4, 2}}, Angular::Cartesian);
    const Vec s = ref::overlap(b);
    const std::size_t n = b.nbf();
    for (std::size_t sh = 0; sh < b.nshell(); ++sh) {
      const ShellView v = b.shell(sh);
      for (int k = 0; k < v.ncontr; ++k) {
        int c = 0;
        for (int i = l; i >= 0; --i)
          for (int j = l - i; j >= 0; --j, ++c) {
            const int kk = l - i - j;
            const double expect = dfact(i) * dfact(j) * dfact(kk) / dfact(l);
            const std::size_t f = v.offset + static_cast<std::size_t>(k * v.nfunc_per_contr + c);
            CAPTURE(l);
            CAPTURE(i);
            CAPTURE(j);
            CHECK(std::abs(s[f * n + f] - expect) < 1e-12);
          }
      }
    }
  }
}

TEST_CASE("adapter (g): closed forms with Raw coefficients (fac_sp mapping, kinetic, rr order)") {
  const double a = 0.7, d = 1.3;
  const double s0 = std::pow(kPi / (2 * a), 1.5);
  for (Angular ang : {Angular::Cartesian, Angular::Spherical}) {
    const bool cart = ang == Angular::Cartesian;
    // s: cartesian function d*exp, spherical d*Y00*exp
    const Basis bs({raw_shell(0, {0.1, 0.2, 0.3}, a, d)}, ang, Normalization::Raw);
    const double fs = cart ? 1.0 : 1.0 / (4 * kPi);
    CHECK(ref::overlap(bs)[0] == doctest::Approx(d * d * fs * s0).epsilon(1e-12));
    CHECK(ref::kinetic(bs)[0] == doctest::Approx(d * d * fs * 1.5 * a * s0).epsilon(1e-12));
    // p: x exp (cart) or sqrt(3/4pi) x exp (sph) -> diagonal for every component
    const Basis bp({raw_shell(1, {0.1, 0.2, 0.3}, a, d)}, ang, Normalization::Raw);
    const double fp = cart ? 1.0 : 3.0 / (4 * kPi);
    const Vec sp = ref::overlap(bp);
    for (int c = 0; c < 3; ++c) {
      CAPTURE(c);
      CHECK(sp[static_cast<std::size_t>(c) * 4] == doctest::Approx(d * d * fp * s0 / (4 * a)).epsilon(1e-12));
    }
  }
  // two cartesian s Gaussians (coefficient 1): dipole, rr (component order), 3c overlap
  const std::array<double, 3> A{0.1, -0.4, 0.7}, B{0.9, 0.3, -0.2}, C{-0.5, 0.6, 0.1}, O{0.2, 0.1, -0.3};
  const double ea = 0.8, eb = 1.4, ec = 0.6, p = ea + eb;
  const Basis b2({raw_shell(0, A, ea), raw_shell(0, B, eb)}, Angular::Cartesian, Normalization::Raw);
  double RAB2 = 0.0;
  std::array<double, 3> P{};
  for (int i = 0; i < 3; ++i) {
    RAB2 += (A[i] - B[i]) * (A[i] - B[i]);
    P[i] = (ea * A[i] + eb * B[i]) / p;
  }
  const double S = std::pow(kPi / p, 1.5) * std::exp(-ea * eb / p * RAB2);
  const Vec dip = ref::dipole(b2, O), rr = ref::second_moment(b2, O);
  REQUIRE(dip.size() == 3 * 4);
  REQUIRE(rr.size() == 9 * 4);
  for (int i = 0; i < 3; ++i) {
    CAPTURE(i);
    CHECK(dip[static_cast<std::size_t>(i) * 4 + 1] == doctest::Approx(S * (P[i] - O[i])).epsilon(1e-11));
    for (int j = 0; j < 3; ++j) {
      CAPTURE(j);
      const double expect = S * ((P[i] - O[i]) * (P[j] - O[j]) + (i == j ? 1.0 / (2 * p) : 0.0));
      // libcint int1e_rr order: xx xy xz yx yy yz zx zy zz  -> comp = 3*i + j
      CHECK(rr[static_cast<std::size_t>(3 * i + j) * 4 + 1] == doctest::Approx(expect).epsilon(1e-11));
    }
  }
  const Basis aux({raw_shell(0, C, ec)}, Angular::Cartesian, Normalization::Raw);
  double RAC2 = 0.0, RBC2 = 0.0;
  for (int i = 0; i < 3; ++i) {
    RAC2 += (A[i] - C[i]) * (A[i] - C[i]);
    RBC2 += (B[i] - C[i]) * (B[i] - C[i]);
  }
  const double q = p + ec;
  const double s3 = std::pow(kPi / q, 1.5) * std::exp(-(ea * eb * RAB2 + ea * ec * RAC2 + eb * ec * RBC2) / q);
  const Vec o3 = ref::overlap_3c(b2, aux);  // [mu][nu][P] = 2x2x1
  REQUIRE(o3.size() == 4);
  CHECK(o3[0 * 2 + 1] == doctest::Approx(s3).epsilon(1e-11));
  CHECK(o3[1 * 2 + 0] == doctest::Approx(s3).epsilon(1e-11));
}

TEST_CASE("adapter (c): 2-index layout against independently indexed libcint blocks") {
  std::mt19937_64 rng(2024);
  const std::array<double, 3> O{0.3, -0.2, 0.5};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, kMixed, ang);
    const Vec dip = ref::dipole(b, O);
    const std::size_t N = b.nbf();
    REQUIRE(dip.size() == 3 * N * N);

    CintEnv e({&b});
    std::vector<int> atm = (e.atm)(), bas = (e.bas)();
    std::vector<double> env = e.env();
    for (int i = 0; i < 3; ++i) env[PTR_COMMON_ORIG + i] = O[static_cast<std::size_t>(i)];
    Vec direct(3 * N * N, -999.0);
    std::size_t off_i = 0;
    for (std::size_t si = 0; si < b.nshell(); ++si) {
      std::size_t off_j = 0;
      const std::size_t ni = static_cast<std::size_t>(b.shell(si).nfunc);
      for (std::size_t sj = 0; sj < b.nshell(); ++sj) {
        const std::size_t nj = static_cast<std::size_t>(b.shell(sj).nfunc);
        std::vector<double> out(3 * ni * nj, 0.0);
        int shls[2] = {static_cast<int>(si), static_cast<int>(sj)};
        (ang == Angular::Spherical ? int1e_r_sph : int1e_r_cart)(
            out.data(), nullptr, shls, atm.data(), e.natm(), bas.data(), e.nbas(), env.data(), nullptr,
            nullptr);
        for (std::size_t c = 0; c < 3; ++c)
          for (std::size_t jj = 0; jj < nj; ++jj)
            for (std::size_t ii = 0; ii < ni; ++ii)  // libcint: comp slowest, first shell fastest
              direct[c * N * N + (off_i + ii) * N + (off_j + jj)] = out[c * ni * nj + jj * ni + ii];
        off_j += nj;
      }
      off_i += ni;
    }
    check_close(dip, direct, 0.0, 0.0);
  }
}

TEST_CASE("adapter (c): mixed overlap(b1,b2) is the transpose of overlap(b2,b1)") {
  std::mt19937_64 rng(99);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b1 = random_basis(rng, {{0, 2, 1}, {2, 2, 2}, {1, 1, 3}}, ang);
    const Basis b2 = random_basis(rng, {{3, 2, 1}, {1, 3, 2}}, ang);
    const Vec s12 = ref::overlap(b1, b2), s21 = ref::overlap(b2, b1);
    const std::size_t n1 = b1.nbf(), n2 = b2.nbf();
    REQUIRE(s12.size() == n1 * n2);
    Vec t(n1 * n2);
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t j = 0; j < n2; ++j) t[i * n2 + j] = s21[j * n1 + i];
    check_close(s12, t, 1e-13, 1e-12);
    // and the square overlap of the concatenation contains it as an off-diagonal block
    CHECK(n1 != n2);
  }
}

TEST_CASE("adapter (d): 3-index layout and symmetries") {
  std::mt19937_64 rng(31337);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = random_basis(rng, {{0, 2, 1}, {1, 2, 2}, {2, 1, 1}, {1, 3, 1}}, ang);
    const Basis aux = random_basis(rng, {{3, 2, 1}, {0, 3, 1}, {2, 2, 2}}, ang);
    const std::size_t N = orb.nbf(), M = aux.nbf();
    const Vec c3 = ref::coulomb_3c(orb, aux);
    REQUIRE(c3.size() == N * N * M);
    Vec swapped(c3.size());
    for (std::size_t m = 0; m < N; ++m)
      for (std::size_t n = 0; n < N; ++n)
        for (std::size_t P = 0; P < M; ++P) swapped[(n * N + m) * M + P] = c3[(m * N + n) * M + P];
    check_close(c3, swapped, 1e-12, 1e-10);

    // whole tensor == assembled block() calls
    CintEnv e({&orb, &aux});
    Vec asm_(c3.size(), -999.0);
    for (std::size_t a = 0; a < orb.nshell(); ++a)
      for (std::size_t b = 0; b < orb.nshell(); ++b)
        for (std::size_t P = 0; P < aux.nshell(); ++P) {
          const Vec blk = e.block(RefOp::Coulomb3c, {{0, a}, {0, b}, {1, P}});
          const ShellView va = orb.shell(a), vb = orb.shell(b), vp = aux.shell(P);
          const std::size_t na = static_cast<std::size_t>(va.nfunc), nb = static_cast<std::size_t>(vb.nfunc),
                            np = static_cast<std::size_t>(vp.nfunc);
          REQUIRE(blk.size() == na * nb * np);
          for (std::size_t i = 0; i < na; ++i)
            for (std::size_t j = 0; j < nb; ++j)
              for (std::size_t k = 0; k < np; ++k)
                asm_[((va.offset + i) * N + (vb.offset + j)) * M + (vp.offset + k)] =
                    blk[(i * nb + j) * np + k];
        }
    check_close(c3, asm_, 0.0, 0.0);
  }
}

TEST_CASE("adapter (d): (ab|cd) 8-fold symmetry") {
  std::mt19937_64 rng(4711);
  const Basis b = random_basis(rng, {{0, 2, 1}, {1, 1, 2}, {2, 1, 1}}, Angular::Spherical, 1.2);
  const std::size_t n = b.nbf();
  const Vec g = ref::coulomb_4c(b);
  REQUIRE(g.size() == n * n * n * n);
  auto at = [&](std::size_t a, std::size_t bb, std::size_t c, std::size_t d) {
    return g[((a * n + bb) * n + c) * n + d];
  };
  double worst = 0.0, maxv = 0.0;
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t bb = 0; bb < n; ++bb)
      for (std::size_t c = 0; c < n; ++c)
        for (std::size_t d = 0; d < n; ++d) {
          const double v = at(a, bb, c, d);
          maxv = std::max(maxv, std::abs(v));
          for (double w : {at(bb, a, c, d), at(a, bb, d, c), at(bb, a, d, c), at(c, d, a, bb),
                           at(d, c, a, bb), at(c, d, bb, a), at(d, c, bb, a)})
            worst = std::max(worst, std::abs(v - w));
        }
  CHECK(maxv > 1e-3);
  CHECK(worst < 1e-11);
}

TEST_CASE("adapter (e): nuclear() equals int1e_nuc for integer charges and is linear") {
  std::mt19937_64 rng(555);
  const std::vector<PointCharge> ints = {{1.0, {0.2, 0.1, -0.4}}, {8.0, {-0.9, 0.5, 0.3}}, {6.0, {0.0, 0.0, 1.1}}};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, kMixed, ang);
    const Vec ours = ref::nuclear(b, ints);

    CintEnv e({&b});
    std::vector<int> atm = (e.atm)(), bas = (e.bas)();
    std::vector<double> env = e.env();
    for (const PointCharge& c : ints) {
      const std::size_t ia = atm.size() / ATM_SLOTS;
      atm.resize(atm.size() + ATM_SLOTS, 0);
      atm[ia * ATM_SLOTS + CHARGE_OF] = static_cast<int>(c.charge);
      atm[ia * ATM_SLOTS + PTR_COORD] = static_cast<int>(env.size());
      env.insert(env.end(), c.position.begin(), c.position.end());
    }
    const std::size_t N = b.nbf();
    Vec direct(N * N, -999.0);
    for (std::size_t si = 0; si < b.nshell(); ++si)
      for (std::size_t sj = 0; sj < b.nshell(); ++sj) {
        const ShellView vi = b.shell(si), vj = b.shell(sj);
        const std::size_t ni = static_cast<std::size_t>(vi.nfunc), nj = static_cast<std::size_t>(vj.nfunc);
        std::vector<double> out(ni * nj, 0.0);
        int shls[2] = {static_cast<int>(si), static_cast<int>(sj)};
        (ang == Angular::Spherical ? int1e_nuc_sph : int1e_nuc_cart)(
            out.data(), nullptr, shls, atm.data(), static_cast<int>(atm.size() / ATM_SLOTS), bas.data(),
            e.nbas(), env.data(), nullptr, nullptr);
        for (std::size_t jj = 0; jj < nj; ++jj)
          for (std::size_t ii = 0; ii < ni; ++ii)
            direct[(vi.offset + ii) * N + (vj.offset + jj)] = out[jj * ni + ii];
      }
    check_close(ours, direct, 1e-11, 1e-10);

    // linearity with fractional / negative charges
    const PointCharge c1{0.3, {0.4, -0.2, 0.9}}, c2{-1.7, {-1.0, 0.8, 0.1}};
    const Vec u1 = ref::nuclear(b, std::vector<PointCharge>{{1.0, c1.position}});
    const Vec u2 = ref::nuclear(b, std::vector<PointCharge>{{1.0, c2.position}});
    const Vec both = ref::nuclear(b, std::vector<PointCharge>{c1, c2});
    Vec comb(both.size());
    for (std::size_t i = 0; i < comb.size(); ++i) comb[i] = c1.charge * u1[i] + c2.charge * u2[i];
    check_close(both, comb, 1e-11, 1e-10);
    // no charges -> zero
    const Vec none = ref::nuclear(b, std::vector<PointCharge>{});
    CHECK(none.size() == N * N);
    for (double v : none) CHECK(v == 0.0);
  }
}

TEST_CASE("adapter (f): range separation, erf + erfc = 1") {
  std::mt19937_64 rng(808);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis aux = random_basis(rng, {{0, 2, 1}, {1, 2, 1}, {2, 1, 2}, {3, 1, 1}}, ang, 1.5);
    const Vec full = ref::coulomb_2c(aux), lr = ref::coulomb_2c(aux, 0.3), sr = ref::coulomb_2c(aux, -0.3);
    Vec sum(full.size());
    double diff = 0.0;
    for (std::size_t i = 0; i < sum.size(); ++i) {
      sum[i] = lr[i] + sr[i];
      diff = std::max(diff, std::abs(lr[i] - full[i]));
    }
    CHECK(diff > 1e-3);  // the switch must matter
    check_close(sum, full, 1e-11, 1e-11);
  }
  // same for the 3-centre kernel
  const Basis orb = random_basis(rng, {{0, 2, 1}, {1, 1, 1}}, Angular::Spherical, 1.5);
  const Basis aux = random_basis(rng, {{1, 2, 1}, {2, 1, 1}}, Angular::Spherical, 1.5);
  const Vec f3 = ref::coulomb_3c(orb, aux), l3 = ref::coulomb_3c(orb, aux, 0.4), s3 = ref::coulomb_3c(orb, aux, -0.4);
  Vec sum3(f3.size());
  for (std::size_t i = 0; i < sum3.size(); ++i) sum3[i] = l3[i] + s3[i];
  check_close(sum3, f3, 1e-11, 1e-11);
}
