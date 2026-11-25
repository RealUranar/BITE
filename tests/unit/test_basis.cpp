#include "doctest.h"
#include "gtoint/basis.hpp"
#include "gtoint/gtoint.hpp"
#include "core/indexing.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gtoint;

namespace {

constexpr double kPi = 3.14159265358979323846;

Shell make_shell(int l, std::vector<double> e, std::vector<double> c, int ncontr = 1,
                 std::array<double, 3> ctr = {0.1, 0.2, 0.3}) {
  Shell s;
  s.l = l;
  s.center = ctr;
  s.exponents = std::move(e);
  s.coefficients = std::move(c);
  s.ncontr = ncontr;
  return s;
}

double rel(double a, double b) { return std::abs(a - b) / std::abs(b); }

double dfact_odd(int l) {  // (2l-1)!!
  double df = 1.0;
  for (int n = 2 * l - 1; n > 1; n -= 2) df *= n;
  return df;
}

// int_0^inf t^(2l+2) exp(-t^2) dt by composite 5-point Gauss-Legendre
double radial_quadrature(int l) {
  const double x[3] = {0.0, 0.5384693101056831, 0.9061798459386640};
  const double w[3] = {0.5688888888888889, 0.4786286704993665, 0.2369268850561891};
  const int panels = 400;
  const double T = 12.0, h = T / panels;
  double sum = 0.0;
  for (int p = 0; p < panels; ++p) {
    const double mid = (p + 0.5) * h, hw = 0.5 * h;
    for (int q = -2; q <= 2; ++q) {
      const double t = mid + hw * x[std::abs(q)] * (q < 0 ? -1 : 1);
      sum += hw * w[std::abs(q)] * std::pow(t, 2 * l + 2) * std::exp(-t * t);
    }
  }
  return sum;
}

std::vector<Shell> mixed_shells() {
  std::vector<Shell> v;
  v.push_back(make_shell(0, {5.0, 1.0, 0.2}, {0.1, 0.5, 0.6}));               // s segmented
  v.push_back(make_shell(1, {2.0, 0.5}, {0.3, 0.8, 0.7, 0.2}, 2));            // p general
  v.push_back(make_shell(2, {1.2}, {1.0}));                                   // d
  v.push_back(make_shell(3, {0.9, 0.3}, {0.4, 0.7}));                         // f
  v.push_back(make_shell(0, {3.0, 0.4}, {1.0, 0.0, 0.0, 1.0, 0.5, 0.5}, 3));  // s general
  return v;
}

}  // namespace

TEST_CASE("counts, offsets, nbf for mixed basis") {
  {
    Basis b(mixed_shells(), Angular::Spherical);
    CHECK(b.nshell() == 5);
    CHECK(b.nbf() == 1 + 6 + 5 + 7 + 3);
    const std::size_t off[] = {0, 1, 7, 12, 19};
    for (std::size_t i = 0; i < 5; ++i) {
      CHECK(b.offset(i) == off[i]);
      CHECK(b.shell(i).offset == off[i]);
    }
    CHECK(b.shell(1).nfunc_per_contr == 3);
    CHECK(b.shell(1).nfunc == 6);
    CHECK(b.shell(3).nfunc == 7);
    CHECK(b.angular() == Angular::Spherical);
    CHECK(b.normalization() == Normalization::Unit);
    CHECK(b.max_l() == 3);
    CHECK(b.max_nprim() == 3);
    CHECK(b.max_ncontr() == 3);
    CHECK(b.max_nfunc() == 7);
    CHECK(b.input_shells().size() == 5);
    CHECK(b.input_shells()[3].l == 3);
  }
  {
    Basis b(mixed_shells(), Angular::Cartesian, Normalization::Raw);
    CHECK(b.nbf() == 1 + 6 + 6 + 10 + 3);
    CHECK(b.offset(3) == 13);
    CHECK(b.offset(4) == 23);
    CHECK(b.shell(2).nfunc_per_contr == 6);
    CHECK(b.max_nfunc() == 10);
    CHECK(b.normalization() == Normalization::Raw);
  }
  static_assert(ncart(0) == 1 && ncart(2) == 6 && ncart(3) == 10);
  static_assert(nsph(0) == 1 && nsph(2) == 5 && nsph(4) == 9);
}

TEST_CASE("empty basis") {
  Basis b({}, Angular::Spherical);
  CHECK(b.nshell() == 0);
  CHECK(b.nbf() == 0);
  CHECK(b.max_nfunc() == 0);
}

TEST_CASE("cart_index / cart_powers") {
  for (int l = 0; l <= max_angular_momentum; ++l) {
    int expected = 0;
    for (int i = l; i >= 0; --i)
      for (int j = l - i; j >= 0; --j) {
        const int k = l - i - j;
        CHECK(cart_index(i, j, k) == expected);
        int a, b, c;
        cart_powers(l, expected, a, b, c);
        CHECK(a == i);
        CHECK(b == j);
        CHECK(c == k);
        ++expected;
      }
    CHECK(expected == ncart(l));
  }
  const int ref[6][3] = {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
  for (int idx = 0; idx < 6; ++idx) {
    CHECK(cart_index(ref[idx][0], ref[idx][1], ref[idx][2]) == idx);
    int a, b, c;
    cart_powers(2, idx, a, b, c);
    CHECK(a == ref[idx][0]);
    CHECK(b == ref[idx][1]);
    CHECK(c == ref[idx][2]);
  }
}

TEST_CASE("N_rad and N_cart closed forms and quadrature") {
  const double exps[] = {0.013, 0.2, 1.0, 3.7, 150.0, 4.2e4};
  for (int l = 0; l <= 8; ++l) {
    const double q = radial_quadrature(l);
    CHECK(rel(q, 0.5 * std::tgamma(l + 1.5)) < 1e-13);
    for (double a : exps) {
      const double nr_closed =
          std::sqrt(2.0 * std::pow(2.0 * a, l + 1.5) / std::tgamma(l + 1.5));
      CHECK(rel(detail::n_rad(l, a), nr_closed) < 1e-13);
      // quadrature of int r^(2l+2) exp(-2a r^2) dr = (2a)^-(l+3/2) * q
      const double nr_quad = 1.0 / std::sqrt(std::pow(2.0 * a, -(l + 1.5)) * q);
      CHECK(rel(detail::n_rad(l, a), nr_quad) < 1e-13);
      // x^l exp(-a r^2): int x^2l e^{-2a x^2} dx * (pi/(2a)) = (2l-1)!!/(4a)^l * sqrt(pi/2a)^3
      const double s = dfact_odd(l) / std::pow(4.0 * a, l) * std::pow(kPi / (2.0 * a), 1.5);
      const double nc_closed = 1.0 / std::sqrt(s);
      CHECK(rel(detail::n_cart(l, a), nc_closed) < 1e-13);

      Basis bs({make_shell(l, {a}, {1.0})}, Angular::Spherical, Normalization::Primitive);
      CHECK(rel(bs.shell(0).coefs[0], nr_closed) < 1e-13);
      Basis bc({make_shell(l, {a}, {1.0})}, Angular::Cartesian, Normalization::Primitive);
      CHECK(rel(bc.shell(0).coefs[0], nc_closed) < 1e-13);
    }
  }
  // l=0: N_rad = 2 (2a)^(3/4) / pi^(1/4)
  CHECK(rel(detail::n_rad(0, 0.7), 2.0 * std::pow(1.4, 0.75) / std::pow(kPi, 0.25)) < 1e-13);
}

TEST_CASE("Unit normalisation: contracted self overlap is 1") {
  for (int l = 0; l <= 6; ++l) {
    const std::vector<double> e = {13.0, 2.5, 0.6, 0.11};
    const std::vector<double> d = {0.02, -0.4, 0.9, 0.35, 1.0, 0.3, -0.2, 0.05};
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      Basis b({make_shell(l, e, d, 2)}, ang);
      const ShellView v = b.shell(0);
      for (int k = 0; k < 2; ++k) {
        double sum = 0.0;
        for (int p = 0; p < 4; ++p)
          for (int q = 0; q < 4; ++q) {
            const double cp = v.coefs[k * 4 + p], cq = v.coefs[k * 4 + q];
            const double ap = e[p], aq = e[q];
            if (ang == Angular::Spherical)
              sum += cp * cq * std::tgamma(l + 1.5) / (2.0 * std::pow(ap + aq, l + 1.5));
            else
              sum += cp * cq * dfact_odd(l) / std::pow(2.0 * (ap + aq), l) *
                     std::pow(kPi / (ap + aq), 1.5);
          }
        CHECK(std::abs(sum - 1.0) < 1e-13);
      }
    }
  }
}

TEST_CASE("Unit with single primitive equals Primitive with coefficient 1") {
  Basis bu({make_shell(2, {0.8}, {3.0})}, Angular::Spherical, Normalization::Unit);
  Basis bp({make_shell(2, {0.8}, {1.0})}, Angular::Spherical, Normalization::Primitive);
  CHECK(rel(bu.shell(0).coefs[0], bp.shell(0).coefs[0]) < 1e-14);
}

TEST_CASE("Primitive and Raw modes") {
  const std::vector<double> e = {2.0, 0.5};
  const std::vector<double> d = {0.7, -0.3};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    Basis bp({make_shell(1, e, d)}, ang, Normalization::Primitive);
    Basis br({make_shell(1, e, d)}, ang, Normalization::Raw);
    for (int p = 0; p < 2; ++p) {
      const double n =
          ang == Angular::Spherical ? detail::n_rad(1, e[p]) : detail::n_cart(1, e[p]);
      CHECK(rel(bp.shell(0).coefs[p], d[p] * n) < 1e-14);
      CHECK(br.shell(0).coefs[p] == d[p]);
      CHECK(br.shell(0).exps[p] == e[p]);
    }
  }
  // no contraction rescaling in Primitive / Raw, so a zero contraction is accepted
  CHECK_NOTHROW(Basis({make_shell(0, {1.0, 2.0}, {0.0, 0.0})}, Angular::Spherical,
                      Normalization::Raw));
  CHECK_NOTHROW(Basis({make_shell(0, {1.0, 2.0}, {0.0, 0.0})}, Angular::Spherical,
                      Normalization::Primitive));
}

TEST_CASE("ShellView content") {
  Shell s = make_shell(1, {2.0, 0.5}, {0.3, 0.8, 0.7, 0.2}, 2, {1.0, 2.0, 3.0});
  s.atom = 4;
  Basis b({s}, Angular::Cartesian, Normalization::Raw);
  const ShellView v = b.shell(0);
  CHECK(v.l == 1);
  CHECK(v.nprim == 2);
  CHECK(v.ncontr == 2);
  CHECK(v.atom == 4);
  CHECK(v.center[0] == 1.0);
  CHECK(v.center[1] == 2.0);
  CHECK(v.center[2] == 3.0);
  CHECK(v.coefs[2] == 0.7);
  CHECK(v.coefs[3] == 0.2);
  CHECK(v.nfunc == 6);
}

TEST_CASE("validation errors") {
  auto bad = [](std::vector<Shell> v) { return Basis(std::move(v), Angular::Spherical); };
  const Shell ok = make_shell(0, {1.0}, {1.0});
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();

  CHECK_THROWS_AS(bad({make_shell(-1, {1.0}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(max_angular_momentum + 1, {1.0}, {1.0})}),
                  std::invalid_argument);
  CHECK_NOTHROW(bad({make_shell(max_angular_momentum, {1.0}, {1.0})}));
  CHECK_THROWS_AS(bad({make_shell(0, {}, {})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {1.0}, 0)}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {1.0}, -2)}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0, 2.0}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {1.0, 1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {1.0}, 2)}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {0.0}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {-1.0}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {inf}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {nan}, {1.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {nan})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {inf})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0}, {0.0})}), std::invalid_argument);
  CHECK_THROWS_AS(bad({make_shell(0, {1.0, 2.0}, {1.0, 1.0, 0.0, 0.0}, 2)}),
                  std::invalid_argument);

  try {
    bad({ok, ok, make_shell(0, {-1.0}, {1.0})});
    FAIL("expected throw");
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).find("shell 2") != std::string::npos);
  }
  try {
    bad({ok, make_shell(0, {1.0, 2.0}, {1.0, 1.0, 0.0, 0.0}, 2)});
    FAIL("expected throw");
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).find("shell 1") != std::string::npos);
  }
}

namespace {
void check_same_views(const Basis& a, const Basis& b) {
  REQUIRE(a.nshell() == b.nshell());
  CHECK(a.nbf() == b.nbf());
  for (std::size_t i = 0; i < a.nshell(); ++i) {
    const ShellView x = a.shell(i), y = b.shell(i);
    CHECK(x.l == y.l);
    CHECK(x.nprim == y.nprim);
    CHECK(x.ncontr == y.ncontr);
    CHECK(x.offset == y.offset);
    CHECK(x.nfunc == y.nfunc);
    for (int c = 0; c < 3; ++c) CHECK(x.center[c] == y.center[c]);
    for (int p = 0; p < x.nprim; ++p) CHECK(x.exps[p] == y.exps[p]);
    for (int p = 0; p < x.nprim * x.ncontr; ++p) CHECK(x.coefs[p] == y.coefs[p]);
  }
}
}  // namespace

TEST_CASE("copy and move keep views valid and identical") {
  Basis orig(mixed_shells(), Angular::Spherical);
  std::vector<std::vector<double>> snap;
  for (std::size_t i = 0; i < orig.nshell(); ++i) {
    const ShellView v = orig.shell(i);
    snap.emplace_back(v.coefs, v.coefs + v.nprim * v.ncontr);
  }
  Basis copy(orig);
  check_same_views(orig, copy);
  CHECK(copy.shell(1).coefs != orig.shell(1).coefs);  // views point into the copy
  Basis assigned({}, Angular::Cartesian);
  assigned = orig;
  check_same_views(orig, assigned);
  Basis moved(std::move(copy));
  check_same_views(orig, moved);
  Basis moved2({}, Angular::Cartesian);
  moved2 = std::move(assigned);
  check_same_views(orig, moved2);
  for (std::size_t i = 0; i < moved.nshell(); ++i) {
    const ShellView v = moved.shell(i);
    for (int p = 0; p < v.nprim * v.ncontr; ++p) CHECK(v.coefs[p] == snap[i][p]);
  }
  CHECK(moved.angular() == Angular::Spherical);
  CHECK(moved.max_nfunc() == 7);
  CHECK(moved.input_shells().size() == 5);
}
