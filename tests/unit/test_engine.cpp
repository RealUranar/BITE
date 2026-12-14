// Engine shell blocks must be exactly the kernel blocks; span lifetime; move semantics; argument checks.
#include <doctest.h>

#include <array>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec to_vec(std::span<const double> s) { return Vec(s.begin(), s.end()); }

std::size_t bd(const ShellView& s, Angular a) { return static_cast<std::size_t>(kernel::block_dim(s, a)); }

}  // namespace

TEST_CASE("Engine blocks equal direct kernel calls") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const std::vector<PointCharge> q = {{8.0, {0.0, 0.0, 0.2}}, {1.0, {0.0, 1.4, -0.9}}, {-0.5, {1.0, 2.0, 3.0}}};
  const std::array<double, 3> org = {0.1, -0.2, 0.3};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(water(), svp, ang);
    const Basis aux = make_basis(water(), jk, ang);
    Engine eng(ang);
    CHECK(eng.angular() == ang);
    kernel::Workspace ws;
    for (std::size_t i = 0; i < orb.nshell(); i += 2)
      for (std::size_t j = 0; j < orb.nshell(); j += 3) {
        const ShellView a = orb.shell(i), b = orb.shell(j), c = aux.shell((i + j) % aux.nshell()),
                        d = orb.shell((i * 5 + j) % orb.nshell());
        CHECK(static_cast<std::size_t>(eng.dim(a)) == bd(a, ang));
        const std::size_t n2 = bd(a, ang) * bd(b, ang);
        const std::size_t n3 = n2 * bd(c, ang);
        const std::size_t n4 = bd(a, ang) * bd(b, ang) * bd(c, ang) * bd(d, ang);
        Vec ref(n2);
        kernel::overlap(a, b, ang, ws, ref.data());
        CHECK(to_vec(eng.overlap(a, b)) == ref);
        kernel::kinetic(a, b, ang, ws, ref.data());
        CHECK(to_vec(eng.kinetic(a, b)) == ref);
        kernel::nuclear(a, b, q, ang, ws, ref.data());
        CHECK(to_vec(eng.nuclear(a, b, q)) == ref);
        kernel::coulomb_2c(a, b, 0.0, ang, ws, ref.data());
        CHECK(to_vec(eng.coulomb(a, b)) == ref);
        kernel::coulomb_2c(a, b, 0.4, ang, ws, ref.data());
        CHECK(to_vec(eng.coulomb(a, b, 0.4)) == ref);
        const auto empty = eng.nuclear(a, b, {});
        CHECK(empty.size() == n2);
        for (double x : empty) CHECK(x == 0.0);
        for (int order = 0; order <= 3; ++order) {
          Vec m(static_cast<std::size_t>(kernel::multipole_ncomp(order)) * n2);
          kernel::multipole(a, b, org.data(), order, ang, ws, m.data());
          CHECK(to_vec(eng.multipole(a, b, org, order)) == m);
        }
        Vec r3(n3);
        kernel::coulomb_3c(a, b, c, 0.0, ang, ws, r3.data());
        CHECK(to_vec(eng.coulomb(a, b, c)) == r3);
        kernel::coulomb_3c(a, b, c, -0.3, ang, ws, r3.data());
        CHECK(to_vec(eng.coulomb(a, b, c, -0.3)) == r3);
        kernel::overlap_3c(a, b, c, ang, ws, r3.data());
        CHECK(to_vec(eng.overlap_3c(a, b, c)) == r3);
        Vec r4(n4);
        kernel::coulomb_4c(a, b, c, d, 0.0, ang, ws, r4.data());
        CHECK(to_vec(eng.coulomb(a, b, c, d)) == r4);
        kernel::coulomb_4c(a, b, c, d, 0.7, ang, ws, r4.data());
        CHECK(to_vec(eng.coulomb(a, b, c, d, 0.7)) == r4);
      }
  }
}

TEST_CASE("Engine span lifetime and move semantics") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const ShellView s0 = b.shell(0), s3 = b.shell(3), s5 = b.shell(5);
  Engine eng(Angular::Spherical);

  const std::span<const double> first = eng.overlap(s0, s3);
  const Vec first_copy = to_vec(first);
  CHECK(first.size() == bd(s0, Angular::Spherical) * bd(s3, Angular::Spherical));

  // the span is valid until the next call; a copy taken before survives, a second call gives a new result
  const std::span<const double> second = eng.kinetic(s0, s5);
  CHECK(second.size() == bd(s0, Angular::Spherical) * bd(s5, Angular::Spherical));
  Engine other(Angular::Spherical);
  CHECK(to_vec(other.overlap(s0, s3)) == first_copy);

  // moving the engine moves the buffer: the span of the last call is still valid and unchanged
  const Vec second_copy = to_vec(second);
  const double* ptr = second.data();
  Engine moved(std::move(eng));
  CHECK(second.data() == ptr);
  CHECK(to_vec(second) == second_copy);
  CHECK(moved.angular() == Angular::Spherical);
  CHECK(to_vec(moved.overlap(s0, s3)) == first_copy);

  Engine assigned(Angular::Cartesian);
  assigned = std::move(moved);
  CHECK(assigned.angular() == Angular::Spherical);
  CHECK(to_vec(assigned.overlap(s0, s3)) == first_copy);

  static_assert(!std::is_copy_constructible_v<Engine>);
  static_assert(!std::is_copy_assignable_v<Engine>);
  static_assert(std::is_nothrow_move_constructible_v<Engine>);
}

TEST_CASE("Engine caches detect edits to shell buffers in place") {
  const Angular ang = Angular::Cartesian;
  const Basis basis({{1, {0.0, 0.1, 0.2}, {0.8}, {1.0}},
                     {2, {0.9, 0.2, 0.3}, {1.0}, {1.0}},
                     {1, {0.3, 0.4, 0.5}, {0.9}, {1.0}}}, ang);
  ShellView a = basis.shell(0);
  double center[] = {a.center[0], a.center[1], a.center[2]};
  double exponent = a.exps[0], coefficient = a.coefs[0];
  a.center = center;
  a.exps = &exponent;
  a.coefs = &coefficient;
  const auto b = basis.shell(1), c = basis.shell(2);
  Engine engine(ang);
  DerivEngine deriv(ang);
  for (int step = 0; step < 4; ++step) {
    Engine fresh(ang);
    DerivEngine fresh_deriv(ang);
    CHECK(to_vec(engine.coulomb(a, b, c)) == to_vec(fresh.coulomb(a, b, c)));
    CHECK(to_vec(engine.overlap_3c(a, b, c)) == to_vec(fresh.overlap_3c(a, b, c)));
    CHECK(to_vec(deriv.coulomb(a, b, c)) == to_vec(fresh_deriv.coulomb(a, b, c)));
    CHECK(to_vec(deriv.overlap_3c(a, b, c)) == to_vec(fresh_deriv.overlap_3c(a, b, c)));
    if (step == 0) center[1] += 0.5;
    if (step == 1) exponent *= 1.5;
    if (step == 2) coefficient *= 0.5;
  }
}

TEST_CASE("DerivEngine auxiliary cache: in-place edits, reused buffers, many shells") {
  // DerivEngine::coulomb(a, b, c) keeps the one-centre data of c in a direct-mapped table keyed by the address of
  // c.exps and checked by value (i71). Every result must equal the kernel's single-use entry bit for bit.
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb({{0, {0.0, 0.1, 0.2}, {3.0, 0.7}, {0.4, 0.7}},
                     {2, {0.9, -0.2, 0.3}, {1.1}, {1.0}}}, ang);
    const ShellView a = orb.shell(0), b = orb.shell(1);
    kernel::Workspace ws;
    auto ref = [&](const ShellView& x, const ShellView& y, const ShellView& z) {
      Vec r(9 * bd(x, ang) * bd(y, ang) * bd(z, ang));
      kernel::coulomb_3c_deriv(x, y, z, 0.0, ang, kernel::kDerivA | kernel::kDerivB | kernel::kDerivC, ws, r.data());
      return r;
    };
    auto fix = [&](ShellView& v) {
      v.nfunc_per_contr = ang == Angular::Spherical ? nsph(v.l) : ncart(v.l);
      v.nfunc = v.ncontr * v.nfunc_per_contr;
    };
    DerivEngine eng(ang);
    // (1) one caller buffer edited in place between calls: centre, exponent, coefficient, l, primitive count
    double center[] = {0.4, 0.5, -0.6};
    double exps[] = {0.9, 0.3};
    double coefs[] = {1.0, 0.5};
    ShellView c{};
    c.l = 1;
    c.nprim = 1;
    c.ncontr = 1;
    c.center = center;
    c.exps = exps;
    c.coefs = coefs;
    fix(c);
    for (int step = 0; step < 6; ++step) {
      CHECK(to_vec(eng.coulomb(a, b, c)) == ref(a, b, c));
      CHECK(to_vec(eng.coulomb(b, a, c)) == ref(b, a, c));
      if (step == 0) center[2] += 0.25;
      if (step == 1) exps[0] *= 1.5;
      if (step == 2) coefs[0] *= -0.5;
      if (step == 3) c.l = 3;
      if (step == 4) c.nprim = 2;
      fix(c);
    }
    // (2) more distinct shells than the table holds and than the rebuild limit (2048 builds), visited twice in
    // two orders: slot collisions, table resets, and pointers to the same data from two shells
    const int n = 2600;
    std::vector<std::array<double, 3>> ex(static_cast<std::size_t>(n));
    std::vector<double> co(static_cast<std::size_t>(n), 1.0);
    std::vector<ShellView> cs(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i);
      ex[k] = {0.2 + 0.001 * i, 0.0, 0.0};
      cs[k] = c;
      cs[k].l = i % 4;
      cs[k].nprim = 1;
      cs[k].exps = ex[k].data();
      cs[k].coefs = &co[k];
      cs[k].center = i % 3 ? center : ex[(k + 1) % ex.size()].data();
      fix(cs[k]);
    }
    int bad = 0;
    for (int pass = 0; pass < 2; ++pass)
      for (int i = 0; i < n; ++i) {
        const ShellView& z = cs[static_cast<std::size_t>(pass ? n - 1 - i : (i * 7) % n)];
        if (to_vec(eng.coulomb(a, b, z)) != ref(a, b, z)) ++bad;
      }
    CHECK(bad == 0);
    // (3) a moved-from engine's successor keeps working with the cache
    DerivEngine moved(std::move(eng));
    CHECK(to_vec(moved.coulomb(a, b, cs[5])) == ref(a, b, cs[5]));
  }
}

TEST_CASE("Engine rejects malformed arguments") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  Engine eng(Angular::Spherical);
  const ShellView good = b.shell(0);
  ShellView bad = good;
  bad.l = 11;
  CHECK_THROWS_AS((void)eng.overlap(good, bad), std::invalid_argument);
  bad = good;
  bad.exps = nullptr;
  CHECK_THROWS_AS((void)eng.coulomb(good, good, bad), std::invalid_argument);
  bad = good;
  bad.nprim = 0;
  CHECK_THROWS_AS((void)eng.kinetic(bad, good), std::invalid_argument);
  CHECK_THROWS_AS((void)eng.multipole(good, good, {0, 0, 0}, 5), std::invalid_argument);
  CHECK_THROWS_AS((void)eng.multipole(good, good, {0, 0, 0}, -1), std::invalid_argument);
  // the engine stays usable after an exception
  CHECK(eng.overlap(good, good).size() == bd(good, Angular::Spherical) * bd(good, Angular::Spherical));
}
