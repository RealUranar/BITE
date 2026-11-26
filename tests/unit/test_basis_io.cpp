#include "doctest.h"
#include "gtoint/basis_io.hpp"
#include "gtoint/gtoint.hpp"
#include "common/molecules.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>

using namespace gtoint;
namespace fs = std::filesystem;

namespace {

fs::path basis_dir() { return fs::path(GTOINT_SOURCE_DIR) / "data" / "basis"; }

BasisSet load(const char* name) { return load_gaussian94(basis_dir() / (std::string(name) + ".gbs")); }

std::size_t nbf(const std::vector<Atom>& mol, const char* set, Angular a) {
  return make_basis(mol, load(set), a).nbf();
}

std::string error_of(const std::string& text) {
  try {
    parse_gaussian94(text);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

}  // namespace

TEST_CASE("parse_gaussian94: snippet with SP, comments, D exponents") {
  const char* text =
      "! a comment\n"
      "\n"
      "H     0   ! trailing comment\n"
      "S    2   1.00\n"
      "   0.5000000D+01    0.4D+00\n"
      "   1.0               0.6\n"
      "SP   2   1.00\n"
      "   2.0   0.3   0.7\n"
      "   0.5   0.8   0.2\n"
      "****\n"
      "C     0\n"
      "D    1   1.00\n"
      "   1.5  1.0\n"
      "H    1   2.00\n"
      "   0.25  1.0\n"
      "****\n";
  const BasisSet b = parse_gaussian94(text);
  CHECK(b.elements() == std::vector<int>{1, 6});
  const auto h = b.shells(1);
  REQUIRE(h.size() == 3);
  CHECK(h[0].l == 0);
  CHECK(h[0].exponents == std::vector<double>{5.0, 1.0});
  CHECK(h[0].coefficients == std::vector<double>{0.4, 0.6});
  CHECK(h[1].l == 0);
  CHECK(h[1].coefficients == std::vector<double>{0.3, 0.8});
  CHECK(h[2].l == 1);
  CHECK(h[2].exponents == std::vector<double>{2.0, 0.5});
  CHECK(h[2].coefficients == std::vector<double>{0.7, 0.2});
  const auto c = b.shells(6);
  REQUIRE(c.size() == 2);
  CHECK(c[0].l == 2);
  CHECK(c[1].l == 5);
  CHECK(c[1].exponents[0] == doctest::Approx(1.0));  // 0.25 * 2^2
  CHECK_THROWS_AS(b.shells(8), std::out_of_range);
  CHECK_FALSE(b.has_element(8));
}

TEST_CASE("parse_gaussian94: higher l letters, bare L, multi-element line") {
  const char* text =
      "He Ne 0\n"
      "I 1 1.0\n 1.0 1.0\n"
      "K 1 1.0\n 1.0 1.0\n"
      "L 1 1.0\n 1.0 1.0\n"
      "L 1 1.0\n 1.0 1.0 1.0\n"
      "****\n";
  const BasisSet b = parse_gaussian94(text);
  for (int z : {2, 10}) {
    const auto s = b.shells(z);
    REQUIRE(s.size() == 5);
    CHECK(s[0].l == 6);
    CHECK(s[1].l == 7);
    CHECK(s[2].l == 8);
    CHECK(s[3].l == 0);
    CHECK(s[4].l == 1);
  }
}

TEST_CASE("parse_gaussian94: letter L is decided by the column count; SP equals three-column L") {
  // multi-primitive shells: SP (BSE spelling) and a three-column L (original Gaussian meaning) are identical
  const char* sp =
      "H 0\nSP 2 1.00\n 3.0 0.1 0.4\n 1.0 0.9 0.6\n****\n";
  const char* l3 =
      "H 0\nL 2 1.00\n 3.0 0.1 0.4\n 1.0 0.9 0.6\n****\n";
  const BasisSet a = parse_gaussian94(sp), b = parse_gaussian94(l3);
  for (const BasisSet* s : {&a, &b}) {
    const auto h = s->shells(1);
    REQUIRE(h.size() == 2);
    CHECK(h[0].l == 0);
    CHECK(h[1].l == 1);
    CHECK(h[0].exponents == std::vector<double>{3.0, 1.0});
    CHECK(h[1].exponents == std::vector<double>{3.0, 1.0});
    CHECK(h[0].coefficients == std::vector<double>{0.1, 0.9});
    CHECK(h[1].coefficients == std::vector<double>{0.4, 0.6});
  }
  // two columns: the single shell l = 8 (BSE letter sequence S P D F G H I K L M N), also for several primitives
  const BasisSet c = parse_gaussian94("H 0\nL 2 1.00\n 3.0 0.1\n 1.0 0.9\nM 1 1.00\n 1.0 1.0\nN 1 1.00\n 1.0 1.0\n****\n");
  const auto h = c.shells(1);
  REQUIRE(h.size() == 3);
  CHECK(h[0].l == 8);
  CHECK(h[0].coefficients == std::vector<double>{0.1, 0.9});
  CHECK(h[1].l == 9);
  CHECK(h[2].l == 10);
  // mixing column counts inside one L shell is an error with the line number; SP needs three columns
  CHECK(error_of("H 0\nL 2 1.00\n 3.0 0.1\n 1.0 0.9 0.6\n").find("line 4") != std::string::npos);
  CHECK(error_of("H 0\nL 2 1.00\n 3.0 0.1 0.4\n 1.0 0.9\n").find("line 4") != std::string::npos);
  CHECK(error_of("H 0\nL 1 1.00\n 3.0\n").find("line 3") != std::string::npos);
}

TEST_CASE("parse_gaussian94: errors carry line numbers") {
  CHECK(error_of("H 0\nS 1 1.00\n1.0 abc\n").find("line 3") != std::string::npos);
  CHECK(error_of("S 1 1.00\n1.0 1.0\n").find("line 1") != std::string::npos);
  CHECK(error_of("H 0\nQ 1 1.00\n").find("line 2") != std::string::npos);
  CHECK(error_of("H 0\nS 1 1.00\n1.0\n").find("line 3") != std::string::npos);
  CHECK(error_of("H 0\nS 1 1.00\n-1.0 1.0\n").find("line 3") != std::string::npos);
  CHECK(error_of("H 0\nSP 1 1.00\n1.0 1.0\n").find("line 3") != std::string::npos);
  CHECK(error_of("H 0\nS x 1.00\n").find("line 2") != std::string::npos);
  CHECK(error_of("H 0\nS 2 1.00\n1.0 1.0\n****\n").find("line 4") != std::string::npos);
  CHECK_THROWS_AS(parse_gaussian94("H 0\nS 1 1.00\n"), std::runtime_error);  // truncated
  CHECK_THROWS_AS(load_gaussian94(basis_dir() / "does-not-exist.gbs"), std::runtime_error);
}

TEST_CASE("atomic_number / element_symbol") {
  CHECK(atomic_number("H") == 1);
  CHECK(atomic_number("fe") == 26);
  CHECK(atomic_number("OG") == 118);
  CHECK_THROWS_AS(atomic_number("Xx"), std::invalid_argument);
  CHECK_THROWS_AS(atomic_number(""), std::invalid_argument);
  CHECK_THROWS_AS(element_symbol(0), std::out_of_range);
  CHECK_THROWS_AS(element_symbol(119), std::out_of_range);
  for (int z = 1; z <= 118; ++z) CHECK(atomic_number(element_symbol(z)) == z);
  CHECK(element_symbol(79) == "Au");
}

TEST_CASE("make_basis: function counts") {
  namespace T = gtoint::testing;
  const auto w = T::water();
  CHECK(nbf(w, "def2-svp", Angular::Spherical) == 24);  // O 3s2p1d=14, H 2s1p=5
  CHECK(nbf(w, "def2-svp", Angular::Cartesian) == 25);
  CHECK(nbf(T::benzene(), "def2-tzvp", Angular::Spherical) == 222);  // C 5s3p2d1f=31, H 3s1p=6
  CHECK(nbf(w, "cc-pvtz", Angular::Spherical) == 58);  // O 4s3p2d1f=30, H 3s2p1d=14
  // cc-pV6Z: O 7s6p5d4f3g2h1i = 140, H 6s5p4d3f2g1h = 91 (2*91+140)
  const Basis b6 = make_basis(w, load("cc-pv6z"), Angular::Spherical);
  CHECK(b6.nbf() == 322);
  CHECK(b6.max_l() == 6);
  CHECK(nbf(w, "sto-3g", Angular::Spherical) == 7);
  // shells in atom order with atom index
  const Basis b = make_basis(w, load("def2-svp"), Angular::Spherical);
  REQUIRE(b.nshell() == 6 + 3 + 3);
  CHECK(b.shell(0).atom == 0);
  CHECK(b.shell(5).atom == 0);
  CHECK(b.shell(6).atom == 1);
  CHECK(b.shell(11).atom == 2);
  CHECK(b.shell(0).center[2] == doctest::Approx(w[0].position[2]));
  const std::vector<Atom> au{{79, {0, 0, 0}}};
  CHECK_THROWS_AS(make_basis(au, load("def2-svp"), Angular::Spherical), std::out_of_range);
}

TEST_CASE("bundled basis files load and build valid bases") {
  int nfiles = 0;
  for (const auto& e : fs::directory_iterator(basis_dir())) {
    if (e.path().extension() != ".gbs") continue;
    ++nfiles;
    const BasisSet set = load_gaussian94(e.path());
    INFO(e.path().filename().string());
    CHECK(set.name() == e.path().stem().string());
    REQUIRE_FALSE(set.elements().empty());
    for (int z : set.elements()) {
      CHECK(z >= 1);
      CHECK(z <= 36);
      const std::vector<Atom> a{{z, {0.1, 0.2, 0.3}}};
      for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
        const Basis b = make_basis(a, set, ang, Normalization::Unit);
        CHECK(b.nbf() > 0);
      }
    }
  }
  CHECK(nfiles >= 11);
  CHECK(load("sto-3g").elements().size() == 36);
  CHECK(load("def2-svp").has_element(36));
}

TEST_CASE("test molecules: sanity") {
  namespace T = gtoint::testing;
  struct Item {
    const char* name;
    std::vector<Atom> mol;
    std::size_t n;
  };
  const std::vector<Item> items = {
      {"h2", T::h2(), 2},       {"water", T::water(), 3},           {"ammonia", T::ammonia(), 4},
      {"co2", T::co2(), 3},     {"methane", T::methane(), 5},       {"benzene", T::benzene(), 12},
      {"dimer", T::water_dimer_far(), 6}, {"fe_co5", T::fe_co5(), 11}, {"he", T::he_single(), 1}};
  for (const auto& it : items) {
    INFO(it.name);
    CHECK(it.mol.size() == it.n);
    double dmin = 1e30;
    for (std::size_t i = 0; i < it.mol.size(); ++i)
      for (std::size_t j = i + 1; j < it.mol.size(); ++j) {
        double d2 = 0;
        for (int k = 0; k < 3; ++k) {
          const double d = it.mol[i].position[k] - it.mol[j].position[k];
          d2 += d * d;
        }
        dmin = std::min(dmin, std::sqrt(d2));
      }
    if (it.mol.size() > 1) CHECK(dmin > 0.5 * bohr_per_angstrom);
  }
  for (const auto& a : T::co2()) CHECK(std::abs(a.position[0]) + std::abs(a.position[1]) == 0.0);
  for (const auto& a : T::benzene()) CHECK(a.position[2] == 0.0);
  const auto he = T::he_single()[0];
  CHECK(std::abs(he.position[0]) + std::abs(he.position[1]) + std::abs(he.position[2]) > 0.1);
  const auto d = T::water_dimer_far();
  CHECK(d[3].position[0] - d[0].position[0] == doctest::Approx(10.0 * bohr_per_angstrom));
}
