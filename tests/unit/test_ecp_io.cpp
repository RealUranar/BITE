// Gaussian94 ECP reader (parse_gaussian94_ecp, make_ecp) and the basis reader on a combined basis + ECP file.
#include "doctest.h"
#include "gtoint/basis_io.hpp"
#include "gtoint/ecp.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>

using namespace gtoint;

namespace {

std::filesystem::path data_file() { return std::filesystem::path(GTOINT_SOURCE_DIR) / "tests" / "unit" / "data" / "ecp_test.gbs"; }

std::string err_of(const std::string& text) {
  try {
    (void)parse_gaussian94_ecp(text);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

const char* kGood =
    "XE-ECP 1 28\n"
    "p-ul potential\n"
    "  1\n"
    "2 1.0 -2.0\n"
    "s-ul potential\n"
    "  1\n"
    "2 2.0 3.0\n";

}  // namespace

TEST_CASE("ecp io: hand-written file, ECP reader") {
  const EcpSet e = load_gaussian94_ecp(data_file());
  CHECK(e.name() == "ecp_test");
  REQUIRE(e.elements() == std::vector<int>{37, 53});
  CHECK_FALSE(e.has_element(1));
  CHECK_THROWS_AS((void)e.potential(1), std::out_of_range);

  const EcpPotential& rb = e.potential(37);
  CHECK(rb.ncore == 28);
  CHECK(rb.lmax == 3);
  REQUIRE(rb.local.size() == 1);
  CHECK(rb.local[0].power == 2);
  CHECK(rb.local[0].exponent == 3.8431140);
  CHECK(rb.local[0].coefficient == -12.3169000);
  REQUIRE(rb.semilocal.size() == 3);
  REQUIRE(rb.semilocal[0].size() == 3);
  CHECK(rb.semilocal[0][0].exponent == 5.0365510);
  CHECK(rb.semilocal[0][0].coefficient == 89.5001980);
  CHECK(rb.semilocal[1][1].exponent == 1.4707090);
  CHECK(rb.semilocal[2][1].coefficient == 0.9628390);
  CHECK(rb.semilocal[2][2].coefficient == 12.3169000);

  const EcpPotential& io = e.potential(53);
  CHECK(io.ncore == 46);
  CHECK(io.lmax == 4);
  REQUIRE(io.local.size() == 2);
  CHECK(io.local[0].power == 1);
  CHECK(io.local[1].exponent == 0.9);  // Fortran D exponent
  REQUIRE(io.semilocal.size() == 4);
  CHECK(io.semilocal[0][0].power == 0);
  CHECK(io.semilocal[0][0].coefficient == 12.5);
  CHECK(io.semilocal[1].size() == 1);
  CHECK(io.semilocal[2][0].power == 1);
  CHECK(io.semilocal[3][0].coefficient == -5.0);

  const std::vector<Atom> atoms = {{1, {0, 0, 0}}, {37, {1, 2, 3}}, {53, {4, 5, 6}}, {1, {7, 8, 9}}};
  const std::vector<EcpCenter> c = make_ecp(atoms, e);
  REQUIRE(c.size() == 2);
  CHECK(c[0].atom == 1);
  CHECK(c[0].position == std::array<double, 3>{1, 2, 3});
  CHECK(c[0].potential.lmax == 3);
  CHECK(c[1].atom == 2);
  CHECK(c[1].potential.ncore == 46);
}

TEST_CASE("ecp io: combined file with the basis reader") {
  const BasisSet b = load_gaussian94(data_file());
  REQUIRE(b.elements() == std::vector<int>{1, 37});
  CHECK(b.shells(1).size() == 2);
  const auto rb = b.shells(37);
  REQUIRE(rb.size() == 4);  // s, s+p from SP, d
  CHECK(rb[0].l == 0);
  CHECK(rb[1].l == 0);
  CHECK(rb[2].l == 1);
  CHECK(rb[3].l == 2);
  CHECK(rb[3].exponents[0] == 0.45);
  CHECK_FALSE(b.has_element(53));  // an ECP alone opens no basis entry
  // the ECP section alone gives an empty basis set; the basis section alone an empty ECP set
  CHECK(parse_gaussian94(kGood).elements().empty());
  CHECK(parse_gaussian94_ecp("H 0\nS 1 1.00\n 1.0 1.0\n****\n").elements().empty());
  // an ECP section cut short is an error for the basis reader as well
  CHECK_THROWS_AS((void)parse_gaussian94("XE-ECP 1 28\np-ul potential\n 2\n2 1.0 1.0\n"), std::runtime_error);
}

TEST_CASE("ecp io: malformed input") {
  CHECK(err_of(kGood).empty());
  const EcpSet g = parse_gaussian94_ecp(kGood);
  REQUIRE(g.has_element(54));
  CHECK(g.potential(54).semilocal[0][0].coefficient == 3.0);

  auto has = [](const std::string& msg, const char* what) {
    INFO(msg);
    CHECK(msg.find(what) != std::string::npos);
  };
  has(err_of("QQ-ECP 1 28\n"), "unknown element symbol 'QQ'");
  has(err_of("XE-ECP x 28\n"), "invalid ECP lmax");
  has(err_of("XE-ECP 1 -3\n"), "core electron count");
  has(err_of("XE-ECP 1 28\np-ul potential\n 1\n2 1.0 -2.0\n"), "unexpected end of input");
  has(err_of("XE-ECP 1 28\nd-ul potential\n 1\n2 1.0 -2.0\ns-ul potential\n 1\n2 2.0 3.0\n"), "expected the 'p' block title");
  has(err_of("XE-ECP 1 28\np-ul potential\n one\n"), "number of terms");
  has(err_of("XE-ECP 1 28\np-ul potential\n 1\n3 1.0 -2.0\ns-ul potential\n 0\n"), "power must be 0, 1 or 2");
  has(err_of("XE-ECP 1 28\np-ul potential\n 1\n2 -1.0 -2.0\ns-ul potential\n 0\n"), "invalid ECP exponent");
  has(err_of("XE-ECP 1 28\np-ul potential\n 1\n2 1.0 abc\ns-ul potential\n 0\n"), "invalid ECP coefficient");
  has(err_of("XE-ECP 1 28\np-ul potential\n 1\n2 1.0\ns-ul potential\n 0\n"), "power exponent coefficient");
  has(err_of("XE-ECP 1 28\np-ul potential\n 2\n2 1.0 1.0\ns-ul potential\n 0\n"), "line 5");  // too few terms
  CHECK_THROWS_AS((void)load_gaussian94_ecp("does/not/exist.gbs"), std::runtime_error);
}
