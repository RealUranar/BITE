// C ABI: round trips against the C++ drivers / Engine, queries, error paths.
#include <doctest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

using Vec = std::vector<double>;

std::string gbs_path(const char* name) {
  return (std::filesystem::path(GTOINT_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs")).string();
}
BasisSet load(const char* name) { return load_gaussian94(gbs_path(name)); }

bool same(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// RAII handle
struct CBasis {
  gtoint_basis* h = nullptr;
  CBasis() = default;
  CBasis(const CBasis&) = delete;
  CBasis& operator=(const CBasis&) = delete;
  ~CBasis() { gtoint_basis_destroy(h); }
};

// flat arrays of a C++ basis
struct Flat {
  std::vector<int> l, nprim, ncontr;
  Vec centers, exps, coefs;
};
Flat flatten(const Basis& b) {
  Flat f;
  for (const Shell& s : b.input_shells()) {
    f.l.push_back(s.l);
    f.nprim.push_back(static_cast<int>(s.exponents.size()));
    f.ncontr.push_back(s.ncontr);
    f.centers.insert(f.centers.end(), s.center.begin(), s.center.end());
    f.exps.insert(f.exps.end(), s.exponents.begin(), s.exponents.end());
    f.coefs.insert(f.coefs.end(), s.coefficients.begin(), s.coefficients.end());
  }
  return f;
}

void atoms_flat(const std::vector<Atom>& atoms, std::vector<int>& Z, Vec& xyz) {
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
}

}  // namespace

TEST_CASE("capi: version and build info") {
  int ma = -1, mi = -1, pa = -1;
  CHECK(gtoint_version(&ma, &mi, &pa) == 0);
  const Version v = version();
  CHECK(ma == v.major);
  CHECK(mi == v.minor);
  CHECK(pa == v.patch);
  CHECK(std::string(gtoint_version_string()) == version_string());
  CHECK(std::string(gtoint_build_info()) == build_info());
  CHECK(gtoint_last_error() != nullptr);
}

TEST_CASE("capi: basis from flat arrays and from Gaussian94 equal the C++ basis; queries") {
  const BasisSet svp = load("def2-svp");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const int sph = ang == Angular::Spherical;
    const Basis ref = make_basis(water(), svp, ang);
    const Flat f = flatten(ref);

    CBasis a;
    REQUIRE(gtoint_basis_create(&a.h, static_cast<int64_t>(ref.nshell()), f.l.data(), f.centers.data(),
                                f.nprim.data(), f.ncontr.data(), f.exps.data(), static_cast<int64_t>(f.exps.size()),
                                f.coefs.data(), static_cast<int64_t>(f.coefs.size()), sph, GTOINT_NORM_UNIT) == 0);
    std::vector<int> Z;
    Vec xyz;
    atoms_flat(water(), Z, xyz);
    CBasis g;
    REQUIRE(gtoint_basis_from_gaussian94(&g.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         GTOINT_NORM_UNIT) == 0);

    for (const CBasis* cb : {&a, &g}) {
      int64_t nbf = 0;
      int64_t nshell = 0;
      int is_sph = -1;
      CHECK(gtoint_basis_nbf(cb->h, &nbf) == 0);
      CHECK(gtoint_basis_nshell(cb->h, &nshell) == 0);
      CHECK(gtoint_basis_is_spherical(cb->h, &is_sph) == 0);
      CHECK(static_cast<std::size_t>(nbf) == ref.nbf());
      CHECK(static_cast<std::size_t>(nshell) == ref.nshell());
      CHECK(is_sph == sph);
      for (int64_t i = 0; i < nshell; ++i) {
        int64_t off = -1, size = -1;
        int l = -1;
        CHECK(gtoint_basis_shell_offset(cb->h, i, &off) == 0);
        CHECK(gtoint_basis_shell_size(cb->h, i, &size) == 0);
        CHECK(gtoint_basis_shell_l(cb->h, i, &l) == 0);
        const ShellView sv = ref.shell(static_cast<std::size_t>(i));
        CHECK(static_cast<std::size_t>(off) == sv.offset);
        CHECK(size == sv.nfunc);
        CHECK(l == sv.l);
      }
      // identical overlap matrices -> identical basis
      Vec s(ref.nbf() * ref.nbf());
      gtoint_exec_options one;
      REQUIRE(gtoint_exec_options_init(&one) == 0);
      one.nthreads = 1;
      CHECK(gtoint_overlap(cb->h, s.data(), static_cast<int64_t>(s.size()), &one) == 0);
      CHECK(same(s, overlap(ref)));
    }
  }
}

TEST_CASE("capi: drivers equal the C++ drivers (water def2-SVP / jkfit), all classes, bit-exactly") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const int sph = ang == Angular::Spherical;
    const Basis o = make_basis(water(), svp, ang), x = make_basis(water(), jk, ang);
    CBasis co, cx;
    REQUIRE(gtoint_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         GTOINT_NORM_UNIT) == 0);
    REQUIRE(gtoint_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(),
                                         sph, GTOINT_NORM_UNIT) == 0);
    const std::size_t n = o.nbf(), m = x.nbf();
    ExecOptions e1, e2;
    e1.nthreads = 2;
    e2.nthreads = 2;
    e2.omega = 0.3;
    auto sz = [](const Vec& v) { return static_cast<int64_t>(v.size()); };
    gtoint_exec_options c1, c2;  // same options as e1 / e2
    REQUIRE(gtoint_exec_options_init(&c1) == 0);
    REQUIRE(gtoint_exec_options_init(&c2) == 0);
    c1.nthreads = 2;
    c2.nthreads = 2;
    c2.omega = 0.3;

    Vec r(n * n);
    CHECK(gtoint_overlap(co.h, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, overlap(o, e1)));
    CHECK(gtoint_kinetic(co.h, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, kinetic(o, e1)));

    const std::vector<PointCharge> q = {{8.0, {0.0, 0.0, 0.2}}, {-1.5, {0.5, 1.4, -0.9}}};
    const double qc[2] = {8.0, -1.5};
    const double qx[6] = {0.0, 0.0, 0.2, 0.5, 1.4, -0.9};
    CHECK(gtoint_nuclear(co.h, 2, qc, qx, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, nuclear(o, q, e1)));
    CHECK(gtoint_nuclear(co.h, 0, nullptr, nullptr, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, nuclear(o, {}, e1)));

    const double org[3] = {0.1, -0.2, 0.3};
    for (int order = 0; order <= 3; ++order) {
      Vec mp(static_cast<std::size_t>((order + 1) * (order + 2) / 2) * n * n);
      CHECK(gtoint_multipole(co.h, org, order, mp.data(), sz(mp), &c1) == 0);
      CHECK(same(mp, multipole(o, {org[0], org[1], org[2]}, order, e1)));
    }

    Vec j2(m * m);
    CHECK(gtoint_coulomb_2c(cx.h, j2.data(), sz(j2), &c2) == 0);
    CHECK(same(j2, coulomb_2c(x, e2)));

    Vec ov(n * m), cm(n * m);
    CHECK(gtoint_overlap_mixed(co.h, cx.h, ov.data(), sz(ov), &c1) == 0);
    CHECK(same(ov, overlap(o, x, e1)));
    CHECK(gtoint_coulomb_2c_mixed(co.h, cx.h, cm.data(), sz(cm), &c2) == 0);
    CHECK(same(cm, coulomb_2c(o, x, e2)));

    Vec j3(n * n * m);
    CHECK(gtoint_coulomb_3c(co.h, cx.h, j3.data(), sz(j3), &c2) == 0);
    CHECK(same(j3, coulomb_3c(o, x, e2)));
    CHECK(gtoint_overlap_3c(co.h, cx.h, j3.data(), sz(j3), &c1) == 0);
    CHECK(same(j3, overlap_3c(o, x, e1)));

    Vec j4(n * n * n * n);
    CHECK(gtoint_coulomb_4c(co.h, j4.data(), sz(j4), &c2) == 0);
    CHECK(same(j4, coulomb_4c(o, e2)));
  }
}

TEST_CASE("capi: engine blocks equal the C++ Engine; capacity handling") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const int sph = ang == Angular::Spherical;
    const Basis o = make_basis(water(), svp, ang), x = make_basis(water(), jk, ang);
    CBasis co, cx;
    REQUIRE(gtoint_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         GTOINT_NORM_UNIT) == 0);
    REQUIRE(gtoint_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(),
                                         sph, GTOINT_NORM_UNIT) == 0);
    gtoint_engine* ce = nullptr;
    REQUIRE(gtoint_engine_create(&ce, sph) == 0);
    Engine eng(ang);
    Vec buf(200000);
    const int64_t cap = static_cast<int64_t>(buf.size());
    int64_t nw = -1;
    auto got = [&](std::size_t n) { return Vec(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n)); };
    auto span_vec = [](std::span<const double> s) { return Vec(s.begin(), s.end()); };

    const int64_t ia = 5, ib = 2, ic = 7, id = 9;  // shells of O/H/H
    const ShellView a = o.shell(5), b = o.shell(2), c = x.shell(7), d = o.shell(9);
    const std::vector<PointCharge> q = {{1.0, {0.1, 0.2, 0.3}}};
    const double qc[1] = {1.0}, qx[3] = {0.1, 0.2, 0.3}, org[3] = {0.0, 0.5, 1.0};

    REQUIRE(gtoint_engine_overlap(ce, co.h, ia, co.h, ib, buf.data(), cap, &nw) == 0);
    Vec ref = span_vec(eng.overlap(a, b));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_kinetic(ce, co.h, ia, co.h, ib, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.kinetic(a, b));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_nuclear(ce, co.h, ia, co.h, ib, 1, qc, qx, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.nuclear(a, b, q));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_multipole(ce, co.h, ia, co.h, ib, org, 2, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.multipole(a, b, {org[0], org[1], org[2]}, 2));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_coulomb_2c(ce, co.h, ia, cx.h, ic, 0.4, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, c, 0.4));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_coulomb_3c(ce, co.h, ia, co.h, ib, cx.h, ic, 0.4, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, b, c, 0.4));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_overlap_3c(ce, co.h, ia, co.h, ib, cx.h, ic, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.overlap(a, b, c));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(gtoint_engine_coulomb_4c(ce, co.h, ia, co.h, ib, co.h, ic % 12, co.h, id, 0.0, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, b, o.shell(static_cast<std::size_t>(ic % 12)), d));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));

    // capacity: too small -> error, nothing written, *nwritten = required size
    Vec small(3, -7.0);
    CHECK(gtoint_engine_overlap(ce, co.h, ia, co.h, ib, small.data(), 3, &nw) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(static_cast<std::size_t>(nw) == span_vec(eng.overlap(a, b)).size());
    CHECK(small == Vec(3, -7.0));
    CHECK(std::string(gtoint_last_error()).find("too small") != std::string::npos);
    CHECK(gtoint_engine_destroy(ce) == 0);
  }
}

TEST_CASE("capi: error paths") {
  const std::string path = gbs_path("def2-svp");
  const int Z[1] = {1};
  const double xyz[3] = {0, 0, 0};
  const int l[1] = {0}, np[1] = {1}, nc[1] = {1};
  const double ctr[3] = {0, 0, 0}, ex[1] = {1.0}, co[1] = {1.0};
  Vec buf(4);

  SUBCASE("basis creation") {
    gtoint_basis* b = reinterpret_cast<gtoint_basis*>(0x1);
    CHECK(gtoint_basis_create(nullptr, 1, l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(gtoint_basis_create(&b, 1, nullptr, ctr, np, nc, ex, 1, co, 1, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);  // *out is reset on failure
    CHECK(std::string(gtoint_last_error()).size() > 0);
    const int bad_l[1] = {11};
    CHECK(gtoint_basis_create(&b, 1, bad_l, ctr, np, nc, ex, 1, co, 1, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(std::string(gtoint_last_error()).find("shell 0") != std::string::npos);
    const int neg_l[1] = {-1};
    CHECK(gtoint_basis_create(&b, 1, neg_l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    const int zero_np[1] = {0};
    CHECK(gtoint_basis_create(&b, 1, l, ctr, zero_np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(gtoint_basis_create(&b, -1, l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 1, 1, 17) != 0);  // bad normalisation
    // wrong array lengths: exponents / coefficients must match sum(nprim) / sum(ncontr*nprim) exactly
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, ex, 2, co, 1, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(std::string(gtoint_last_error()).find("exponents") != std::string::npos);
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, ex, 0, co, 1, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 0, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(std::string(gtoint_last_error()).find("coefficients") != std::string::npos);
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, nullptr, 1, co, 1, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);
    // a valid one works and an empty one too
    CHECK(gtoint_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 1, 1, GTOINT_NORM_RAW) == 0);
    CHECK(b != nullptr);
    CHECK(gtoint_basis_destroy(b) == 0);
    CHECK(gtoint_basis_create(&b, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 1, 0) == 0);
    CHECK(gtoint_basis_destroy(b) == 0);
    CHECK(gtoint_basis_destroy(nullptr) == 0);
  }

  SUBCASE("gaussian94 loader") {
    gtoint_basis* b = nullptr;
    CHECK(gtoint_basis_from_gaussian94(&b, nullptr, 1, Z, xyz, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_basis_from_gaussian94(&b, (path + ".missing").c_str(), 1, Z, xyz, 1, 0) == GTOINT_ERR_IO);
    CHECK(std::string(gtoint_last_error()).size() > 0);
    const int Zbad[1] = {118};  // element absent from def2-SVP
    CHECK(gtoint_basis_from_gaussian94(&b, path.c_str(), 1, Zbad, xyz, 1, 0) == GTOINT_ERR_IO);
    CHECK(gtoint_basis_from_gaussian94(&b, path.c_str(), 1, nullptr, xyz, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_basis_from_gaussian94(&b, path.c_str(), -1, Z, xyz, 1, 0) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);
  }

  SUBCASE("queries and drivers with NULL / bad arguments") {
    gtoint_basis* b = nullptr;
    REQUIRE(gtoint_basis_from_gaussian94(&b, path.c_str(), 1, Z, xyz, 1, 0) == 0);
    int64_t nbf = 0, off = 0, ns = 0, v = 0, ncomp = 0;
    int lv = 0;
    CHECK(gtoint_basis_nbf(nullptr, &nbf) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_basis_nbf(b, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_basis_nshell(nullptr, &ns) != 0);
    CHECK(gtoint_basis_shell_offset(b, -1, &off) != 0);
    CHECK(gtoint_basis_shell_offset(b, 1000, &off) != 0);
    CHECK(gtoint_basis_shell_size(b, 1000, &v) != 0);
    CHECK(gtoint_basis_shell_l(b, 1000, &lv) != 0);
    REQUIRE(gtoint_basis_nbf(b, &nbf) == 0);
    REQUIRE(nbf == 5);  // H def2-SVP: 2s + 1p
    CHECK(gtoint_multipole_ncomp(2, &ncomp) == 0);
    CHECK(ncomp == 6);
    CHECK(gtoint_multipole_ncomp(5, &ncomp) == GTOINT_ERR_INVALID_ARGUMENT);

    CHECK(gtoint_overlap(nullptr, buf.data(), 25, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    Vec mat(25);
    CHECK(gtoint_overlap(b, nullptr, 25, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_overlap(b, mat.data(), 24, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(std::string(gtoint_last_error()).find("25") != std::string::npos);
    CHECK(gtoint_overlap(b, mat.data(), -1, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_overlap(b, nullptr, 0, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);  // size query
    CHECK(gtoint_overlap(b, mat.data(), 25, nullptr) == 0);
    CHECK(gtoint_kinetic(b, mat.data(), 3, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_nuclear(b, 2, nullptr, nullptr, mat.data(), 25, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_nuclear(b, -1, nullptr, nullptr, mat.data(), 25, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    const double org[3] = {0, 0, 0};
    Vec big(1000);
    CHECK(gtoint_multipole(b, org, 5, big.data(), 1000, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_multipole(b, org, -1, big.data(), 1000, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_multipole(b, nullptr, 1, big.data(), 1000, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_multipole(b, org, 2, big.data(), 6 * 25 - 1, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_coulomb_2c(b, mat.data(), 1, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_coulomb_3c(b, b, big.data(), 124, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_coulomb_3c(b, nullptr, big.data(), 1000, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_coulomb_4c(b, big.data(), 624, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
    CHECK(gtoint_overlap_mixed(b, nullptr, mat.data(), 25, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    gtoint_exec_options bad;
    REQUIRE(gtoint_exec_options_init(&bad) == 0);
    bad.screening = 17;
    CHECK(gtoint_coulomb_2c(b, mat.data(), 25, &bad) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_exec_options_init(nullptr) == GTOINT_ERR_INVALID_ARGUMENT);

    // basis / engine angular mismatch
    gtoint_engine* e = nullptr;
    REQUIRE(gtoint_engine_create(&e, 0) == 0);  // cartesian engine, spherical basis
    int64_t nw = 0;
    CHECK(gtoint_engine_overlap(e, b, 0, b, 0, mat.data(), 25, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(std::string(gtoint_last_error()).find("engine") != std::string::npos);
    CHECK(gtoint_engine_overlap(nullptr, b, 0, b, 0, mat.data(), 25, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
    gtoint_engine_destroy(e);
    REQUIRE(gtoint_engine_create(&e, 1) == 0);
    CHECK(gtoint_engine_overlap(e, b, 0, b, 99, mat.data(), 25, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_engine_overlap(e, b, 0, b, 0, nullptr, 25, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_engine_overlap(e, b, 0, b, 0, mat.data(), 25, nullptr) == 0);
    CHECK(gtoint_engine_overlap(e, b, 0, b, 0, nullptr, 0, &nw) == GTOINT_ERR_BUFFER_TOO_SMALL);  // size query
    CHECK(nw == 1);  // s shell with 3 primitives contracted: 1 function
    CHECK(gtoint_engine_multipole(e, b, 0, b, 0, org, 9, mat.data(), 25, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
    CHECK(gtoint_engine_create(nullptr, 1) != 0);
    gtoint_engine_destroy(e);

    // bases of different angular type in one driver call
    gtoint_basis* c = nullptr;
    REQUIRE(gtoint_basis_from_gaussian94(&c, path.c_str(), 1, Z, xyz, 0, 0) == 0);
    CHECK(gtoint_overlap_mixed(b, c, big.data(), 1000, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
    gtoint_basis_destroy(c);
    gtoint_basis_destroy(b);
  }
}

TEST_CASE("capi: NULL options equal default options; options take effect") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis co, cx;
  REQUIRE(gtoint_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), 1,
                                       GTOINT_NORM_UNIT) == 0);
  REQUIRE(gtoint_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       GTOINT_NORM_UNIT) == 0);
  gtoint_exec_options def;
  REQUIRE(gtoint_exec_options_init(&def) == 0);
  CHECK(def.nthreads == 0);
  CHECK(def.omega == 0.0);
  CHECK(def.screening == GTOINT_SCREEN_RIGOROUS);
  CHECK(def.threshold == 1e-14);

  const Basis o = make_basis(water(), svp, Angular::Spherical), x = make_basis(water(), jk, Angular::Spherical);
  const std::size_t n = o.nbf(), m = x.nbf();
  Vec a(n * n * m), b(n * n * m);
  auto sz = [](const Vec& v) { return static_cast<int64_t>(v.size()); };
  CHECK(gtoint_coulomb_3c(co.h, cx.h, a.data(), sz(a), nullptr) == 0);
  CHECK(gtoint_coulomb_3c(co.h, cx.h, b.data(), sz(b), &def) == 0);
  CHECK(same(a, b));
  CHECK(gtoint_overlap_3c(co.h, cx.h, a.data(), sz(a), nullptr) == 0);
  CHECK(gtoint_overlap_3c(co.h, cx.h, b.data(), sz(b), &def) == 0);
  CHECK(same(a, b));
  Vec p(n * n), q(n * n);
  CHECK(gtoint_kinetic(co.h, p.data(), sz(p), nullptr) == 0);
  CHECK(gtoint_kinetic(co.h, q.data(), sz(q), &def) == 0);
  CHECK(same(p, q));
  Vec j2a(m * m), j2b(m * m);
  CHECK(gtoint_coulomb_2c(cx.h, j2a.data(), sz(j2a), nullptr) == 0);
  CHECK(gtoint_coulomb_2c(cx.h, j2b.data(), sz(j2b), &def) == 0);
  CHECK(same(j2a, j2b));
  Vec g1(3 * n * n), g2(3 * n * n);
  CHECK(gtoint_overlap_deriv(co.h, g1.data(), sz(g1), nullptr) == 0);
  CHECK(gtoint_overlap_deriv(co.h, g2.data(), sz(g2), &def) == 0);
  CHECK(same(g1, g2));
  // contracted drivers
  Vec D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) D[i * n + i] = 1.0;
  Vec ga(m), gb(m);
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, D.data(), sz(D), ga.data(), sz(ga),
                                   nullptr) == 0);
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, D.data(), sz(D), gb.data(), sz(gb), &def) ==
        0);
  CHECK(same(ga, gb));
  Vec ja(n * n), jb(n * n);
  CHECK(gtoint_build_jk(co.h, 1, D.data(), sz(D), ja.data(), sz(ja), nullptr, 0, nullptr) == 0);
  CHECK(gtoint_build_jk(co.h, 1, D.data(), sz(D), jb.data(), sz(jb), nullptr, 0, &def) == 0);
  CHECK(same(ja, jb));
  // the options are honoured: omega changes the Coulomb metric, screening off is accepted
  gtoint_exec_options lr = def;
  lr.omega = 0.3;
  CHECK(gtoint_coulomb_2c(cx.h, j2b.data(), sz(j2b), &lr) == 0);
  CHECK_FALSE(same(j2a, j2b));
  ExecOptions e;
  e.omega = 0.3;
  CHECK(same(j2b, coulomb_2c(x, e)));
  gtoint_exec_options off = def;
  off.screening = GTOINT_SCREEN_OFF;
  CHECK(gtoint_coulomb_3c(co.h, cx.h, b.data(), sz(b), &off) == 0);
  ExecOptions eoff;
  eoff.screening = Screening::off();
  CHECK(same(b, coulomb_3c(o, x, eoff)));
}

TEST_CASE("capi: too-small buffers and wrong-length inputs give a status and a message") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis co, cx;
  REQUIRE(gtoint_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), 1,
                                       GTOINT_NORM_UNIT) == 0);
  REQUIRE(gtoint_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       GTOINT_NORM_UNIT) == 0);
  int64_t n = 0, m = 0;
  REQUIRE(gtoint_basis_nbf(co.h, &n) == 0);
  REQUIRE(gtoint_basis_nbf(cx.h, &m) == 0);
  auto msg = [] { return std::string(gtoint_last_error()); };
  auto has = [&](const char* s) { return msg().find(s) != std::string::npos; };
  Vec big(static_cast<std::size_t>(n * n * m));  // large enough for every tensor below that is not meant to fail

  // output capacities: one element short -> BUFFER_TOO_SMALL with the required size in the message
  gtoint_exec_options* none = nullptr;
  CHECK(gtoint_overlap(co.h, big.data(), n * n - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(has("too small"));
  CHECK(gtoint_overlap_mixed(co.h, cx.h, big.data(), n * m - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_2c(cx.h, big.data(), m * m - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_3c(co.h, cx.h, big.data(), n * n * m - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_3c_packed(co.h, cx.h, big.data(), n * (n + 1) / 2 * m - 1, none) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_overlap_deriv(co.h, big.data(), 3 * n * n - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_3c_deriv_aux(co.h, cx.h, big.data(), 3 * n * n * m - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_function_integrals(cx.h, big.data(), m - 1) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_function_integrals(cx.h, big.data(), m) == GTOINT_OK);

  // matrices of the contracted drivers
  Vec D(static_cast<std::size_t>(n * n), 0.0), c(static_cast<std::size_t>(m), 0.5), out(static_cast<std::size_t>(n * n));
  for (int64_t i = 0; i < n; ++i) D[static_cast<std::size_t>(i * n + i)] = 1.0;
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, D.data(), n * n, big.data(), m - 1, none) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, D.data(), n * n - 1, big.data(), m, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);  // wrong input length
  CHECK(has("wrong length"));
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, D.data(), n * n + 1, big.data(), m, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);  // longer than required is wrong too
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, 2, D.data(), n * n, big.data(), 2 * m, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);  // ndens inconsistent with nD
  CHECK(gtoint_contract_3c_density(co.h, cx.h, GTOINT_METRIC_COULOMB, -1, D.data(), n * n, big.data(), m, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_contract_3c_coefficients(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, c.data(), m - 1, out.data(), n * n,
                                        none) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_contract_3c_coefficients(co.h, cx.h, GTOINT_METRIC_COULOMB, 1, c.data(), m, out.data(), n * n - 1,
                                        none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_build_jk(co.h, 1, D.data(), n * n - 1, out.data(), n * n, nullptr, 0, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_build_jk(co.h, 1, D.data(), n * n, out.data(), n * n - 1, nullptr, 0, none) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_build_jk(co.h, 1, D.data(), n * n, nullptr, 0, out.data(), n * n - 1, none) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_matrix_ri(co.h, cx.h, 1, D.data(), n * n, out.data(), n * n - 1, none) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);

  // fitter: coefficient capacity, result array capacity, charges length
  gtoint_fitter* f = nullptr;
  REQUIRE(gtoint_fitter_create(&f, cx.h, nullptr) == GTOINT_OK);
  gtoint_fit_result res[2];
  CHECK(gtoint_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m - 1, nullptr, 0) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, res, 0) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(has("results"));
  CHECK(gtoint_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, res, 1) == GTOINT_OK);
  CHECK(gtoint_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, nullptr, 0) == GTOINT_OK);
  const double charge = 1.0;
  CHECK(gtoint_fitter_solve(f, 1, c.data(), m, &charge, 0, big.data(), m, nullptr, 0) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_fitter_solve(f, 1, c.data(), m + 1, nullptr, 0, big.data(), m, nullptr, 0) ==
        GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_fitter_solve(f, 1, c.data(), m, nullptr, 0, big.data(), m, nullptr, 0) == GTOINT_OK);
  CHECK(gtoint_fitter_coulomb_matrix(f, co.h, 1, D.data(), n * n, out.data(), n * n - 1) ==
        GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_fitter_destroy(f) == GTOINT_OK);

  // gradient helpers: input lengths and atom indices
  Vec g(9);
  const std::vector<int64_t> shell_atom = [&] {
    int64_t ns = 0;
    gtoint_basis_nshell(co.h, &ns);
    std::vector<int64_t> v(static_cast<std::size_t>(ns));
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int64_t>(i % 3);
    return v;
  }();
  CHECK(gtoint_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n, g.data(), 9, none) == GTOINT_OK);
  CHECK(gtoint_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n - 1, g.data(), 9, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n, g.data(), 8, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_kinetic_gradient(co.h, shell_atom.data(), 2, D.data(), n * n, g.data(), 9, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);  // atom index 2 >= natom
  CHECK(gtoint_coulomb_2c_gradient(cx.h, nullptr, 3, c.data(), m, c.data(), m - 1, g.data(), 9, none) ==
        GTOINT_ERR_INVALID_ARGUMENT);

  // pair lists
  const int64_t bad_pair[2] = {0, 1};  // j > i
  CHECK(gtoint_coulomb_3c_pairs(co.h, cx.h, bad_pair, 1, big.data(), n * n * m, none) == GTOINT_ERR_INVALID_ARGUMENT);
  const int64_t pair[2] = {1, 0};
  int64_t need = 0;
  REQUIRE(gtoint_pair_blocks_size(co.h, cx.h, pair, 1, &need) == GTOINT_OK);
  CHECK(gtoint_coulomb_3c_pairs(co.h, cx.h, pair, 1, big.data(), need - 1, none) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(gtoint_coulomb_3c_pairs(co.h, cx.h, pair, 1, big.data(), need, none) == GTOINT_OK);

  // derivative engine: capacity and size query
  gtoint_deriv_engine* de = nullptr;
  REQUIRE(gtoint_deriv_engine_create(&de, 1) == GTOINT_OK);
  int64_t nw = 0;
  CHECK(gtoint_deriv_engine_overlap(de, co.h, 0, co.h, 1, nullptr, 0, &nw) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(nw > 0);
  CHECK(gtoint_deriv_engine_overlap(de, co.h, 0, co.h, 1, big.data(), nw, &nw) == GTOINT_OK);
  gtoint_deriv_engine_destroy(de);
}

TEST_CASE("capi: fit info carries the note; a single error channel") {
  const BasisSet jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis cx;
  REQUIRE(gtoint_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       GTOINT_NORM_UNIT) == 0);
  gtoint_fitter* f = nullptr;
  gtoint_fit_options fo;
  REQUIRE(gtoint_fit_options_init(&fo) == GTOINT_OK);
  fo.solver = GTOINT_FIT_SOLVER_EIGEN;
  REQUIRE(gtoint_fitter_create(&f, cx.h, &fo) == GTOINT_OK);
  gtoint_fit_info info;
  std::memset(&info, 0x7f, sizeof info);
  REQUIRE(gtoint_fitter_info(f, &info) == GTOINT_OK);
  CHECK(info.method == GTOINT_FIT_EIGEN_PSEUDOINVERSE);
  const BasisSet jkset = jk;
  const Basis aux = make_basis(water(), jkset, Angular::Spherical);
  FitOptions cfo;
  cfo.solver = FitOptions::Solver::Eigen;
  const DensityFitter cf(aux, cfo);
  const std::size_t len = std::strlen(info.note);
  CHECK(len < sizeof info.note);  // NUL-terminated
  CHECK(std::string(info.note) == cf.info().note.substr(0, sizeof info.note - 1));
  gtoint_fitter_destroy(f);

  // every failing call reports through gtoint_last_error()
  CHECK(gtoint_fitter_create(&f, nullptr, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(std::string(gtoint_last_error()).find("aux") != std::string::npos);
  CHECK(gtoint_overlap_deriv(nullptr, nullptr, 0, nullptr) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(std::string(gtoint_last_error()).find("basis") != std::string::npos);
}
