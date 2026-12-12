// C ABI: round trips against the C++ drivers / Engine, queries, error paths.
#include <doctest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

std::string gbs_path(const char* name) {
  return (std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs")).string();
}
BasisSet load(const char* name) { return load_gaussian94(gbs_path(name)); }

bool same(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// RAII handle
struct CBasis {
  bite_basis* h = nullptr;
  CBasis() = default;
  CBasis(const CBasis&) = delete;
  CBasis& operator=(const CBasis&) = delete;
  ~CBasis() { bite_basis_destroy(h); }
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

int create_basis(CBasis& cb, const Basis& b) {
  const Flat f = flatten(b);
  return bite_basis_create(&cb.h, static_cast<int64_t>(b.nshell()), f.l.data(), f.centers.data(),
                           f.nprim.data(), f.ncontr.data(), f.exps.data(), static_cast<int64_t>(f.exps.size()),
                           f.coefs.data(), static_cast<int64_t>(f.coefs.size()), b.angular() == Angular::Spherical,
                           static_cast<int>(b.normalization()));
}

struct TestFile {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
      ("bite_capi_" + std::to_string(std::random_device{}()));
  ~TestFile() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

int64_t len(const Vec& v) { return static_cast<int64_t>(v.size()); }

Basis small_basis() {
  return Basis({{0, {0.0, 0.1, 0.0}, {0.7, 0.3}, {0.5, 0.4}, 1, 0},
                {1, {1.5, 0.0, 0.3}, {1.3}, {1.0}, 1, 1}}, Angular::Spherical);
}

void atoms_flat(const std::vector<Atom>& atoms, std::vector<int>& Z, Vec& xyz) {
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
}

}  // namespace

TEST_CASE("capi: AO grid, point potentials and pnucp match C++ bit for bit") {
  const Basis basis = small_basis();
  CBasis cb;
  REQUIRE(create_basis(cb, basis) == BITE_OK);
  const Vec xyz = {0.0, 0.1, 0.0, 1.3, 0.2, 0.3, 0.5, -0.5, 0.8};
  constexpr int64_t npts = 3;
  Vec expected(10 * npts * basis.nbf()), actual(expected.size());
  ao_values(basis, npts, xyz.data(), 2, expected.data());
  CHECK(bite_ao_values(cb.h, npts, xyz.data(), 2, nullptr, 0, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
  REQUIRE(bite_ao_values(cb.h, npts, xyz.data(), 2, actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_ao_values(cb.h, 0, nullptr, 0, nullptr, 0, nullptr) == BITE_OK);
  CHECK(bite_ao_values(cb.h, npts, xyz.data(), 4, actual.data(), len(actual), nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_ao_values(cb.h, npts, xyz.data(), -1, actual.data(), len(actual), nullptr) == BITE_ERR_INVALID_ARGUMENT);
  // deriv 3: 20 components
  CHECK(bite_ao_values(cb.h, npts, xyz.data(), 3, actual.data(), len(actual), nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
  expected.resize(20 * npts * basis.nbf());
  actual.resize(expected.size());
  ao_values(basis, npts, xyz.data(), 3, expected.data());
  REQUIRE(bite_ao_values(cb.h, npts, xyz.data(), 3, actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));

  const std::size_t shell_list[] = {1, 0, 1};
  const int64_t c_shell_list[] = {1, 0, 1};
  expected.resize(4 * npts * ao_nbf(basis, shell_list));
  actual.resize(expected.size());
  ao_values(basis, shell_list, npts, xyz.data(), 1, expected.data());
  REQUIRE(bite_ao_values_subset(cb.h, 3, c_shell_list, npts, xyz.data(), 1,
                                actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  const int64_t bad_shells[] = {0, 2};
  CHECK(bite_ao_values_subset(cb.h, 2, bad_shells, npts, xyz.data(), 1,
                             actual.data(), len(actual), nullptr) == BITE_ERR_INVALID_ARGUMENT);
  expected = ao_shell_radii(basis, 1e-10, 2);
  actual.resize(expected.size());
  REQUIRE(bite_ao_shell_radii(cb.h, 1e-10, 2, actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  expected = ao_shell_radii(basis, 1e-10, 3);
  REQUIRE(bite_ao_shell_radii(cb.h, 1e-10, 3, actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_ao_shell_radii(cb.h, 1e-10, 4, actual.data(), len(actual), nullptr) == BITE_ERR_INVALID_ARGUMENT);

  ExecOptions opt;
  opt.omega = -0.5;
  opt.nthreads = 2;
  bite_exec_options co;
  REQUIRE(bite_exec_options_init(&co) == BITE_OK);
  co.omega = opt.omega;
  co.nthreads = opt.nthreads;
  expected = point_potential(basis, xyz, opt);
  actual.resize(expected.size());
  REQUIRE(bite_point_potential(cb.h, npts, xyz.data(), actual.data(), len(actual), &co) == BITE_OK);
  CHECK(same(expected, actual));
  expected = point_potential_hessian(basis, xyz, opt);
  actual.resize(expected.size());
  REQUIRE(bite_point_potential_hessian(cb.h, npts, xyz.data(), actual.data(), len(actual), &co) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_point_potential_hessian(cb.h, npts, xyz.data(), actual.data(), len(actual) - 1, &co) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  const Vec test_density(basis.nbf() * basis.nbf(), 0.75);
  expected = contract_point_potential_hessian(basis, xyz, test_density, opt);
  actual.resize(expected.size());
  REQUIRE(bite_contract_point_potential_hessian(cb.h, npts, xyz.data(), test_density.data(), len(test_density),
                                                 actual.data(), len(actual), &co) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_contract_point_potential_hessian(cb.h, npts, xyz.data(), test_density.data(), len(test_density) - 1,
                                              actual.data(), len(actual), &co) == BITE_ERR_INVALID_ARGUMENT);

  Vec F(npts * basis.nbf());
  for (std::size_t i = 0; i < F.size(); ++i) F[i] = static_cast<double>(i) / 7.0 - 0.6;
  expected = contract_point_potential(basis, xyz, F, opt);
  actual.resize(expected.size());
  REQUIRE(bite_contract_point_potential(cb.h, npts, xyz.data(), F.data(), len(F),
                                        actual.data(), len(actual), &co) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_contract_point_potential(cb.h, npts, xyz.data(), F.data(), len(F) - 1,
                                      actual.data(), len(actual), &co) == BITE_ERR_INVALID_ARGUMENT);

  const double q[] = {2.0, -0.5};
  const PointCharge charges[] = {{q[0], {xyz[0], xyz[1], xyz[2]}}, {q[1], {xyz[3], xyz[4], xyz[5]}}};
  expected = pnucp(basis, charges, opt);
  actual.resize(expected.size());
  REQUIRE(bite_pnucp(cb.h, 2, q, xyz.data(), actual.data(), len(actual), &co) == BITE_OK);
  CHECK(same(expected, actual));
}

TEST_CASE("capi: ECP loading, ECP integrals and contracted gradients match C++ bit for bit") {
  const Basis basis = small_basis();
  CBasis cb;
  REQUIRE(create_basis(cb, basis) == BITE_OK);
  const std::vector<Atom> atoms = {{1, {0.0, 0.1, 0.0}}, {37, {1.5, 0.0, 0.3}}};
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(atoms, Z, xyz);
  const TestFile file;
  {
    std::ofstream out(file.path);
    out << "RB-ECP 1 28\np-ul potential\n1\n2 1.7 -0.5\ns-ul potential\n1\n2 0.8 1.2\n";
    REQUIRE(static_cast<bool>(out));
  }
  const std::string path = file.path.string();
  const auto centers = make_ecp(atoms, load_gaussian94_ecp(file.path));
  REQUIRE(centers.size() == 1);
  REQUIRE(centers[0].atom == 1);
  bite_ecp_set* set = nullptr;
  REQUIRE(bite_load_gaussian94_ecp(&set, path.c_str()) == BITE_OK);
  bite_ecp_centers* raw = nullptr;
  const int rc = bite_make_ecp(&raw, set, 2, Z.data(), xyz.data());
  CHECK(bite_ecp_set_destroy(set) == BITE_OK);
  REQUIRE(rc == BITE_OK);
  const std::unique_ptr<bite_ecp_centers, decltype(&bite_ecp_centers_destroy)> cc(raw, bite_ecp_centers_destroy);
  Vec expected = ecp(basis, centers), actual(expected.size());
  REQUIRE(bite_ecp(cb.h, cc.get(), actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));

  Vec D(basis.nbf() * basis.nbf());
  for (std::size_t i = 0; i < D.size(); ++i) D[i] = static_cast<double>(i) / 8.0 - 0.5;
  const int64_t shell_atom[] = {0, 1};
  expected = ecp_gradient(basis, centers, D);
  actual.resize(expected.size());
  REQUIRE(bite_ecp_gradient(cb.h, cc.get(), shell_atom, 2, D.data(), len(D),
                            actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_ecp_gradient(cb.h, cc.get(), shell_atom, 2, D.data(), len(D),
                          actual.data(), len(actual) - 1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);

  const double cj[] = {0.5};
  const double ck[] = {-0.25};
  expected = coulomb_4c_gradient(basis, D, D, cj, ck);
  REQUIRE(bite_coulomb_4c_gradient(cb.h, shell_atom, 2, 1, D.data(), len(D), D.data(), len(D),
                                  cj, 1, ck, 1, actual.data(), len(actual), nullptr) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_coulomb_4c_gradient(cb.h, shell_atom, 2, 1, D.data(), len(D), D.data(), len(D),
                                cj, 1, nullptr, 1, actual.data(), len(actual), nullptr) == BITE_ERR_INVALID_ARGUMENT);
}

TEST_CASE("capi: density-fitting B tensors and stored JK match C++ bit for bit") {
  const Basis basis = small_basis();
  CBasis cb;
  REQUIRE(create_basis(cb, basis) == BITE_OK);
  bite_fitter* raw_fitter = nullptr;
  REQUIRE(bite_fitter_create(&raw_fitter, cb.h, nullptr) == BITE_OK);
  const std::unique_ptr<bite_fitter, decltype(&bite_fitter_destroy)> cf(raw_fitter, bite_fitter_destroy);
  const DensityFitter fitter(basis);
  Vec expected = fitter.b_tensor_packed(basis), actual(expected.size());
  REQUIRE(bite_fitter_b_tensor_packed(cf.get(), cb.h, actual.data(), len(actual)) == BITE_OK);
  CHECK(same(expected, actual));

  const int64_t cpairs[] = {1, 0, 0, 0};
  const ShellPair pairs[] = {{1, 0}, {0, 0}};
  const std::size_t naux = fitter.naux(), nvalues = pair_blocks_size(basis, basis, pairs);
  expected.resize(nvalues);
  actual.resize(nvalues);
  fitter.b_tensor_pairs(basis, pairs, expected.data());
  REQUIRE(bite_fitter_b_tensor_pairs(cf.get(), cb.h, cpairs, 2, actual.data(), len(actual)) == BITE_OK);
  CHECK(same(expected, actual));
  expected.resize(nvalues / naux);
  actual.resize(expected.size());
  fitter.b_tensor_pairs(basis, pairs, 1, 2, expected.data());
  REQUIRE(bite_fitter_b_tensor_pairs_range(cf.get(), cb.h, cpairs, 2, 1, 2, actual.data(), len(actual)) == BITE_OK);
  CHECK(same(expected, actual));
  CHECK(bite_fitter_b_tensor_pairs_range(cf.get(), cb.h, cpairs, 2, 2, 1, nullptr, 0) == BITE_ERR_INVALID_ARGUMENT);

  int64_t bytes = 0;
  REQUIRE(bite_stored_jk_bytes_needed(cb.h, &bytes, nullptr) == BITE_OK);
  CHECK(bytes == static_cast<int64_t>(StoredJK::bytes_needed(basis)));
  bite_stored_jk* raw = nullptr;
  CHECK(bite_stored_jk_create(&raw, cb.h, bytes - 1, nullptr) == BITE_ERR_OUT_OF_MEMORY);
  REQUIRE(raw == nullptr);
  REQUIRE(bite_stored_jk_create(&raw, cb.h, bytes, nullptr) == BITE_OK);
  const std::unique_ptr<bite_stored_jk, decltype(&bite_stored_jk_destroy)> cj(raw, bite_stored_jk_destroy);
  const auto stored = StoredJK::create(basis, {}, static_cast<std::size_t>(bytes));
  REQUIRE(stored.has_value());
  Vec D(basis.nbf() * basis.nbf()), J(D.size()), K(D.size()), wantJ(D.size()), wantK(D.size());
  for (std::size_t i = 0; i < D.size(); ++i) D[i] = static_cast<double>(i) / 8.0;
  ExecOptions op;
  op.nonsymmetric_k = true;
  stored->contract(1, D.data(), wantJ.data(), wantK.data(), op);
  REQUIRE(bite_stored_jk_contract(cj.get(), 1, D.data(), len(D), J.data(), len(J),
                                  K.data(), len(K), 1, nullptr) == BITE_OK);
  CHECK(same(J, wantJ));
  CHECK(same(K, wantK));
  CHECK(bite_stored_jk_contract(cj.get(), 1, D.data(), len(D), J.data(), len(J),
                                K.data(), len(K) - 1, 1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);

  const TestFile file;
  const std::string path = file.path.string();
  REQUIRE(bite_stored_jk_save(cj.get(), path.c_str()) == BITE_OK);
  auto cpp_loaded = StoredJK::load(file.path, basis, {}, static_cast<std::size_t>(bytes));
  REQUIRE(cpp_loaded.has_value());
  REQUIRE(bite_stored_jk_load(&raw, path.c_str(), cb.h, bytes, nullptr) == BITE_OK);
  const std::unique_ptr<bite_stored_jk, decltype(&bite_stored_jk_destroy)> loaded(raw, bite_stored_jk_destroy);
  J.assign(D.size(), 0.0);
  K.assign(D.size(), 0.0);
  REQUIRE(bite_stored_jk_contract(loaded.get(), 1, D.data(), len(D), J.data(), len(J),
                                  K.data(), len(K), 1, nullptr) == BITE_OK);
  CHECK(same(J, wantJ));
  CHECK(same(K, wantK));

  // streaming forms: same bits; a buffer below one shell-quartet block is rejected
  const auto blk = static_cast<int64_t>(StoredJK::min_stream_buffer_bytes(basis));
  CHECK(bite_stored_jk_open_streaming(&raw, path.c_str(), cb.h, blk - 1, nullptr) == BITE_ERR_IO);
  REQUIRE(raw == nullptr);
  REQUIRE(bite_stored_jk_open_streaming(&raw, path.c_str(), cb.h, blk, nullptr) == BITE_OK);
  const std::unique_ptr<bite_stored_jk, decltype(&bite_stored_jk_destroy)> streamed(raw, bite_stored_jk_destroy);
  const TestFile created_file;
  const std::string created = created_file.path.string();
  CHECK(bite_stored_jk_create_streaming(&raw, created.c_str(), cb.h, blk - 1, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  REQUIRE(bite_stored_jk_create_streaming(&raw, created.c_str(), cb.h, blk, nullptr) == BITE_OK);
  const std::unique_ptr<bite_stored_jk, decltype(&bite_stored_jk_destroy)> made(raw, bite_stored_jk_destroy);
  for (const bite_stored_jk* h : {streamed.get(), made.get()}) {
    J.assign(D.size(), 0.0);
    K.assign(D.size(), 0.0);
    REQUIRE(bite_stored_jk_contract(h, 1, D.data(), len(D), J.data(), len(J), K.data(), len(K), 1, nullptr) == BITE_OK);
    CHECK(same(J, wantJ));
    CHECK(same(K, wantK));
  }
}

TEST_CASE("capi: version and build info") {
  int ma = -1, mi = -1, pa = -1;
  CHECK(bite_version(&ma, &mi, &pa) == 0);
  const Version v = version();
  CHECK(ma == v.major);
  CHECK(mi == v.minor);
  CHECK(pa == v.patch);
  CHECK(std::string(bite_version_string()) == version_string());
  CHECK(std::string(bite_build_info()) == build_info());
  CHECK(bite_last_error() != nullptr);
}

TEST_CASE("capi: basis from flat arrays and from Gaussian94 equal the C++ basis; queries") {
  const BasisSet svp = load("def2-svp");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const int sph = ang == Angular::Spherical;
    const Basis ref = make_basis(water(), svp, ang);
    const Flat f = flatten(ref);

    CBasis a;
    REQUIRE(bite_basis_create(&a.h, static_cast<int64_t>(ref.nshell()), f.l.data(), f.centers.data(),
                                f.nprim.data(), f.ncontr.data(), f.exps.data(), static_cast<int64_t>(f.exps.size()),
                                f.coefs.data(), static_cast<int64_t>(f.coefs.size()), sph, BITE_NORM_UNIT) == 0);
    std::vector<int> Z;
    Vec xyz;
    atoms_flat(water(), Z, xyz);
    CBasis g;
    REQUIRE(bite_basis_from_gaussian94(&g.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         BITE_NORM_UNIT) == 0);

    for (const CBasis* cb : {&a, &g}) {
      int64_t nbf = 0;
      int64_t nshell = 0;
      int is_sph = -1;
      CHECK(bite_basis_nbf(cb->h, &nbf) == 0);
      CHECK(bite_basis_nshell(cb->h, &nshell) == 0);
      CHECK(bite_basis_is_spherical(cb->h, &is_sph) == 0);
      CHECK(static_cast<std::size_t>(nbf) == ref.nbf());
      CHECK(static_cast<std::size_t>(nshell) == ref.nshell());
      CHECK(is_sph == sph);
      for (int64_t i = 0; i < nshell; ++i) {
        int64_t off = -1, size = -1;
        int l = -1;
        CHECK(bite_basis_shell_offset(cb->h, i, &off) == 0);
        CHECK(bite_basis_shell_size(cb->h, i, &size) == 0);
        CHECK(bite_basis_shell_l(cb->h, i, &l) == 0);
        const ShellView sv = ref.shell(static_cast<std::size_t>(i));
        CHECK(static_cast<std::size_t>(off) == sv.offset);
        CHECK(size == sv.nfunc);
        CHECK(l == sv.l);
      }
      // identical overlap matrices -> identical basis
      Vec s(ref.nbf() * ref.nbf());
      bite_exec_options one;
      REQUIRE(bite_exec_options_init(&one) == 0);
      one.nthreads = 1;
      CHECK(bite_overlap(cb->h, s.data(), static_cast<int64_t>(s.size()), &one) == 0);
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
    REQUIRE(bite_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         BITE_NORM_UNIT) == 0);
    REQUIRE(bite_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(),
                                         sph, BITE_NORM_UNIT) == 0);
    const std::size_t n = o.nbf(), m = x.nbf();
    ExecOptions e1, e2;
    e1.nthreads = 2;
    e2.nthreads = 2;
    e2.omega = 0.3;
    auto sz = [](const Vec& v) { return static_cast<int64_t>(v.size()); };
    bite_exec_options c1, c2;  // same options as e1 / e2
    REQUIRE(bite_exec_options_init(&c1) == 0);
    REQUIRE(bite_exec_options_init(&c2) == 0);
    c1.nthreads = 2;
    c2.nthreads = 2;
    c2.omega = 0.3;

    Vec r(n * n);
    CHECK(bite_overlap(co.h, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, overlap(o, e1)));
    CHECK(bite_kinetic(co.h, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, kinetic(o, e1)));

    const std::vector<PointCharge> q = {{8.0, {0.0, 0.0, 0.2}}, {-1.5, {0.5, 1.4, -0.9}}};
    const double qc[2] = {8.0, -1.5};
    const double qx[6] = {0.0, 0.0, 0.2, 0.5, 1.4, -0.9};
    CHECK(bite_nuclear(co.h, 2, qc, qx, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, nuclear(o, q, e1)));
    CHECK(bite_nuclear(co.h, 0, nullptr, nullptr, r.data(), sz(r), &c1) == 0);
    CHECK(same(r, nuclear(o, {}, e1)));

    const double org[3] = {0.1, -0.2, 0.3};
    for (int order = 0; order <= 3; ++order) {
      Vec mp(static_cast<std::size_t>((order + 1) * (order + 2) / 2) * n * n);
      CHECK(bite_multipole(co.h, org, order, mp.data(), sz(mp), &c1) == 0);
      CHECK(same(mp, multipole(o, {org[0], org[1], org[2]}, order, e1)));
    }

    Vec j2(m * m);
    CHECK(bite_coulomb_2c(cx.h, j2.data(), sz(j2), &c2) == 0);
    CHECK(same(j2, coulomb_2c(x, e2)));

    Vec ov(n * m), cm(n * m);
    CHECK(bite_overlap_mixed(co.h, cx.h, ov.data(), sz(ov), &c1) == 0);
    CHECK(same(ov, overlap(o, x, e1)));
    CHECK(bite_coulomb_2c_mixed(co.h, cx.h, cm.data(), sz(cm), &c2) == 0);
    CHECK(same(cm, coulomb_2c(o, x, e2)));

    Vec j3(n * n * m);
    CHECK(bite_coulomb_3c(co.h, cx.h, j3.data(), sz(j3), &c2) == 0);
    CHECK(same(j3, coulomb_3c(o, x, e2)));
    CHECK(bite_overlap_3c(co.h, cx.h, j3.data(), sz(j3), &c1) == 0);
    CHECK(same(j3, overlap_3c(o, x, e1)));

    Vec j4(n * n * n * n);
    CHECK(bite_coulomb_4c(co.h, j4.data(), sz(j4), &c2) == 0);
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
    REQUIRE(bite_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), sph,
                                         BITE_NORM_UNIT) == 0);
    REQUIRE(bite_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(),
                                         sph, BITE_NORM_UNIT) == 0);
    bite_engine* ce = nullptr;
    REQUIRE(bite_engine_create(&ce, sph) == 0);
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

    REQUIRE(bite_engine_overlap(ce, co.h, ia, co.h, ib, buf.data(), cap, &nw) == 0);
    Vec ref = span_vec(eng.overlap(a, b));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_kinetic(ce, co.h, ia, co.h, ib, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.kinetic(a, b));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_nuclear(ce, co.h, ia, co.h, ib, 1, qc, qx, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.nuclear(a, b, q));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_multipole(ce, co.h, ia, co.h, ib, org, 2, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.multipole(a, b, {org[0], org[1], org[2]}, 2));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_coulomb_2c(ce, co.h, ia, cx.h, ic, 0.4, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, c, 0.4));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_coulomb_3c(ce, co.h, ia, co.h, ib, cx.h, ic, 0.4, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, b, c, 0.4));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_overlap_3c(ce, co.h, ia, co.h, ib, cx.h, ic, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.overlap_3c(a, b, c));
    CHECK(same(got(ref.size()), ref));
    REQUIRE(bite_engine_coulomb_4c(ce, co.h, ia, co.h, ib, co.h, ic % 12, co.h, id, 0.0, buf.data(), cap, &nw) == 0);
    ref = span_vec(eng.coulomb(a, b, o.shell(static_cast<std::size_t>(ic % 12)), d));
    CHECK(static_cast<std::size_t>(nw) == ref.size());
    CHECK(same(got(ref.size()), ref));

    // capacity: too small -> error, nothing written, *nwritten = required size
    Vec small(3, -7.0);
    CHECK(bite_engine_overlap(ce, co.h, ia, co.h, ib, small.data(), 3, &nw) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(static_cast<std::size_t>(nw) == span_vec(eng.overlap(a, b)).size());
    CHECK(small == Vec(3, -7.0));
    CHECK(std::string(bite_last_error()).find("too small") != std::string::npos);
    CHECK(bite_engine_destroy(ce) == 0);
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
    bite_basis* b = reinterpret_cast<bite_basis*>(0x1);
    CHECK(bite_basis_create(nullptr, 1, l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(bite_basis_create(&b, 1, nullptr, ctr, np, nc, ex, 1, co, 1, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);  // *out is reset on failure
    CHECK(std::string(bite_last_error()).size() > 0);
    const int bad_l[1] = {11};
    CHECK(bite_basis_create(&b, 1, bad_l, ctr, np, nc, ex, 1, co, 1, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(std::string(bite_last_error()).find("shell 0") != std::string::npos);
    const int neg_l[1] = {-1};
    CHECK(bite_basis_create(&b, 1, neg_l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    const int zero_np[1] = {0};
    CHECK(bite_basis_create(&b, 1, l, ctr, zero_np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(bite_basis_create(&b, -1, l, ctr, np, nc, ex, 1, co, 1, 1, 0) != 0);
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 1, 1, 17) != 0);  // bad normalisation
    // wrong array lengths: exponents / coefficients must match sum(nprim) / sum(ncontr*nprim) exactly
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, ex, 2, co, 1, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(std::string(bite_last_error()).find("exponents") != std::string::npos);
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, ex, 0, co, 1, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 0, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(std::string(bite_last_error()).find("coefficients") != std::string::npos);
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, nullptr, 1, co, 1, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);
    // a valid one works and an empty one too
    CHECK(bite_basis_create(&b, 1, l, ctr, np, nc, ex, 1, co, 1, 1, BITE_NORM_RAW) == 0);
    CHECK(b != nullptr);
    CHECK(bite_basis_destroy(b) == 0);
    CHECK(bite_basis_create(&b, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 1, 0) == 0);
    CHECK(bite_basis_destroy(b) == 0);
    CHECK(bite_basis_destroy(nullptr) == 0);
  }

  SUBCASE("gaussian94 loader") {
    bite_basis* b = nullptr;
    CHECK(bite_basis_from_gaussian94(&b, nullptr, 1, Z, xyz, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_basis_from_gaussian94(&b, (path + ".missing").c_str(), 1, Z, xyz, 1, 0) == BITE_ERR_IO);
    CHECK(std::string(bite_last_error()).size() > 0);
    const int Zbad[1] = {118};  // element absent from def2-SVP
    CHECK(bite_basis_from_gaussian94(&b, path.c_str(), 1, Zbad, xyz, 1, 0) == BITE_ERR_IO);
    CHECK(bite_basis_from_gaussian94(&b, path.c_str(), 1, nullptr, xyz, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_basis_from_gaussian94(&b, path.c_str(), -1, Z, xyz, 1, 0) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(b == nullptr);
  }

  SUBCASE("queries and drivers with NULL / bad arguments") {
    bite_basis* b = nullptr;
    REQUIRE(bite_basis_from_gaussian94(&b, path.c_str(), 1, Z, xyz, 1, 0) == 0);
    int64_t nbf = 0, off = 0, ns = 0, v = 0, ncomp = 0;
    int lv = 0;
    CHECK(bite_basis_nbf(nullptr, &nbf) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_basis_nbf(b, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_basis_nshell(nullptr, &ns) != 0);
    CHECK(bite_basis_shell_offset(b, -1, &off) != 0);
    CHECK(bite_basis_shell_offset(b, 1000, &off) != 0);
    CHECK(bite_basis_shell_size(b, 1000, &v) != 0);
    CHECK(bite_basis_shell_l(b, 1000, &lv) != 0);
    REQUIRE(bite_basis_nbf(b, &nbf) == 0);
    REQUIRE(nbf == 5);  // H def2-SVP: 2s + 1p
    CHECK(bite_multipole_ncomp(2, &ncomp) == 0);
    CHECK(ncomp == 6);
    CHECK(bite_multipole_ncomp(5, &ncomp) == BITE_ERR_INVALID_ARGUMENT);

    CHECK(bite_overlap(nullptr, buf.data(), 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    Vec mat(25);
    CHECK(bite_overlap(b, nullptr, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_overlap(b, mat.data(), 24, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(std::string(bite_last_error()).find("25") != std::string::npos);
    CHECK(bite_overlap(b, mat.data(), -1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_overlap(b, nullptr, 0, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);  // size query
    CHECK(bite_overlap(b, mat.data(), 25, nullptr) == 0);
    CHECK(bite_kinetic(b, mat.data(), 3, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_nuclear(b, 2, nullptr, nullptr, mat.data(), 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_nuclear(b, -1, nullptr, nullptr, mat.data(), 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    const double org[3] = {0, 0, 0};
    Vec big(1000);
    CHECK(bite_multipole(b, org, 5, big.data(), 1000, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_multipole(b, org, -1, big.data(), 1000, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_multipole(b, nullptr, 1, big.data(), 1000, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_multipole(b, org, 2, big.data(), 6 * 25 - 1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_2c(b, mat.data(), 1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_3c(b, b, big.data(), 124, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_3c(b, nullptr, big.data(), 1000, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_4c(b, big.data(), 624, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_overlap_mixed(b, nullptr, mat.data(), 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    bite_exec_options bad;
    REQUIRE(bite_exec_options_init(&bad) == 0);
    bad.screening = 17;
    CHECK(bite_coulomb_2c(b, mat.data(), 25, &bad) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_exec_options_init(nullptr) == BITE_ERR_INVALID_ARGUMENT);

    // basis / engine angular mismatch
    bite_engine* e = nullptr;
    REQUIRE(bite_engine_create(&e, 0) == 0);  // cartesian engine, spherical basis
    int64_t nw = 0;
    CHECK(bite_engine_overlap(e, b, 0, b, 0, mat.data(), 25, &nw) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(std::string(bite_last_error()).find("engine") != std::string::npos);
    CHECK(bite_engine_overlap(nullptr, b, 0, b, 0, mat.data(), 25, &nw) == BITE_ERR_INVALID_ARGUMENT);
    bite_engine_destroy(e);
    REQUIRE(bite_engine_create(&e, 1) == 0);
    CHECK(bite_engine_overlap(e, b, 0, b, 99, mat.data(), 25, &nw) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_engine_overlap(e, b, 0, b, 0, nullptr, 25, &nw) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_engine_overlap(e, b, 0, b, 0, mat.data(), 25, nullptr) == 0);
    CHECK(bite_engine_overlap(e, b, 0, b, 0, nullptr, 0, &nw) == BITE_ERR_BUFFER_TOO_SMALL);  // size query
    CHECK(nw == 1);  // s shell with 3 primitives contracted: 1 function
    CHECK(bite_engine_multipole(e, b, 0, b, 0, org, 9, mat.data(), 25, &nw) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_engine_create(nullptr, 1) != 0);
    bite_engine_destroy(e);

    // bases of different angular type in one driver call
    bite_basis* c = nullptr;
    REQUIRE(bite_basis_from_gaussian94(&c, path.c_str(), 1, Z, xyz, 0, 0) == 0);
    CHECK(bite_overlap_mixed(b, c, big.data(), 1000, nullptr) == BITE_ERR_INVALID_ARGUMENT);
    bite_basis_destroy(c);
    bite_basis_destroy(b);
  }
}

TEST_CASE("capi: NULL options equal default options; options take effect") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis co, cx;
  REQUIRE(bite_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), 1,
                                       BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       BITE_NORM_UNIT) == 0);
  bite_exec_options def;
  REQUIRE(bite_exec_options_init(&def) == 0);
  CHECK(def.nthreads == 0);
  CHECK(def.omega == 0.0);
  CHECK(def.screening == BITE_SCREEN_RIGOROUS);
  CHECK(def.threshold == 1e-14);

  const Basis o = make_basis(water(), svp, Angular::Spherical), x = make_basis(water(), jk, Angular::Spherical);
  const std::size_t n = o.nbf(), m = x.nbf();
  Vec a(n * n * m), b(n * n * m);
  auto sz = [](const Vec& v) { return static_cast<int64_t>(v.size()); };
  CHECK(bite_coulomb_3c(co.h, cx.h, a.data(), sz(a), nullptr) == 0);
  CHECK(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &def) == 0);
  CHECK(same(a, b));
  CHECK(bite_overlap_3c(co.h, cx.h, a.data(), sz(a), nullptr) == 0);
  CHECK(bite_overlap_3c(co.h, cx.h, b.data(), sz(b), &def) == 0);
  CHECK(same(a, b));
  Vec p(n * n), q(n * n);
  CHECK(bite_kinetic(co.h, p.data(), sz(p), nullptr) == 0);
  CHECK(bite_kinetic(co.h, q.data(), sz(q), &def) == 0);
  CHECK(same(p, q));
  Vec j2a(m * m), j2b(m * m);
  CHECK(bite_coulomb_2c(cx.h, j2a.data(), sz(j2a), nullptr) == 0);
  CHECK(bite_coulomb_2c(cx.h, j2b.data(), sz(j2b), &def) == 0);
  CHECK(same(j2a, j2b));
  Vec g1(3 * n * n), g2(3 * n * n);
  CHECK(bite_overlap_deriv(co.h, g1.data(), sz(g1), nullptr) == 0);
  CHECK(bite_overlap_deriv(co.h, g2.data(), sz(g2), &def) == 0);
  CHECK(same(g1, g2));
  // contracted drivers
  Vec D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) D[i * n + i] = 1.0;
  Vec ga(m), gb(m);
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 1, D.data(), sz(D), ga.data(), sz(ga),
                                   nullptr) == 0);
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 1, D.data(), sz(D), gb.data(), sz(gb), &def) ==
        0);
  CHECK(same(ga, gb));
  Vec ja(n * n), jb(n * n);
  CHECK(bite_build_jk(co.h, 1, D.data(), sz(D), ja.data(), sz(ja), nullptr, 0, nullptr) == 0);
  CHECK(bite_build_jk(co.h, 1, D.data(), sz(D), jb.data(), sz(jb), nullptr, 0, &def) == 0);
  CHECK(same(ja, jb));
  // the options are honoured: omega changes the Coulomb metric, screening off is accepted
  bite_exec_options lr = def;
  lr.omega = 0.3;
  CHECK(bite_coulomb_2c(cx.h, j2b.data(), sz(j2b), &lr) == 0);
  CHECK_FALSE(same(j2a, j2b));
  ExecOptions e;
  e.omega = 0.3;
  CHECK(same(j2b, coulomb_2c(x, e)));
  bite_exec_options off = def;
  off.screening = BITE_SCREEN_OFF;
  CHECK(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &off) == 0);
  ExecOptions eoff;
  eoff.screening = Screening::off();
  const Vec unscreened = coulomb_3c(o, x, eoff);
  CHECK(same(b, unscreened));
  const bite_exec_options zero{};
  REQUIRE(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &zero) == BITE_OK);
  CHECK(same(b, unscreened));
  for (int mode : {BITE_SCREEN_RIGOROUS, BITE_SCREEN_ESTIMATE}) {
    bite_exec_options checked = def;
    checked.screening = mode;
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
      checked.threshold = value;
      CHECK(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &checked) == BITE_ERR_INVALID_ARGUMENT);
      CHECK(std::string(bite_last_error()).find("screening threshold") != std::string::npos);
    }
    checked.threshold = -1.0;
    REQUIRE(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &checked) == BITE_OK);
    CHECK(same(b, unscreened));
  }
  off.threshold = std::numeric_limits<double>::quiet_NaN();
  REQUIRE(bite_coulomb_3c(co.h, cx.h, b.data(), sz(b), &off) == BITE_OK);
  CHECK(same(b, unscreened));
}

TEST_CASE("capi: too-small buffers and wrong-length inputs give a status and a message") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis co, cx;
  REQUIRE(bite_basis_from_gaussian94(&co.h, gbs_path("def2-svp").c_str(), 3, Z.data(), xyz.data(), 1,
                                       BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       BITE_NORM_UNIT) == 0);
  int64_t n = 0, m = 0;
  REQUIRE(bite_basis_nbf(co.h, &n) == 0);
  REQUIRE(bite_basis_nbf(cx.h, &m) == 0);
  auto msg = [] { return std::string(bite_last_error()); };
  auto has = [&](const char* s) { return msg().find(s) != std::string::npos; };
  Vec big(static_cast<std::size_t>(n * n * m));  // large enough for every tensor below that is not meant to fail

  // output capacities: one element short -> BUFFER_TOO_SMALL with the required size in the message
  bite_exec_options* none = nullptr;
  CHECK(bite_overlap(co.h, big.data(), n * n - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(has("too small"));
  CHECK(bite_overlap_mixed(co.h, cx.h, big.data(), n * m - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_2c(cx.h, big.data(), m * m - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c(co.h, cx.h, big.data(), n * n * m - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_packed(co.h, cx.h, big.data(), n * (n + 1) / 2 * m - 1, none) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_overlap_deriv(co.h, big.data(), 3 * n * n - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_deriv_aux(co.h, cx.h, big.data(), 3 * n * n * m - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_function_integrals(cx.h, big.data(), m - 1) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_function_integrals(cx.h, big.data(), m) == BITE_OK);

  // matrices of the contracted drivers
  Vec D(static_cast<std::size_t>(n * n), 0.0), c(static_cast<std::size_t>(m), 0.5), out(static_cast<std::size_t>(n * n));
  for (int64_t i = 0; i < n; ++i) D[static_cast<std::size_t>(i * n + i)] = 1.0;
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 1, D.data(), n * n, big.data(), m - 1, none) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 1, D.data(), n * n - 1, big.data(), m, none) ==
        BITE_ERR_INVALID_ARGUMENT);  // wrong input length
  CHECK(has("wrong length"));
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 1, D.data(), n * n + 1, big.data(), m, none) ==
        BITE_ERR_INVALID_ARGUMENT);  // longer than required is wrong too
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, 2, D.data(), n * n, big.data(), 2 * m, none) ==
        BITE_ERR_INVALID_ARGUMENT);  // ndens inconsistent with nD
  CHECK(bite_contract_3c_density(co.h, cx.h, BITE_METRIC_COULOMB, -1, D.data(), n * n, big.data(), m, none) ==
        BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_contract_3c_coefficients(co.h, cx.h, BITE_METRIC_COULOMB, 1, c.data(), m - 1, out.data(), n * n,
                                        none) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_contract_3c_coefficients(co.h, cx.h, BITE_METRIC_COULOMB, 1, c.data(), m, out.data(), n * n - 1,
                                        none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_build_jk(co.h, 1, D.data(), n * n - 1, out.data(), n * n, nullptr, 0, none) ==
        BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_build_jk(co.h, 1, D.data(), n * n, out.data(), n * n - 1, nullptr, 0, none) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_build_jk(co.h, 1, D.data(), n * n, nullptr, 0, out.data(), n * n - 1, none) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_matrix_ri(co.h, cx.h, 1, D.data(), n * n, out.data(), n * n - 1, none) ==
        BITE_ERR_BUFFER_TOO_SMALL);

  // fitter: coefficient capacity, result array capacity, charges length
  bite_fitter* f = nullptr;
  REQUIRE(bite_fitter_create(&f, cx.h, nullptr) == BITE_OK);
  bite_fit_result res[2];
  CHECK(bite_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m - 1, nullptr, 0) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, res, 0) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(has("results"));
  CHECK(bite_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, res, 1) == BITE_OK);
  CHECK(bite_fitter_fit(f, co.h, 1, D.data(), n * n, big.data(), m, nullptr, 0) == BITE_OK);
  const double charge = 1.0;
  CHECK(bite_fitter_solve(f, 1, c.data(), m, &charge, 0, big.data(), m, nullptr, 0) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_fitter_solve(f, 1, c.data(), m + 1, nullptr, 0, big.data(), m, nullptr, 0) ==
        BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_fitter_solve(f, 1, c.data(), m, nullptr, 0, big.data(), m, nullptr, 0) == BITE_OK);
  CHECK(bite_fitter_coulomb_matrix(f, co.h, 1, D.data(), n * n, out.data(), n * n - 1) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_fitter_destroy(f) == BITE_OK);

  // gradient helpers: input lengths and atom indices
  Vec g(9);
  const std::vector<int64_t> shell_atom = [&] {
    int64_t ns = 0;
    bite_basis_nshell(co.h, &ns);
    std::vector<int64_t> v(static_cast<std::size_t>(ns));
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int64_t>(i % 3);
    return v;
  }();
  CHECK(bite_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n, g.data(), 9, none) == BITE_OK);
  CHECK(bite_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n - 1, g.data(), 9, none) ==
        BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_kinetic_gradient(co.h, nullptr, 3, D.data(), n * n, g.data(), 8, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_kinetic_gradient(co.h, shell_atom.data(), 2, D.data(), n * n, g.data(), 9, none) ==
        BITE_ERR_INVALID_ARGUMENT);  // atom index 2 >= natom
  CHECK(bite_coulomb_2c_gradient(cx.h, nullptr, 3, c.data(), m, c.data(), m - 1, g.data(), 9, none) ==
        BITE_ERR_INVALID_ARGUMENT);

  // pair lists
  const int64_t bad_pair[2] = {0, 1};  // j > i
  CHECK(bite_coulomb_3c_pairs(co.h, cx.h, bad_pair, 1, big.data(), n * n * m, none) == BITE_ERR_INVALID_ARGUMENT);
  const int64_t pair[2] = {1, 0};
  int64_t need = 0;
  REQUIRE(bite_pair_blocks_size(co.h, cx.h, pair, 1, &need) == BITE_OK);
  CHECK(bite_coulomb_3c_pairs(co.h, cx.h, pair, 1, big.data(), need - 1, none) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_pairs(co.h, cx.h, pair, 1, big.data(), need, none) == BITE_OK);

  // derivative engine: capacity and size query
  bite_deriv_engine* de = nullptr;
  REQUIRE(bite_deriv_engine_create(&de, 1) == BITE_OK);
  int64_t nw = 0;
  CHECK(bite_deriv_engine_overlap(de, co.h, 0, co.h, 1, nullptr, 0, &nw) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(nw > 0);
  CHECK(bite_deriv_engine_overlap(de, co.h, 0, co.h, 1, big.data(), nw, &nw) == BITE_OK);
  bite_deriv_engine_destroy(de);
}

TEST_CASE("capi: fit info carries the note; a single error channel") {
  const BasisSet jk = load("def2-universal-jkfit");
  std::vector<int> Z;
  Vec xyz;
  atoms_flat(water(), Z, xyz);
  CBasis cx;
  REQUIRE(bite_basis_from_gaussian94(&cx.h, gbs_path("def2-universal-jkfit").c_str(), 3, Z.data(), xyz.data(), 1,
                                       BITE_NORM_UNIT) == 0);
  bite_fitter* f = nullptr;
  bite_fit_options fo;
  REQUIRE(bite_fit_options_init(&fo) == BITE_OK);
  fo.exec.nthreads = 4;
  fo.solver = BITE_FIT_SOLVER_EIGEN;
  REQUIRE(bite_fitter_create_with_metric_threads(&f, cx.h, &fo, 1) == BITE_OK);
  bite_fit_info info;
  std::memset(&info, 0x7f, sizeof info);
  REQUIRE(bite_fitter_info(f, &info) == BITE_OK);
  CHECK(info.method == BITE_FIT_EIGEN_PSEUDOINVERSE);
  const BasisSet jkset = jk;
  const Basis aux = make_basis(water(), jkset, Angular::Spherical);
  FitOptions cfo;
  cfo.solver = FitOptions::Solver::Eigen;
  cfo.exec.nthreads = 1;
  const DensityFitter cf(aux, cfo);
  const std::size_t len = std::strlen(info.note);
  CHECK(len < sizeof info.note);  // NUL-terminated
  CHECK(std::string(info.note) == cf.info().note.substr(0, sizeof info.note - 1));
  const auto n = static_cast<int64_t>(aux.nbf());
  const Vec gamma(aux.nbf(), 0.125);
  Vec actual(gamma.size()), expected(gamma.size());
  REQUIRE(bite_fitter_solve(f, 1, gamma.data(), n, nullptr, 0, actual.data(), n, nullptr, 0) == BITE_OK);
  cf.solve(1, gamma.data(), expected.data());
  CHECK(actual == expected);
  bite_fitter_destroy(f);
  CHECK(bite_fitter_create_with_metric_threads(&f, cx.h, &fo, -1) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(f == nullptr);
  CHECK(std::string(bite_last_error()).find("metric_threads") != std::string::npos);

  // every failing call reports through bite_last_error()
  CHECK(bite_fitter_create(&f, nullptr, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(std::string(bite_last_error()).find("aux") != std::string::npos);
  CHECK(bite_overlap_deriv(nullptr, nullptr, 0, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(std::string(bite_last_error()).find("basis") != std::string::npos);
}
