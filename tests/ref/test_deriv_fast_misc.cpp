// Remaining fast-path / interface checks of the derivative work:
//  * multipole derivatives (order 1, 2) vs libcint int1e_irp = <a| r_O nabla |b> and int1e_irrp =
//    <a| r_O r_O nabla |b> (nabla on the ket): d/dB_k <a|(r-O)^m|b> = -<a|(r-O)^m d_k b>; A by hermiticity
//    (libcint with the shells swapped, transposed); 1e-10 of the block scale (5e-9 in libcint's digit-loss
//    regime, total angular momentum > 7). Higher orders (3, 4) have no libcint counterpart: they stay
//    validated by finite differences (tests/properties/test_deriv_fd.cpp);
//  * RI-J gradient helper: Schwarz x density screening vs screening off, thread-count independence;
//  * C ABI of the derivative engine (gtoint_deriv_engine_*) vs gtoint::DerivEngine, and the unified error
//    reporting (gtoint_last_error, gtoint_deriv_last_error alias).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "gtoint/basis_io.hpp"
#include "gtoint/derivatives.hpp"
#include "gtoint/gtoint.h"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"
#include "ref/libcint_api.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

using Vec = std::vector<double>;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// |a - b| <= abs + scale * S + rel |b|, S = max |b|
bool close(const Vec& a, const Vec& b, double abs, double scale, double rel, double* worst = nullptr) {
  if (a.size() != b.size()) return false;
  const double S = maxabs(b);
  bool ok = true;
  double w = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    w = std::max(w, d / std::max(S, 1e-300));
    if (!(d <= abs + scale * S + rel * std::abs(b[i]))) ok = false;
  }
  if (worst) *worst = std::max(*worst, w);
  return ok;
}

}  // namespace

TEST_CASE("deriv_fast: multipole derivatives (order 1, 2) vs libcint int1e_irp / int1e_irrp") {
  std::mt19937_64 rng(9202);
  kernel::Workspace ws;
  const std::array<double, 3> O = {0.31, -0.42, 0.57};
  double worst = 0.0;
  for (int la = 0; la <= 4; ++la)
    for (int lb = 0; lb <= 4; ++lb) {
      const Basis b = random_basis(rng, {{la, 3, (la + lb) % 2 + 1}, {lb, 2, 1}}, Angular::Spherical);
      ref::CintEnv env({&b});
      env.set_common_origin(O);
      const ShellView sa = b.shell(0), sb = b.shell(1);
      const std::size_t da = static_cast<std::size_t>(sa.nfunc), db = static_cast<std::size_t>(sb.nfunc);
      for (int order : {1, 2}) {
        const std::size_t nc = static_cast<std::size_t>(kernel::multipole_ncomp(order));
        Vec ours(6 * nc * da * db);
        kernel::multipole_deriv(sa, sb, O.data(), order, Angular::Spherical, ws, ours.data());
        // libcint components: order 1: (m, k) -> m*3 + k; order 2: (i, j, k) -> (i*3 + j)*3 + k
        const int nlc = order == 1 ? 9 : 27;
        auto lc = [&](int s0, int s1, std::size_t d0, std::size_t d1) {
          Vec r(static_cast<std::size_t>(nlc) * d0 * d1);
          int shls[4] = {env.shell_index(0, static_cast<std::size_t>(s0)), env.shell_index(0, static_cast<std::size_t>(s1)), 0, 0};
          (order == 1 ? int1e_irp_sph : int1e_irrp_sph)(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()),
                                                        env.natm(), const_cast<int*>((env.bas)().data()), env.nbas(),
                                                        const_cast<double*>((env.env)().data()), nullptr, nullptr);
          return r;
        };
        const Vec rab = lc(0, 1, da, db), rba = lc(1, 0, db, da);
        // our components in libcint numbering
        std::vector<int> lcc;
        if (order == 1) {
          lcc = {0, 1, 2};
        } else {
          for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j) lcc.push_back(i * 3 + j);
        }
        Vec want(ours.size());
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t c = 0; c < nc; ++c)
            for (std::size_t p = 0; p < da; ++p)
              for (std::size_t q = 0; q < db; ++q) {
                const std::size_t comp = static_cast<std::size_t>(lcc[c]) * 3 + x;
                // centre B: -<a| O d_x b>  (column-major libcint block [comp][a + da b])
                want[((3 + x) * nc + c) * da * db + p * db + q] = -rab[comp * da * db + p + da * q];
                // centre A: -<b| O d_x a> transposed
                want[(x * nc + c) * da * db + p * db + q] = -rba[comp * da * db + q + db * p];
              }
        double w1 = 0.0;
        // libcint's one-electron digit-loss regime (total angular momentum > 7, see test_deriv_blocks.cpp and
        // docs/libcint_accuracy_notes.md): measured 1.6e-10 S at la = lb = 4, order 2
        const double scale = la + lb + order > 7 ? 5e-9 : 1e-10;
        const bool ok = close(ours, want, 1e-12, scale, 1e-9, &w1);
        worst = std::max(worst, w1);
        INFO("multipole order " << order << " la=" << la << " lb=" << lb << ": worst |d|/S " << w1 << ", S "
                                << maxabs(want));
        CHECK(ok);
      }
    }
  std::printf("[deriv_fast] multipole derivatives vs libcint irp/irrp: worst |d|/S %.2e\n", worst);
}

TEST_CASE("deriv_fast: C ABI of the derivative engine and unified error reporting") {
  std::mt19937_64 rng(9203);
  const Basis bas = random_basis(rng, {{2, 3, 1}, {1, 2, 2}, {3, 2, 1}, {0, 3, 1}}, Angular::Spherical);
  std::vector<int> l, nprim, ncontr;
  std::vector<double> centers, exps, coefs;
  for (const Shell& s : bas.input_shells()) {
    l.push_back(s.l);
    nprim.push_back(static_cast<int>(s.exponents.size()));
    ncontr.push_back(s.ncontr);
    centers.insert(centers.end(), s.center.begin(), s.center.end());
    exps.insert(exps.end(), s.exponents.begin(), s.exponents.end());
    coefs.insert(coefs.end(), s.coefficients.begin(), s.coefficients.end());
  }
  gtoint_basis* hb = nullptr;
  REQUIRE(gtoint_basis_create(&hb, static_cast<int64_t>(l.size()), l.data(), centers.data(), nprim.data(), ncontr.data(),
                              exps.data(), static_cast<int64_t>(exps.size()), coefs.data(),
                              static_cast<int64_t>(coefs.size()), 1, GTOINT_NORM_UNIT) == GTOINT_OK);
  gtoint_deriv_engine* de = nullptr;
  REQUIRE(gtoint_deriv_engine_create(&de, 1) == GTOINT_OK);
  // the C handle normalises the input shells itself: compare with a C++ engine on the same normalisation
  DerivEngine eng(Angular::Spherical);
  Vec out(20000);
  int64_t nw = -1;
  auto same = [&](std::span<const double> ref) {
    REQUIRE(nw == static_cast<int64_t>(ref.size()));
    Vec r(ref.begin(), ref.end()), o(out.begin(), out.begin() + nw);
    return close(o, r, 0.0, 0.0, 0.0);
  };
  const std::vector<PointCharge> q = {{1.5, {0.1, 0.2, 0.3}}, {-0.7, {1.0, -0.5, 0.2}}};
  const double qc[2] = {1.5, -0.7}, qx[6] = {0.1, 0.2, 0.3, 1.0, -0.5, 0.2};
  const double org[3] = {0.1, -0.1, 0.2};
  const ShellView s0 = bas.shell(0), s1 = bas.shell(1), s2 = bas.shell(2), s3 = bas.shell(3);
  CHECK(gtoint_deriv_engine_overlap(de, hb, 0, hb, 1, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.overlap(s0, s1)));
  CHECK(gtoint_deriv_engine_kinetic(de, hb, 2, hb, 1, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.kinetic(s2, s1)));
  CHECK(gtoint_deriv_engine_nuclear(de, hb, 0, hb, 2, 2, qc, qx, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.nuclear(s0, s2, q)));
  CHECK(gtoint_deriv_engine_nuclear_all(de, hb, 0, hb, 2, 2, qc, qx, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.nuclear_all(s0, s2, q)));
  CHECK(gtoint_deriv_engine_multipole(de, hb, 1, hb, 1, org, 2, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.multipole(s1, s1, {org[0], org[1], org[2]}, 2)));
  CHECK(gtoint_deriv_engine_coulomb_2c(de, hb, 2, hb, 0, -0.3, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.coulomb(s2, s0, -0.3)));
  CHECK(gtoint_deriv_engine_coulomb_3c(de, hb, 0, hb, 1, hb, 2, 0.3, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.coulomb(s0, s1, s2, 0.3)));
  CHECK(gtoint_deriv_engine_overlap_3c(de, hb, 2, hb, 3, hb, 1, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.overlap(s2, s3, s1)));
  CHECK(gtoint_deriv_engine_coulomb_4c(de, hb, 0, hb, 1, hb, 3, hb, 2, 0.0, out.data(), 20000, &nw) == GTOINT_OK);
  CHECK(same(eng.coulomb(s0, s1, s3, s2, 0.0)));
  // buffer too small: nothing written, required size reported, message through gtoint_last_error
  nw = -1;
  CHECK(gtoint_deriv_engine_overlap(de, hb, 0, hb, 1, out.data(), 3, &nw) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(nw == 6 * 5 * 6);
  CHECK(std::string(gtoint_last_error()).find("too small") != std::string::npos);
  CHECK(gtoint_deriv_engine_overlap(de, hb, 0, hb, 9, out.data(), 20000, &nw) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(std::string(gtoint_last_error()).find("out of range") != std::string::npos);
  // derivative drivers report through gtoint_last_error as well
  CHECK(gtoint_overlap_deriv(hb, out.data(), 1, nullptr) == GTOINT_ERR_BUFFER_TOO_SMALL);
  CHECK(std::string(gtoint_last_error()).find("too small") != std::string::npos);
  CHECK(gtoint_deriv_engine_create(nullptr, 1) == GTOINT_ERR_INVALID_ARGUMENT);
  CHECK(gtoint_deriv_engine_destroy(de) == GTOINT_OK);
  CHECK(gtoint_basis_destroy(hb) == GTOINT_OK);
}

TEST_CASE("deriv_fast: RI-J gradient screening (Schwarz x density) changes the result by less than the threshold scale") {
  const auto atoms = water_dimer_far();
  const auto load = [](const char* name) {
    return load_gaussian94(std::filesystem::path(GTOINT_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
  };
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  std::mt19937_64 rng(9204);
  std::normal_distribution<double> nd(0.0, 0.2);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  std::vector<double> D(n * n), c(m);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = nd(rng);
  for (double& x : c) x = nd(rng);
  for (double omega : {0.0, 0.3, -0.3}) {
    ExecOptions on, off;
    on.omega = off.omega = omega;
    off.screening = Screening::off();
    const std::vector<double> gs = coulomb_3c_gradient(orb, aux, D, c, on);
    const std::vector<double> gf = coulomb_3c_gradient(orb, aux, D, c, off);
    double d = 0.0, s = 0.0;
    for (std::size_t i = 0; i < gs.size(); ++i) {
      d = std::max(d, std::abs(gs[i] - gf[i]));
      s = std::max(s, std::abs(gf[i]));
    }
    INFO("omega " << omega << ": max|screened - unscreened| " << d << " (max |g| " << s << ")");
    CHECK(d <= 1e-11);
    // every thread count gives the same bits
    ExecOptions one = on;
    one.nthreads = 1;
    CHECK(coulomb_3c_gradient(orb, aux, D, c, one) == gs);
  }
}
