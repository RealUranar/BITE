// build_jk and StoredJK (build + contract) against J and K contracted in plain loops from the dense libcint
// (mu nu|la si) tensor (ref::coulomb_4c; erfc = full - erf as in test_drivers.cpp). Nothing of BITE enters the
// reference except the basis, the geometry and the libcint environment arrays.
//   J[mu nu] = sum (mu nu|la si) D[la si]      K[mu nu] = sum (mu la|nu si) D[la si]
// (K of (D + D^T)/2 by default, of D as passed with nonsymmetric_k).
// Molecules: water cc-pVTZ (58 functions, d and f), ethane def2-SVP (58, two heavy atoms).
// Densities: three at once (two symmetric, one non-symmetric); operators 1/r, erf(0.3 r)/r (water only), erfc(0.3 r)/r.
// Tolerances (max |ours - ref| / max |ref|, all elements):
//   * screening off / stored tau_b = 0: 1e-10 (rounding + libcint's accuracy; water cc-pVTZ has L <= 12 so
//     libcint is inside the strict regime of test_coulomb_4c.cpp);
//   * default screening 1e-14: every skipped term is below nbf^2 tau max(1, max|D|) (fock.hpp / stored_jk.hpp),
//     added to the rounding tolerance; 1e-9: the same bound with tau = 1e-9.
// 1 thread and 4 threads (without OpenMP both are serial).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

constexpr double kRound = 1e-10;  // relative to the largest reference element

// Plain-loop reference contraction of the dense tensor T[mu][nu][la][si].
void contract_ref(const Vec& T, std::size_t n, std::size_t nd, const Vec& D, bool symK, Vec& J, Vec& K) {
  const std::size_t n2 = n * n;
  J.assign(nd * n2, 0.0);
  K.assign(nd * n2, 0.0);
  for (std::size_t d = 0; d < nd; ++d) {
    const double* Dd = D.data() + d * n2;
    Vec Dk(Dd, Dd + n2);
    if (symK)
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) Dk[a * n + b] = 0.5 * (Dd[a * n + b] + Dd[b * n + a]);
    for (std::size_t m = 0; m < n; ++m)
      for (std::size_t v = 0; v < n; ++v) {
        double j = 0.0, k = 0.0;
        for (std::size_t l = 0; l < n; ++l)
          for (std::size_t s = 0; s < n; ++s) {
            j += T[((m * n + v) * n + l) * n + s] * Dd[l * n + s];
            k += T[((m * n + l) * n + v) * n + s] * Dk[l * n + s];
          }
        J[d * n2 + m * n + v] = j;
        K[d * n2 + m * n + v] = k;
      }
  }
}

double max_dev(const double* a, const Vec& ref, std::size_t off, std::size_t len) {
  double e = 0.0;
  for (std::size_t i = 0; i < len; ++i) e = std::max(e, std::fabs(a[i] - ref[off + i]));
  return e;
}

struct Worst {
  double ratio = 0.0;  // max error / tolerance over everything checked
};

// error of `got` (nd blocks) against `ref`, tolerance tol_abs = kRound max|ref| + extra
void check(const std::string& label, const double* got, const Vec& ref, double extra, Worst& w) {
  const double tol = kRound * max_abs(ref) + extra;
  const double e = max_dev(got, ref, 0, ref.size());
  w.ratio = std::max(w.ratio, e / tol);
  INFO(label << ": max abs error " << e << " (max |ref| " << max_abs(ref) << "), tolerance " << tol);
  CHECK(e <= tol);
}

ExecOptions eo(double omega, int nt, double tau, bool nonsym = false) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nt;
  o.nonsymmetric_k = nonsym;
  if (tau > 0)
    o.screening.threshold = tau;
  else
    o.screening = Screening::off();
  return o;
}

void run(const std::string& name, const std::vector<Atom>& atoms, const char* bas, const std::vector<double>& omegas) {
  const Basis orb = load_basis(atoms, bas);
  const std::size_t n = orb.nbf(), n2 = n * n, nd = 3;
  REQUIRE(n <= 60);
  Vec D = random_density(orb, 11);
  for (const Vec& d : {random_density(orb, 12), random_density(orb, 13, false)}) D.insert(D.end(), d.begin(), d.end());
  const double dmax = std::max(1.0, max_abs(D));
  const Vec full = ref::coulomb_4c(orb, 0.0);
  Worst wb, ws;
  Vec erf;  // libcint erf tensor, computed once
  for (double omega : omegas) {
    const std::string tag = name + "/" + bas + " omega=" + std::to_string(omega);
    Vec T = full;
    if (omega != 0.0) {
      if (erf.empty()) erf = ref::coulomb_4c(orb, std::fabs(omega));
      T = erf;
      if (omega < 0)
        for (std::size_t i = 0; i < T.size(); ++i) T[i] = full[i] - T[i];  // erfc = full - erf
    }
    Vec Jr, Kr, Knr, Jx;
    contract_ref(T, n, nd, D, true, Jr, Kr);
    contract_ref(T, n, nd, D, false, Jx, Knr);  // K of D as passed
    std::vector<std::pair<int, double>> combos = {{4, 1e-14}, {1, 0.0}};  // (threads, tau)
    if (omega == omegas[0]) combos = {{1, 1e-14}, {4, 0.0}, {4, 1e-9}};
    {
      for (const auto& [nt, tau] : combos) {
        const double extra = tau > 0 ? static_cast<double>(n2) * tau * dmax : 0.0;
        const std::string t = tag + " nt=" + std::to_string(nt) + " tau=" + std::to_string(tau);
        // ---- build_jk: both, then J only, K only, non-symmetric K
        const JKResult x = build_jk(orb, D, true, true, eo(omega, nt, tau));
        check("build_jk J " + t, x.J.data(), Jr, extra, wb);
        check("build_jk K " + t, x.K.data(), Kr, extra, wb);
        const JKResult jo = build_jk(orb, D, true, false, eo(omega, nt, tau));
        const JKResult ko = build_jk(orb, D, false, true, eo(omega, nt, tau));
        CHECK(jo.K.empty());
        CHECK(ko.J.empty());
        check("build_jk J-only " + t, jo.J.data(), Jr, extra, wb);
        check("build_jk K-only " + t, ko.K.data(), Kr, extra, wb);
        const JKResult xn = build_jk(orb, D, false, true, eo(omega, nt, tau, true));
        check("build_jk nonsym K " + t, xn.K.data(), Knr, extra, wb);
        // ---- StoredJK built with the same options
        std::string why;
        const auto st = StoredJK::create(orb, eo(omega, nt, tau), std::size_t{1} << 30, &why);
        REQUIRE_MESSAGE(st.has_value(), why);
        Vec J(nd * n2), K(nd * n2), Kn(nd * n2);
        st->contract(nd, D.data(), J.data(), K.data(), eo(omega, nt, tau));
        check("StoredJK J " + t, J.data(), Jr, extra, ws);
        check("StoredJK K " + t, K.data(), Kr, extra, ws);
        std::fill(J.begin(), J.end(), -7.0);
        std::fill(K.begin(), K.end(), -7.0);
        st->contract(nd, D.data(), J.data(), nullptr, eo(omega, nt, 0.0));  // contraction screening off
        st->contract(nd, D.data(), nullptr, K.data(), eo(omega, nt, 0.0));
        check("StoredJK J-only, unscreened contraction " + t, J.data(), Jr, extra, ws);
        check("StoredJK K-only, unscreened contraction " + t, K.data(), Kr, extra, ws);
        st->contract(nd, D.data(), nullptr, Kn.data(), eo(omega, nt, 1e-14, true));
        check("StoredJK nonsym K " + t, Kn.data(), Knr, extra, ws);
      }
    }
  }
  std::printf("[ref_jk] %s/%s nbf=%zu: largest error / tolerance build_jk %.3g, StoredJK %.3g\n", name.c_str(), bas, n,
              wb.ratio, ws.ratio);
}

}  // namespace

TEST_CASE("build_jk and StoredJK vs libcint: water cc-pVTZ (d, f), 1/r, erf, erfc") {
  run("water", water(), "cc-pvtz", {0.0, 0.3, -0.3});
}

TEST_CASE("build_jk and StoredJK vs libcint: ethane def2-SVP (two heavy atoms), 1/r, erfc") {
  run("ethane", alkane(2), "def2-svp", {0.0, -0.3});
}

TEST_CASE("mixed-density direct and StoredJK match independent libcint contractions") {
  const Basis orb = load_basis(water(), "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n, nd = 5;
  const Vec full = ref::coulomb_4c(orb, 0.0);
  const Vec erf = ref::coulomb_4c(orb, 0.3);
  // The compact antisymmetric workspace holds density slots 1 and 3. Slot 3 is purely antisymmetric.
  Vec D;
  for (std::size_t d = 0; d < nd; ++d) {
    Vec density = random_density(orb, 74 + d, d % 2 == 0);
    if (d == 3)
      for (std::size_t i = 0; i < n; ++i) {
        density[i * n + i] = 0.0;
        for (std::size_t j = 0; j < i; ++j) {
          const double a = 0.5 * (density[i * n + j] - density[j * n + i]);
          density[i * n + j] = a;
          density[j * n + i] = -a;
        }
      }
    D.insert(D.end(), density.begin(), density.end());
  }
  for (double omega : {0.0, 0.3, -0.3}) {
    CAPTURE(omega);
    Vec T = omega == 0.0 ? full : erf;
    if (omega < 0.0)
      for (std::size_t i = 0; i < T.size(); ++i) T[i] = full[i] - T[i];
    Vec Jref, Kref;
    contract_ref(T, n, nd, D, false, Jref, Kref);
    const ExecOptions opt = eo(omega, 4, 0.0, true);
    const auto stored = StoredJK::create(orb, opt, std::size_t{1} << 26);
    REQUIRE(stored.has_value());
    const JKResult direct = build_jk(orb, D, true, true, opt);
    Vec J(nd * n2), K(nd * n2);
    stored->contract(nd, D.data(), J.data(), K.data(), opt);
    Worst w;
    check("direct J", direct.J.data(), Jref, 0.0, w);
    check("direct K", direct.K.data(), Kref, 0.0, w);
    check("stored J", J.data(), Jref, 0.0, w);
    check("stored K", K.data(), Kref, 0.0, w);
  }
}
