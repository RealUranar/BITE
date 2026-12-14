// Screening of the whole-tensor drivers (drivers/screening.hpp, bite/drivers.hpp):
//  * Schwarz factors and Gaussian-envelope bounds are true upper bounds (random shells, l <= 6,
//    contracted, 1/r, erf, erfc);
//  * the significant-pair list contains every orbital shell pair with an element above threshold;
//  * screened vs unscreened drivers: max |difference| <= threshold (Rigorous) for thresholds 1e-14,
//    1e-10, 1e-8 on water dimer (10 A apart), decane and benzene (def2-SVP + def2-universal-jkfit);
//    Estimate mode: measured error printed and checked against the documented bound (10 x threshold).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <thread>
#include <vector>

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "drivers/screening.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double max_abs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::fabs(x));
  return m;
}

/// Why two tensors that should be bit-identical are not (issue #34: a CI-only failure, AppleClang under
/// Rosetta): sizes, number of differing elements (NaN != NaN counts as differing, as in operator==), the first
/// differing index (with its (p,q,r,s) for an n^4 tensor when n > 0), both values (%.17g and %a) and whether
/// either is NaN, and the largest |difference| among the finite ones.
std::string describe_diff(const Vec& a, const Vec& b, std::size_t n = 0) {
  char line[512];
  std::string s;
  if (a.size() != b.size()) {
    std::snprintf(line, sizeof line, "sizes differ: %zu vs %zu; ", a.size(), b.size());
    s += line;
  }
  const std::size_t m = std::min(a.size(), b.size());
  std::size_t ndiff = 0, first = m, nnan_a = 0, nnan_b = 0;
  double dmax = 0.0;
  std::size_t imax = m;
  for (std::size_t i = 0; i < m; ++i) {
    nnan_a += std::isnan(a[i]) ? 1 : 0;
    nnan_b += std::isnan(b[i]) ? 1 : 0;
    if (a[i] == b[i]) continue;
    if (ndiff++ == 0) first = i;
    const double d = std::fabs(a[i] - b[i]);
    if (std::isfinite(d) && d > dmax) {
      dmax = d;
      imax = i;
    }
  }
  std::snprintf(line, sizeof line, "%zu of %zu elements differ; NaN elements: %zu in a, %zu in b", ndiff, m, nnan_a,
                nnan_b);
  s += line;
  if (first < m) {
    const double x = a[first], y = b[first];
    std::snprintf(line, sizeof line, "; first at %zu", first);
    s += line;
    if (n > 0 && m == n * n * n * n) {
      std::snprintf(line, sizeof line, " = (%zu,%zu,%zu,%zu)", first / (n * n * n), first / (n * n) % n,
                    first / n % n, first % n);
      s += line;
    }
    std::snprintf(line, sizeof line, ": a = %.17g (%a)%s, b = %.17g (%a)%s", x, x, std::isnan(x) ? " NaN" : "", y, y,
                  std::isnan(y) ? " NaN" : "");
    s += line;
  }
  if (imax < m) {
    std::snprintf(line, sizeof line, "; max finite |a - b| = %.3e at %zu (a = %.17g, b = %.17g)", dmax, imax, a[imax],
                  b[imax]);
    s += line;
  }
  return s;
}

ExecOptions opts(double omega, double tau, Screening::Mode mode = Screening::Mode::Rigorous, int nt = 0) {
  ExecOptions o;
  o.nthreads = nt;
  o.omega = omega;
  o.screening.threshold = tau;
  o.screening.mode = mode;
  return o;
}
ExecOptions opts_off(double omega) {
  ExecOptions o;
  o.omega = omega;
  o.screening = Screening::off();
  return o;
}

std::vector<ShellPair> all_pairs(const Basis& b) {
  std::vector<ShellPair> p;
  for (std::uint32_t i = 0; i < b.nshell(); ++i)
    for (std::uint32_t j = 0; j <= i; ++j) p.push_back({i, j});
  return p;
}

enum class K3 { Coulomb, Overlap };

Vec pairs3(K3 k, const Basis& o, const Basis& x, std::span<const ShellPair> p, const ExecOptions& opt) {
  return k == K3::Coulomb ? coulomb_3c_pairs(o, x, p, opt) : overlap_3c_pairs(o, x, p, opt);
}

/// max |screened - unscreened| over the whole three-centre tensor, evaluated pair-batch by pair-batch
/// (bounded memory); per-pair maxima of the unscreened blocks in `pmax`.
double diff3(K3 k, const Basis& o, const Basis& x, const ExecOptions& on, const ExecOptions& off, Vec* pmax = nullptr) {
  const std::vector<ShellPair> all = all_pairs(o);
  if (pmax) pmax->assign(all.size(), 0.0);
  double d = 0.0;
  const std::size_t batch = 600;
  for (std::size_t b0 = 0; b0 < all.size(); b0 += batch) {
    const std::span<const ShellPair> sub(all.data() + b0, std::min(batch, all.size() - b0));
    const Vec r = pairs3(k, o, x, sub, off);
    const Vec s = pairs3(k, o, x, sub, on);
    REQUIRE(r.size() == s.size());
    std::size_t off_e = 0;
    for (std::size_t q = 0; q < sub.size(); ++q) {
      const std::size_t len = static_cast<std::size_t>(o.shell(sub[q].i).nfunc) * static_cast<std::size_t>(o.shell(sub[q].j).nfunc) * x.nbf();
      double m = 0.0;
      for (std::size_t e = off_e; e < off_e + len; ++e) {
        d = std::max(d, std::fabs(r[e] - s[e]));
        m = std::max(m, std::fabs(r[e]));
      }
      if (pmax) (*pmax)[b0 + q] = m;
      off_e += len;
    }
  }
  return d;
}

double diff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

}  // namespace

// =================================================================================================
// bounds
// =================================================================================================

TEST_CASE("screening: Schwarz factors bound (ab|cd), (ab|P), (P|Q) for 1/r, erf, erfc; envelopes bound overlaps") {
  std::mt19937_64 rng(4242);
  bite::testing::uniform_int_distribution<int> ul(0, 4), unp(1, 3), unc(1, 2);
  kernel::Workspace ws;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::vector<Shell> sh;
    for (int s = 0; s < 14; ++s) {
      int l = ul(rng);
      if (s == 3) l = 5;
      if (s == 7 && ang == Angular::Spherical) l = 6;
      sh.push_back(random_shell(rng, {l, unp(rng), unc(rng)}, 3.0));
    }
    const Basis b(sh, ang);
    std::vector<kernel::ShellPairData> one;
    kernel::Workspace arena;
    for (std::size_t i = 0; i < b.nshell(); ++i) one.push_back(kernel::make_one_centre_data(b.shell(i), ang, arena));
    std::vector<drv::Envelope> env;
    for (std::size_t i = 0; i < b.nshell(); ++i) env.push_back(drv::shell_envelope(b.shell(i), ang));
    // a set of pairs
    struct P {
      std::size_t i, j;
      kernel::ShellPairData d;
    };
    std::vector<P> pairs;
    for (std::size_t i = 0; i < b.nshell(); i += 2)
      for (std::size_t j = 0; j <= i; j += 3) pairs.push_back({i, j, kernel::make_shell_pair_data(b.shell(i), b.shell(j), ang, arena)});
    for (double omega : {0.0, 0.4, -0.4}) {
      std::vector<double> qp(b.nshell()), qab(pairs.size());
      for (std::size_t k = 0; k < b.nshell(); ++k) qp[k] = drv::schwarz_aux(one[k], omega, ws);
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        qab[p] = drv::schwarz_pair(pairs[p].d, omega, ws);
        // the envelope Schwarz bound (used to avoid most exact diagonals) is an upper bound of Q
        const double qe = drv::schwarz_envelope(drv::pair_envelope(env[pairs[p].i], env[pairs[p].j]));
        CHECK(qab[p] <= qe * (1.0 + 1e-12));
      }
      double worst4 = 0, worst3 = 0, worst2 = 0;  // max |integral| / bound
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        const auto& dp = pairs[p].d;
        // (ab|cd)
        for (std::size_t q = 0; q <= p; q += 2) {
          if (pairs[p].d.L + pairs[q].d.L > 14) continue;  // keep the test fast
          const auto& dq = pairs[q].d;
          Vec blk(static_cast<std::size_t>(dp.nrows) * static_cast<std::size_t>(dq.nrows));
          kernel::coulomb_4c(dp, dq, omega, ws, blk.data());
          const double bound = qab[p] * qab[q];
          worst4 = std::max(worst4, max_abs(blk) / bound);
        }
        // (ab|P)
        for (std::size_t k = 0; k < b.nshell(); ++k) {
          const std::size_t dk = static_cast<std::size_t>(kernel::block_dim(b.shell(k), ang));
          Vec blk(static_cast<std::size_t>(dp.nrows) * dk);
          kernel::coulomb_3c(dp, one[k], omega, ws, blk.data());
          worst3 = std::max(worst3, max_abs(blk) / (qab[p] * qp[k]));
        }
      }
      for (std::size_t i = 0; i < b.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          const std::size_t di = static_cast<std::size_t>(kernel::block_dim(b.shell(i), ang));
          const std::size_t dj = static_cast<std::size_t>(kernel::block_dim(b.shell(j), ang));
          Vec blk(di * dj);
          kernel::coulomb_2c(one[i], one[j], omega, ws, blk.data());
          worst2 = std::max(worst2, max_abs(blk) / (qp[i] * qp[j]));
        }
      INFO("ang " << (ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << ": max |I|/bound 4c " << worst4
                  << " 3c " << worst3 << " 2c " << worst2);
      CHECK(worst4 <= 1.0 + 1e-12);
      CHECK(worst3 <= 1.0 + 1e-12);
      CHECK(worst2 <= 1.0 + 1e-12);
      CHECK(worst2 >= 1.0 - 1e-12);  // attained on the diagonal blocks (Q_P^2 = max diagonal element)
    }
    // envelopes: |<ab>| <= S_ab and |<abc>| <= overlap3_bound
    double w2 = 0, w3 = 0;
    for (std::size_t i = 0; i < b.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        const ShellView a = b.shell(i), c = b.shell(j);
        const drv::PairEnvelope pe = drv::pair_envelope(env[i], env[j]);
        const std::size_t di = static_cast<std::size_t>(kernel::block_dim(a, ang)), dj = static_cast<std::size_t>(kernel::block_dim(c, ang));
        Vec s(di * dj);
        kernel::overlap(a, c, ang, ws, s.data());
        w2 = std::max(w2, max_abs(s) / pe.S);
        for (std::size_t k = 0; k < b.nshell(); k += 2) {
          const std::size_t dk = static_cast<std::size_t>(kernel::block_dim(b.shell(k), ang));
          Vec t(di * dj * dk);
          kernel::overlap_3c(a, c, b.shell(k), ang, ws, t.data());
          const double bnd = drv::overlap3_bound(pe, env[k]);
          if (max_abs(t) > 0) w3 = std::max(w3, max_abs(t) / bnd);
        }
      }
    INFO("envelope: max |S|/bound " << w2 << ", max |S3|/bound " << w3);
    CHECK(w2 <= 1.0 + 1e-12);  // attained (to rounding) by single-primitive s pairs
    CHECK(w3 <= 1.0 + 1e-12);
    std::printf("[screening] %s: max overlap/envelope bound %.3g, 3c overlap/bound %.3g\n",
                ang == Angular::Spherical ? "sph" : "cart", w2, w3);
  }
}

// =================================================================================================
// on/off errors, significant pairs
// =================================================================================================

namespace {
struct Mol {
  const char* name;
  std::vector<Atom> atoms;
};
}  // namespace

TEST_CASE("screening: three-centre on/off error <= threshold, pair list complete (water dimer, decane, benzene)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (const Mol& mol : {Mol{"water dimer 10 A", water_dimer_far()}, Mol{"decane", decane()}, Mol{"benzene", benzene()}}) {
    const Basis o = make_basis(mol.atoms, svp, Angular::Spherical);
    const Basis x = make_basis(mol.atoms, jk, Angular::Spherical);
    const std::vector<ShellPair> all = all_pairs(o);
    struct Op {
      K3 kind;
      double omega;
      const char* name;
    };
    for (const Op& op : {Op{K3::Coulomb, 0.0, "(ab|P) 1/r"}, Op{K3::Coulomb, 0.3, "(ab|P) erf"},
                         Op{K3::Coulomb, -0.3, "(ab|P) erfc"}, Op{K3::Overlap, 0.0, "<abP>"}}) {
      for (double tau : {1e-14, 1e-10, 1e-8}) {
        Vec pmax;
        const double d = diff3(op.kind, o, x, opts(op.omega, tau), opts_off(op.omega), &pmax);
        const std::vector<ShellPair> sig = op.kind == K3::Coulomb ? coulomb_3c_significant_pairs(o, x, opts(op.omega, tau))
                                                                 : overlap_3c_significant_pairs(o, x, opts(op.omega, tau));
        std::size_t missing = 0;
        for (std::size_t p = 0; p < all.size(); ++p) {
          if (pmax[p] <= tau) continue;
          const bool found = std::any_of(sig.begin(), sig.end(), [&](const ShellPair& s) { return s.i == all[p].i && s.j == all[p].j; });
          if (!found) ++missing;
        }
        std::printf("[screening] %-16s %-12s tau=%.0e rigorous: max err %.3e (%.2f tau), %zu/%zu pairs significant\n",
                    mol.name, op.name, tau, d, d / tau, sig.size(), all.size());
        INFO(mol.name << " " << op.name << " tau=" << tau << " max err " << d);
        CHECK(d <= tau);
        CHECK(missing == 0);
        if (op.kind == K3::Coulomb) {
          const double de = diff3(op.kind, o, x, opts(op.omega, tau, Screening::Mode::Estimate), opts_off(op.omega));
          const std::size_t nsig_e = coulomb_3c_significant_pairs(o, x, opts(op.omega, tau, Screening::Mode::Estimate)).size();
          std::printf("[screening] %-16s %-12s tau=%.0e estimate: max err %.3e (%.2f tau), %zu pairs significant\n", mol.name,
                      op.name, tau, de, de / tau, nsig_e);
          CHECK(de <= 10.0 * tau);
        }
      }
    }
  }
  std::fflush(stdout);
}

TEST_CASE("screening: four-centre and two-centre on/off error <= threshold") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit"), sto = load("sto-3g");
  const Basis wd = make_basis(water_dimer_far(), svp, Angular::Spherical);
  const Basis bz = make_basis(benzene(), sto, Angular::Spherical);
  const Basis dx = make_basis(decane(), jk, Angular::Spherical);
  for (double omega : {0.0, 0.3, -0.3}) {
    const Vec r4w = coulomb_4c(wd, opts_off(omega)), r4b = coulomb_4c(bz, opts_off(omega));
    const Vec r2 = coulomb_2c(dx, opts_off(omega));
    for (double tau : {1e-14, 1e-10, 1e-8}) {
      const double dw = diff(coulomb_4c(wd, opts(omega, tau)), r4w);
      const double db = diff(coulomb_4c(bz, opts(omega, tau)), r4b);
      const double d2 = diff(coulomb_2c(dx, opts(omega, tau)), r2);
      std::printf("[screening] omega=%+.1f tau=%.0e: 4c water dimer %.3e, 4c benzene/sto-3g %.3e, 2c decane/jkfit %.3e\n", omega,
                  tau, dw, db, d2);
      CHECK(dw <= tau);
      CHECK(db <= tau);
      CHECK(d2 <= tau);
    }
  }
  std::fflush(stdout);
}

TEST_CASE("screening: derivative drivers (3c orb/aux, 4c) on/off error <= threshold, bit-identical over threads") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(water_dimer_far(), svp, Angular::Spherical);
  const Basis x = make_basis(water_dimer_far(), jk, Angular::Spherical);
  // number of elements screened to exact zero (non-zero without screening): the screening must be active
  auto nzero = [](const Vec& on, const Vec& off) {
    std::size_t c = 0;
    for (std::size_t i = 0; i < on.size(); ++i) c += (on[i] == 0.0 && off[i] != 0.0) ? 1 : 0;
    return c;
  };
  struct Op {
    const char* name;
    double omega;
    Vec (*f)(const Basis&, const Basis&, const ExecOptions&);
  };
  const Op ops[] = {{"coulomb_3c_deriv_orb 1/r", 0.0, &coulomb_3c_deriv_orb},
                    {"coulomb_3c_deriv_orb erf", 0.3, &coulomb_3c_deriv_orb},
                    {"coulomb_3c_deriv_orb erfc", -0.3, &coulomb_3c_deriv_orb},
                    {"coulomb_3c_deriv_aux 1/r", 0.0, &coulomb_3c_deriv_aux},
                    {"coulomb_3c_deriv_aux erfc", -0.3, &coulomb_3c_deriv_aux},
                    {"overlap_3c_deriv_orb", 0.0, &overlap_3c_deriv_orb},
                    {"overlap_3c_deriv_aux", 0.0, &overlap_3c_deriv_aux}};
  for (const Op& op : ops) {
    const Vec ref = op.f(o, x, opts_off(op.omega));
    for (double tau : {1e-14, 1e-10, 1e-8}) {
      const Vec s = op.f(o, x, opts(op.omega, tau, Screening::Mode::Rigorous, 1));
      const double d = diff(s, ref);
      const std::size_t z = nzero(s, ref);
      std::printf("[screening] deriv %-26s tau=%.0e: max err %.3e (%.2f tau), %zu elements screened\n", op.name, tau, d,
                  d / tau, z);
      INFO(op.name << " tau=" << tau);
      CHECK(d <= tau);
      if (tau == 1e-8) {
        CHECK(z > 0);
        const Vec s4 = op.f(o, x, opts(op.omega, tau, Screening::Mode::Rigorous, 4));
        CHECK(diff(s4, s) == 0.0);
      }
    }
  }
  const Basis bz = make_basis(benzene(), load("sto-3g"), Angular::Spherical);
  for (const Basis* b : {&o, &bz})
    for (double omega : {0.0, -0.3}) {
      const Vec ref = coulomb_4c_deriv(*b, opts_off(omega));
      for (double tau : {1e-14, 1e-10, 1e-8}) {
        const Vec s = coulomb_4c_deriv(*b, opts(omega, tau, Screening::Mode::Rigorous, 1));
        const double d = diff(s, ref);
        const std::size_t z = nzero(s, ref);
        std::printf("[screening] deriv coulomb_4c_deriv nbf=%zu omega=%+.1f tau=%.0e: max err %.3e (%.2f tau), %zu screened\n",
                    b->nbf(), omega, tau, d, d / tau, z);
        CHECK(d <= tau);
        if (tau == 1e-8) {
          CHECK(z > 0);
          CHECK(diff(coulomb_4c_deriv(*b, opts(omega, tau, Screening::Mode::Rigorous, 4)), s) == 0.0);
        }
      }
    }
  std::fflush(stdout);
}

TEST_CASE("drivers: concurrent calls from several threads (per-thread workspaces are reused between calls)") {
  const Basis o = make_basis(water_dimer_far(), load("def2-svp"), Angular::Spherical);
  const Basis x = make_basis(water_dimer_far(), load("def2-universal-jkfit"), Angular::Spherical);
  const Vec r3 = coulomb_3c(o, x, opts(0.0, 1e-14, Screening::Mode::Rigorous, 1));
  const Vec r4 = coulomb_4c(o, opts(0.0, 1e-14, Screening::Mode::Rigorous, 1));
  const Vec rd = coulomb_3c_deriv_orb(o, x, opts(0.0, 1e-14, Screening::Mode::Rigorous, 1));
  std::vector<int> ok(4, 0);
  std::vector<std::thread> th;
  for (int t = 0; t < 4; ++t)
    th.emplace_back([&, t] {
      bool good = true;
      for (int rep = 0; rep < 2; ++rep) {
        good = good && coulomb_3c(o, x, opts(0.0, 1e-14, Screening::Mode::Rigorous, 2)) == r3;
        good = good && coulomb_4c(o, opts(0.0, 1e-14, Screening::Mode::Rigorous, 3)) == r4;
        good = good && coulomb_3c_deriv_orb(o, x, opts(0.0, 1e-14, Screening::Mode::Rigorous, 2)) == rd;
      }
      ok[static_cast<std::size_t>(t)] = good ? 1 : 0;
    });
  for (auto& t : th) t.join();
  for (int t = 0; t < 4; ++t) CHECK(ok[static_cast<std::size_t>(t)] == 1);
}

TEST_CASE("screening: C ABI (options, packed, significant pairs, pair list)") {
  const std::filesystem::path svp = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  const std::filesystem::path jk = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-universal-jkfit.gbs";
  const std::vector<Atom> at = water_dimer_far();
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : at) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis *o = nullptr, *x = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&o, svp.string().c_str(), static_cast<int64_t>(Z.size()), Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&x, jk.string().c_str(), static_cast<int64_t>(Z.size()), Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis bo = make_basis(at, load("def2-svp"), Angular::Spherical);
  const Basis bx = make_basis(at, load("def2-universal-jkfit"), Angular::Spherical);
  bite_exec_options op;
  REQUIRE(bite_exec_options_init(&op) == 0);
  CHECK(op.screening == BITE_SCREEN_RIGOROUS);
  CHECK(op.threshold == 1e-14);
  op.omega = 0.3;
  const Vec ref = coulomb_3c_packed(bo, bx, opts(0.3, 1e-14));
  Vec out(ref.size());
  CHECK(bite_coulomb_3c_packed(o, x, out.data(), static_cast<int64_t>(out.size()), &op) == 0);
  CHECK(out == ref);
  CHECK(bite_coulomb_3c_packed(o, x, out.data(), static_cast<int64_t>(out.size()) - 1, &op) == BITE_ERR_BUFFER_TOO_SMALL);
  const Vec sref = overlap_3c_packed(bo, bx);
  Vec sout(sref.size());
  CHECK(bite_overlap_3c_packed(o, x, sout.data(), static_cast<int64_t>(sout.size()), nullptr) == 0);
  CHECK(sout == sref);
  // significant pairs: size query, too small, full
  int64_t np = -1;
  CHECK(bite_coulomb_3c_significant_pairs(o, x, nullptr, 0, &np, &op) == 0);
  const std::vector<ShellPair> sig = coulomb_3c_significant_pairs(bo, bx, opts(0.3, 1e-14));
  CHECK(np == static_cast<int64_t>(sig.size()));
  std::vector<int64_t> pl(2 * static_cast<std::size_t>(np));
  CHECK(bite_coulomb_3c_significant_pairs(o, x, pl.data(), np - 1, &np, &op) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_significant_pairs(o, x, pl.data(), np, &np, &op) == 0);
  for (std::size_t p = 0; p < sig.size(); ++p) {
    CHECK(pl[2 * p] == static_cast<int64_t>(sig[p].i));
    CHECK(pl[2 * p + 1] == static_cast<int64_t>(sig[p].j));
  }
  int64_t nd = 0;
  CHECK(bite_pair_blocks_size(o, x, pl.data(), np, &nd) == 0);
  const Vec pref = coulomb_3c_pairs(bo, bx, sig, opts(0.3, 1e-14));
  CHECK(nd == static_cast<int64_t>(pref.size()));
  Vec pout(pref.size());
  CHECK(bite_coulomb_3c_pairs(o, x, pl.data(), np, pout.data(), nd, &op) == 0);
  CHECK(pout == pref);
  const int64_t badpair[2] = {0, 1};
  CHECK(bite_coulomb_3c_pairs(o, x, badpair, 1, pout.data(), nd, &op) == BITE_ERR_INVALID_ARGUMENT);
  // off and estimate modes
  op.omega = 0.0;
  op.screening = BITE_SCREEN_OFF;
  Vec j4(bo.nbf() * bo.nbf() * bo.nbf() * bo.nbf());
  CHECK(bite_coulomb_4c(o, j4.data(), static_cast<int64_t>(j4.size()), &op) == 0);
  CHECK(j4 == coulomb_4c(bo, opts_off(0.0)));
  op.screening = BITE_SCREEN_ESTIMATE;
  op.threshold = 1e-10;
  Vec j3(bo.nbf() * bo.nbf() * bx.nbf());
  CHECK(bite_coulomb_3c(o, x, j3.data(), static_cast<int64_t>(j3.size()), &op) == 0);
  CHECK(j3 == coulomb_3c(bo, bx, opts(0.0, 1e-10, Screening::Mode::Estimate)));
  CHECK(bite_overlap_3c(o, x, j3.data(), static_cast<int64_t>(j3.size()), &op) == 0);
  Vec j2(bx.nbf() * bx.nbf());
  CHECK(bite_coulomb_2c(x, j2.data(), static_cast<int64_t>(j2.size()), nullptr) == 0);
  CHECK(j2 == coulomb_2c(bx));
  op.screening = 7;
  CHECK(bite_coulomb_2c(x, j2.data(), static_cast<int64_t>(j2.size()), &op) == BITE_ERR_INVALID_ARGUMENT);
  bite_basis_destroy(o);
  bite_basis_destroy(x);
}

TEST_CASE("screening: Screening::off() and default options") {
  const Screening d;
  CHECK(d.enabled);
  CHECK(d.threshold == 1e-14);
  CHECK(d.mode == Screening::Mode::Rigorous);
  CHECK_FALSE(Screening::off().enabled);
  // threshold <= 0 is the same as off: bit-identical
  const Basis o = make_basis(water_dimer_far(), load("def2-svp"), Angular::Spherical);
  ExecOptions z;
  z.screening.threshold = 0.0;
  const Vec a = coulomb_4c(o, z), b = coulomb_4c(o, opts_off(0.0));
  // a = threshold 0, b = Screening::off(); the details are printed only on failure (#34)
  const std::string why = a == b ? std::string() : describe_diff(a, b, o.nbf());
  INFO("threshold 0 (a) vs Screening::off() (b): " << why);
  CHECK(a == b);
}

TEST_CASE("screening: describe_diff (the #34 failure report) names count, first index, values and NaN") {
  const Vec a(16, 1.0);
  Vec b = a;
  b[5] = std::nan("");
  b[9] = 1.5;
  const std::string s = describe_diff(a, b, 2);
  INFO(s);
  CHECK(s.find("2 of 16 elements differ") != std::string::npos);
  CHECK(s.find("NaN elements: 0 in a, 1 in b") != std::string::npos);
  CHECK(s.find("first at 5 = (0,1,0,1)") != std::string::npos);
  CHECK(s.find("b = nan") != std::string::npos);
  CHECK(s.find(") NaN") != std::string::npos);
  CHECK(s.find("max finite |a - b| = 5.000e-01 at 9") != std::string::npos);
  CHECK(describe_diff(a, a).find("0 of 16 elements differ") != std::string::npos);
}
