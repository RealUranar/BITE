// Regression tests for the defects found by the differential stress tool (tests/stress, docs/verification.md)
// and by the targeted review: first use of the static tables from many threads, coincident-centre parity zeros
// for erf with small omega, derivative-plan cache bounds, maximum angular momentum, input validation at the
// C++ and C boundaries, NaN inputs, exceptions inside parallel regions.
#include <doctest.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "drivers/parallel.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

using namespace bite;

// AddressSanitizer aborts on allocation requests beyond its limit ("allocation-size-too-big") instead of
// letting operator new throw std::bad_alloc, so the checks that provoke a real multi-terabyte allocation
// failure only run without ASan (the size-overflow checks that throw before allocating always run).
#if defined(__SANITIZE_ADDRESS__)
#define BITE_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BITE_TEST_ASAN 1
#endif
#endif
#ifndef BITE_TEST_ASAN
#define BITE_TEST_ASAN 0
#endif

namespace {

Shell make_shell(int l, std::array<double, 3> c, std::vector<double> e, std::vector<double> co = {}, int ncontr = 1) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = std::move(e);
  if (co.empty()) co.assign(s.exponents.size() * static_cast<std::size_t>(ncontr), 1.0);
  s.coefficients = std::move(co);
  s.ncontr = ncontr;
  return s;
}

double max_abs(std::span<const double> x) {
  double m = 0;
  for (double v : x) m = std::max(m, std::abs(v));
  return m;
}

}  // namespace

// Must stay the FIRST test case of this file (ctest runs every test file in its own process, so this is the
// first use of every lazily built table: Boys grid, SIMD Boys low table, cart->sph, Gauss-Hermite, ket tables,
// gather / block / derivative plans).
TEST_CASE("first use of all static tables from 32 threads gives identical results") {
  const Basis b({make_shell(3, {0.1, -0.2, 0.3}, {3.1, 0.4}), make_shell(2, {1.0, 0.5, -0.7}, {1.7}),
                 make_shell(4, {-0.6, 0.2, 1.1}, {2.2, 0.3}, {0.5, 0.6, 0.7, -0.2}, 2), make_shell(1, {0, 0, 0}, {0.9})},
                Angular::Spherical);
  const Basis bc({make_shell(5, {0.2, 0.1, 0.0}, {1.3}), make_shell(2, {0.0, 0.9, 0.4}, {0.8, 4.0})},
                 Angular::Cartesian);
  const std::vector<PointCharge> q = {{2.0, {0.3, 0.3, 0.3}}, {1.0, {-1, 0, 2}}};
  auto run = [&](std::vector<double>& out) {
    Engine e(Angular::Spherical), ec(Angular::Cartesian);
    DerivEngine de(Angular::Spherical);
    auto add = [&](std::span<const double> s) { out.insert(out.end(), s.begin(), s.end()); };
    add(e.overlap(b.shell(0), b.shell(2)));
    add(e.kinetic(b.shell(2), b.shell(1)));
    add(e.nuclear(b.shell(0), b.shell(3), q));
    add(e.multipole(b.shell(2), b.shell(0), {0.1, 0.2, 0.3}, 3));
    add(e.coulomb(b.shell(2), b.shell(0), 0.0));
    add(e.coulomb(b.shell(0), b.shell(1), b.shell(2), -0.3));
    add(e.coulomb(b.shell(0), b.shell(1), b.shell(2), b.shell(3), 0.4));
    add(e.overlap_3c(b.shell(0), b.shell(1), b.shell(2)));
    add(ec.coulomb(bc.shell(0), bc.shell(1), bc.shell(1), bc.shell(0)));
    add(ec.overlap_3c(bc.shell(0), bc.shell(1), bc.shell(0)));
    add(de.coulomb(b.shell(0), b.shell(1), b.shell(2)));
    add(de.overlap(b.shell(2), b.shell(1)));
    add(de.nuclear_all(b.shell(1), b.shell(3), q));
  };
  constexpr int kThreads = 32;
  std::vector<std::vector<double>> res(kThreads);
  std::atomic<int> ready{0};
  std::vector<std::thread> th;
  for (int t = 0; t < kThreads; ++t)
    th.emplace_back([&, t] {
      ready.fetch_add(1);
      while (ready.load() < kThreads) std::this_thread::yield();  // start together
      run(res[static_cast<std::size_t>(t)]);
    });
  for (auto& x : th) x.join();
  std::vector<double> serial;
  run(serial);
  for (int t = 0; t < kThreads; ++t) {
    REQUIRE(res[static_cast<std::size_t>(t)].size() == serial.size());
    CHECK(std::memcmp(res[static_cast<std::size_t>(t)].data(), serial.data(), serial.size() * sizeof(double)) == 0);
  }
}

// D1: the Gaussian-product centre was formed in absolute coordinates, (a A + b B)/p - A, leaving ulp(|A|)
// offsets for coincident centres; odd Hermite terms then produced spurious values in elements that vanish by
// parity. Harmless for 1/r, but for erf with small omega the natural (Schwarz) scale of the block is ~omega^3
// smaller than the terms, so the relative error reached 1e-5 (stress: coulomb_3c, coulomb_4c, omega = 1e-3).
TEST_CASE("D1: coincident centres, erf with small omega: parity zeros are exact") {
  const std::array<double, 3> X = {-0.797, -0.935, -0.335};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis bs({make_shell(1, X, {8.28e6}), make_shell(2, X, {0.143, 1.7, 20.0, 381.0}, {0.3, 0.5, 0.2, 0.1}),
                    make_shell(0, X, {0.00252, 0.1, 30.0, 7.89e6}, {0.2, 0.6, 0.3, 0.05}), make_shell(1, X, {0.7}),
                    make_shell(2, X, {3.3})},
                   ang);
    Engine eng(ang);
    const double w = 1e-3;
    // (p d | s): odd parity -> exactly zero; scale sqrt(max(ab|ab) max(c|c))
    auto blk = eng.coulomb(bs.shell(0), bs.shell(1), bs.shell(2), w);
    const std::vector<double> v(blk.begin(), blk.end());
    auto d4 = eng.coulomb(bs.shell(0), bs.shell(1), bs.shell(0), bs.shell(1), w);
    double qab = 0;
    const std::size_t nr = static_cast<std::size_t>(eng.dim(bs.shell(0)) * eng.dim(bs.shell(1)));
    for (std::size_t i = 0; i < nr; ++i) qab = std::max(qab, std::abs(d4[i * nr + i]));
    const double qc = std::abs(eng.coulomb(bs.shell(2), bs.shell(2), w)[0]);
    CHECK(max_abs(v) <= 1e-13 * std::sqrt(qab * qc));
    // single-primitive ShellView path (no pair data): (p d | p) with la + lb = 3, segmented c
    kernel::Workspace ws;
    std::vector<double> sv(static_cast<std::size_t>(eng.dim(bs.shell(3)) * eng.dim(bs.shell(4)) * eng.dim(bs.shell(2))));
    kernel::coulomb_3c(bs.shell(3), bs.shell(4), bs.shell(2), w, ang, ws, sv.data());  // (p d|s): odd -> 0
    auto d4b = eng.coulomb(bs.shell(3), bs.shell(4), bs.shell(3), bs.shell(4), w);
    const std::size_t nr2 = static_cast<std::size_t>(eng.dim(bs.shell(3)) * eng.dim(bs.shell(4)));
    double qab2 = 0;
    for (std::size_t i = 0; i < nr2; ++i) qab2 = std::max(qab2, std::abs(d4b[i * nr2 + i]));
    CHECK(max_abs(sv) <= 1e-13 * std::sqrt(qab2 * qc));
    // (p s | s s): odd -> 0
    auto q4 = eng.coulomb(bs.shell(0), bs.shell(2), bs.shell(2), bs.shell(2), w);
    const std::vector<double> v4(q4.begin(), q4.end());
    auto dps = eng.coulomb(bs.shell(0), bs.shell(2), bs.shell(0), bs.shell(2), w);
    double qps = 0;
    const std::size_t n3 = static_cast<std::size_t>(eng.dim(bs.shell(0)));
    for (std::size_t i = 0; i < n3; ++i) qps = std::max(qps, std::abs(dps[i * n3 + i]));
    auto dss = eng.coulomb(bs.shell(2), bs.shell(2), bs.shell(2), bs.shell(2), w);
    CHECK(max_abs(v4) <= 1e-13 * std::sqrt(qps * std::abs(dss[0])));
    // nuclear attraction, charge on the common centre, odd parity (p|V|d): exactly zero
    const std::vector<PointCharge> q = {{3.0, X}};
    auto nv = eng.nuclear(bs.shell(0), bs.shell(1), q);
    const std::vector<double> vn(nv.begin(), nv.end());
    auto na = eng.nuclear(bs.shell(0), bs.shell(0), q);
    const double qa = std::abs(na[0]);
    auto nb = eng.nuclear(bs.shell(1), bs.shell(1), q);
    CHECK(max_abs(vn) <= 1e-15 * std::sqrt(qa * std::abs(nb[0])));
  }
}

// D2: the derivative-bra plan cache was indexed [la][lb] with extents deriv_max_l + 1, although only the
// DIFFERENTIATED shell is limited to l <= 9: an l = 10 partner shell indexed out of bounds (aliasing the
// plan of another (la, lb) class -> silently wrong blocks, or writes past the table).
TEST_CASE("D2: derivative bra with an l = 10 partner shell (kernel level)") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis bs({make_shell(2, {0.1, 0.2, -0.3}, {1.1, 0.35}), make_shell(10, {-0.4, 0.3, 0.2}, {0.9}),
                    make_shell(1, {0.5, -0.1, 0.4}, {0.7}), make_shell(3, {0.0, 0.0, 0.1}, {1.2}),
                    make_shell(0, {0.3, 0.3, 0.3}, {0.6})},
                   ang);
    kernel::Workspace ws;
    const ShellView a = bs.shell(0), b10 = bs.shell(1), c = bs.shell(2), a3 = bs.shell(3), s0 = bs.shell(4);
    auto dim = [&](const ShellView& s) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); };
    auto check = [&](const ShellView& x, const ShellView& y, unsigned mask) {
      const std::size_t n = 3 * dim(x) * dim(y) * dim(c);
      std::vector<double> fast(n), ref(n);
      kernel::coulomb_3c_deriv(x, y, c, 0.0, ang, mask, ws, fast.data());
      kernel::deriv_ref::coulomb_3c_deriv(x, y, c, 0.0, ang, mask, ws, ref.data());
      double d = 0;
      for (std::size_t i = 0; i < n; ++i) d = std::max(d, std::abs(fast[i] - ref[i]));
      CHECK(d <= 1e-11 * std::max(max_abs(ref), 1e-300));
    };
    check(a3, s0, kernel::kDerivA);   // fills the plan of (3, 0)
    check(a, b10, kernel::kDerivA);   // (2, 10): used to alias slot (3, 0)
    check(a3, s0, kernel::kDerivA);   // (3, 0) still right
    check(b10, a, kernel::kDerivB);   // (10, 2), derivative w.r.t. the l = 2 shell
  }
}

TEST_CASE("maximum angular momentum: (10,10|10,10), (10,10|10,0) and clean failure for huge blocks") {
  const Basis bs({make_shell(10, {0.0, 0.1, -0.1}, {1.3}), make_shell(10, {0.4, -0.2, 0.3}, {0.8}),
                  make_shell(0, {-0.3, 0.2, 0.5}, {0.5})},
                 Angular::Spherical);
  Engine e(Angular::Spherical);
  auto x = e.coulomb(bs.shell(0), bs.shell(1), bs.shell(0), bs.shell(1));  // L = 40, the Boys limit
  const std::vector<double> v(x.begin(), x.end());
  bool finite = true;
  for (double t : v) finite &= std::isfinite(t);
  CHECK(finite);
  const std::size_t n = 21 * 21;
  double asym = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) asym = std::max(asym, std::abs(v[i * n + j] - v[j * n + i]));
  CHECK(asym <= 1e-12 * max_abs(v));
  for (std::size_t i = 0; i < n; ++i) CHECK(v[i * n + i] > 0.0);
  // (10,10|10,0) cartesian block (66 x 66 x 66)
  const Basis bc({make_shell(10, {0.0, 0.1, -0.1}, {1.3, 0.4}), make_shell(10, {0.4, -0.2, 0.3}, {0.8}),
                  make_shell(0, {-0.3, 0.2, 0.5}, {0.5})},
                 Angular::Cartesian);
  Engine ec(Angular::Cartesian);
  auto y = ec.coulomb(bc.shell(0), bc.shell(1), bc.shell(0), bc.shell(2));
  CHECK(y.size() == 66u * 66u * 66u);
  bool fin2 = true;
  for (double t : y) fin2 &= std::isfinite(t);
  CHECK(fin2);
  // a block that cannot be allocated: (10,10|10,10) cartesian with 12 general contractions per shell
  // (792^4 doubles = 3.1 TB, more than the memory of any machine this runs on) must fail with an exception,
  // not overflow, crash or get the process killed (Linux overcommit; not under ASan, see top)
  if (!BITE_TEST_ASAN) {
    std::vector<double> co(12, 1.0);
    const Basis big({make_shell(10, {0, 0, 0}, {1.0}, co, 12)}, Angular::Cartesian);
    CHECK_THROWS((void)ec.coulomb(big.shell(0), big.shell(0), big.shell(0), big.shell(0)));
  }
}

TEST_CASE("maximum angular momentum: Cartesian (10,10|10,10) against 50-digit samples") {
  const Basis basis({make_shell(10, {0.0, 0.125, -0.125}, {1.25}),
                     make_shell(10, {0.375, -0.25, 0.25}, {0.8125})},
                    Angular::Cartesian, Normalization::Raw);
  Engine engine(Angular::Cartesian);
  const auto block = engine.coulomb(basis.shell(0), basis.shell(1), basis.shell(0), basis.shell(1));
  constexpr std::size_t n = 66;
  REQUIRE(block.size() == n * n * n * n);
  struct Sample {
    std::size_t i, j, k, l;
    double value;
  };
  // tests/stress/hp_ref.py with pair_terms restricted to each sampled Cartesian component pair.
  constexpr Sample samples[] = {
      {0, 0, 0, 0, 3.90115363464873862e+5}, {0, 0, 65, 65, 1.51153950750826102e+5},
      {0, 11, 22, 33, -3.32169638394083084e-5}, {10, 26, 10, 26, 1.05830842325529280e-3},
      {14, 50, 59, 2, 1.78715237254019947e-4}, {36, 36, 36, 36, 2.18760919237523064e+1},
      {55, 65, 31, 20, 6.98269943715507460e-2}, {65, 65, 65, 65, 3.90115363464873862e+5}};
  for (const Sample& s : samples) {
    CAPTURE(s.i);
    CAPTURE(s.j);
    CAPTURE(s.k);
    CAPTURE(s.l);
    const double value = block[((s.i * n + s.j) * n + s.k) * n + s.l];
    CHECK(std::abs(value - s.value) <= 2e-11 * std::abs(s.value));
  }
}

TEST_CASE("size computations do not overflow") {
  // nbf = 1000 * 66 = 66000: nbf^4 does not fit in 64 bits -> clean std::length_error, not a wrapped size
  std::vector<double> co(1000, 1.0);
  const Basis big({make_shell(10, {0, 0, 0}, {1.0}, co, 1000)}, Angular::Cartesian);
  REQUIRE(big.nbf() == 66000u);
  CHECK_THROWS_AS(coulomb_4c(big), std::length_error);
  CHECK_THROWS_AS(coulomb_4c_deriv(big), std::length_error);
  // shell pairs whose function-pair count does not fit the int row counters are refused
  kernel::Workspace ws;
  CHECK_THROWS_AS(kernel::make_shell_pair_data(big.shell(0), big.shell(0), Angular::Cartesian, ws), std::length_error);
  // shells whose function count does not fit in int are rejected by Basis
  Shell huge = make_shell(10, {0, 0, 0}, {1.0});
  huge.ncontr = 40000000;  // 66 * 4e7 > INT_MAX; coefficients sized accordingly (320 MB) would be needed:
  huge.coefficients.assign(1, 1.0);  // size mismatch is reported first, so check the size rule directly below
  CHECK_THROWS_AS(Basis({huge}, Angular::Cartesian), std::invalid_argument);
  // workspace requests beyond any addressable size fail like an allocation failure
  CHECK_THROWS_AS(ws.alloc(~std::size_t{0}), std::bad_alloc);
}

TEST_CASE("input validation at the C++ boundary") {
  const Basis sph({make_shell(1, {0, 0, 0}, {1.0})}, Angular::Spherical);
  const Basis cart({make_shell(1, {0, 0, 0}, {1.0})}, Angular::Cartesian);
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  std::vector<double> out(64);
  // empty bases: nothing to do, no exception
  CHECK_NOTHROW(overlap(empty, out.data()));
  CHECK_NOTHROW(coulomb_3c(sph, empty, out.data()));
  CHECK_NOTHROW(coulomb_4c(empty, nullptr));
  CHECK(coulomb_2c(empty).empty());
  // mismatched angular types
  CHECK_THROWS_AS(coulomb_3c(sph, cart, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(overlap(sph, cart, out.data()), std::invalid_argument);
  // null output for a non-empty tensor
  CHECK_THROWS_AS(overlap(sph, nullptr), std::invalid_argument);
  // multipole order
  CHECK_THROWS_AS(multipole(sph, {0, 0, 0}, 5, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(multipole(sph, {0, 0, 0}, -1, out.data()), std::invalid_argument);
  // negative thread counts mean "OpenMP default"
  ExecOptions o;
  o.nthreads = -7;
  CHECK_NOTHROW(overlap(sph, out.data(), o));
  // no charges: zero matrix
  std::vector<double> v(9, 1.0);
  nuclear(sph, {}, v.data());
  CHECK(max_abs(v) == 0.0);
  // non-finite / invalid shells are rejected by Basis
  CHECK_THROWS_AS(Basis({make_shell(1, {std::nan(""), 0, 0}, {1.0})}, Angular::Spherical), std::invalid_argument);
  CHECK_THROWS_AS(Basis({make_shell(11, {0, 0, 0}, {1.0})}, Angular::Spherical), std::invalid_argument);
  CHECK_THROWS_AS(Basis({make_shell(1, {0, 0, 0}, {-1.0})}, Angular::Spherical), std::invalid_argument);
  CHECK_THROWS_AS(Basis({make_shell(1, {0, 0, 0}, {std::numeric_limits<double>::infinity()})}, Angular::Spherical),
                  std::invalid_argument);
  // empty auxiliary basis for density fitting / RI-J
  std::vector<double> D(9, 0.1), J(9, 7.0);
  CHECK_NOTHROW(coulomb_matrix_ri(sph, empty, 1, D.data(), J.data()));
  CHECK(max_abs(J) == 0.0);
  // derivative l limit
  const Basis l10({make_shell(10, {0, 0, 0}, {1.0})}, Angular::Spherical);
  std::vector<double> dbuf(3 * 21 * 21);
  CHECK_THROWS_AS(overlap_deriv(l10, dbuf.data()), std::invalid_argument);
}

TEST_CASE("NaN inputs do not hang and do not crash") {
  const Basis b({make_shell(2, {0.1, 0.2, 0.3}, {1.0, 0.3}), make_shell(1, {1.0, -0.5, 0.2}, {0.7})},
                Angular::Spherical);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::size_t n = b.nbf();
  std::vector<double> out(n * n * n * n);
  const std::vector<PointCharge> q = {{1.0, {nan, 0.0, 0.0}}, {nan, {0.0, 0.0, 0.0}}};
  CHECK_NOTHROW(nuclear(b, q, out.data()));
  CHECK_NOTHROW(multipole(b, {nan, 0, 0}, 2, out.data()));
  // a NaN omega or screening threshold is rejected up front (they used to give all-zero integrals; i51,
  // tests/unit/test_edge_inputs.cpp covers every entry point)
  ExecOptions o;
  o.omega = nan;
  CHECK_THROWS_AS(coulomb_4c(b, out.data(), o), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c(b, b, out.data(), o), std::invalid_argument);
  o.omega = 0.0;
  o.screening.threshold = nan;
  CHECK_THROWS_AS(coulomb_4c(b, out.data(), o), std::invalid_argument);
}

TEST_CASE("an exception inside a parallel region propagates to the caller") {
  // the shared task loop: a task throws on some threads while others keep working
  for (int nt : {1, 3, 16}) {
    std::atomic<int> done{0};
    CHECK_THROWS_AS(drv::parallel_tasks(200, nt,
                                        [&](std::size_t t, drv::ThreadState&) {
                                          if (t % 37 == 5) throw std::runtime_error("task failure");
                                          done.fetch_add(1);
                                        }),
                    std::runtime_error);
    CHECK_THROWS_AS(drv::parallel_tasks(50, nt,
                                        [&](std::size_t t, drv::ThreadState& st) {
                                          if (t == 49) (void)st.ws.alloc(std::size_t{1} << 61);  // bad_alloc
                                        }),
                    std::bad_alloc);
  }
  // derivative driver with an l = 10 orbital shell: std::invalid_argument, not termination
  const Basis b({make_shell(1, {0, 0, 0}, {1.0}), make_shell(10, {1, 0, 0}, {1.0})}, Angular::Spherical);
  std::vector<double> out(3 * b.nbf() * b.nbf());
  ExecOptions o;
  o.nthreads = 16;
  CHECK_THROWS_AS(kinetic_deriv(b, out.data(), o), std::invalid_argument);
  // bad_alloc inside a task: a huge general contraction in the dense 4c driver (not under ASan, see top)
  if (!BITE_TEST_ASAN) {
    std::vector<double> co(40, 1.0);
    const Basis big({make_shell(10, {0, 0, 0}, {1.0}, co, 40)}, Angular::Cartesian);
    CHECK_THROWS(coulomb_4c(big, o));
  }
}

TEST_CASE("DensityFitter: concurrent const use from many threads is bit-identical") {
  const Basis orb({make_shell(0, {0, 0, 0}, {3.0, 0.5}, {0.4, 0.7}), make_shell(1, {0, 0, 1.4}, {0.8}),
                   make_shell(2, {0.3, -0.2, 0.7}, {1.1})},
                  Angular::Spherical);
  const Basis aux({make_shell(0, {0, 0, 0}, {2.0}), make_shell(1, {0, 0, 1.4}, {1.5}), make_shell(2, {0, 0, 0.7}, {0.9}),
                   make_shell(0, {0.3, -0.2, 0.7}, {0.4})},
                  Angular::Spherical);
  const std::size_t n = orb.nbf();
  std::vector<double> D(n * n);
  for (std::size_t i = 0; i < n * n; ++i) D[i] = 0.1 * std::sin(1.0 + static_cast<double>(i));
  FitOptions fo;
  fo.exec.nthreads = 1;
  const DensityFitter fit(aux, fo);
  const std::vector<double> ref = fit.fit(orb, D);
  constexpr int kThreads = 16;
  std::vector<std::vector<double>> res(kThreads);
  std::vector<std::thread> th;
  for (int t = 0; t < kThreads; ++t) th.emplace_back([&, t] { res[static_cast<std::size_t>(t)] = fit.fit(orb, D); });
  for (auto& x : th) x.join();
  for (const auto& r : res) {
    REQUIRE(r.size() == ref.size());
    CHECK(std::memcmp(r.data(), ref.data(), ref.size() * sizeof(double)) == 0);
  }
}

TEST_CASE("C ABI boundary: nulls, capacities, ranges") {
  CHECK(bite_basis_create(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 1, 0) ==
        BITE_ERR_INVALID_ARGUMENT);
  bite_basis* b = nullptr;
  const int l[1] = {2}, np[1] = {1}, nc[1] = {1};
  const double c[3] = {0, 0, 0}, e[1] = {1.0}, co[1] = {1.0};
  REQUIRE(bite_basis_create(&b, 1, l, c, np, nc, e, 1, co, 1, 1, BITE_NORM_UNIT) == BITE_OK);
  double out[25];
  CHECK(bite_overlap(b, out, 24, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_overlap(b, nullptr, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_overlap(nullptr, out, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_overlap(b, out, -1, nullptr) == BITE_ERR_BUFFER_TOO_SMALL);
  bite_exec_options neg;  // non-positive thread counts mean the OpenMP default
  REQUIRE(bite_exec_options_init(&neg) == BITE_OK);
  neg.nthreads = -3;
  CHECK(bite_overlap(b, out, 25, &neg) == BITE_OK);
  CHECK(bite_nuclear(b, 0, nullptr, nullptr, out, 25, nullptr) == BITE_OK);
  CHECK(bite_nuclear(b, -1, nullptr, nullptr, out, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_nuclear(b, 2, nullptr, nullptr, out, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_multipole(b, nullptr, 1, out, 25, nullptr) == BITE_ERR_INVALID_ARGUMENT);
  const int lbad[1] = {11};
  bite_basis* bad = nullptr;
  CHECK(bite_basis_create(&bad, 1, lbad, c, np, nc, e, 1, co, 1, 1, BITE_NORM_UNIT) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bad == nullptr);
  const double cnan[3] = {std::nan(""), 0, 0};
  CHECK(bite_basis_create(&bad, 1, l, cnan, np, nc, e, 1, co, 1, 1, BITE_NORM_UNIT) == BITE_ERR_INVALID_ARGUMENT);
  bite_engine* eng = nullptr;
  REQUIRE(bite_engine_create(&eng, 1) == BITE_OK);
  int64_t nw = 0;
  CHECK(bite_engine_overlap(eng, b, 0, b, 1, out, 25, &nw) == BITE_ERR_INVALID_ARGUMENT);  // index range
  CHECK(bite_engine_overlap(eng, b, 0, b, 0, out, 3, &nw) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(nw == 25);
  bite_engine* ecart = nullptr;
  REQUIRE(bite_engine_create(&ecart, 0) == BITE_OK);
  CHECK(bite_engine_overlap(ecart, b, 0, b, 0, out, 25, &nw) == BITE_ERR_INVALID_ARGUMENT);  // angular type
  bite_engine_destroy(ecart);
  bite_engine_destroy(eng);
  // empty auxiliary basis
  bite_basis* empty = nullptr;
  REQUIRE(bite_basis_create(&empty, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 1, 0) == BITE_OK);
  CHECK(bite_coulomb_3c(b, empty, nullptr, 0, nullptr) == BITE_OK);
  bite_basis_destroy(empty);
  bite_basis_destroy(b);
}
