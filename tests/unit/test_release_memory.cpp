// bite::release_memory / bite_release_memory: every buffer kept between driver calls (per-thread
// workspaces with the scratch of ecp and ao_values, pair-data arena pool, 4c scratch buffer) is freed;
// drivers work (bit-identically) afterwards;
// calling it twice, before any driver, and from another thread while no driver runs is safe; the ao_values
// and ecp scratch kept by other live threads (not the releasing one) is freed too, also while those threads run
// ecp calls (a state in use is skipped), and a thread that exits takes its
// kept state with it. Also: the coulomb_4c direct-scatter fallback (forced through drv::force_4c_fallback) equals the packed path.
#include <doctest.h>

#include <atomic>
#include <cstdio>
#include <latch>
#include <thread>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "drivers/parallel.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/ecp.hpp"
#include "bite/grid.hpp"

using namespace bite;

namespace {
bool same(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) return false;
  return true;
}
}  // namespace

TEST_CASE("release_memory frees the retained buffers; drivers still work") {
  release_memory();  // nothing retained yet (or left over from earlier tests): must be harmless
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp"), aux = testing::load_basis(at, "def2-universal-jkfit");
  ExecOptions o;
  o.nthreads = 4;
  const std::vector<double> eri = coulomb_4c(orb, o);  // packed 4c scratch buffer (kept)
  const std::vector<double> t3 = coulomb_3c(orb, aux, o);  // pair-data arenas (pooled), thread workspaces
  std::vector<double> D(orb.nbf() * orb.nbf(), 0.0);
  for (std::size_t i = 0; i < orb.nbf(); ++i) D[i * orb.nbf() + i] = 1.0;
  const std::vector<double> g = contract_3c_density(orb, aux, FitMetric::Coulomb, D, o);
  const std::size_t before = drv::retained_bytes();
  MESSAGE("retained before release: " << before << " bytes");
  CHECK(before > 0);
  release_memory();
  CHECK(drv::retained_bytes() == 0);
  release_memory();  // twice
  CHECK(drv::retained_bytes() == 0);
  // drivers allocate afresh and give the same bits
  CHECK(same(coulomb_4c(orb, o), eri));
  CHECK(same(coulomb_3c(orb, aux, o), t3));
  CHECK(same(contract_3c_density(orb, aux, FitMetric::Coulomb, D, o), g));
  CHECK(drv::retained_bytes() > 0);
  // from another thread (no driver running), through the C ABI
  int rc = -1;
  std::thread th([&] { rc = bite_release_memory(); });
  th.join();
  CHECK(rc == 0);
  CHECK(drv::retained_bytes() == 0);
  CHECK(same(coulomb_3c(orb, aux, o), t3));
}

TEST_CASE("release_memory frees the per-thread scratch of ao_values and of ecp; retained_bytes counts it") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp");
  const std::vector<double> pts = {0.1, 0.2, 0.3, -1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.5, -0.5, 0.25, 3.0, 1.0, -2.0};
  const std::size_t npts = pts.size() / 3;
  std::vector<double> v(ao_ncomp(2) * npts * orb.nbf()), v2(v.size());
  release_memory();
  REQUIRE(drv::retained_bytes() == 0);
  ao_values(orb, npts, pts.data(), 2, v.data());  // no driver ran: only its two batch buffers are kept
  CHECK(drv::retained_bytes() > 0);
  release_memory();
  CHECK(drv::retained_bytes() == 0);
  ao_values(orb, npts, pts.data(), 2, v2.data());
  CHECK(same(v, v2));

  EcpCenter c;  // a made-up semi-local potential on the first atom
  c.position = at[0].position;
  c.potential.lmax = 1;
  c.potential.local = {{2, 1.0, -0.5}};
  c.potential.semilocal = {{{2, 2.0, 3.0}}};
  const std::vector<EcpCenter> cs{c};
  ExecOptions o;
  o.nthreads = 2;
  release_memory();
  const std::vector<double> u = ecp(orb, cs, o);
  MESSAGE("retained after ecp: " << drv::retained_bytes() << " bytes");
  CHECK(drv::retained_bytes() > 0);
  release_memory();
  CHECK(drv::retained_bytes() == 0);
  CHECK(same(ecp(orb, cs, o), u));
}

TEST_CASE("coulomb_4c direct-scatter fallback (no packed scratch buffer) == packed path, bit-identical") {
  const auto at = testing::water();
  for (const char* bas : {"def2-svp", "def2-tzvp"}) {
    const Basis orb = testing::load_basis(at, bas);
    for (bool scr : {true, false})
      for (double omega : {0.0, -0.4}) {
        ExecOptions o;
        o.omega = omega;
        if (!scr) o.screening = Screening::off();
        o.nthreads = 4;
        const std::vector<double> ref = coulomb_4c(orb, o);
        drv::force_4c_fallback(true);
        std::vector<std::vector<double>> fb;
        try {
          for (int nt : {1, 3, 8}) {
            o.nthreads = nt;
            fb.push_back(coulomb_4c(orb, o));
          }
        } catch (...) {
          drv::force_4c_fallback(false);
          throw;
        }
        drv::force_4c_fallback(false);
        for (const auto& v : fb) {
          INFO(bas << " screening " << scr << " omega " << omega);
          CHECK(same(v, ref));
        }
      }
  }
}

TEST_CASE("release_memory from one thread frees the ao_values scratch kept by other live threads") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp");
  const std::vector<double> pts = {0.1, 0.2, 0.3, -1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.5, -0.5, 0.25, 3.0, 1.0, -2.0};
  const std::size_t npts = pts.size() / 3;
  std::vector<double> ref(ao_ncomp(1) * npts * orb.nbf());
  release_memory();
  REQUIRE(drv::retained_bytes() == 0);
  ao_values(orb, npts, pts.data(), 1, ref.data());
  const std::size_t one = drv::retained_bytes();  // the scratch of one thread
  REQUIRE(one > 0);
  release_memory();
  REQUIRE(drv::retained_bytes() == 0);

  constexpr int nth = 3;
  std::vector<std::vector<double>> v1(nth, std::vector<double>(ref.size())), v2 = v1;
  std::latch filled(nth), released(1);
  std::vector<std::thread> ths;
  for (int t = 0; t < nth; ++t)
    ths.emplace_back([&, t] {
      ao_values(orb, npts, pts.data(), 1, v1[t].data());
      filled.count_down();
      released.wait();  // alive (its thread_local slot registered) while the main thread releases
      ao_values(orb, npts, pts.data(), 1, v2[t].data());
    });
  filled.wait();
  CHECK(drv::retained_bytes() == nth * one);  // kept by the workers, none by this thread
  release_memory();                          // called on a thread that never held their scratch
  CHECK(drv::retained_bytes() == 0);
  released.count_down();
  for (auto& th : ths) th.join();
  CHECK(drv::retained_bytes() == 0);  // the workers re-allocated and then exited: their slots are gone
  for (int t = 0; t < nth; ++t) {
    CHECK(same(v1[t], ref));
    CHECK(same(v2[t], ref));
  }
}

TEST_CASE("release_memory from one thread frees the ecp scratch kept by other live threads (also while they run)") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp");
  EcpCenter c;  // a made-up semi-local potential on the first atom
  c.position = at[0].position;
  c.atom = 0;
  c.potential.lmax = 2;
  c.potential.local = {{2, 1.0, -0.5}};
  c.potential.semilocal = {{{2, 2.0, 3.0}}, {{2, 1.5, -1.0}}};
  const std::vector<EcpCenter> cs{c};
  const std::size_t n = orb.nbf();
  std::vector<double> D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / (1.0 + static_cast<double>(i + j));
  ExecOptions o;
  o.nthreads = 1;  // the work runs on the calling thread, so the scratch is kept in that thread's slot
  release_memory();
  REQUIRE(drv::retained_bytes() == 0);
  const std::vector<double> u = ecp(orb, cs, o), g = ecp_gradient(orb, cs, D, o);
  const std::size_t one = drv::retained_bytes();  // the scratch (angular cache, gradient vectors) of one thread
  MESSAGE("ecp scratch of one thread: " << one << " bytes");
  REQUIRE(one > 0);
  release_memory();
  REQUIRE(drv::retained_bytes() == 0);

  constexpr int nth = 3;
  std::vector<std::vector<double>> u1(nth), g1(nth), u2(nth), g2(nth);
  std::latch filled(nth), released(1);
  std::vector<std::thread> ths;
  for (int t = 0; t < nth; ++t)
    ths.emplace_back([&, t] {
      u1[t] = ecp(orb, cs, o);
      g1[t] = ecp_gradient(orb, cs, D, o);
      filled.count_down();
      released.wait();  // alive (its thread_local slot registered) while the main thread releases
      u2[t] = ecp(orb, cs, o);
      g2[t] = ecp_gradient(orb, cs, D, o);
    });
  filled.wait();
  CHECK(drv::retained_bytes() == nth * one);  // kept by the workers, none by this thread
  release_memory();                          // called on a thread that never held their scratch
  CHECK(drv::retained_bytes() == 0);
  released.count_down();
  for (auto& th : ths) th.join();
  CHECK(drv::retained_bytes() == 0);  // the workers re-allocated and then exited: their slots are gone
  for (int t = 0; t < nth; ++t) {
    CHECK(same(u1[t], u));
    CHECK(same(g1[t], g));
    CHECK(same(u2[t], u));
    CHECK(same(g2[t], g));
  }

  // releases racing with running ecp calls: a state in use is skipped, never freed under the call
  constexpr int rounds = 20;
  std::atomic<int> bad{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> run;
  for (int t = 0; t < nth; ++t)
    run.emplace_back([&] {
      for (int r = 0; r < rounds; ++r) {
        if (!same(ecp(orb, cs, o), u)) bad.fetch_add(1);
        if (!same(ecp_gradient(orb, cs, D, o), g)) bad.fetch_add(1);
      }
    });
  std::thread rel([&] {
    while (!stop.load()) {
      release_memory();
      std::this_thread::yield();
    }
  });
  for (auto& th : run) th.join();
  stop.store(true);
  rel.join();
  CHECK(bad.load() == 0);
  release_memory();
  CHECK(drv::retained_bytes() == 0);
}
