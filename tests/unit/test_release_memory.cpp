// gtoint::release_memory / gtoint_release_memory: every buffer kept between driver calls (per-thread
// workspaces, pair-data arena pool, 4c scratch buffer) is freed; drivers work (bit-identically) afterwards;
// calling it twice, before any driver, and from another thread while no driver runs is safe. Also: the
// coulomb_4c direct-scatter fallback (forced through drv::force_4c_fallback) equals the packed path.
#include <doctest.h>

#include <cstdio>
#include <thread>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "drivers/parallel.hpp"
#include "gtoint/gtoint.h"
#include "gtoint/gtoint.hpp"

using namespace gtoint;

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
  std::thread th([&] { rc = gtoint_release_memory(); });
  th.join();
  CHECK(rc == 0);
  CHECK(drv::retained_bytes() == 0);
  CHECK(same(coulomb_3c(orb, aux, o), t3));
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
