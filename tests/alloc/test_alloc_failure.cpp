// Allocation failure (i58, audit/NEXT_W12.md item 1): the global operator new of this executable (bite_tests_alloc,
// separate because the replacement is process-wide) can be told to fail exactly once, after k further
// allocations. For every k up to the allocations of one call, a driver at 4 threads either succeeds or throws
// std::bad_alloc (C API: BITE_ERR_OUT_OF_MEMORY) -- never std::terminate (which a throw from a destructor, a
// noexcept function or out of an OpenMP region would cause; ~PooledArena -> ArenaPool::release -> free_.push_back
// did, the first arena returned after release_memory() always allocates) -- nothing leaks (operator new blocks
// alive before and after the sweep, both after release_memory(); Workspace::add_block leaked its block when growing
// its block list failed, i59) -- and the next call is bit-identical.
// The hook is compiled out under ASan / TSan (they own operator new) and on Windows (a DLL build has its own
// operator new); where the library's allocations do not reach it, the test says so and checks nothing.
#include <doctest.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define BITE_ALLOC_HOOK 0
#endif
#endif
#if !defined(BITE_ALLOC_HOOK) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(_WIN32))
#define BITE_ALLOC_HOOK 0
#endif
#ifndef BITE_ALLOC_HOOK
#define BITE_ALLOC_HOOK 1
#endif

namespace {
std::atomic<long> g_countdown{-1};  // < 0: never fail; k >= 0: the (k + 1)-th allocation from now fails, once
std::atomic<long> g_allocs{0};
std::atomic<long> g_live{0};  // blocks from operator new not yet deleted (leak check)

#if BITE_ALLOC_HOOK
bool fail_now() noexcept {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (g_countdown.load(std::memory_order_relaxed) < 0) return false;
  return g_countdown.fetch_sub(1, std::memory_order_relaxed) == 0;
}
void* do_alloc(std::size_t n, std::size_t al) noexcept {
  if (fail_now()) return nullptr;
  if (n == 0) n = 1;
  void* p = nullptr;
  if (al <= alignof(std::max_align_t))
    p = std::malloc(n);
  else if (posix_memalign(&p, al, n) != 0)
    p = nullptr;
  if (p) g_live.fetch_add(1, std::memory_order_relaxed);
  return p;
}
void hook_free(void* p) noexcept {
  if (!p) return;
  g_live.fetch_sub(1, std::memory_order_relaxed);
  std::free(p);
}
void* must(void* p) {
  if (!p) throw std::bad_alloc();
  return p;
}
#endif
}  // namespace

#if BITE_ALLOC_HOOK
void* operator new(std::size_t n) { return must(do_alloc(n, 0)); }
void* operator new[](std::size_t n) { return must(do_alloc(n, 0)); }
void* operator new(std::size_t n, std::align_val_t a) { return must(do_alloc(n, static_cast<std::size_t>(a))); }
void* operator new[](std::size_t n, std::align_val_t a) { return must(do_alloc(n, static_cast<std::size_t>(a))); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return do_alloc(n, 0); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return do_alloc(n, 0); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return do_alloc(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return do_alloc(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { hook_free(p); }
void operator delete[](void* p) noexcept { hook_free(p); }
void operator delete(void* p, std::size_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::size_t) noexcept { hook_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { hook_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { hook_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { hook_free(p); }
#endif

using namespace bite;

namespace {
/// Allocations of one call of f (after release_memory(), as in the sweep).
template <class F>
long allocs_per_call(F&& f) {
  release_memory();
  const long a0 = g_allocs.load();
  f();
  return g_allocs.load() - a0;
}

/// For k = 0 .. allocations of one call: release_memory() (empties the arena pool, whose list then has to grow
/// again), one injected failure after k allocations; f must succeed or throw std::bad_alloc. Returns the number
/// of calls that ended in std::bad_alloc.
template <class F>
long sweep(F&& f, long ncall) {
  long failed = 0;
  for (long k = 0; k <= ncall; ++k) {
    release_memory();
    g_countdown.store(k);
    try {
      f();
    } catch (const std::bad_alloc&) {
      ++failed;
    }
    g_countdown.store(-1);
  }
  return failed;
}
}  // namespace

TEST_CASE("allocation failure: drivers throw std::bad_alloc (never terminate) and work afterwards") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp"), aux = testing::load_basis(at, "def2-universal-jkfit");
  ExecOptions o;
  o.nthreads = 4;
  const std::size_t n = orb.nbf();
  std::vector<double> D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(2 + i + j);

  const std::vector<double> V = coulomb_2c(aux, o), T = coulomb_3c(orb, aux, o);
  const JKResult jk = build_jk(orb, D, true, true, o);
  const std::vector<double> g = contract_3c_density(orb, aux, FitMetric::Coulomb, D, o);

  const long n2c = allocs_per_call([&] { (void)coulomb_2c(aux, o); });
  if (n2c == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    return;
  }
  struct Case {
    std::string name;
    std::function<void()> call;
    std::function<bool()> same;
  };
  std::vector<double> r;
  JKResult rjk;
  const std::vector<Case> cases = {
      {"coulomb_2c", [&] { r = coulomb_2c(aux, o); }, [&] { return r == V; }},
      {"coulomb_3c", [&] { r = coulomb_3c(orb, aux, o); }, [&] { return r == T; }},
      {"build_jk", [&] { rjk = build_jk(orb, D, true, true, o); }, [&] { return rjk.J == jk.J && rjk.K == jk.K; }},
      {"contract_3c_density", [&] { r = contract_3c_density(orb, aux, FitMetric::Coulomb, D, o); },
       [&] { return r == g; }},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    const long ncall = allocs_per_call(c.call);
    release_memory();
    const long live0 = g_live.load();
    const long failed = sweep(c.call, ncall);
    release_memory();
    CHECK(g_live.load() == live0);  // no block leaked by an injected failure (i59: Workspace::add_block)
    MESSAGE(c.name << ": " << ncall << " allocations per call, " << failed << " injected failures gave std::bad_alloc");
    CHECK(failed > 0);
    c.call();  // after all the failures: the same bits
    CHECK(c.same());
  }
}

TEST_CASE("allocation failure: the C API returns BITE_ERR_OUT_OF_MEMORY") {
  const auto at = testing::water();
  const Basis aux = testing::load_basis(at, "def2-universal-jkfit");
  std::vector<int> l, np, nc;
  std::vector<double> ctr, ex, co;
  for (const Shell& s : aux.input_shells()) {
    l.push_back(s.l);
    np.push_back(static_cast<int>(s.exponents.size()));
    nc.push_back(1);
    ctr.insert(ctr.end(), s.center.begin(), s.center.end());
    ex.insert(ex.end(), s.exponents.begin(), s.exponents.end());
    co.insert(co.end(), s.coefficients.begin(), s.coefficients.begin() + static_cast<std::ptrdiff_t>(s.exponents.size()));
  }
  bite_basis* b = nullptr;
  REQUIRE(bite_basis_create(&b, static_cast<int64_t>(l.size()), l.data(), ctr.data(), np.data(), nc.data(), ex.data(),
                            static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()), 1,
                            BITE_NORM_UNIT) == BITE_OK);
  bite_exec_options opts;
  REQUIRE(bite_exec_options_init(&opts) == BITE_OK);
  opts.nthreads = 4;
  std::vector<double> ref(aux.nbf() * aux.nbf()), out(aux.nbf() * aux.nbf());
  const int64_t nout = static_cast<int64_t>(out.size());
  REQUIRE(bite_coulomb_2c(b, ref.data(), nout, &opts) == BITE_OK);
  release_memory();
  const long a0 = g_allocs.load();
  REQUIRE(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_OK);
  const long ncall = g_allocs.load() - a0;
  if (ncall == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    bite_basis_destroy(b);
    return;
  }
  release_memory();
  const long live0 = g_live.load();
  long oom = 0, other = 0;
  for (long k = 0; k <= ncall; ++k) {
    release_memory();
    g_countdown.store(k);
    const int rc = bite_coulomb_2c(b, out.data(), nout, &opts);
    g_countdown.store(-1);
    if (rc == BITE_ERR_OUT_OF_MEMORY)
      ++oom;
    else if (rc != BITE_OK)
      ++other;
  }
  MESSAGE("bite_coulomb_2c: " << ncall << " allocations per call, " << oom << " BITE_ERR_OUT_OF_MEMORY");
  CHECK(oom > 0);
  CHECK(other == 0);
  release_memory();
  CHECK(g_live.load() == live0);
  REQUIRE(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_OK);
  CHECK(out == ref);
  bite_basis_destroy(b);
}
