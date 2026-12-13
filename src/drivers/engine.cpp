#include "bite/engine.hpp"

#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/portability.hpp"
#include "drivers/options_check.hpp"
#include "drivers/shell_check.hpp"
#include "drivers/shell_pair_key.hpp"
#include "integrals/kernels.hpp"

namespace bite {

struct Engine::Impl {
  explicit Impl(Angular a) : ang(a) {}
  Angular ang;
  kernel::Workspace ws;
  std::vector<double> buf;

  // ---- (ab|c): shell-pair data of the last (a, b), reused while consecutive calls share the pair
  // (the usual loop over auxiliary shells). The key is a copy of everything the pair data depends
  // on, compared by value, so a caller may reuse or modify its buffers freely between calls.
  kernel::Workspace pair_ws;
  kernel::ShellPairData pair{};
  drv::ShellPairKey pair_key;

  const kernel::ShellPairData& pair_data(const ShellView& a, const ShellView& b) {
    if (pair_key.matches(a, b)) return pair;
    values(a, "a");  // a hit equals a shell checked before (drivers/shell_check.hpp)
    values(b, "b");
    pair_key.clear();
    pair_ws.release(kernel::Workspace::Mark{});
    pair = kernel::make_shell_pair_data(a, b, ang, pair_ws);
    pair_key.save(a, b);
    return pair;
  }

  // ---- int a b c: overlap pair data of the last (a, b), same caching rule as pair_data ----------
  kernel::Workspace ov_ws;
  kernel::OverlapPairData ov_pair{};
  drv::ShellPairKey ov_key;
  const kernel::OverlapPairData& overlap_pair_data(const ShellView& a, const ShellView& b) {
    if (ov_key.matches(a, b)) return ov_pair;
    values(a, "a");
    values(b, "b");
    ov_key.clear();
    ov_ws.release(kernel::Workspace::Mark{});
    ov_pair = kernel::make_overlap_pair_data(a, b, ang, ov_ws);
    ov_key.save(a, b);
    return ov_pair;
  }

  // ---- (a|b): one-centre data of the last bra a, reused while consecutive calls share a (the usual
  // loop over b for a fixed a, e.g. a metric triangle); same caching rule as pair_data. The ket side
  // is built per call in ws. Bounded by one shell's data; freed with the Engine like the pair caches.
  kernel::Workspace oc_ws;
  kernel::ShellPairData oc{};
  drv::ShellPairKey oc_key;
  const kernel::ShellPairData& one_centre_data(const ShellView& a) {
    if (oc_key.matches(a)) return oc;
    values(a, "a");
    oc_key.clear();
    oc_ws.release(kernel::Workspace::Mark{});
    oc = kernel::make_one_centre_data(a, ang, oc_ws);
    oc_key.save(a);
    return oc;
  }

  static void check(const ShellView& s, const char* name) {
    if (s.l < 0 || s.l > max_angular_momentum)
      throw std::invalid_argument(std::string("bite::Engine: shell ") + name + ": l = " + std::to_string(s.l) +
                                  " outside [0, " + std::to_string(max_angular_momentum) + "]");
    if (s.nprim < 1 || s.ncontr < 1)
      throw std::invalid_argument(std::string("bite::Engine: shell ") + name + ": nprim and ncontr must be >= 1");
    if (!s.center || !s.exps || !s.coefs)
      throw std::invalid_argument(std::string("bite::Engine: shell ") + name + ": null pointer in ShellView");
  }
  /// Exponents finite and > 0, centre finite (after check; drivers/shell_check.hpp). Called where a shell is set
  /// up: in the cache-miss path of a cached shell, on every call for the others.
  static void values(const ShellView& s, const char* name) { drv::check_shell_values(s, "bite::Engine", name); }
  std::size_t d(const ShellView& s) const { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }
  std::span<double> prepare(std::size_t n) {
    if (n > buf.size()) detail::guard_double_allocation(n);
    buf.resize(n);
    return {buf.data(), n};
  }
};

Engine::Engine(Angular angular) : impl_(std::make_unique<Impl>(angular)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Angular Engine::angular() const noexcept { return impl_->ang; }

int Engine::dim(const ShellView& s) const noexcept { return kernel::block_dim(s, impl_->ang); }

std::span<const double> Engine::overlap(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::overlap(a, b, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::kinetic(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::kinetic(a, b, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::nuclear(const ShellView& a, const ShellView& b,
                                        std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::nuclear(a, b, charges, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::multipole(const ShellView& a, const ShellView& b,
                                          const std::array<double, 3>& origin, int order) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  if (order < 0 || order > 4)
    throw std::invalid_argument("bite::Engine::multipole: order must be in [0, 4]");
  auto out = impl_->prepare(static_cast<std::size_t>(kernel::multipole_ncomp(order)) * impl_->d(a) * impl_->d(b));
  kernel::multipole(a, b, origin.data(), order, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, double omega) {
  drv::check_omega(omega, "bite::Engine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(b, "b");  // a: in one_centre_data
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  // bra one-centre data cached across calls, ket built per call; same builder as before, so bit-identical
  const kernel::ShellPairData& da = impl_->one_centre_data(a);
  kernel::Workspace::Scope scope(impl_->ws);
  const kernel::ShellPairData db = kernel::make_one_centre_data(b, impl_->ang, impl_->ws);
  kernel::coulomb_2c(da, db, omega, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        double omega) {
  drv::check_omega(omega, "bite::Engine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::values(c, "c");  // a, b: in pair_data (or below on the direct path)
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  if (a.l == 0 && b.l == 0 && c.l == 0 && a.ncontr == 1 && b.ncontr == 1 && c.ncontr == 1 && omega == 0.0) {
    // segmented (ss|s): the ShellView kernel's direct path (no pair data) is the cheapest, and the
    // Engine stays bit-identical to the kernel call
    Impl::values(a, "a");
    Impl::values(b, "b");
    kernel::coulomb_3c(a, b, c, omega, impl_->ang, impl_->ws, out.data());
    return out;
  }
  const kernel::ShellPairData& ab = impl_->pair_data(a, b);
  kernel::coulomb_3c(ab, c, omega, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        const ShellView& d, double omega) {
  drv::check_omega(omega, "bite::Engine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::check(d, "d");
  Impl::values(c, "c");  // a, b: in pair_data
  Impl::values(d, "d");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c) * impl_->d(d));
  // bra pair data cached across calls (the usual loop runs over ket pairs for a fixed bra pair; the
  // cache is shared with the (ab|c) entry point), ket pair data built per call; same values as the
  // ShellView kernel, which builds both pairs the same way
  const kernel::ShellPairData& ab = impl_->pair_data(a, b);
  kernel::Workspace::Scope scope(impl_->ws);
  const kernel::ShellPairData cd = kernel::make_shell_pair_data(c, d, impl_->ang, impl_->ws);
  kernel::coulomb_4c(ab, cd, omega, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::values(c, "c");  // a, b: in overlap_pair_data
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  // pair data reused while consecutive calls share (a, b); bit-identical to kernel::overlap_3c
  const kernel::OverlapPairData& ab = impl_->overlap_pair_data(a, b);
  kernel::overlap_3c(ab, c, impl_->ws, out.data());
  return out;
}

}  // namespace bite
