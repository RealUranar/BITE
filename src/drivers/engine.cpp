#include "bite/engine.hpp"

#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/portability.hpp"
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
  bool pair_valid = false;
  std::vector<double> pair_key;
  std::vector<double> key_tmp;

  static void append_key(std::vector<double>& k, const ShellView& s) {
    k.push_back(static_cast<double>(s.l));
    k.push_back(static_cast<double>(s.nprim));
    k.push_back(static_cast<double>(s.ncontr));
    k.insert(k.end(), s.center, s.center + 3);
    k.insert(k.end(), s.exps, s.exps + s.nprim);
    k.insert(k.end(), s.coefs, s.coefs + static_cast<std::size_t>(s.nprim) * static_cast<std::size_t>(s.ncontr));
  }
  const kernel::ShellPairData& pair_data(const ShellView& a, const ShellView& b) {
    key_tmp.clear();
    append_key(key_tmp, a);
    append_key(key_tmp, b);
    if (pair_valid && key_tmp == pair_key) return pair;
    pair_valid = false;
    pair_ws.release(kernel::Workspace::Mark{});
    pair = kernel::make_shell_pair_data(a, b, ang, pair_ws);
    pair_key.swap(key_tmp);
    pair_valid = true;
    return pair;
  }

  // ---- int a b c: overlap pair data of the last (a, b), same caching rule as pair_data ----------
  kernel::Workspace ov_ws;
  kernel::OverlapPairData ov_pair{};
  bool ov_valid = false;
  std::vector<double> ov_key;
  const kernel::OverlapPairData& overlap_pair_data(const ShellView& a, const ShellView& b) {
    key_tmp.clear();
    append_key(key_tmp, a);
    append_key(key_tmp, b);
    if (ov_valid && key_tmp == ov_key) return ov_pair;
    ov_valid = false;
    ov_ws.release(kernel::Workspace::Mark{});
    ov_pair = kernel::make_overlap_pair_data(a, b, ang, ov_ws);
    ov_key.swap(key_tmp);
    ov_valid = true;
    return ov_pair;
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
  std::size_t d(const ShellView& s) const { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }
  std::span<double> prepare(std::size_t n) {
    // A block larger than the machine's memory fails here on every system: Windows refuses the allocation,
    // Linux with overcommit would grant it and kill the process while resize() fills it.
    // shortcut: only the Engine's block buffer is guarded; the drivers' vector overloads still rely on the
    // allocator (a job memory limit below the physical memory is not seen either). Guard them when needed.
    if (n > detail::physical_memory_bytes() / sizeof(double)) throw std::bad_alloc();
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
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::overlap(a, b, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::kinetic(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::kinetic(a, b, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::nuclear(const ShellView& a, const ShellView& b,
                                        std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::nuclear(a, b, charges, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::multipole(const ShellView& a, const ShellView& b,
                                          const std::array<double, 3>& origin, int order) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  if (order < 0 || order > 4)
    throw std::invalid_argument("bite::Engine::multipole: order must be in [0, 4]");
  auto out = impl_->prepare(static_cast<std::size_t>(kernel::multipole_ncomp(order)) * impl_->d(a) * impl_->d(b));
  kernel::multipole(a, b, origin.data(), order, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::Workspace::Scope scope(impl_->ws);
  const kernel::ShellPairData da = kernel::make_one_centre_data(a, impl_->ang, impl_->ws);
  const kernel::ShellPairData db = kernel::make_one_centre_data(b, impl_->ang, impl_->ws);
  kernel::coulomb_2c(da, db, omega, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  if (a.l == 0 && b.l == 0 && c.l == 0 && a.ncontr == 1 && b.ncontr == 1 && c.ncontr == 1 && omega == 0.0) {
    // segmented (ss|s): the ShellView kernel's direct path (no pair data) is the cheapest, and the
    // Engine stays bit-identical to the kernel call
    kernel::coulomb_3c(a, b, c, omega, impl_->ang, impl_->ws, out.data());
    return out;
  }
  const kernel::ShellPairData& ab = impl_->pair_data(a, b);
  kernel::coulomb_3c(ab, c, omega, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        const ShellView& d, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::check(d, "d");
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

std::span<const double> Engine::overlap(const ShellView& a, const ShellView& b, const ShellView& c) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  // pair data reused while consecutive calls share (a, b); bit-identical to kernel::overlap_3c
  const kernel::OverlapPairData& ab = impl_->overlap_pair_data(a, b);
  kernel::overlap_3c(ab, c, impl_->ws, out.data());
  return out;
}

}  // namespace bite
