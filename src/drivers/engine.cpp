#include "gtoint/engine.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/kernels.hpp"

namespace gtoint {

struct Engine::Impl {
  explicit Impl(Angular a) : ang(a) {}
  Angular ang;
  kernel::Workspace ws;
  std::vector<double> buf;

  static void check(const ShellView& s, const char* name) {
    if (s.l < 0 || s.l > max_angular_momentum)
      throw std::invalid_argument(std::string("gtoint::Engine: shell ") + name + ": l = " + std::to_string(s.l) +
                                  " outside [0, " + std::to_string(max_angular_momentum) + "]");
    if (s.nprim < 1 || s.ncontr < 1)
      throw std::invalid_argument(std::string("gtoint::Engine: shell ") + name + ": nprim and ncontr must be >= 1");
    if (!s.center || !s.exps || !s.coefs)
      throw std::invalid_argument(std::string("gtoint::Engine: shell ") + name + ": null pointer in ShellView");
  }
  std::size_t d(const ShellView& s) const { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }
  std::span<double> prepare(std::size_t n) {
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
    throw std::invalid_argument("gtoint::Engine::multipole: order must be in [0, 4]");
  auto out = impl_->prepare(static_cast<std::size_t>(kernel::multipole_ncomp(order)) * impl_->d(a) * impl_->d(b));
  kernel::multipole(a, b, origin.data(), order, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b));
  kernel::coulomb_2c(a, b, omega, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  kernel::coulomb_3c(a, b, c, omega, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                        const ShellView& d, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::check(d, "d");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c) * impl_->d(d));
  kernel::coulomb_4c(a, b, c, d, omega, impl_->ang, impl_->ws, out.data());
  return out;
}

std::span<const double> Engine::overlap(const ShellView& a, const ShellView& b, const ShellView& c) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  auto out = impl_->prepare(impl_->d(a) * impl_->d(b) * impl_->d(c));
  kernel::overlap_3c(a, b, c, impl_->ang, impl_->ws, out.data());
  return out;
}

}  // namespace gtoint
