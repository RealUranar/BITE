#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/derivatives.hpp"
#include "core/portability.hpp"
#include "drivers/options_check.hpp"
#include "drivers/shell_check.hpp"
#include "drivers/shell_pair_key.hpp"
#include "integrals/deriv_kernels.hpp"

namespace bite {

namespace {
constexpr unsigned kAll3 = kernel::kDerivA | kernel::kDerivB | kernel::kDerivC;
constexpr unsigned kAll4 = kAll3 | kernel::kDerivD;
}  // namespace

struct DerivEngine::Impl {
  explicit Impl(Angular a) : ang(a) {}
  Angular ang;
  kernel::Workspace ws;
  std::vector<double> buf;

  // derivative pair data of the last (a, b), reused while consecutive calls share the pair (key = copy of
  // everything the pair data depends on, compared by value; same rule as Engine)
  kernel::Workspace pair_ws;
  kernel::DerivPair pair{};
  drv::ShellPairKey pair_key;

  kernel::Workspace ov_ws;
  kernel::DerivOverlapPair ov_pair{};
  drv::ShellPairKey ov_key;

  const kernel::DerivPair& pair_data(const ShellView& a, const ShellView& b) {
    if (pair_key.matches(a, b)) return pair;
    values(a, "a");  // a hit equals a shell checked before (drivers/shell_check.hpp)
    values(b, "b");
    pair_key.clear();
    pair_ws.release(kernel::Workspace::Mark{});
    pair = kernel::make_deriv_pair(a, b, ang, kernel::kPairNeedAll, pair_ws);
    pair_key.save(a, b);
    return pair;
  }
  const kernel::DerivOverlapPair& overlap_pair_data(const ShellView& a, const ShellView& b) {
    if (ov_key.matches(a, b)) return ov_pair;
    values(a, "a");
    values(b, "b");
    ov_key.clear();
    ov_ws.release(kernel::Workspace::Mark{});
    ov_pair = kernel::make_deriv_overlap_pair(a, b, ang, kernel::kPairNeedAll, ov_ws);
    ov_key.save(a, b);
    return ov_pair;
  }

  static void check(const ShellView& s, const char* name) {
    if (s.l < 0 || s.l > kernel::deriv_max_l)
      throw std::invalid_argument(std::string("bite::DerivEngine: shell ") + name + ": l = " + std::to_string(s.l) +
                                  " outside [0, " + std::to_string(kernel::deriv_max_l) + "]");
    if (s.nprim < 1 || s.ncontr < 1)
      throw std::invalid_argument(std::string("bite::DerivEngine: shell ") + name + ": nprim and ncontr must be >= 1");
    if (!s.center || !s.exps || !s.coefs)
      throw std::invalid_argument(std::string("bite::DerivEngine: shell ") + name + ": null pointer in ShellView");
  }
  /// Exponents finite and > 0, centre finite (after check; drivers/shell_check.hpp). Called where a shell is set
  /// up: in the cache-miss path of a cached shell, on every call for the others.
  static void values(const ShellView& s, const char* name) { drv::check_shell_values(s, "bite::DerivEngine", name); }
  std::size_t d(const ShellView& s) const { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }
  double* prepare(std::size_t n) {
    if (n > buf.size()) detail::guard_double_allocation(n);
    buf.resize(n);
    return buf.data();
  }
  std::span<const double> result() const { return {buf.data(), buf.size()}; }
};

DerivEngine::DerivEngine(Angular angular) : impl_(std::make_unique<Impl>(angular)) {}
DerivEngine::~DerivEngine() = default;
DerivEngine::DerivEngine(DerivEngine&&) noexcept = default;
DerivEngine& DerivEngine::operator=(DerivEngine&&) noexcept = default;

Angular DerivEngine::angular() const noexcept { return impl_->ang; }
int DerivEngine::dim(const ShellView& s) const noexcept { return kernel::block_dim(s, impl_->ang); }

std::span<const double> DerivEngine::overlap(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::overlap_deriv(a, b, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::kinetic(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::kinetic_deriv(a, b, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::nuclear(const ShellView& a, const ShellView& b,
                                             std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::nuclear_deriv(a, b, charges, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::nuclear_all(const ShellView& a, const ShellView& b,
                                                 std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  double* o = impl_->prepare((2 + charges.size()) * 3 * impl_->d(a) * impl_->d(b));
  kernel::nuclear_deriv_all(a, b, charges, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::multipole(const ShellView& a, const ShellView& b,
                                               const std::array<double, 3>& origin, int order) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  if (order < 0 || order > 4) throw std::invalid_argument("bite::DerivEngine::multipole: order must be in [0, 4]");
  double* o = impl_->prepare(6 * static_cast<std::size_t>(kernel::multipole_ncomp(order)) * impl_->d(a) * impl_->d(b));
  kernel::multipole_deriv(a, b, origin.data(), order, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, double omega) {
  drv::check_omega(omega, "bite::DerivEngine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::values(a, "a");
  Impl::values(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::coulomb_2c_deriv(a, b, omega, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                             double omega) {
  drv::check_omega(omega, "bite::DerivEngine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::values(c, "c");  // a, b: in pair_data / overlap_pair_data
  double* o = impl_->prepare(9 * impl_->d(a) * impl_->d(b) * impl_->d(c));
  const kernel::DerivPair& ab = impl_->pair_data(a, b);
  kernel::coulomb_3c_deriv(ab, c, omega, kAll3, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                             const ShellView& d, double omega) {
  drv::check_omega(omega, "bite::DerivEngine::coulomb");
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::check(d, "d");
  Impl::values(c, "c");  // a, b: in pair_data
  Impl::values(d, "d");
  double* o = impl_->prepare(12 * impl_->d(a) * impl_->d(b) * impl_->d(c) * impl_->d(d));
  const kernel::DerivPair& ab = impl_->pair_data(a, b);
  kernel::Workspace::Scope scope(impl_->ws);
  const kernel::DerivPair cd = kernel::make_deriv_pair(c, d, impl_->ang, kernel::kPairNeedAll, impl_->ws);
  kernel::coulomb_4c_deriv(ab, cd, omega, kAll4, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::values(c, "c");  // a, b: in pair_data / overlap_pair_data
  double* o = impl_->prepare(9 * impl_->d(a) * impl_->d(b) * impl_->d(c));
  const kernel::DerivOverlapPair& ab = impl_->overlap_pair_data(a, b);
  kernel::overlap_3c_deriv(ab, c, kAll3, impl_->ws, o);
  return impl_->result();
}

}  // namespace bite
