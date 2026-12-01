#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/derivatives.hpp"
#include "core/portability.hpp"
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
  std::vector<double> key_tmp;

  // derivative pair data of the last (a, b), reused while consecutive calls share the pair (key = copy of
  // everything the pair data depends on, compared by value; same rule as Engine)
  kernel::Workspace pair_ws;
  kernel::DerivPair pair{};
  bool pair_valid = false;
  std::vector<double> pair_key;

  kernel::Workspace ov_ws;
  kernel::DerivOverlapPair ov_pair{};
  bool ov_valid = false;
  std::vector<double> ov_key;

  static void append_key(std::vector<double>& k, const ShellView& s) {
    k.push_back(static_cast<double>(s.l));
    k.push_back(static_cast<double>(s.nprim));
    k.push_back(static_cast<double>(s.ncontr));
    k.insert(k.end(), s.center, s.center + 3);
    k.insert(k.end(), s.exps, s.exps + s.nprim);
    k.insert(k.end(), s.coefs, s.coefs + static_cast<std::size_t>(s.nprim) * static_cast<std::size_t>(s.ncontr));
  }
  void make_key(const ShellView& a, const ShellView& b) {
    key_tmp.clear();
    append_key(key_tmp, a);
    append_key(key_tmp, b);
  }
  const kernel::DerivPair& pair_data(const ShellView& a, const ShellView& b) {
    make_key(a, b);
    if (pair_valid && key_tmp == pair_key) return pair;
    pair_valid = false;
    pair_ws.release(kernel::Workspace::Mark{});
    pair = kernel::make_deriv_pair(a, b, ang, kernel::kPairNeedAll, pair_ws);
    pair_key.swap(key_tmp);
    pair_valid = true;
    return pair;
  }
  const kernel::DerivOverlapPair& overlap_pair_data(const ShellView& a, const ShellView& b) {
    make_key(a, b);
    if (ov_valid && key_tmp == ov_key) return ov_pair;
    ov_valid = false;
    ov_ws.release(kernel::Workspace::Mark{});
    ov_pair = kernel::make_deriv_overlap_pair(a, b, ang, kernel::kPairNeedAll, ov_ws);
    ov_key.swap(key_tmp);
    ov_valid = true;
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
  std::size_t d(const ShellView& s) const { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }
  double* prepare(std::size_t n) {
    detail::guard_double_allocation(n);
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
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::overlap_deriv(a, b, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::kinetic(const ShellView& a, const ShellView& b) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::kinetic_deriv(a, b, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::nuclear(const ShellView& a, const ShellView& b,
                                             std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::nuclear_deriv(a, b, charges, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::nuclear_all(const ShellView& a, const ShellView& b,
                                                 std::span<const PointCharge> charges) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  double* o = impl_->prepare((2 + charges.size()) * 3 * impl_->d(a) * impl_->d(b));
  kernel::nuclear_deriv_all(a, b, charges, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::multipole(const ShellView& a, const ShellView& b,
                                               const std::array<double, 3>& origin, int order) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  if (order < 0 || order > 4) throw std::invalid_argument("bite::DerivEngine::multipole: order must be in [0, 4]");
  double* o = impl_->prepare(6 * static_cast<std::size_t>(kernel::multipole_ncomp(order)) * impl_->d(a) * impl_->d(b));
  kernel::multipole_deriv(a, b, origin.data(), order, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  double* o = impl_->prepare(6 * impl_->d(a) * impl_->d(b));
  kernel::coulomb_2c_deriv(a, b, omega, impl_->ang, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                             double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  double* o = impl_->prepare(9 * impl_->d(a) * impl_->d(b) * impl_->d(c));
  const kernel::DerivPair& ab = impl_->pair_data(a, b);
  kernel::coulomb_3c_deriv(ab, c, omega, kAll3, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                             const ShellView& d, double omega) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  Impl::check(d, "d");
  double* o = impl_->prepare(12 * impl_->d(a) * impl_->d(b) * impl_->d(c) * impl_->d(d));
  const kernel::DerivPair& ab = impl_->pair_data(a, b);
  kernel::Workspace::Scope scope(impl_->ws);
  const kernel::DerivPair cd = kernel::make_deriv_pair(c, d, impl_->ang, kernel::kPairNeedAll, impl_->ws);
  kernel::coulomb_4c_deriv(ab, cd, omega, kAll4, impl_->ws, o);
  return impl_->result();
}

std::span<const double> DerivEngine::overlap(const ShellView& a, const ShellView& b, const ShellView& c) {
  Impl::check(a, "a");
  Impl::check(b, "b");
  Impl::check(c, "c");
  double* o = impl_->prepare(9 * impl_->d(a) * impl_->d(b) * impl_->d(c));
  const kernel::DerivOverlapPair& ab = impl_->overlap_pair_data(a, b);
  kernel::overlap_3c_deriv(ab, c, kAll3, impl_->ws, o);
  return impl_->result();
}

}  // namespace bite
