#include "bite/grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "drivers/screening.hpp"

namespace bite {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

double scaled_gap(double a, double b, double scale) {
  const double gap = a - b;
  return std::isfinite(gap) ? scale * gap : scale * a - scale * b;
}

}  // namespace

AOShellPairBounds::AOShellPairBounds(const Basis& basis) {
  const std::size_t ns = basis.nshell();
  std::vector<drv::Envelope> shells;
  shells.reserve(ns);
  std::vector<double> amplitudes;
  amplitudes.reserve(ns);
  for (std::size_t i = 0; i < ns; ++i) {
    const ShellView view = basis.shell(i);
    shells.push_back(drv::shell_envelope(view, basis.angular()));
    const double m = shells.back().M;
    const std::size_t ncoef = static_cast<std::size_t>(view.ncontr) * static_cast<std::size_t>(view.nprim);
    if (m == 0.0 && std::all_of(view.coefs, view.coefs + ncoef, [](double c) { return c == 0.0; }))
      amplitudes.push_back(-inf);
    else
      amplitudes.push_back(std::isnormal(m) ? std::log(m) : inf);
  }
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      const auto& a = shells[i];
      const auto& b = shells[j];
      const double p = a.alpha + b.alpha;
      Pair pair{{}, 1.0, inf};
      if (amplitudes[i] == -inf || amplitudes[j] == -inf) {
        pair.log_weight = -inf;
      } else if (std::isfinite(amplitudes[i]) && std::isfinite(amplitudes[j]) && std::isnormal(p)) {
        // Keep the product amplitude in logarithmic form. Widely separated shells may give a
        // representable bound below the caller's threshold even when their product prefactor underflows.
        pair.root_exponent = std::sqrt(p);
        const double b_fraction = b.alpha / p;
        const double reduced = std::sqrt(std::min(a.alpha, b.alpha)) * std::sqrt(std::max(a.alpha, b.alpha) / p);
        double attenuation = 0.0;
        for (std::size_t d = 0; d < 3; ++d) {
          pair.center[d] = std::lerp(a.C[d], b.C[d], b_fraction);
          const double gap = scaled_gap(a.C[d], b.C[d], reduced);
          attenuation += gap * gap;
        }
        pair.log_weight = amplitudes[i] + amplitudes[j] - attenuation;
        if (pair.log_weight == -inf) pair.log_weight = -std::numeric_limits<double>::max();
      }
      pairs_.push_back(pair);
    }
}

void AOShellPairBounds::evaluate(std::span<const double> points, std::span<double> bounds) const {
  if (points.size() % 3 != 0 || bounds.size() != size())
    throw std::invalid_argument("bite::AOShellPairBounds: expected xyz triples and one output per shell pair");
  if (points.empty()) {
    std::fill(bounds.begin(), bounds.end(), 0.0);
    return;
  }

  std::array<double, 3> lo{inf, inf, inf}, hi{-inf, -inf, -inf};
  for (std::size_t g = 0; g < points.size(); g += 3)
    for (std::size_t d = 0; d < 3; ++d) {
      const double x = points[g + d];
      if (!std::isfinite(x)) throw std::invalid_argument("bite::AOShellPairBounds: nonfinite grid point");
      lo[d] = std::min(lo[d], x);
      hi[d] = std::max(hi[d], x);
    }

  for (std::size_t q = 0; q < size(); ++q) {
    const Pair& pair = pairs_[q];
    if (!std::isfinite(pair.log_weight)) {
      bounds[q] = pair.log_weight == -inf ? 0.0 : inf;
      continue;
    }
    // The Gaussian is largest at the closest point of the box to its product centre.
    double dist2 = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
      const double gap = scaled_gap(pair.center[d], std::clamp(pair.center[d], lo[d], hi[d]), pair.root_exponent);
      dist2 += gap * gap;
    }
    bounds[q] = std::nextafter(std::exp(pair.log_weight - dist2), inf);
  }
}

}  // namespace bite
