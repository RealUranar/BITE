#include "bite/fourier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "drivers/linalg.hpp"
#include "drivers/parallel.hpp"
#include "integrals/pair_data.hpp"
#include "md/hermite.hpp"

namespace bite {
namespace {

using std::size_t;
using Complex = std::complex<double>;
using drv::ThreadState;
using kernel::ShellPairData;
constexpr int kMaxDegree = 2 * max_angular_momentum;

struct Powers {
  WaveVector k;
  double scale, log_scale;
  double axis[3][kMaxDegree + 1];
};

struct Primitive {
  WaveVector center;
  double inverse_width;
  double log_volume;
};

struct ShellIndices {
  size_t i, j;
};

std::vector<ShellIndices> shell_pairs(const Basis& basis) {
  std::vector<ShellIndices> pairs;
  for (size_t i = 0; i < basis.nshell(); ++i)
    for (size_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  return pairs;
}

void check_matrix(size_t n, size_t m, size_t size) {
  if ((m != 0 && n > std::numeric_limits<size_t>::max() / m) || n * m != size)
    throw std::invalid_argument("bite: wrong Fourier matrix extent");
}

int hermite_columns(const ShellPairData& pair) {
  if (pair.nprim > std::numeric_limits<int>::max() / pair.nherm)
    throw std::length_error("bite: Fourier shell pair exceeds the BLAS integer range");
  return pair.nprim * pair.nherm;
}

void validate_waves(std::span<const WaveVector> waves) {
  for (const WaveVector& wave : waves)
    for (double k : wave)
      if (!std::isfinite(k)) throw std::invalid_argument("bite: Fourier wave vectors must be finite");
}

void wave_powers(Powers& w, const WaveVector& wave, int L) {
  w.k = wave;
  w.scale = 1.0;
  for (double k : wave) w.scale = std::max(w.scale, std::abs(k));
  w.log_scale = std::log(w.scale);
  for (int d = 0; d < 3; ++d) {
    const double x = wave[static_cast<size_t>(d)] / w.scale;
    w.axis[d][0] = 1.0;
    for (int l = 1; l <= L; ++l) w.axis[d][l] = w.axis[d][l - 1] * x;
  }
}

std::vector<Primitive> primitives(const ShellPairData& pair) {
  std::vector<Primitive> result;
  result.reserve(static_cast<size_t>(pair.nprim));
  for (int p = 0; p < pair.nprim; ++p) {
    const double root = std::sqrt(pair.p[p]);
    result.push_back({{pair.Px[p], pair.Py[p], pair.Pz[p]}, 0.5 / root, 1.5 * (std::log(md::pi) - std::log(pair.p[p]))});
  }
  return result;
}

// Differentiating the primitive transform with respect to the product centre multiplies it by i*k.
// The amplitude of degree d carries |scale|^d, so the normalized powers cannot overflow.
template <class Add>
void moments(const Powers& wave, const Primitive& p, int L, Add&& add) {
  const double x = wave.k[0] * p.inverse_width;
  const double y = wave.k[1] * p.inverse_width;
  const double z = wave.k[2] * p.inverse_width;
  const double log_base = p.log_volume - (x * x + y * y + z * z);
  const double top = std::exp(log_base + static_cast<double>(L) * wave.log_scale);
  if (top == 0.0) return;
  if (!std::isfinite(top)) throw std::overflow_error("bite: Fourier Gaussian moment is out of range");

  const double phase = wave.k[0] * p.center[0] + wave.k[1] * p.center[1] + wave.k[2] * p.center[2];
  if (!std::isfinite(phase)) throw std::overflow_error("bite: Fourier phase is out of range");
  const double c = std::cos(phase), s = std::sin(phase);
  const double cr[] = {c, -s, -c, s}, ci[] = {s, c, -s, -c};
  double re[kMaxDegree + 1], im[kMaxDegree + 1];
  // Recur down from the highest degree; if a term enters subnormal range, evaluate that term directly.
  double amplitude = top;
  for (int l = L; l >= 0; --l) {
    if (!std::isnormal(amplitude)) amplitude = std::exp(log_base + static_cast<double>(l) * wave.log_scale);
    re[l] = amplitude * cr[l % 4];
    im[l] = amplitude * ci[l % 4];
    amplitude /= wave.scale;
  }
  int h = 0;
  for (int t = 0; t <= L; ++t)
    for (int u = 0; u <= L - t; ++u) {
      const double xy = wave.axis[0][t] * wave.axis[1][u];
      for (int v = 0; v <= L - t - u; ++v, ++h) {
        const double xyz = xy * wave.axis[2][v];
        add(h, xyz * re[t + u + v], xyz * im[t + u + v]);
      }
    }
}

struct HermiteDensity {
  int L = 0;
  int nherm = 0;
  std::vector<Primitive> ps;
  std::vector<double> density;
};

}  // namespace

void fourier_overlap(const Basis& basis, size_t i, size_t j, std::span<const WaveVector> waves,
                     std::span<Complex> out, int nthreads) {
  if (i >= basis.nshell() || j >= basis.nshell())
    throw std::invalid_argument("bite::fourier_overlap: shell index out of range");
  const ShellView a = basis.shell(std::max(i, j)), b = basis.shell(std::min(i, j));
  const size_t na = static_cast<size_t>(a.nfunc), nb = static_cast<size_t>(b.nfunc);
  check_matrix(waves.size(), na * nb, out.size());
  if (out.empty()) return;
  validate_waves(waves);

  kernel::Workspace workspace;
  const auto pair = kernel::make_shell_pair_data(a, b, basis.angular(), workspace, 0.0);
  const auto ps = primitives(pair);
  const int nk = hermite_columns(pair);
  if (nk == 0) {
    std::fill(out.begin(), out.end(), Complex{});
    return;
  }
  constexpr size_t block_size = 32;
  drv::parallel_tasks(1 + (waves.size() - 1) / block_size, nthreads, [&](size_t task, ThreadState& st) {
    const size_t first = task * block_size, count = std::min(block_size, waves.size() - first);
    st.tmp.assign(2 * count * static_cast<size_t>(nk), 0.0);
    st.blk.resize(2 * count * pair.row_dim());
    for (size_t g = 0; g < count; ++g) {
      Powers powers;
      wave_powers(powers, waves[first + g], pair.L);
      for (size_t p = 0; p < ps.size(); ++p)
        moments(powers, ps[p], pair.L, [&](int h, double re, double im) {
          const size_t col = p * static_cast<size_t>(pair.nherm) + static_cast<size_t>(h);
          st.tmp[(2 * g) * static_cast<size_t>(nk) + col] = re;
          st.tmp[(2 * g + 1) * static_cast<size_t>(nk) + col] = im;
        });
    }
    la::gemm(false, false, static_cast<int>(2 * count), pair.nrows, nk, 1.0,
             st.tmp.data(), nk, pair.E, pair.nrows_pad, 0.0, st.blk.data(), pair.nrows, 1);
    for (size_t g = 0; g < count; ++g)
      for (size_t u = 0; u < na; ++u)
        for (size_t v = 0; v < nb; ++v) {
          const size_t row = i == j && u < v ? v * na + u : u * nb + v;
          const size_t dst = i < j ? v * na + u : u * nb + v;
          out[(first + g) * pair.row_dim() + dst] =
              {st.blk[(2 * g) * pair.row_dim() + row], st.blk[(2 * g + 1) * pair.row_dim() + row]};
        }
  });
}

void contract_fourier_overlap(const Basis& basis, std::span<const WaveVector> waves, std::span<const double> D,
                              std::span<Complex> out, int nthreads) {
  const size_t n = basis.nbf();
  check_matrix(n, n, D.size());
  check_matrix(waves.size(), 1, out.size());
  if (out.empty()) return;
  validate_waves(waves);
  const auto pairs = shell_pairs(basis);
  std::vector<HermiteDensity> projected(pairs.size());
  drv::parallel_for(pairs.size(), nthreads, [&](size_t q, ThreadState& st) {
    const auto [i, j] = pairs[q];
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t na = static_cast<size_t>(a.nfunc), nb = static_cast<size_t>(b.nfunc);
    st.buf.assign(na * nb, 0.0);
    for (size_t u = 0; u < na; ++u)
      for (size_t v = 0; v < (i == j ? u + 1 : nb); ++v) {
        const size_t mu = a.offset + u, nu = b.offset + v;
        st.buf[u * nb + v] = D[mu * n + nu] + (mu == nu ? 0.0 : D[nu * n + mu]);
      }
    if (std::all_of(st.buf.begin(), st.buf.end(), [](double x) { return x == 0.0; })) return;

    kernel::Workspace::Scope scope(st.ws);
    const auto pair = kernel::make_shell_pair_data(a, b, basis.angular(), st.ws, 0.0);
    const int nk = hermite_columns(pair);
    if (nk == 0) return;
    HermiteDensity& d = projected[q];
    d.L = pair.L;
    d.nherm = pair.nherm;
    d.ps = primitives(pair);
    d.density.resize(static_cast<size_t>(nk));
    la::gemv(false, nk, pair.nrows, 1.0, pair.E, pair.nrows_pad, st.buf.data(), 0.0, d.density.data(), 1);
  });

  const int L = 2 * basis.max_l();
  drv::parallel_for(waves.size(), nthreads, [&](size_t g, ThreadState&) {
    Powers powers;
    wave_powers(powers, waves[g], L);
    double real = 0.0, imag = 0.0;
    for (const HermiteDensity& d : projected)
      for (size_t p = 0; p < d.ps.size(); ++p) {
        const double* coeff = d.density.data() + p * static_cast<size_t>(d.nherm);
        moments(powers, d.ps[p], d.L, [&](int h, double re, double im) {
          real += coeff[h] * re;
          imag += coeff[h] * im;
        });
      }
    out[g] = {real, imag};
  });
}

void contract_fourier_overlap_adjoint(const Basis& basis, std::span<const WaveVector> waves,
                                      std::span<const Complex> weights, std::span<double> out, int nthreads) {
  const size_t n = basis.nbf();
  check_matrix(n, n, out.size());
  check_matrix(waves.size(), 1, weights.size());
  if (out.empty()) return;
  if (waves.empty()) {
    std::fill(out.begin(), out.end(), 0.0);
    return;
  }
  validate_waves(waves);
  const int L = 2 * basis.max_l();
  std::vector<Powers> powers(waves.size());
  drv::parallel_for(waves.size(), nthreads, [&](size_t g, ThreadState&) { wave_powers(powers[g], waves[g], L); });
  const auto pairs = shell_pairs(basis);
  drv::parallel_for(pairs.size(), nthreads, [&](size_t q, ThreadState& st) {
    const auto [i, j] = pairs[q];
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t na = static_cast<size_t>(a.nfunc), nb = static_cast<size_t>(b.nfunc);
    kernel::Workspace::Scope scope(st.ws);
    const auto pair = kernel::make_shell_pair_data(a, b, basis.angular(), st.ws, 0.0);
    const int nk = hermite_columns(pair);
    const auto ps = primitives(pair);
    st.tmp.assign(static_cast<size_t>(nk), 0.0);
    st.blk.assign(na * nb, 0.0);
    for (size_t p = 0; p < ps.size(); ++p) {
      double* vals = st.tmp.data() + p * static_cast<size_t>(pair.nherm);
      for (size_t g = 0; g < waves.size(); ++g)
        moments(powers[g], ps[p], pair.L, [&](int h, double re, double im) {
          vals[h] += re * weights[g].real() + im * weights[g].imag();
        });
    }
    if (nk != 0)
      la::gemv(true, nk, pair.nrows, 1.0, pair.E, pair.nrows_pad, st.tmp.data(), 0.0, st.blk.data(), 1);
    for (size_t u = 0; u < na; ++u)
      for (size_t v = 0; v < (i == j ? u + 1 : nb); ++v) {
        const size_t mu = a.offset + u, nu = b.offset + v;
        out[mu * n + nu] = out[nu * n + mu] = st.blk[u * nb + v];
      }
  });
}

}  // namespace bite
