// Helpers for the density-contracted driver tests (header-only): basis loading, random and realistic
// densities, and reference contractions built from the existing dense / pair-list tensor drivers.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <span>
#include <string>
#include <vector>

#include "drivers/linalg.hpp"
#include "bite/bite.hpp"

namespace bite::testing {

using Vec = std::vector<double>;

inline Basis load_basis(const std::vector<Atom>& atoms, const std::string& name, Angular ang = Angular::Spherical) {
  const auto f = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (name + ".gbs");
  return make_basis(atoms, load_gaussian94(f), ang);
}

inline double max_abs(std::span<const double> v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::fabs(x));
  return m;
}

/// max |a - b| / max(max|b|, tiny)
inline double rel_err(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size()) return 1e300;
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i])) return 1e300;
    d = std::max(d, std::fabs(a[i] - b[i]));
  }
  return d / std::max(max_abs(b), 1e-300);
}

inline bool bit_equal(std::span<const double> a, std::span<const double> b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

/// Random symmetric matrix with entries decaying like exp(-|R_mu - R_nu| / 4) times U(-1, 1) (n x n).
inline Vec random_density(const Basis& b, std::uint64_t seed, bool symmetric = true) {
  const std::size_t n = b.nbf();
  std::vector<std::array<double, 3>> pos(n);
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) pos[v.offset + static_cast<std::size_t>(f)] = {v.center[0], v.center[1], v.center[2]};
  }
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      const double r = std::hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1], pos[i][2] - pos[j][2]);
      const double v = u(rng) * std::exp(-r / 4.0);
      D[i * n + j] = v;
      D[j * n + i] = symmetric ? v : u(rng) * std::exp(-r / 4.0);
    }
  return D;
}

/// Closed-shell density 2 C_occ C_occ^T from the core Hamiltonian T + V in the Loewdin-orthogonalised
/// basis (S^-1/2 H S^-1/2), nocc = (sum Z - charge) / 2.
inline Vec core_density(const Basis& b, const std::vector<Atom>& atoms, int charge = 0) {
  const std::size_t n = b.nbf();
  const int ni = static_cast<int>(n);
  std::vector<PointCharge> q;
  int nel = -charge;
  for (const Atom& a : atoms) {
    q.push_back({static_cast<double>(a.Z), a.position});
    nel += a.Z;
  }
  const std::size_t nocc = static_cast<std::size_t>(nel / 2);
  Vec S = overlap(b), H = kinetic(b), V = nuclear(b, q);
  for (std::size_t i = 0; i < n * n; ++i) H[i] += V[i];
  Vec U = S, w(n);
  la::eigh(ni, U.data(), w.data());
  Vec X(n * n, 0.0);  // S^-1/2 = U diag(w^-1/2) U^T
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < n; ++k) s += U[i * n + k] * U[j * n + k] / std::sqrt(w[k]);
      X[i * n + j] = s;
    }
  Vec T(n * n), Hp(n * n);
  la::gemm(false, false, ni, ni, ni, 1.0, H.data(), ni, X.data(), ni, 0.0, T.data(), ni);
  la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, T.data(), ni, 0.0, Hp.data(), ni);
  la::eigh(ni, Hp.data(), w.data());
  Vec C(n * n);
  la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, Hp.data(), ni, 0.0, C.data(), ni);
  Vec D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < nocc; ++k) s += C[i * n + k] * C[j * n + k];
      D[i * n + j] = 2.0 * s;
    }
  return D;
}

/// Reference contractions from the pair-list three-centre driver (unscreened unless opt says otherwise),
/// in chunks of shell pairs (bounded memory). Returns gamma[d][P] for D (ndens densities) and/or
/// J[d][mu][nu] for c (nvec vectors).
struct Ref3c {
  Vec gamma, J;
};
inline Ref3c reference_3c(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t ndens, const double* D,
                          std::size_t nvec, const double* c, ExecOptions opt = [] {
                            ExecOptions o;
                            o.screening = Screening::off();
                            return o;
                          }()) {
  const std::size_t n = orb.nbf(), m = aux.nbf();
  Ref3c r;
  r.gamma.assign(ndens * m, 0.0);
  r.J.assign(nvec * n * n, 0.0);
  std::vector<ShellPair> all;
  for (std::uint32_t i = 0; i < orb.nshell(); ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const std::size_t chunk = 256;
  for (std::size_t p0 = 0; p0 < all.size(); p0 += chunk) {
    const std::span<const ShellPair> lst(all.data() + p0, std::min(chunk, all.size() - p0));
    const Vec t = metric == FitMetric::Coulomb ? coulomb_3c_pairs(orb, aux, lst, opt) : overlap_3c_pairs(orb, aux, lst, opt);
    std::size_t off = 0;
    for (const ShellPair& p : lst) {
      const ShellView a = orb.shell(p.i), b = orb.shell(p.j);
      for (int x = 0; x < a.nfunc; ++x)
        for (int y = 0; y < b.nfunc; ++y) {
          const std::size_t mu = a.offset + static_cast<std::size_t>(x), nu = b.offset + static_cast<std::size_t>(y);
          const double* row = t.data() + off + (static_cast<std::size_t>(x) * static_cast<std::size_t>(b.nfunc) + static_cast<std::size_t>(y)) * m;
          for (std::size_t d = 0; d < ndens; ++d) {
            const double* Dd = D + d * n * n;
            const double w = p.i == p.j ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
            if (w != 0.0)
              for (std::size_t P = 0; P < m; ++P) r.gamma[d * m + P] += w * row[P];
          }
          for (std::size_t v = 0; v < nvec; ++v) {
            double s = 0.0;
            for (std::size_t P = 0; P < m; ++P) s += c[v * m + P] * row[P];
            r.J[v * n * n + mu * n + nu] = s;
            r.J[v * n * n + nu * n + mu] = s;
          }
        }
      off += static_cast<std::size_t>(a.nfunc) * static_cast<std::size_t>(b.nfunc) * m;
    }
  }
  return r;
}

/// J and K from the dense (mu nu|la si) tensor (small systems only).
inline void reference_jk(const Basis& orb, std::size_t ndens, const double* D, Vec& J, Vec& K, double omega = 0.0) {
  const std::size_t n = orb.nbf(), n2 = n * n;
  ExecOptions o;
  o.omega = omega;
  o.screening = Screening::off();
  const Vec eri = coulomb_4c(orb, o);
  J.assign(ndens * n2, 0.0);
  K.assign(ndens * n2, 0.0);
  for (std::size_t d = 0; d < ndens; ++d) {
    Vec Ds(n2);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) Ds[a * n + b] = 0.5 * (D[d * n2 + a * n + b] + D[d * n2 + b * n + a]);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) {
        double sj = 0.0, sk = 0.0;
        for (std::size_t c = 0; c < n; ++c)
          for (std::size_t e = 0; e < n; ++e) {
            sj += eri[((a * n + b) * n + c) * n + e] * Ds[c * n + e];
            sk += eri[((a * n + c) * n + b) * n + e] * Ds[c * n + e];
          }
        J[d * n2 + a * n + b] = sj;
        K[d * n2 + a * n + b] = sk;
      }
  }
}

inline double trace_product(const double* A, const double* B, std::size_t n2) {
  double s = 0.0;
  for (std::size_t i = 0; i < n2; ++i) s += A[i] * B[i];
  return s;
}

}  // namespace bite::testing
