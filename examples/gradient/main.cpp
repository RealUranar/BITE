// gtoint C++ example: nuclear-attraction and overlap gradients for water, checked by finite differences.
//   water / def2-SVP, spherical functions.   usage: gradient [path/to/data/basis]
//
// Density D and energy-weighted density W come from a core-Hamiltonian guess (small Jacobi solver below).
// Energy expression with D, W frozen (they do not depend on the geometry in this test):
//     E(R) = Tr(D V(R)) - Tr(W S(R)),   V = nuclear attraction of the three nuclei, basis functions on atoms.
// Analytic gradient:  dE/dR_a = nuclear_gradient(D)_a - overlap_gradient(W)_a   (both are [natom][3]).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include <gtoint/gtoint.hpp>

using Mat = std::vector<double>;  // row-major n x n

static void jacobi_eigh(Mat A, std::size_t n, std::vector<double>& w, Mat& V) {  // A = V diag(w) V^T, ascending
  V.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
    if (off < 1e-26) break;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = p + 1; q < n; ++q) {
        const double apq = A[p * n + q];
        if (std::abs(apq) < 1e-300) continue;
        const double theta = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (std::size_t k = 0; k < n; ++k) {
          const double akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return A[a * n + a] < A[b * n + b]; });
  std::vector<double> w2(n);
  Mat V2(n * n);
  for (std::size_t k = 0; k < n; ++k) {
    w2[k] = A[order[k] * n + order[k]];
    for (std::size_t i = 0; i < n; ++i) V2[i * n + k] = V[i * n + order[k]];
  }
  w = w2;
  V = V2;
}

static Mat matmul(const Mat& A, const Mat& B, std::size_t n) {
  Mat C(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t j = 0; j < n; ++j) C[i * n + j] += A[i * n + k] * B[k * n + j];
  return C;
}

static double dot(const Mat& A, const Mat& B) {
  double s = 0.0;
  for (std::size_t i = 0; i < A.size(); ++i) s += A[i] * B[i];
  return s;
}

using Atoms = std::vector<gtoint::Atom>;

static std::vector<gtoint::PointCharge> nuclei_of(const Atoms& atoms) {
  std::vector<gtoint::PointCharge> q;
  for (const auto& a : atoms) q.push_back({double(a.Z), a.position});
  return q;
}

// E(R) = Tr(D V(R)) - Tr(W S(R)) with the basis functions following the atoms.
static double energy(const Atoms& atoms, const gtoint::BasisSet& set, const Mat& D, const Mat& W) {
  const auto basis = gtoint::make_basis(atoms, set, gtoint::Angular::Spherical);
  const auto q = nuclei_of(atoms);
  return dot(D, gtoint::nuclear(basis, q)) - dot(W, gtoint::overlap(basis));
}

int main(int argc, char** argv) {
  try {
    const std::string dir = argc > 1 ? argv[1] : "data/basis";
    const auto set = gtoint::load_gaussian94(dir + "/def2-svp.gbs");
    const double f = gtoint::bohr_per_angstrom;
    Atoms water = {{8, {0.0, 0.0, 0.1173 * f}}, {1, {0.0, 0.7572 * f, -0.4692 * f}}, {1, {0.0, -0.7572 * f, -0.4692 * f}}};
    const auto basis = gtoint::make_basis(water, set, gtoint::Angular::Spherical);
    const std::size_t n = basis.nbf();
    const int natom = int(water.size());

    // ---- density D and energy-weighted density W (core-Hamiltonian guess) ----------------------------------
    const Mat S = gtoint::overlap(basis), T = gtoint::kinetic(basis), V = gtoint::nuclear(basis, nuclei_of(water));
    Mat H(n * n);
    for (std::size_t i = 0; i < n * n; ++i) H[i] = T[i] + V[i];
    std::vector<double> s_eval, e;
    Mat s_vec, cp;
    jacobi_eigh(S, n, s_eval, s_vec);
    Mat X(n * n, 0.0);  // S^{-1/2}
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t k = 0; k < n; ++k) X[i * n + j] += s_vec[i * n + k] * s_vec[j * n + k] / std::sqrt(s_eval[k]);
    jacobi_eigh(matmul(X, matmul(H, X, n), n), n, e, cp);
    const Mat C = matmul(X, cp, n);
    Mat D(n * n, 0.0), W(n * n, 0.0);  // D = 2 sum_i C_i C_i^T,  W = 2 sum_i e_i C_i C_i^T
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu < n; ++nu)
        for (std::size_t i = 0; i < 5; ++i) {
          D[mu * n + nu] += 2.0 * C[mu * n + i] * C[nu * n + i];
          W[mu * n + nu] += 2.0 * e[i] * C[mu * n + i] * C[nu * n + i];
        }

    // ---- analytic gradient: [natom][3] -------------------------------------------------------------------------
    // Shell::atom is set by make_basis; charge k belongs to atom k (empty charge_atom).
    const auto q = nuclei_of(water);
    const std::vector<double> gV = gtoint::nuclear_gradient(basis, q, D);  // Tr(D dV/dR_a)
    const std::vector<double> gS = gtoint::overlap_gradient(basis, W);     // Tr(W dS/dR_a)
    std::vector<double> g(3 * std::size_t(natom));
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = gV[i] - gS[i];

    // ---- central finite difference of E(R) ---------------------------------------------------------------------
    const double h = 1e-4;  // bohr
    double max_diff = 0.0, sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
    std::printf("nbf = %zu\nnatom = %d\n", n, natom);
    std::printf("E = %.10f\n", dot(D, V) - dot(W, S));
    std::printf("atom axis       analytic       finite-diff\n");
    for (int a = 0; a < natom; ++a)
      for (int x = 0; x < 3; ++x) {
        Atoms p = water, m = water;
        p[std::size_t(a)].position[std::size_t(x)] += h;
        m[std::size_t(a)].position[std::size_t(x)] -= h;
        const double fd = (energy(p, set, D, W) - energy(m, set, D, W)) / (2.0 * h);
        const double an = g[3 * std::size_t(a) + std::size_t(x)];
        max_diff = std::max(max_diff, std::abs(an - fd));
        std::printf("%4d %4c %14.8f %14.8f\n", a, "xyz"[x], an, fd);
      }
    for (int a = 0; a < natom; ++a) {
      sum_x += g[3 * std::size_t(a)];
      sum_y += g[3 * std::size_t(a) + 1];
      sum_z += g[3 * std::size_t(a) + 2];
    }
    std::printf("max |analytic - finite difference| = %.6e\n", max_diff);
    std::printf("sum over atoms (translational invariance) = %.6e %.6e %.6e\n", sum_x, sum_y, sum_z);
    std::printf("gradient norm = %.10f\n", std::sqrt(dot(g, g)));
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
