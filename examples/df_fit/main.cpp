// gtoint C++ example: density fitting of a water core-Hamiltonian density.
//   water / def2-SVP (orbital basis), def2-universal-jkfit (auxiliary basis), spherical functions.
//   usage: df_fit [path/to/data/basis]
//
// 1. density: closed-shell core-Hamiltonian guess, D = 2 sum_i^occ C_i C_i^T (5 occupied orbitals),
//    obtained with the small Jacobi eigen-solver below (no SCF needed).
// 2. fit D in the Coulomb metric with DensityFitter, without and with exact charge conservation.
// 3. RI-J matrix from the fit, compared with the exact J of build_jk (four-centre integrals).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include <gtoint/gtoint.hpp>

using Mat = std::vector<double>;  // row-major n x n

// Cyclic Jacobi: A (symmetric) = V diag(w) V^T; eigenvalues ascending, V[:, k] = k-th eigenvector.
static void jacobi_eigh(Mat A, std::size_t n, std::vector<double>& w, Mat& V) {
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
        for (std::size_t k = 0; k < n; ++k) {  // A <- A J (columns p, q)
          const double akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {  // A <- J^T A (rows p, q)
          const double apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (std::size_t k = 0; k < n; ++k) {  // V <- V J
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

static double dot(const Mat& A, const Mat& B) {  // sum_mn A_mn B_mn
  double s = 0.0;
  for (std::size_t i = 0; i < A.size(); ++i) s += A[i] * B[i];
  return s;
}

int main(int argc, char** argv) {
  try {
    const std::string dir = argc > 1 ? argv[1] : "data/basis";
    const auto orb_set = gtoint::load_gaussian94(dir + "/def2-svp.gbs");
    const auto aux_set = gtoint::load_gaussian94(dir + "/def2-universal-jkfit.gbs");

    const double f = gtoint::bohr_per_angstrom;  // water, geometry in bohr
    const std::vector<gtoint::Atom> water = {{8, {0.0, 0.0, 0.1173 * f}},
                                             {1, {0.0, 0.7572 * f, -0.4692 * f}},
                                             {1, {0.0, -0.7572 * f, -0.4692 * f}}};
    const auto orb = gtoint::make_basis(water, orb_set, gtoint::Angular::Spherical);
    const auto aux = gtoint::make_basis(water, aux_set, gtoint::Angular::Spherical);
    const std::size_t n = orb.nbf(), naux = aux.nbf();

    // ---- core-Hamiltonian guess ---------------------------------------------------------------------
    std::vector<gtoint::PointCharge> nuclei;
    for (const auto& a : water) nuclei.push_back({double(a.Z), a.position});
    const Mat S = gtoint::overlap(orb), T = gtoint::kinetic(orb), V = gtoint::nuclear(orb, nuclei);
    Mat H(n * n);
    for (std::size_t i = 0; i < n * n; ++i) H[i] = T[i] + V[i];

    std::vector<double> s_eval, e_orb;
    Mat s_vec, c_prime;
    jacobi_eigh(S, n, s_eval, s_vec);
    Mat X(n * n, 0.0);  // S^{-1/2}
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t k = 0; k < n; ++k) X[i * n + j] += s_vec[i * n + k] * s_vec[j * n + k] / std::sqrt(s_eval[k]);
    jacobi_eigh(matmul(X, matmul(H, X, n), n), n, e_orb, c_prime);
    const Mat C = matmul(X, c_prime, n);  // C[mu][i], orthonormal in the S metric
    const std::size_t nocc = 5;
    Mat D(n * n, 0.0);  // D[mu][nu] = 2 sum_i C[mu][i] C[nu][i]
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu < n; ++nu)
        for (std::size_t i = 0; i < nocc; ++i) D[mu * n + nu] += 2.0 * C[mu * n + i] * C[nu * n + i];
    const double nelec = dot(D, S);  // Tr(D S)

    // ---- exact J from four-centre integrals (the reference for the fit) -----------------------------------
    const gtoint::JKResult jk = gtoint::build_jk(orb, D, /*want_j=*/true, /*want_k=*/false);
    const double rho_rho = dot(D, jk.J);  // (rho|rho) = Tr(D J[D])

    std::printf("nbf = %zu\nnaux = %zu\n", n, naux);
    std::printf("electrons Tr(DS) = %.10f\n", nelec);
    std::printf("orbital energy 1 = %.8f\n", e_orb[0]);
    std::printf("(rho|rho) = %.10f\n", rho_rho);

    // ---- Coulomb-metric fit, plain and with exact charge conservation -------------------------------------
    Mat J_ri;
    for (const bool conserve : {false, true}) {
      gtoint::FitOptions opt;  // metric Coulomb, omega 0, rigorous screening 1e-14
      opt.conserve_charge = conserve;
      const gtoint::DensityFitter fitter(aux, opt);
      std::vector<gtoint::FitResult> res;
      const std::vector<double> c = fitter.fit(orb, D, &res);  // c[P], naux values for one density
      const gtoint::FitResult& r = res[0];
      const double err2 = r.error_norm(rho_rho);  // ||rho - rho_fit||^2 in the Coulomb metric
      const char* tag = conserve ? "constrained" : "plain";
      std::printf("[%s] coefficients = %zu\n", tag, c.size());
      std::printf("[%s] electrons in fit = %.10f\n", tag, r.charge_fit);
      std::printf("[%s] fit error (rho-rho_fit|rho-rho_fit) = %.6e\n", tag, err2);
      std::printf("[%s] relative fit error = %.6e\n", tag, err2 / rho_rho);
      std::printf("[%s] solver: %s, condition %.3e\n", tag,
                  fitter.info().method == gtoint::FitInfo::Method::Cholesky ? "Cholesky" : "eigen",
                  fitter.info().condition);
      if (conserve) {  // RI-J with this (constrained) fit: J = sum_P c_P (mu nu|P)
        J_ri.assign(n * n, 0.0);
        fitter.coulomb_matrix(orb, 1, D.data(), J_ri.data());
      }
    }

    // ---- RI-J versus direct J -------------------------------------------------------------------------------
    const Mat J_ri2 = gtoint::coulomb_matrix_ri(orb, aux, D);  // one-shot: plain Coulomb fit
    double trJ_ri = 0.0, trJ = 0.0, maxdiff = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      trJ_ri += J_ri2[i * n + i];
      trJ += jk.J[i * n + i];
    }
    for (std::size_t i = 0; i < n * n; ++i) maxdiff = std::max(maxdiff, std::abs(J_ri2[i] - jk.J[i]));
    std::printf("trace(J direct) = %.10f\n", trJ);
    std::printf("trace(J RI) = %.10f\n", trJ_ri);
    std::printf("Tr(D J) direct = %.10f\n", rho_rho);
    std::printf("Tr(D J) RI = %.10f\n", dot(D, J_ri2));
    std::printf("max |J RI - J direct| = %.6e\n", maxdiff);
    std::printf("Tr(D J) RI constrained = %.10f\n", dot(D, J_ri));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
