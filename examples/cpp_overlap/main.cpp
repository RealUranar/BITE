// gtoint C++ example: water / def2-SVP, trace of the overlap and kinetic-energy matrices.
//   usage: cpp_overlap [path/to/def2-svp.gbs]
#include <cstdio>
#include <exception>
#include <vector>

#include <gtoint/gtoint.hpp>

int main(int argc, char** argv) {
  try {
    const char* path = argc > 1 ? argv[1] : "data/basis/def2-svp.gbs";
    const gtoint::BasisSet set = gtoint::load_gaussian94(path);

    // water, geometry in bohr
    const double f = gtoint::bohr_per_angstrom;
    const std::vector<gtoint::Atom> water = {{8, {0.0, 0.0, 0.1173 * f}},
                                             {1, {0.0, 0.7572 * f, -0.4692 * f}},
                                             {1, {0.0, -0.7572 * f, -0.4692 * f}}};
    const gtoint::Basis basis = gtoint::make_basis(water, set, gtoint::Angular::Spherical);

    gtoint::ExecOptions opt;  // default: all OpenMP threads
    const std::vector<double> S = gtoint::overlap(basis, opt);
    const std::vector<double> T = gtoint::kinetic(basis, opt);

    const std::size_t n = basis.nbf();
    double trS = 0.0, trT = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      trS += S[i * n + i];
      trT += T[i * n + i];
    }
    std::printf("gtoint %s (%s)\n", gtoint::version_string(), gtoint::build_info());
    std::printf("nbf = %zu\n", n);
    std::printf("trace(S) = %.10f\n", trS);
    std::printf("trace(T) = %.10f\n", trT);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
