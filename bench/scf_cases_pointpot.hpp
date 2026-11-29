// scf cases for point_potential / contract_point_potential (included by bench/suite_scf.hpp): the current path against
// the previous ones (drv::*_v0 and *_v1, the R step before R8, src/drivers/point_potential.cpp) on the same basis and points, same binary,
// interleaved, 1 and 8 threads. Deterministic grid (golden-ratio sequence around the atoms) and deterministic F.

}  // leave main.cpp's anonymous namespace: the v0 functions have external linkage
namespace bite::drv {
void point_potential_v0(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt);
void contract_point_potential_v0(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                                 const ExecOptions& opt);
void point_potential_v1(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt);
void contract_point_potential_v1(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                                 const ExecOptions& opt);
}  // namespace bite::drv
namespace {

void scf_cases_pointpot(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  // point i: atom i % natom, direction from the golden-ratio sequence on the sphere, radius 0.3 .. 3.3 bohr
  auto make_pts = [](const std::vector<Atom>& mol, std::size_t np) {
    std::vector<double> p(3 * np);
    const double phi = 0.6180339887498949;
    for (std::size_t i = 0; i < np; ++i) {
      const double u = std::fmod(static_cast<double>(i) * phi, 1.0), v = std::fmod(static_cast<double>(i) * 0.7548776662466927, 1.0);
      const double r = 0.3 + 3.0 * std::fmod(static_cast<double>(i) * 0.5698402909980532, 1.0);
      const double ct = 2.0 * u - 1.0, st = std::sqrt(1.0 - ct * ct), ph = 6.283185307179586 * v;
      const Atom& a = mol[i % mol.size()];
      p[3 * i] = a.position[0] + r * st * std::cos(ph);
      p[3 * i + 1] = a.position[1] + r * st * std::sin(ph);
      p[3 * i + 2] = a.position[2] + r * ct;
    }
    return p;
  };
  struct Mol {
    const char* name;
    std::vector<Atom> atoms;
    std::size_t np;
  };
  const std::size_t npt = c.opt.quick ? 1000 : 4000;
  for (const Mol& m : {Mol{"benzene", testing::benzene(), npt}, Mol{"decane", testing::decane(), npt}}) {
    const Basis b = load_basis(m.atoms, "def2-svp");
    const std::size_t n = b.nbf();
    const std::vector<double> P = make_pts(m.atoms, m.np);
    std::vector<double> F(m.np * n);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
    scf_case(c, std::string("pointpot contract ") + m.name + "/def2-SVP " + std::to_string(m.np) + "pt", m.np * n,
             static_cast<double>(m.np), "pt", {1, 8},
             [&](int nt, double* G) { contract_point_potential(b, m.np, P.data(), F.data(), G, opt_nt(nt)); },
             {{"old", [&](int nt, double* G) { bite::drv::contract_point_potential_v0(b, m.np, P.data(), F.data(), G, opt_nt(nt)); },
               1e-12},
              {"v1", [&](int nt, double* G) { bite::drv::contract_point_potential_v1(b, m.np, P.data(), F.data(), G, opt_nt(nt)); },
               1e-12}});
  }
  {
    const auto mol = testing::benzene();
    const Basis b = load_basis(mol, "def2-svp");
    const std::size_t n = b.nbf(), np = 100;
    const std::vector<double> P = make_pts(mol, np);
    scf_case(c, "pointpot dense benzene/def2-SVP 100pt", np * n * n, static_cast<double>(np), "pt", {1, 8},
             [&](int nt, double* A) { point_potential(b, np, P.data(), A, opt_nt(nt)); },
             {{"old", [&](int nt, double* A) { bite::drv::point_potential_v0(b, np, P.data(), A, opt_nt(nt)); }, 1e-12},
              {"v1", [&](int nt, double* A) { bite::drv::point_potential_v1(b, np, P.data(), A, opt_nt(nt)); }, 1e-12}});
  }
}
