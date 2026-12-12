// scf cases for point_potential / contract_point_potential (included by bench/suite_scf.hpp), 1 and 8 threads.
// Deterministic grid (golden-ratio sequence around the atoms) and deterministic F. No second side since the old
// paths were deleted on 2026-11-30: the cases stay so that a build-against-build run still times these drivers.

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
             {});
  }
  {
    const auto mol = testing::benzene();
    const Basis b = load_basis(mol, "def2-svp");
    const std::size_t n = b.nbf(), np = 100;
    const std::vector<double> P = make_pts(mol, np);
    scf_case(c, "pointpot dense benzene/def2-SVP 100pt", np * n * n, static_cast<double>(np), "pt", {1, 8},
             [&](int nt, double* A) { point_potential(b, np, P.data(), A, opt_nt(nt)); },
             {});
  }
  // Many small calls (issue #29): 512 points per timed run in calls of k points, as a COSX build in small batches or
  // an electrostatic potential point by point. The PointPotentialPlan is built once, outside the timed run.
  {
    const auto mol = testing::benzene();
    const Basis b = load_basis(mol, "def2-svp");
    const PointPotentialPlan plan(b, /*with_gradient=*/true);
    const std::size_t n = b.nbf(), np = 512, natom = mol.size();
    const std::vector<double> P = make_pts(mol, np);
    std::vector<double> F(np * n), ga(3 * natom);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
    for (std::size_t k : {1, 8, 64, 512})
      scf_case(c, "pointpot small calls contract benzene/def2-SVP 512pt in " + std::to_string(k) + "pt", np * n,
               static_cast<double>(np), "pt", {1, 8}, [&](int nt, double* G) {
                 for (std::size_t g = 0; g < np; g += k)
                   contract_point_potential(plan, k, P.data() + 3 * g, F.data() + g * n, G + g * n, opt_nt(nt));
               }, {});
    // PointPotentialPlan budget_bytes: half of the pair data (the other half is rebuilt per call) against all of them
    {
      const PointPotentialPlan full(b), none(b, false, {}, 0);
      const PointPotentialPlan half(b, false, {}, (full.memory_bytes() - none.memory_bytes()) / 2);
      for (std::size_t k : {8, 64})
        for (const auto& [label, pl] : {std::pair<const char*, const PointPotentialPlan*>{"unlimited", &full},
                                        {"half budget", &half}})
          scf_case(c, std::string("pointpot plan budget contract benzene/def2-SVP 512pt in ") + std::to_string(k) + "pt, " + label,
                   np * n, static_cast<double>(np), "pt", {1, 8}, [&, pl = pl](int nt, double* G) {
                     for (std::size_t g = 0; g < np; g += k)
                       contract_point_potential(*pl, k, P.data() + 3 * g, F.data() + g * n, G + g * n, opt_nt(nt));
                   }, {});
    }
    for (std::size_t k : {8, 64})
      scf_case(c, "pointpot small calls gradient benzene/def2-SVP 512pt in " + std::to_string(k) + "pt", 3 * np,
               static_cast<double>(np), "pt", {1, 8}, [&](int nt, double* out) {
                 for (std::size_t g = 0; g < np; g += k) {
                   const std::span<const double> f(F.data() + g * n, k * n), p(P.data() + 3 * g, 3 * k);
                   contract_point_potential_gradient(plan, p, f, f, ga, std::span<double>(out + 3 * g, 3 * k), opt_nt(nt));
                 }
               }, {});
  }
}
