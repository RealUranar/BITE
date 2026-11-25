// Smoke test of the libcint reference build: closed forms for s functions, PYPZPX ordering,
// and the range-separated Coulomb switch (WITH_RANGE_COULOMB).
#include <doctest.h>

#include <array>
#include <cmath>
#include <vector>

#include "libcint_api.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Mol {
  std::vector<int> atm, bas;
  std::vector<double> env;
  int natm = 0, nbas = 0;
  Mol() : env(PTR_ENV_START, 0.0) {}
  int add_atom(double x, double y, double z) {
    atm.resize((natm + 1) * ATM_SLOTS, 0);
    atm[natm * ATM_SLOTS + CHARGE_OF] = 1;
    atm[natm * ATM_SLOTS + PTR_COORD] = (int)env.size();
    env.push_back(x); env.push_back(y); env.push_back(z);
    return natm++;
  }
  // single-primitive shell, normalised radial part (as libcint examples do)
  int add_shell(int atom, int l, double a) {
    bas.resize((nbas + 1) * BAS_SLOTS, 0);
    int* b = &bas[nbas * BAS_SLOTS];
    b[ATOM_OF] = atom; b[ANG_OF] = l; b[NPRIM_OF] = 1; b[NCTR_OF] = 1;
    b[PTR_EXP] = (int)env.size(); env.push_back(a);
    b[PTR_COEFF] = (int)env.size(); env.push_back(CINTgto_norm(l, a));
    return nbas++;
  }
  double call(CINTIntegralFunction f, std::vector<int> shls, std::vector<double>* out_all = nullptr,
              size_t nout = 1) {
    std::vector<double> out(nout, 0.0);
    f(out.data(), nullptr, shls.data(), atm.data(), natm, bas.data(), nbas, env.data(), nullptr, nullptr);
    if (out_all) *out_all = out;
    return out[0];
  }
};

double dist(const std::array<double, 3>& a, const std::array<double, 3>& b) {
  return std::sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2]));
}
double nrm(double a) { return std::pow(2.0 * a / kPi, 0.75); }  // normalised s primitive
// 1/r with optional erf attenuation: erf(sqrt(k) R)/R, R->0 limit 2 sqrt(k/pi)
double erf_over_r(double k, double R) {
  return R < 1e-12 ? 2.0 * std::sqrt(k / kPi) : std::erf(std::sqrt(k) * R) / R;
}
}  // namespace

TEST_CASE("libcint: normalised s primitive self-overlap is 1") {
  Mol m;
  int A = m.add_atom(0.1, -0.2, 0.3);
  int s = m.add_shell(A, 0, 1.3);
  CHECK(m.call(int1e_ovlp_sph, {s, s}) == doctest::Approx(1.0).epsilon(1e-12));
}

TEST_CASE("libcint: s-s overlap closed form") {
  const std::array<double, 3> pa{0, 0, 0}, pb{0.4, -0.7, 1.1};
  const double a = 0.9, b = 1.7;
  Mol m;
  int A = m.add_atom(pa[0], pa[1], pa[2]), B = m.add_atom(pb[0], pb[1], pb[2]);
  int s1 = m.add_shell(A, 0, a), s2 = m.add_shell(B, 0, b);
  const double R = dist(pa, pb), p = a + b;
  const double ref = std::pow(4 * a * b / (p * p), 0.75) * std::exp(-a * b / p * R * R);
  CHECK(m.call(int1e_ovlp_sph, {s1, s2}) == doctest::Approx(ref).epsilon(1e-12));
}

TEST_CASE("libcint: int2c2e_sph of two s primitives (Boys F0 / erf)") {
  const std::array<double, 3> pa{0, 0, 0}, pb{0.4, -0.7, 1.1};
  const double a = 0.9, b = 1.7;
  Mol m;
  int A = m.add_atom(pa[0], pa[1], pa[2]), B = m.add_atom(pb[0], pb[1], pb[2]);
  int s1 = m.add_shell(A, 0, a), s2 = m.add_shell(B, 0, b);
  const double R = dist(pa, pb);
  const double ref = nrm(a) * nrm(b) * std::pow(kPi / a, 1.5) * std::pow(kPi / b, 1.5) *
                     erf_over_r(a * b / (a + b), R);
  CHECK(m.call(int2c2e_sph, {s1, s2}) == doctest::Approx(ref).epsilon(1e-10));
}

TEST_CASE("libcint: PYPZPX active - p components ordered (y,z,x)") {
  Mol m;
  int A = m.add_atom(0, 0, 0);
  int s = m.add_shell(A, 0, 0.8), p = m.add_shell(A, 1, 1.4);
  // <s| r_c |p_k>, out[c*3 + k] (ncomp-major, then p component, ni = 1)
  std::vector<double> out;
  m.call(int1e_r_sph, {s, p}, &out, 9);
  // PYPZPX: p order is (y,z,x) -> k=0 pairs with c=y(1), k=1 with c=z(2), k=2 with c=x(0)
  const double v = out[1 * 3 + 0];
  CHECK(v > 1e-3);
  CHECK(out[2 * 3 + 1] == doctest::Approx(v).epsilon(1e-12));
  CHECK(out[0 * 3 + 2] == doctest::Approx(v).epsilon(1e-12));
  for (int c = 0; c < 3; ++c)
    for (int k = 0; k < 3; ++k) {
      const bool diag = (c == 1 && k == 0) || (c == 2 && k == 1) || (c == 0 && k == 2);
      if (!diag) CHECK(std::abs(out[c * 3 + k]) < 1e-13);
    }
}

TEST_CASE("libcint: (ss|ss) closed form, plain and erf-attenuated (range-separated)") {
  const std::array<double, 3> P[4] = {{0, 0, 0}, {0.5, 0.2, -0.3}, {1.2, -0.8, 0.9}, {-0.4, 1.0, 1.6}};
  const double ex[4] = {0.9, 1.3, 0.7, 1.9};
  Mol m;
  int sh[4];
  for (int i = 0; i < 4; ++i) sh[i] = m.add_shell(m.add_atom(P[i][0], P[i][1], P[i][2]), 0, ex[i]);

  const double p = ex[0] + ex[1], q = ex[2] + ex[3];
  std::array<double, 3> Pc, Qc;
  for (int k = 0; k < 3; ++k) {
    Pc[k] = (ex[0] * P[0][k] + ex[1] * P[1][k]) / p;
    Qc[k] = (ex[2] * P[2][k] + ex[3] * P[3][k]) / q;
  }
  const double Kab = std::exp(-ex[0] * ex[1] / p * std::pow(dist(P[0], P[1]), 2));
  const double Kcd = std::exp(-ex[2] * ex[3] / q * std::pow(dist(P[2], P[3]), 2));
  const double pref = nrm(ex[0]) * nrm(ex[1]) * nrm(ex[2]) * nrm(ex[3]) * Kab * Kcd *
                      std::pow(kPi / p, 1.5) * std::pow(kPi / q, 1.5);
  const double R = dist(Pc, Qc), alpha = p * q / (p + q);

  CHECK(m.call(int2e_sph, {sh[0], sh[1], sh[2], sh[3]}) ==
        doctest::Approx(pref * erf_over_r(alpha, R)).epsilon(1e-10));

  const double omega = 0.5;
  m.env[PTR_RANGE_OMEGA] = omega;
  const double alpha_w = alpha * omega * omega / (alpha + omega * omega);
  const double plain = pref * erf_over_r(alpha, R);
  const double attenuated = pref * erf_over_r(alpha_w, R);
  const double got = m.call(int2e_sph, {sh[0], sh[1], sh[2], sh[3]});
  CHECK(std::abs(attenuated - plain) > 1e-4 * std::abs(plain));  // the switch must matter
  CHECK(got == doctest::Approx(attenuated).epsilon(1e-10));
}
