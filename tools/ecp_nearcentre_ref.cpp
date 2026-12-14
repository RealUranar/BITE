// Quad-precision reference for ECP integrals of functions NEAR (and on) the ECP centre; writes
// tests/unit/data/ecp_nearcentre_ref.txt (read by unit.test_ecp_nearcentre). Deterministic; independent of the library.
//
// Build and run (Linux x86-64, GCC or clang with libquadmath):
//     g++ -std=gnu++17 -fext-numeric-literals -O2 tools/ecp_nearcentre_ref.cpp -lquadmath -o ecp_nearcentre_ref
//     ./ecp_nearcentre_ref > tests/unit/data/ecp_nearcentre_ref.txt          (about 10 s)
//     ./ecp_nearcentre_ref 12 > check.txt   (12 more series terms: must agree to ~1e-30)
//
// Method (ECP centre C at the origin; __float128, 113-bit mantissa). A primitive is
//     chi_a(r u) = poly_a(r u - A) exp(-alpha (r^2 + |A|^2)) exp(r kappa_a . u),   kappa_a = 2 alpha A,
// so the angular integrand at radius r is exp(-alpha r^2) times a POWER SERIES in r (exponential series of
// r kappa.u times the polynomial). Semi-local channel l, term c r^(n-2) exp(-zeta r^2):
//     c int r^n exp(-zeta r^2) sum_m Pa_m(r) Pb_m(r) dr,   Pa_m(r) = int Y_lm(u) chi_a(r u) dOmega;
// the series coefficients of Pa_m are integrated over the sphere EXACTLY (Gauss-Legendre in cos(theta) x trapezoid
// in phi, exact beyond the series degree), and every radial integral int r^(n+p) exp(-q r^2) dr is closed form.
// Local part: the same with the product chi_a chi_b. This is the expansion about C that the library avoids (it
// cancels catastrophically for tight functions FAR from C); near C (sqrt(alpha) |A| <= 0.5 here) all terms are
// small and 113 bits leave >= 25 correct digits. The series is cut when x^K / K! < 1e-32,
// x = max |kappa| * 8 / sqrt(alpha + beta), plus la + lb terms (and the optional extra terms of argv[1]).
//
// Output: '#' comments; "case <id> <E|G> <pot> la alpha Ax Ay Az ca lb beta Bx By Bz cb" (doubles in %.17g, the
// library reads exactly these); then lines "<blk> <idx> <value>" with idx = ca * ncart(lb') + cb over the cartesian
// components (order of the library) of the block. E: blk 0 = <a|U|b>. G (shells of a gradient, as
// ecpk::cart_block_deriv): blk 0 <a+|U|b>, 1 <a-|U|b> (la > 0), 2 <a|U|b+>, 3 <a|U|b-> (lb > 0), with a+ / a- of
// degree la +- 1 and coefficients 2 alpha ca / ca (likewise b). Coefficients ca, cb normalise the x^l component.
// Potentials: 0 = def2 ECP of iodine (lmax 3, power-2 terms; tests/unit/data/def2_svp_ecp_I_Rb.gbs), 1 = a synthetic
// one with powers 0, 1, 2 in the local part (numerical local branch of the library) and channels l <= 3.
#include <quadmath.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

using Q = __float128;
using V = std::vector<Q>;

struct Term { int n; Q z, c; };
struct Pot { int lmax; std::vector<Term> local; std::vector<std::vector<Term>> semi; };

static Q q(const char* s) { return strtoflt128(s, nullptr); }

Pot pot_I() {
  Pot p;
  p.lmax = 3;
  const char* loc[][2] = {{"19.45860900", "-21.84204000"}, {"19.34926000", "-28.46819100"}, {"4.82376700", "-0.24371300"},
                          {"4.88431500", "-0.32080400"}};
  for (auto& t : loc) p.local.push_back({2, q(t[0]), q(t[1])});
  const char* tail[][2] = {{"19.45860900", "21.84204000"}, {"19.34926000", "28.46819100"}, {"4.82376700", "0.24371300"},
                           {"4.88431500", "0.32080400"}};
  const char* s0[][2] = {{"40.01583500", "49.99429300"}, {"17.42974700", "281.02531700"}, {"9.00548400", "61.57332600"}};
  const char* s1[][2] = {{"15.35546600", "67.44284100"}, {"14.97183300", "134.88113700"}, {"8.96016400", "14.67505100"},
                         {"8.25909600", "29.37566600"}};
  const char* s2[][2] = {{"15.06890800", "35.43952900"}, {"14.55532200", "53.17605700"}, {"6.71864700", "9.06719500"},
                         {"6.45639300", "13.20693700"}, {"1.19177900", "0.08933500"}, {"1.29115700", "0.05238000"}};
  p.semi.resize(3);
  for (auto& t : s0) p.semi[0].push_back({2, q(t[0]), q(t[1])});
  for (auto& t : s1) p.semi[1].push_back({2, q(t[0]), q(t[1])});
  for (auto& t : s2) p.semi[2].push_back({2, q(t[0]), q(t[1])});
  for (int l = 0; l < 3; ++l)
    for (auto& t : tail) p.semi[l].push_back({2, q(t[0]), q(t[1])});
  return p;
}
Pot pot_S() {
  Pot p;
  p.lmax = 4;
  p.local = {{1, q("3.0"), q("-5.0")}, {0, q("0.8"), q("1.5")}, {2, q("12.0"), q("-20.0")}};
  p.semi.resize(4);
  p.semi[0] = {{2, q("25.0"), q("60.0")}, {0, q("4.0"), q("3.0")}};
  p.semi[1] = {{1, q("15.0"), q("40.0")}, {2, q("6.0"), q("-7.0")}};
  p.semi[2] = {{2, q("9.0"), q("20.0")}};
  p.semi[3] = {{0, q("2.0"), q("1.2")}, {2, q("30.0"), q("15.0")}};
  return p;
}

struct Comp { int i, j, k; };
std::vector<Comp> comps(int l) {
  std::vector<Comp> c;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j) c.push_back({i, j, l - i - j});
  return c;
}

void gauss_legendre(int n, V& x, V& w) {
  x.assign(n, 0);
  w.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    Q z = cosq(M_PIq * (i + 0.75Q) / (n + 0.5Q)), pp = 1;
    for (int it = 0; it < 200; ++it) {
      Q p0 = 1, p1 = 0;
      for (int k = 1; k <= n; ++k) {
        Q p2 = p1;
        p1 = p0;
        p0 = ((2 * k - 1) * z * p1 - (k - 1) * p2) / k;
      }
      pp = n * (z * p0 - p1) / (z * z - 1);
      Q dz = p0 / pp;
      z -= dz;
      if (fabsq(dz) < 1e-32Q) break;
    }
    Q p0 = 1, p1 = 0;
    for (int k = 1; k <= n; ++k) {
      Q p2 = p1;
      p1 = p0;
      p0 = ((2 * k - 1) * z * p1 - (k - 1) * p2) / k;
    }
    pp = n * (z * p0 - p1) / (z * z - 1);
    x[i] = z;
    w[i] = 2 / ((1 - z * z) * pp * pp);
  }
}

// real orthonormal Y_lm, all l < L, index l*l + l + m
void ylm(int L, Q x, Q y, Q z, Q* out) {
  for (int l = 0; l < L; ++l)
    for (int m = 0; m <= l; ++m) {
      // P_l^m(z) without Condon-Shortley phase, times s^m folded into cos/sin(m phi) via (x + i y)^m
      Q pmm = 1;
      for (int k = 1; k <= m; ++k) pmm *= (2 * k - 1);
      Q pl = pmm, plm1 = 0;
      for (int ll = m + 1; ll <= l; ++ll) {
        Q nx = ((2 * ll - 1) * z * pl - (ll + m - 1) * plm1) / (ll - m);
        plm1 = pl;
        pl = nx;
      }
      Q re = 1, im = 0;
      for (int k = 0; k < m; ++k) {
        Q r2 = re * x - im * y;
        im = re * y + im * x;
        re = r2;
      }
      Q f = (2 * l + 1) / (4 * M_PIq);
      for (int k = l - m + 1; k <= l + m; ++k) f /= k;
      f = sqrtq(f);
      if (m == 0) out[l * l + l] = f * pl;
      else {
        out[l * l + l + m] = sqrtq(2.0Q) * f * pl * re;
        out[l * l + l - m] = sqrtq(2.0Q) * f * pl * im;
      }
    }
}

struct Pt { Q u[3], w; V Y; };
std::map<std::pair<int, int>, std::vector<Pt>> sph_cache;
const std::vector<Pt>& sphere(int deg, int L) {
  auto key = std::make_pair(deg, L);
  auto it = sph_cache.find(key);
  if (it != sph_cache.end()) return it->second;
  const int nt = deg / 2 + 2, np = deg + 2;
  V zs, ws;
  gauss_legendre(nt, zs, ws);
  std::vector<Pt> pts;
  for (int i = 0; i < nt; ++i) {
    Q s = sqrtq(1 - zs[i] * zs[i]);
    for (int j = 0; j < np; ++j) {
      Q ph = 2 * M_PIq * j / np;
      Pt p;
      p.u[0] = s * cosq(ph);
      p.u[1] = s * sinq(ph);
      p.u[2] = zs[i];
      p.w = ws[i] * 2 * M_PIq / np;
      p.Y.assign(L * L, 0);
      ylm(L, p.u[0], p.u[1], p.u[2], p.Y.data());
      pts.push_back(std::move(p));
    }
  }
  return sph_cache.emplace(key, std::move(pts)).first->second;
}

V polmul(const V& a, const V& b, int K) {
  V o(std::min<std::size_t>(a.size() + b.size() - 1, K + 1), 0);
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < b.size() && i + j <= (std::size_t)K; ++j) o[i + j] += a[i] * b[j];
  return o;
}

// per component: series coefficients in r of poly(r u - A) e^{r kappa.u}
std::vector<V> fseries(const Q* u, int l, const Q* A, const Q* kap, int K) {
  Q t = kap[0] * u[0] + kap[1] * u[1] + kap[2] * u[2];
  V e(K + 1);
  e[0] = 1;
  for (int k = 1; k <= K; ++k) e[k] = e[k - 1] * t / k;
  std::vector<V> pw[3];
  for (int d = 0; d < 3; ++d) {
    pw[d].push_back(V{1});
    V lin{-A[d], u[d]};
    for (int k = 0; k < l; ++k) pw[d].push_back(polmul(pw[d].back(), lin, K));
  }
  std::vector<V> res;
  for (auto c : comps(l)) res.push_back(polmul(polmul(polmul(pw[0][c.i], pw[1][c.j], K), pw[2][c.k], K), e, K));
  return res;
}

Q radial(const V& T, int n, Q qq) {
  Q s = 0;
  for (std::size_t p = 0; p < T.size(); ++p)
    if (T[p] != 0) {
      Q a = (n + (int)p + 1) / 2.0Q;
      s += T[p] * tgammaq(a) / (2 * powq(qq, a));
    }
  return s;
}

std::vector<Q> block(const Pot& P, int la, Q al, const Q* A, Q ca, int lb, Q be, const Q* B, Q cb, int extraK) {
  Q ka[3], kb[3], dA2 = 0, dB2 = 0;
  for (int d = 0; d < 3; ++d) {
    ka[d] = 2 * al * A[d];
    kb[d] = 2 * be * B[d];
    dA2 += A[d] * A[d];
    dB2 += B[d] * B[d];
  }
  const Q pref = expq(-al * dA2 - be * dB2) * ca * cb;
  const auto ca_ = comps(la), cb_ = comps(lb);
  const int na = ca_.size(), nb = cb_.size(), L = P.lmax;
  double x = std::max(std::sqrt((double)(ka[0] * ka[0] + ka[1] * ka[1] + ka[2] * ka[2])),
                      std::sqrt((double)(kb[0] * kb[0] + kb[1] * kb[1] + kb[2] * kb[2]))) * 8.0 / std::sqrt((double)(al + be));
  int K = 8;
  for (;; ++K) {
    double t = std::pow(x, K) / std::tgamma(K + 1.0);
    if (t < 1e-32) break;
  }
  K += la + lb + extraK;
  const auto& pts = sphere(K + L + 2, L);
  // S[l][side][c][m] series
  std::vector<std::vector<std::vector<V>>> Sa(L), Sb(L);
  for (int l = 0; l < L; ++l) {
    Sa[l].assign(na, std::vector<V>(2 * l + 1, V(K + 1, 0)));
    Sb[l].assign(nb, std::vector<V>(2 * l + 1, V(K + 1, 0)));
  }
  std::vector<std::vector<V>> loc(na, std::vector<V>(nb, V(K + 1, 0)));
  for (const Pt& p : pts) {
    auto fa = fseries(p.u, la, A, ka, K), fb = fseries(p.u, lb, B, kb, K);
    for (int l = 0; l < L; ++l)
      for (int m = 0; m < 2 * l + 1; ++m) {
        const Q wy = p.w * p.Y[l * l + m];
        for (int c = 0; c < na; ++c)
          for (std::size_t k = 0; k < fa[c].size(); ++k) Sa[l][c][m][k] += wy * fa[c][k];
        for (int c = 0; c < nb; ++c)
          for (std::size_t k = 0; k < fb[c].size(); ++k) Sb[l][c][m][k] += wy * fb[c][k];
      }
    for (int i = 0; i < na; ++i)
      for (int j = 0; j < nb; ++j) {
        V pr = polmul(fa[i], fb[j], K);
        for (std::size_t k = 0; k < pr.size(); ++k) loc[i][j][k] += p.w * pr[k];
      }
  }
  std::vector<Q> out(na * nb);
  for (int i = 0; i < na; ++i)
    for (int j = 0; j < nb; ++j) {
      Q tot = 0;
      for (auto& t : P.local) tot += t.c * radial(loc[i][j], t.n, t.z + al + be);
      for (int l = 0; l < L; ++l) {
        V T(K + 1, 0);
        for (int m = 0; m < 2 * l + 1; ++m) {
          V pr = polmul(Sa[l][i][m], Sb[l][j][m], K);
          for (std::size_t k = 0; k < pr.size(); ++k) T[k] += pr[k];
        }
        for (auto& t : P.semi[l]) tot += t.c * radial(T, t.n, t.z + al + be);
      }
      out[i * nb + j] = pref * tot;
    }
  return out;
}


double norm(int l, double a) {  // normalises the x^l component of an unnormalised cartesian primitive
  double df = 1.0;
  for (int k = 1; k < 2 * l; k += 2) df *= k;
  return std::pow(2.0 * a / 3.14159265358979323846, 0.75) * std::pow(4.0 * a, 0.5 * l) / std::sqrt(df);
}

int main(int argc, char** argv) {
  const int extraK = argc > 1 ? std::atoi(argv[1]) : 0;
  const Pot pots[2] = {pot_I(), pot_S()};
  const double n[3] = {0.48, -0.6, 0.64}, far[3] = {1.2, -0.8, 1.5}, zero[3] = {0.0, 0.0, 0.0};
  struct Kind { const char* name; char type; int pot, la; double alpha; int lb; double beta; int where; };
  // where: 0 = b at A (same centre as a), 1 = b on the ECP centre, 2 = b on another atom
  const Kind kinds[] = {{"I_a1e3_l1_S", 'G', 0, 1, 1e3, 1, 370.0, 0}, {"I_a1e5_l2_O", 'E', 0, 2, 1e5, 1, 5e4, 1},
                        {"S_a1e4_l0_F", 'G', 1, 0, 1e4, 2, 0.7, 2},   {"I_a2e3_l3_D", 'E', 0, 3, 2e3, 0, 0.15, 1},
                        {"S_a5e4_l1_P", 'G', 1, 1, 5e4, 1, 0.15, 1}};
  const double dist[] = {0.0, 1e-16, 1e-13, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3};
  std::printf("# ECP blocks of functions near (and on) the ECP centre, quad-precision series reference;\n"
              "# generated by tools/ecp_nearcentre_ref.cpp (do not edit). Format: see that file.\n");
  for (double d : dist)
    for (const Kind& k : kinds) {
      double A[3], B[3];
      for (int i = 0; i < 3; ++i) {
        A[i] = d * n[i];
        B[i] = k.where == 0 ? A[i] : k.where == 1 ? zero[i] : far[i];
      }
      const double ca = norm(k.la, k.alpha), cb = norm(k.lb, k.beta);
      char id[64];
      std::snprintf(id, sizeof id, "%s_d%.0e", k.name, d);
      std::printf("case %s %c %d %d %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g %.17g %.17g\n", id, k.type, k.pot,
                  k.la, k.alpha, A[0], A[1], A[2], ca, k.lb, k.beta, B[0], B[1], B[2], cb);
      const Q al = k.alpha, be = k.beta, qA[3] = {A[0], A[1], A[2]}, qB[3] = {B[0], B[1], B[2]};
      struct Job { int blk, l1; Q c1; int l2; Q c2; };
      std::vector<Job> jobs;
      if (k.type == 'E') jobs.push_back({0, k.la, ca, k.lb, cb});
      else {
        // coefficients of the shifted shells in double first (as the library forms them), then exact in quad
        const double cap = 2.0 * k.alpha * ca, cbp = 2.0 * k.beta * cb;
        jobs.push_back({0, k.la + 1, cap, k.lb, cb});
        if (k.la > 0) jobs.push_back({1, k.la - 1, ca, k.lb, cb});
        jobs.push_back({2, k.la, ca, k.lb + 1, cbp});
        if (k.lb > 0) jobs.push_back({3, k.la, ca, k.lb - 1, cb});
      }
      for (const Job& j : jobs) {
        const std::vector<Q> blk = block(pots[k.pot], j.l1, al, qA, j.c1, j.l2, be, qB, j.c2, extraK);
        for (std::size_t i = 0; i < blk.size(); ++i) {
          char buf[64];
          quadmath_snprintf(buf, sizeof buf, "%.21Qe", blk[i]);
          std::printf("%d %zu %s\n", j.blk, i, buf);
        }
      }
      std::fflush(stdout);
    }
  return 0;
}
