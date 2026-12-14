// bite_stress - differential stress tool: shared infrastructure (random nasty shells, error metric,
// statistics, failure reporting). Not part of the library; see docs/verification.md.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include "common/portable_random.hpp"
#include <sstream>
#include <string>
#include <vector>

#include "bite/basis.hpp"

namespace stress {

using namespace bite;

// ---------------------------------------------------------------------------------------------
// options
// ---------------------------------------------------------------------------------------------
struct Options {
  std::string cls = "all";
  std::uint64_t seed = 1;
  long count = 100;
  int maxl = 4;
  long only_case = -1;  ///< >= 0: run exactly this case index
  long first_case = 0;
  bool verbose = false;
  double tol = 1e-11;   ///< relative to the block scale
  int max_print = 25;   ///< failures printed per class
  bool smoke = false;
  std::string dump;     ///< with --case: write the case for tests/stress/hp_ref.py
  double omega = std::numeric_limits<double>::quiet_NaN();  ///< --omega: overrides omega of class erfc (triage)
};

/// Blocks whose scale is below this are pure underflow noise: compared absolutely against it.
inline constexpr double kUnderflowScale = 1e-280;

// ---------------------------------------------------------------------------------------------
// random numbers
// ---------------------------------------------------------------------------------------------
inline std::uint64_t splitmix(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline std::uint64_t case_seed(std::uint64_t seed, const std::string& cls, long k) {
  std::uint64_t h = 1469598103934665603ull;
  for (char c : cls) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
  return splitmix(splitmix(seed) ^ splitmix(h) ^ splitmix(static_cast<std::uint64_t>(k) + 12345));
}

struct Rng {
  std::mt19937_64 g;
  explicit Rng(std::uint64_t s) : g(s) {}
  double u() { return bite::testing::uniform_real_distribution<double>(0.0, 1.0)(g); }
  double u(double a, double b) { return bite::testing::uniform_real_distribution<double>(a, b)(g); }
  int i(int a, int b) { return bite::testing::uniform_int_distribution<int>(a, b)(g); }  // inclusive
  bool chance(double p) { return u() < p; }
  double logu(double lo, double hi) { return std::exp(u(std::log(lo), std::log(hi))); }
  template <class T>
  const T& pick(const std::vector<T>& v) { return v[static_cast<std::size_t>(i(0, static_cast<int>(v.size()) - 1))]; }
};

using Vec3 = std::array<double, 3>;

// ---------------------------------------------------------------------------------------------
// nasty shells
// ---------------------------------------------------------------------------------------------
struct GenParams {
  int maxl = 4;
  int maxprim = 12;
  int maxcontr = 6;
  double emin = 1e-3, emax = 1e7;
  /// cap on ncart(l)^arity * ncontr^arity style block size handled by the class (elements)
  double max_block = 4e5;
  int arity = 2;
};

/// Angular momentum: uniform over [0, maxl] with extra weight on 0..2 (fast paths).
inline int random_l(Rng& r, int maxl) {
  if (maxl <= 0) return 0;
  if (r.chance(0.35)) return r.i(0, std::min(2, maxl));
  return r.i(0, maxl);
}

/// Exponent set of a shell: log-uniform in [emin, emax], with nearly equal pairs, narrow clusters,
/// and occasionally a single very tight or very diffuse primitive.
inline std::vector<double> random_exponents(Rng& r, int nprim, double emin, double emax) {
  std::vector<double> e;
  const int mode = r.i(0, 4);
  double lo = emin, hi = emax;
  if (mode == 1) {  // narrow window somewhere
    const double c = r.logu(emin, emax);
    lo = std::max(emin, c / 30);
    hi = std::min(emax, c * 30);
  } else if (mode == 2) {  // chemistry-like
    lo = std::max(emin, 0.05);
    hi = std::min(emax, 5e4);
  }
  while (static_cast<int>(e.size()) < nprim) {
    if (!e.empty() && r.chance(0.15)) {
      const double base = e[static_cast<std::size_t>(r.i(0, static_cast<int>(e.size()) - 1))];
      const double rel = r.chance(0.5) ? 1e-10 : 1e-4;
      e.push_back(std::clamp(base * (1.0 + rel * r.u(-1, 1)), emin, emax));
    } else {
      e.push_back(r.logu(lo, hi));
    }
  }
  return e;
}

/// Coefficients [ncontr][nprim]: random, with zero patterns, padding primitives and near-linearly
/// dependent contractions; every contraction keeps at least one non-zero coefficient.
inline std::vector<double> random_coefficients(Rng& r, int nprim, int ncontr) {
  std::vector<double> c(static_cast<std::size_t>(nprim) * static_cast<std::size_t>(ncontr));
  const int pattern = r.i(0, 5);
  for (int k = 0; k < ncontr; ++k)
    for (int p = 0; p < nprim; ++p) {
      double v = r.u(-1, 1);
      if (std::abs(v) < 0.02) v = 0.3;
      if (pattern == 1 && r.chance(0.4)) v = 0.0;                         // scattered zeros
      if (pattern == 2 && ncontr > 1) v = (p == k % nprim) ? 1.0 : 0.0;   // "uncontracted" general contraction
      if (pattern == 3 && nprim > 1 && p == nprim - 1) v = 0.0;           // padding primitive (zero in all)
      c[static_cast<std::size_t>(k) * nprim + p] = v;
    }
  if (pattern == 4 && ncontr > 1)  // near-linear dependence
    for (int k = 1; k < ncontr; ++k)
      for (int p = 0; p < nprim; ++p)
        c[static_cast<std::size_t>(k) * nprim + p] = c[p] * (1.0 + 1e-7 * r.u(-1, 1));
  if (pattern == 5 && ncontr > 1)  // some contractions repeated exactly
    for (int k = 1; k < ncontr; ++k)
      if (r.chance(0.5))
        for (int p = 0; p < nprim; ++p) c[static_cast<std::size_t>(k) * nprim + p] = c[p];
  for (int k = 0; k < ncontr; ++k) {
    bool any = false;
    for (int p = 0; p < nprim; ++p) any |= c[static_cast<std::size_t>(k) * nprim + p] != 0.0;
    if (!any) c[static_cast<std::size_t>(k) * nprim] = 0.7;
  }
  return c;
}

inline int ipow(int b, int e) {
  int r = 1;
  while (e-- > 0) r *= b;
  return r;
}

/// One shell of angular momentum l at `centre`; nprim / ncontr capped so that ncart(l)^arity
/// ncontr^arity stays below max_block.
inline Shell random_shell(Rng& r, int l, const GenParams& gp, const Vec3& centre) {
  Shell s;
  s.l = l;
  s.center = centre;
  int nprim = r.chance(0.3) ? 1 : r.i(1, gp.maxprim);
  if (l >= 6) nprim = std::min(nprim, 6);
  if (l >= 4 && gp.arity >= 3) nprim = std::min(nprim, 5);
  int ncontr = r.chance(0.6) ? 1 : r.i(1, gp.maxcontr);
  const double per = static_cast<double>(ncart(l));
  while (ncontr > 1 && std::pow(per * ncontr, gp.arity) > gp.max_block) --ncontr;
  s.ncontr = ncontr;
  // the upper end is capped at the supported maximum for l (bite::max_exponent; Basis rejects larger exponents)
  s.exponents = random_exponents(r, nprim, gp.emin, std::min(gp.emax, bite::max_exponent(l)));
  s.coefficients = random_coefficients(r, nprim, ncontr);
  return s;
}

/// n centres in a random pattern (name returned for the report).
inline std::vector<Vec3> random_centres(Rng& r, int n, std::string& pattern) {
  std::vector<Vec3> c(static_cast<std::size_t>(n));
  auto rnd = [&](double box) { return Vec3{r.u(-box, box), r.u(-box, box), r.u(-box, box)}; };
  const int mode = r.i(0, 7);
  switch (mode) {
    case 0:
      pattern = "random";
      for (auto& x : c) x = rnd(2.5);
      break;
    case 1: {
      pattern = "all-coincident";
      const Vec3 o = rnd(3.0);
      for (auto& x : c) x = o;
      break;
    }
    case 2:
      pattern = "some-coincident";
      for (int i = 0; i < n; ++i) c[i] = (i > 0 && r.chance(0.5)) ? c[r.i(0, i - 1)] : rnd(2.0);
      break;
    case 3:
      pattern = "near-coincident";
      for (int i = 0; i < n; ++i) {
        if (i > 0 && r.chance(0.6)) {
          c[i] = c[r.i(0, i - 1)];
          for (double& v : c[i]) v += 1e-8 * r.u(-1, 1);
        } else {
          c[i] = rnd(2.0);
        }
      }
      break;
    case 4: {
      pattern = "collinear";
      const Vec3 o = rnd(2.0);
      Vec3 d = rnd(1.0);
      const double nd = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-300;
      for (double& v : d) v /= nd;
      for (auto& x : c) {
        const double t = r.u(-4, 4);
        x = {o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]};
      }
      break;
    }
    case 5:
      pattern = "distant";
      for (auto& x : c) x = rnd(250.0);
      break;
    case 6: {
      pattern = "one-far";
      for (auto& x : c) x = rnd(1.5);
      c[r.i(0, n - 1)] = rnd(250.0);
      break;
    }
    default:
      pattern = "axis-aligned";
      for (auto& x : c) {
        x = {0, 0, 0};
        x[r.i(0, 2)] = r.u(-3, 3);
      }
      break;
  }
  return c;
}

inline const std::vector<double>& omega_set() {
  static const std::vector<double> w = {0.0, 0.0, 0.0, 1e-3, -1e-3, 0.3, -0.3, 5.0, -5.0, -30.0, 1e3, -1e3};
  return w;
}

// ---------------------------------------------------------------------------------------------
// error metric / statistics
// ---------------------------------------------------------------------------------------------
inline int band_of(int L) { return L <= 4 ? 0 : L <= 8 ? 1 : L <= 12 ? 2 : L <= 16 ? 3 : 4; }
inline const char* band_name(int b) {
  static const char* n[5] = {"L<=4", "5-8", "9-12", "13-16", ">16"};
  return n[b];
}

inline double max_abs(const double* x, std::size_t n) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) return std::numeric_limits<double>::infinity();
    m = std::max(m, std::abs(x[i]));
  }
  return m;
}
/// max |a - b| (inf if anything non-finite)
inline double max_diff(const double* a, const double* b, std::size_t n, std::size_t* where = nullptr) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      if (where) *where = i;
      return std::numeric_limits<double>::infinity();
    }
    const double d = std::abs(a[i] - b[i]);
    if (d > m) {
      m = d;
      if (where) *where = i;
    }
  }
  return m;
}

struct RouteStats {
  long n[5] = {0, 0, 0, 0, 0};
  double worst[5] = {0, 0, 0, 0, 0};
  long worst_case[5] = {-1, -1, -1, -1, -1};
  long fails = 0;
};

struct ClassStats {
  std::string name;
  long cases = 0, failed_cases = 0, errors = 0, printed = 0;
  std::map<std::string, RouteStats> routes;  ///< "route" -> stats
};

/// Per-case context: records checks, prints failures with a reproduction recipe.
struct Ctx {
  const Options* opt = nullptr;
  ClassStats* st = nullptr;
  std::string cls;
  long k = 0;
  std::string desc;  ///< shells / parameters of the case
  bool failed = false;
  std::mutex* mtx = nullptr;
  /// appended to route names of tolerance checks (e.g. "@erfc-big") and the tolerance used for them
  std::string suffix;
  double suffix_tol = -1.0;
  /// lower bound of the scale of tolerance checks (0 unless a class sets one, e.g. libcint's cut-offs)
  double floor_scale = 0.0;
  /// optional second-chance scale, evaluated lazily when a tolerance check fails at the primary scale: the
  /// magnitude of the block with ABSOLUTE contraction coefficients (rounding of contracted integrals is
  /// relative to sum |c_p c_q ...| |primitive integrals|, which exceeds the block when the contraction cancels:
  /// near-linearly-dependent contractions, nearly equal exponents). Checks then allow 1e-4 of it.
  std::function<double()> abs_scale_fn;
  double abs_scale = -1.0;
  /// minimum relative tolerance from the conditioning of the input coordinates (see conditioning_tol)
  double cond_tol = 0.0;

  std::string recipe() const {
    std::ostringstream os;
    os << "bite_stress --class " << cls << " --seed " << opt->seed << " --case " << k << " --maxl " << opt->maxl;
    return os.str();
  }
  void fail_msg(const std::string& route, const std::string& msg) {
    failed = true;
    ++st->routes[route].fails;
    if (st->printed < opt->max_print || opt->only_case >= 0) {
      ++st->printed;
      std::printf("FAIL %s case %ld route %s: %s\n    case: %s\n    repro: %s\n", cls.c_str(), k, route.c_str(),
                  msg.c_str(), desc.c_str(), recipe().c_str());
      std::fflush(stdout);
    }
  }
  /// Compare got vs ref (n doubles), error relative to `scale`; tol < 0: use opt->tol; tol == 0: bitwise.
  double check(const std::string& route_in, int L, const double* got, const double* ref, std::size_t n, double scale,
               double tol = -1.0) {
    std::string route = route_in;
    if (tol < 0 && !suffix.empty()) {
      route += suffix;
      if (suffix_tol > 0) tol = suffix_tol;
    }
    // default tolerance grows with the total angular momentum (more terms, larger cart->sph transforms):
    // tol * max(1, (L/6)^2): 1e-11 up to L = 6, 4e-11 at L = 12, 1.1e-10 at L = 20
    if (tol < 0) tol = std::max(opt->tol * std::max(1.0, (L / 6.0) * (L / 6.0)), cond_tol);
    std::size_t where = 0;
    const double d = max_diff(got, ref, n, &where);
    double err;
    if (tol == 0.0) {
      bool same = true;
      for (std::size_t i = 0; i < n; ++i)
        if (std::memcmp(&got[i], &ref[i], sizeof(double)) != 0 && !(got[i] == 0.0 && ref[i] == 0.0)) {
          same = false;
          where = i;
          break;
        }
      err = same ? 0.0 : (d > 0 ? d / std::max(scale, 1e-300) : 1e-300);
      record(route, L, err);
      if (!same) {
        std::ostringstream os;
        os.precision(17);
        os << "not bit-identical: index " << where << " got " << got[where] << " ref " << ref[where]
           << " rel " << err;
        fail_msg(route, os.str());
      }
      return err;
    }
    err = d / std::max({scale, floor_scale, kUnderflowScale});
    if (!std::isfinite(scale)) err = std::numeric_limits<double>::infinity();
    if (!(err <= tol) && abs_scale_fn && std::isfinite(d)) {
      if (abs_scale < 0) abs_scale = abs_scale_fn();
      err = std::min(err, d / std::max({scale, floor_scale, 1e-4 * abs_scale, kUnderflowScale}));
    }
    record(route, L, err);
    if (!(err <= tol)) {
      std::ostringstream os;
      os.precision(17);
      os << "rel.err " << err << " > " << tol << " (scale " << scale << ", n " << n << ", worst index " << where;
      if (where < n) os << ": got " << got[where] << " ref " << ref[where];
      os << ")";
      fail_msg(route, os.str());
    }
    return err;
  }
  void record(const std::string& route, int L, double err) {
    RouteStats& r = st->routes[route];
    const int b = band_of(L);
    ++r.n[b];
    if (err > r.worst[b] || (std::isnan(err))) {
      r.worst[b] = std::isnan(err) ? std::numeric_limits<double>::infinity() : err;
      r.worst_case[b] = k;
    }
  }
  /// boolean condition check
  void expect(const std::string& route, bool ok, const std::string& msg) {
    ++st->routes[route].n[0];
    if (!ok) fail_msg(route, msg);
  }
};

inline std::string shell_desc(const Shell& s) {
  std::ostringstream os;
  os.precision(3);
  os << "l" << s.l << "/K" << s.exponents.size() << "/C" << s.ncontr << "@(" << s.center[0] << "," << s.center[1] << ","
     << s.center[2] << ")[";
  double lo = 1e300, hi = 0;
  for (double e : s.exponents) {
    lo = std::min(lo, e);
    hi = std::max(hi, e);
  }
  os << lo << ".." << hi << "]";
  return os.str();
}

// ---------------------------------------------------------------------------------------------
// index permutation helpers
// ---------------------------------------------------------------------------------------------
/// Generic tensor axis permutation: in has extents dims (row-major); out[perm-applied]:
/// out index (i_perm[0], i_perm[1], ...) = in index (i_0, i_1, ...), i.e. out axis j = in axis perm[j].
inline std::vector<double> permute_axes(const std::vector<double>& in, const std::vector<int>& dims,
                                        const std::vector<int>& perm) {
  const int n = static_cast<int>(dims.size());
  std::vector<int> odims(n);
  for (int j = 0; j < n; ++j) odims[j] = dims[perm[j]];
  std::vector<std::size_t> istride(n), ostride(n);
  std::size_t s = 1;
  for (int j = n - 1; j >= 0; --j) {
    istride[j] = s;
    s *= dims[j];
  }
  s = 1;
  for (int j = n - 1; j >= 0; --j) {
    ostride[j] = s;
    s *= odims[j];
  }
  std::vector<double> out(in.size());
  std::vector<int> idx(n, 0);
  for (std::size_t lin = 0; lin < in.size(); ++lin) {
    std::size_t o = 0;
    for (int j = 0; j < n; ++j) o += static_cast<std::size_t>(idx[perm[j]]) * ostride[j];
    out[o] = in[lin];
    for (int j = n - 1; j >= 0; --j) {
      if (++idx[j] < dims[j]) break;
      idx[j] = 0;
    }
  }
  return out;
}

inline Basis make_basis(const std::vector<Shell>& shells, Angular ang, Normalization norm = Normalization::Unit) {
  return Basis(shells, ang, norm);
}
inline Normalization random_norm(Rng& r) {
  const double u = r.u();
  return u < 0.75 ? Normalization::Unit : (u < 0.9 ? Normalization::Primitive : Normalization::Raw);
}
inline const char* norm_name(Normalization n) {
  return n == Normalization::Unit ? "unit" : n == Normalization::Primitive ? "prim" : "raw";
}
inline int ndim(const ShellView& s, Angular ang) {
  return s.ncontr * (ang == Angular::Spherical ? nsph(s.l) : ncart(s.l));
}

/// Conditioning of absolute input coordinates: a centre at distance R from the origin is known to ulp(R) ~
/// 1.1e-16 R, i.e. to 1.1e-16 R sqrt(alpha) of the width of a primitive with exponent alpha; every route works
/// in absolute coordinates somewhere (P - C, charges, origins), so relative errors of that size are inherent.
/// Returns 100 * 1.1e-16 * max|coordinate| * sqrt(max exponent) (the factor covers the prototype oracle, whose
/// multipole / Gauss-product arithmetic in absolute coordinates is measured up to ~80x this ulp estimate).
inline double conditioning_tol(const std::vector<Shell>& sh, double extra_coord = 0.0) {
  double R = extra_coord, e = 0.0;
  for (const Shell& s : sh) {
    for (double x : s.center) R = std::max(R, std::abs(x));
    for (double a : s.exponents) e = std::max(e, a);
  }
  return 100 * 1.1e-16 * R * std::sqrt(e);
}

/// Copies of shell views with |coefficients| (for Ctx::abs_scale_fn).
struct AbsViews {
  std::vector<std::vector<double>> c;
  std::vector<ShellView> v;
  explicit AbsViews(std::initializer_list<ShellView> sv) {
    for (const ShellView& s : sv) {
      c.emplace_back(s.coefs, s.coefs + static_cast<std::size_t>(s.nprim) * s.ncontr);
      for (double& x : c.back()) x = std::abs(x);
      v.push_back(s);
    }
    for (std::size_t i = 0; i < v.size(); ++i) v[i].coefs = c[i].data();
  }
};
inline std::size_t cart_size(const std::vector<ShellView>& v, int ncomp = 1) {
  std::size_t n = static_cast<std::size_t>(ncomp);
  for (const ShellView& s : v) n *= static_cast<std::size_t>(s.ncontr) * ncart(s.l);
  return n;
}

/// n random shells (centre pattern, repeated shells, random angular type / normalisation).
struct Tuple {
  std::vector<Shell> sh;
  Angular ang = Angular::Spherical;
  Normalization norm = Normalization::Unit;
  std::string desc;
  int Ltot() const {
    int L = 0;
    for (const Shell& s : sh) L += s.l;
    return L;
  }
};
inline Tuple random_tuple(Rng& r, int n, const GenParams& gp, double p_sph = 0.5, bool allow_norm = true) {
  Tuple t;
  std::string pat;
  const auto c = random_centres(r, n, pat);
  t.ang = r.chance(p_sph) ? Angular::Spherical : Angular::Cartesian;
  t.norm = allow_norm ? random_norm(r) : Normalization::Unit;
  for (int i = 0; i < n; ++i) {
    if (i > 0 && r.chance(0.12)) {  // repeat an earlier shell (same centre and exponents)
      t.sh.push_back(t.sh[static_cast<std::size_t>(r.i(0, i - 1))]);
      continue;
    }
    t.sh.push_back(random_shell(r, random_l(r, gp.maxl), gp, c[static_cast<std::size_t>(i)]));
  }
  // keep the total size bounded: shrink contractions of the largest shells
  auto total = [&]() {
    double s = 1;
    for (const Shell& x : t.sh) s *= static_cast<double>(ncart(x.l)) * x.ncontr;
    return s;
  };
  while (total() > gp.max_block) {
    std::size_t big = 0;
    for (std::size_t i = 1; i < t.sh.size(); ++i)
      if (t.sh[i].ncontr * ncart(t.sh[i].l) > t.sh[big].ncontr * ncart(t.sh[big].l)) big = i;
    Shell& s = t.sh[big];
    if (s.ncontr > 1) {
      --s.ncontr;
      s.coefficients.resize(static_cast<std::size_t>(s.ncontr) * s.exponents.size());
    } else if (s.l > 0) {
      --s.l;
    } else {
      break;
    }
  }
  std::ostringstream os;
  os << (t.ang == Angular::Spherical ? "sph " : "cart ") << norm_name(t.norm) << " " << pat;
  for (std::size_t i = 0; i < t.sh.size(); ++i) os << " " << static_cast<char>('a' + i) << "=" << shell_desc(t.sh[i]);
  t.desc = os.str();
  return t;
}

/// Route tag of erfc cases (omega < 0). erfc is evaluated directly (default tolerance, own Schwarz scale),
/// except in the "delta-like" regime (omega^2 / gamma_min)^(Ltot/2) > 1e5: the kernel is then nearly
/// (pi/omega^2) delta(r), the Boys-type seeds G_n are nearly independent of n and the McMurchie-Davidson
/// contraction cancels by up to that factor, amplifying the ~1e-14 relative error of the seeds (library and
/// prototype oracle alike, confirmed with hp_ref.py: e.g. 3e-7 / 1.6e-5 of the Schwarz scale at omega = -1e3 /
/// -1e4 for a d x tight-s | l=6 diffuse block, 1.4e-9 for omega = -5, rho ~ 0.16, Ltot = 10); those routes are
/// tracked separately and only flag errors > 1e-4 (docs/verification.md, limitations).
inline void tag_erfc(Ctx& cx, double w, const std::vector<Shell>& sh) {
  if (!(w < 0)) return;
  if (w <= -5.0) cx.suffix = "@erfc-big";
  double gmin = std::numeric_limits<double>::infinity();
  int ltot = 0, lmax = 0;
  for (const Shell& s : sh) {
    ltot += s.l;
    lmax = std::max(lmax, s.l);
    for (double e : s.exponents) gmin = std::min(gmin, e);
  }
  ltot = std::min(ltot, 4 * lmax);  // driver bases: the largest quartet
  const double lg = w * w > gmin ? 0.5 * ltot * std::log10(w * w / gmin) : 0.0;  // log10 of the cancellation
  if (lg > 5.0) {
    cx.suffix = "@erfc-delta";
    cx.suffix_tol = std::clamp(std::pow(10.0, lg - 16.0), 1e-4, 1.0);  // eps x cancellation, at least 1e-4
  }
}

// ---------------------------------------------------------------------------------------------
// class registry
// ---------------------------------------------------------------------------------------------
using CaseFn = std::function<void(Ctx&, Rng&)>;
struct ClassDef {
  std::string name;
  CaseFn fn;
  double cost = 1.0;  ///< relative cost (smoke uses it to scale counts)
};
std::vector<ClassDef>& registry();
struct Register {
  Register(const char* name, CaseFn fn, double cost = 1.0) { registry().push_back({name, std::move(fn), cost}); }
};

}  // namespace stress
