// Timing / checksum / sampling harness shared by the bite_bench suites.
//
// A "case" is a list of shell tuples plus two callables:
//     gt(const Tup&, double* out)                          -> void   (bite kernel, spherical)
//     lc(const Tup&, double* out, double* cache)           -> long   (libcint *_sph with optimizer;
//                                                                     0 = block screened out;
//                                                                     out == nullptr: cache size query)
// Both sides run the same tuples in the same order; the timed loops sum every block into a
// checksum (4 accumulators, same code on both sides). Verification (sum, sum|x|, sum x^2) is done
// once per case on the very tuple set that is timed.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

namespace bite::bench {

inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Tup {
  int s[4];            ///< global shell indices (same numbering for bite views and libcint bas)
  int n;               ///< number of integrals of the block (spherical)
  std::uint64_t key;   ///< shell-type key (l, nprim, ncontr per slot) for cache-size memoisation
};

struct FastSum {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  void add(const double* p, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      s0 += p[i];
      s1 += p[i + 1];
      s2 += p[i + 2];
      s3 += p[i + 3];
    }
    for (; i < n; ++i) s0 += p[i];
  }
  double value() const { return (s0 + s1) + (s2 + s3); }
};

struct CheckSum {
  double sum = 0, abs = 0, sq = 0;
  void add(const double* p, int n) {
    for (int i = 0; i < n; ++i) {
      sum += p[i];
      abs += std::fabs(p[i]);
      sq += p[i] * p[i];
    }
  }
  double value() const { return sum; }
};

struct Options {
  bool quick = false;
  double min_time = 0.3;     ///< s accumulated per side
  int min_reps = 5;
  double sample_limit = 20;  ///< estimated seconds of one full pass above which a case is sampled
  double sample_target = 2;  ///< aimed duration (s) of one sampled pass of the slower side
  double tol = 1e-8;         ///< checksum agreement (relative)
  std::string filter;        ///< run only cases whose "suite/name" contains this
};

struct Result {
  std::string suite, name;
  std::size_t n_tuples = 0;     ///< tuples of the full case (1 for per-tuple results)
  std::size_t n_timed = 0;      ///< tuples actually executed per pass
  double n_integrals = 0;       ///< integrals of the full case
  double gt_min = 0, gt_med = 0, lc_min = 0, lc_med = 0;
  double ratio = 0;
  bool sampled = false;
  double sample_fraction = 1;
  bool per_tuple = false;
  double checksum_gt = 0, checksum_lc = 0;
};

inline std::uint64_t mix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

/// Deterministic, order-preserving random subset (fraction f of the tuples). Chosen per leading shell pair
/// (s[0], s[1]), so all tuples of a pair stay together: the (ab|P) case computes a pair's whole auxiliary row
/// once, and a per-tuple subset made it recompute that row for almost every tuple (2026-12-01, AKL029).
inline std::vector<Tup> subset(const std::vector<Tup>& all, double f) {
  std::vector<Tup> out;
  const double thr = f * 18446744073709551616.0;
  for (const Tup& t : all) {
    const std::uint64_t pair = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t.s[0])) << 32) |
                               static_cast<std::uint32_t>(t.s[1]);
    if (static_cast<double>(mix64(pair ^ 0x5eedULL)) < thr) out.push_back(t);
  }
  if (out.empty()) out.push_back(all[all.size() / 2]);
  return out;
}

namespace detail {
inline double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
inline double g_sink = 0;  // defeats dead-code elimination of the timed loops
}  // namespace detail

/// Runs one case. Returns false (and prints why) if the checksums of the two sides disagree.
template <class G, class L>
bool run_case(const Options& o, const std::string& suite, const std::string& name, const std::vector<Tup>& all,
              G&& gt, L&& lc, Result& res, bool per_tuple = false) {
  res = Result{};
  res.suite = suite;
  res.name = name;
  res.n_tuples = all.size();
  res.per_tuple = per_tuple;
  for (const Tup& t : all) res.n_integrals += t.n;
  int nmax = 1;
  for (const Tup& t : all) nmax = std::max(nmax, t.n);
  std::vector<double> outv(static_cast<std::size_t>(nmax) + 64);
  // 64-byte aligned output pointer (both sides use the same buffer)
  double* out = outv.data();
  while (reinterpret_cast<std::uintptr_t>(out) % 64) ++out;

  // ---- libcint cache: query once per shell-type combination, allocate once ----
  std::size_t cache_n = 0;
  {
    std::unordered_set<std::uint64_t> seen;
    for (const Tup& t : all)
      if (seen.insert(t.key).second) cache_n = std::max<std::size_t>(cache_n, static_cast<std::size_t>(lc(t, nullptr, nullptr)));
  }
  std::vector<double> cachev(cache_n + 8192);
  double* cache = cachev.data();

  auto gt_pass = [&](const std::vector<Tup>& sel, auto& acc) {
    for (const Tup& t : sel) {
      gt(t, out);
      acc.add(out, t.n);
    }
  };
  auto lc_pass = [&](const std::vector<Tup>& sel, auto& acc) {
    for (const Tup& t : sel)
      if (lc(t, out, cache)) acc.add(out, t.n);
  };
  auto time_once = [&](auto&& pass, const std::vector<Tup>& sel) {
    FastSum a;
    const double t0 = now_s();
    pass(sel, a);
    const double t1 = now_s();
    detail::g_sink += a.value();
    return t1 - t0;
  };

  // ---- sampling decision ----
  std::vector<Tup> sel;
  const double limit = o.quick ? 1.0 : o.sample_limit;
  const double target = o.quick ? 0.3 : o.sample_target;
  bool sampled = false;
  if (all.size() > 400) {
    const std::vector<Tup> probe = subset(all, 200.0 / static_cast<double>(all.size()));
    time_once(gt_pass, probe);  // warm-up (workspace growth, page faults)
    time_once(lc_pass, probe);
    const double tg = time_once(gt_pass, probe), tl = time_once(lc_pass, probe);
    const double scale = static_cast<double>(all.size()) / static_cast<double>(probe.size());
    const double est = std::max(tg, tl) * scale;
    if (est > limit) {
      double f = target / est;
      f = std::max(f, std::min(1.0, 500.0 / static_cast<double>(all.size())));
      f = std::min(f, 1.0);
      sel = subset(all, f);
      sampled = true;
    }
  }
  if (!sampled) sel = all;
  res.sampled = sampled;
  res.n_timed = sel.size();
  res.sample_fraction = static_cast<double>(sel.size()) / static_cast<double>(all.size());

  // ---- verification on the timed tuple set ----
  {
    CheckSum a, b;
    gt_pass(sel, a);
    lc_pass(sel, b);
    res.checksum_gt = a.sum;
    res.checksum_lc = b.sum;
    const double dsum = std::fabs(a.sum - b.sum), dsq = std::fabs(a.sq - b.sq);
    const bool ok = std::isfinite(a.sum) && std::isfinite(b.sum) && dsum <= o.tol * std::max(a.abs, b.abs) &&
                    dsq <= o.tol * std::max(a.sq, b.sq) && std::fabs(a.abs - b.abs) <= o.tol * std::max(a.abs, b.abs);
    if (!ok) {
      std::fprintf(stdout,
                   "CHECKSUM MISMATCH in case %s/%s: bite sum=%.12e abs=%.12e sq=%.12e | libcint sum=%.12e "
                   "abs=%.12e sq=%.12e (tol %.1e) -> case aborted\n",
                   suite.c_str(), name.c_str(), a.sum, a.abs, a.sq, b.sum, b.abs, b.sq, o.tol);
      return false;
    }
  }

  // ---- timing: both sides interleaved sample by sample ----
  struct Side {
    std::vector<double> t;
    int inner = 1;
    double accum = 0;
  } sg, sl;
  const int min_reps = o.quick ? 3 : o.min_reps;
  const double min_time = o.quick ? 0.1 : o.min_time;
  auto calibrate = [&](Side& s, auto&& pass) {
    const double t = std::max(time_once(pass, sel), 1e-9);
    s.inner = static_cast<int>(std::min(1.0e6, std::max(1.0, std::ceil(1.0e-3 / t))));
  };
  calibrate(sg, gt_pass);
  calibrate(sl, lc_pass);
  auto done = [&](const Side& s) {
    const int reps = static_cast<int>(s.t.size());
    if (reps >= 3000) return true;
    if (reps >= min_reps && s.accum >= min_time) return true;
    if (reps >= 3 && s.accum >= 2.5) return true;
    if (reps >= 2 && s.accum >= 10.0) return true;
    return false;
  };
  auto take = [&](Side& s, auto&& pass) {
    FastSum a;
    const double t0 = now_s();
    for (int i = 0; i < s.inner; ++i) pass(sel, a);
    const double t1 = now_s();
    detail::g_sink += a.value();
    s.t.push_back((t1 - t0) / s.inner);
    s.accum += t1 - t0;
  };
  while (!(done(sg) && done(sl))) {
    if (!done(sg)) take(sg, gt_pass);
    if (!done(sl)) take(sl, lc_pass);
  }
  double extrap = static_cast<double>(all.size()) / static_cast<double>(sel.size());
  if (per_tuple) extrap = 1.0 / static_cast<double>(sel.size());
  res.gt_min = *std::min_element(sg.t.begin(), sg.t.end()) * extrap;
  res.gt_med = detail::median(sg.t) * extrap;
  res.lc_min = *std::min_element(sl.t.begin(), sl.t.end()) * extrap;
  res.lc_med = detail::median(sl.t) * extrap;
  res.ratio = res.gt_min / res.lc_min;
  if (per_tuple) {
    res.n_integrals /= static_cast<double>(all.size());
    res.n_tuples = 1;
  }
  return true;
}

}  // namespace bite::bench
