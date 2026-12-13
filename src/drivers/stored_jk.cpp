// Stored four-centre integrals for repeated J / K builds (bite/stored_jk.hpp).
//
// Build: Schwarz factors of all shell pairs (PairTable), kept pairs sorted by decreasing Q, bra row p
// stores the ket prefix 0 .. nq[p]-1 (Q_p Q_q >= tau_b); block (p, q) lives at rowoff[p] + f_p cum[q]
// (layout of coulomb_4c's packed buffer) and holds deg * (ab|cd), deg the orbit size factor of build_jk (the
// kernel's output scale: a power of two, so exactly the product).
// Contraction: build_jk's quartet update over the stored blocks, chunks = fixed ranges of bra rows (from the
// stored sizes only), per-chunk buffers folded in chunk order -> bit-identical for every thread count. Only the parts
// of a chunk buffer the chunk wrote (J of the bra pairs of its rows in which a quartet ran and of the ket blocks up
// to the last one that ran, K rows of those rows' bra shells; recorded while it runs) are folded, and the folder
// clears them (PartFold): a small difference density folds almost nothing. New buffers are allocated outside the
// fold's lock; at most two chunks per thread run ahead of the fold (fewer fresh buffers per call). The element-wise
// final steps (unpacking J, symmetrising J and K) run over the threads.
// Quartets whose four shells have 1, 3 or 5 functions (s, p, spherical d) run a kernel compiled for that
// shape (81 instantiations: block sums in registers, one update of J / K per block, FMA where available);
// the others the general per-element update.
// With one symmetric density in memory a bra row runs in row_one: the same arithmetic with independent
// accumulators in four-double vector lanes, the screening test first over the row's kets (four at a time; skipped
// for a row whose weakest ket passes with the bra weight alone), the kernels reading one precomputed record per
// ket (KetRec); on x86-64 CPUs with AVX-512 an x86-64-v4 clone of it (chosen once by CPUID; bit-identical). The
// value store has 3 doubles of padding for the whole-vector loads at block ends. Kets stay in Schwarz order
// (grouping them by shape inside segments of 64 kets was 1.2 times slower: locality of the J / K / D accesses of
// consecutive kets; I70 found the same for whole rows and segments of 16).
#include "bite/stored_jk.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "integrals/kernels.hpp"
#include "math/simd.hpp"

#if defined(__clang__) || defined(__GNUC__)
#define BITE_SJK_ALWAYS_INLINE __attribute__((always_inline))
#else
#define BITE_SJK_ALWAYS_INLINE
#endif
// AVX-512 clones of the row kernels, chosen at run time by CPUID: x86-64 with GCC-compatible clang or GCC
// (<cpuid.h>, target attributes, GNU inline asm), unless the whole build targets AVX-512 already or the CMake option
// BITE_AVX512_DISPATCH is OFF (defines BITE_NO_AVX512_DISPATCH). MSVC and clang-cl (whose <intrin.h> clashes with
// <cpuid.h>) and other targets take the portable path.
#if !defined(BITE_SJK_AVX512)
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) && \
    !defined(__AVX512F__) && !defined(BITE_NO_AVX512_DISPATCH)
#define BITE_SJK_AVX512 1
#else
#define BITE_SJK_AVX512 0
#endif
#endif
#if BITE_SJK_AVX512
#include <cpuid.h>
// clang: x86-64-v4 with its tuning (256-bit vectors preferred); GCC inlines only between functions of one arch,
// so it gets the same features instead
#if defined(__clang__)
#define BITE_SJK_TARGET_V4 __attribute__((target("arch=x86-64-v4")))
#else
#define BITE_SJK_TARGET_V4 \
  __attribute__((target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,prefer-vector-width=256")))
#endif
#endif

namespace bite {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using std::size_t;
using std::uint64_t;

struct StoredJK::Impl {
  Basis basis;
  double omega = 0.0, tau_b = 0.0;
  std::vector<PairIJ> pairs;      // kept shell pairs, decreasing Q
  std::vector<double> q;          // their Schwarz factors
  std::vector<uint64_t> nq;       // stored kets of bra row p: 0 .. nq[p]-1
  std::vector<uint64_t> rowoff;   // np + 1, offset of row p in val
  std::vector<uint64_t> cum;      // np + 1, prefix sums of f_p
  std::unique_ptr<double[]> val;  // nval doubles (null when streaming)
  uint64_t nval = 0;
  // streaming: values at byte val_off of `file`, at most buffer_bytes of them in memory per contract
  std::filesystem::path file;
  uint64_t val_off = 0;
  size_t buffer_bytes = 0;
  mutable std::atomic<size_t> held{0}, peak{0};  // stored-value bytes in memory during contract

  explicit Impl(const Basis& b) : basis(b) {}

  size_t block(size_t p, size_t q) const { return (cum[p + 1] - cum[p]) * (cum[q + 1] - cum[q]); }
  size_t max_block() const {
    std::vector<uint64_t> pm(pairs.size() + 1, 0);  // pm[k] = max f_q over q < k (stored kets: a prefix)
    for (size_t k = 0; k < pairs.size(); ++k) pm[k + 1] = std::max<uint64_t>(pm[k], cum[k + 1] - cum[k]);
    size_t b = 0;
    for (size_t p = 0; p < pairs.size(); ++p) b = std::max<size_t>(b, (cum[p + 1] - cum[p]) * pm[nq[p]]);
    return b;
  }
  /// Whole blocks from (p, q) on in file order, before row pe, together at most cap doubles; advances
  /// (p, q) past them and returns their doubles. `out` (if given) receives the blocks.
  uint64_t take_blocks(size_t& p, size_t& q, size_t pe, uint64_t cap,
                       std::vector<std::pair<size_t, size_t>>* out = nullptr) const {
    uint64_t n = 0;
    while (p < pe) {
      if (q >= nq[p]) {
        ++p;
        q = 0;
        continue;
      }
      const uint64_t b = block(p, q);
      if (n + b > cap) break;
      if (out) out->push_back({p, q});
      n += b;
      ++q;
    }
    return n;
  }

  /// cum, rowoff and nval from pairs and nq
  void finish(const Shells& O) {
    const size_t np = pairs.size();
    cum.assign(np + 1, 0);
    rowoff.assign(np + 1, 0);
    for (size_t p = 0; p < np; ++p) cum[p + 1] = cum[p] + O.dim[pairs[p].i] * O.dim[pairs[p].j];
    for (size_t p = 0; p < np; ++p) rowoff[p + 1] = rowoff[p] + (cum[p + 1] - cum[p]) * cum[nq[p]];
    nval = rowoff[np];
  }
  static size_t index_bytes(size_t np) {
    return np * (sizeof(PairIJ) + sizeof(double) + sizeof(uint64_t)) + 2 * (np + 1) * sizeof(uint64_t);
  }
  size_t bytes() const {
    return index_bytes(pairs.size()) + (file.empty() ? static_cast<size_t>(nval) * sizeof(double) : 0);
  }
};

namespace {
/// Doubles past the stored values that the row kernels may read (whole vectors of four; never used)
constexpr size_t kValPad = 3;
/// The value store: n doubles and kValPad zeros behind them
std::unique_ptr<double[]> alloc_values(uint64_t n) {
  auto v = std::make_unique_for_overwrite<double[]>(static_cast<size_t>(n) + kValPad);
  for (size_t i = 0; i < kValPad; ++i) v[static_cast<size_t>(n) + i] = 0.0;
  return v;
}
}  // namespace

namespace {
double effective_omega(const ExecOptions& opt) { return opt.omega + 0.0; }  // -0.0 -> +0.0
}  // namespace

/// Plans the storage (no quartet computed). Returns the PairTable (pair data of ALL pairs) and fills
/// m.pairs / q / nq / cum / rowoff / nval; orig[p] = index of kept pair p in `all`.
static std::unique_ptr<PairTable> plan_storage(StoredJK::Impl& m, const Shells& O, int nthreads, std::vector<PairIJ>& all,
                                std::vector<std::uint32_t>& orig) {
  const size_t ns = O.size();
  all.clear();
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  auto tab = std::make_unique<PairTable>(O, all, nthreads, /*want_q=*/true, m.omega);
  double qmax = 0.0;
  for (double x : tab->q) qmax = std::max(qmax, x);
  const double tau = m.tau_b;
  orig.clear();
  for (size_t p = 0; p < all.size(); ++p)
    if (tau <= 0.0 || tab->q[p] * qmax >= tau) orig.push_back(static_cast<std::uint32_t>(p));
  std::stable_sort(orig.begin(), orig.end(), [&](std::uint32_t a, std::uint32_t b) { return tab->q[a] > tab->q[b]; });
  const size_t np = orig.size();
  m.pairs.resize(np);
  m.q.resize(np);
  m.nq.resize(np);
  for (size_t p = 0; p < np; ++p) {
    m.pairs[p] = all[orig[p]];
    m.q[p] = tab->q[orig[p]];
  }
  for (size_t p = 0; p < np; ++p) {
    if (tau <= 0.0) {
      m.nq[p] = p + 1;
      continue;
    }
    // q[p] * q[k] decreases with k: the stored kets are a prefix of 0..p
    const auto it = std::partition_point(m.q.begin(), m.q.begin() + static_cast<std::ptrdiff_t>(p + 1),
                                         [&](double x) { return m.q[p] * x >= tau; });
    m.nq[p] = static_cast<uint64_t>(it - m.q.begin());
  }
  m.finish(O);
  return tab;
}

namespace {

// ---- file helpers -------------------------------------------------------------------------------------
constexpr char kMagic[8] = {'B', 'I', 'T', 'E', 'J', 'K', '\0', '\0'};
constexpr std::uint32_t kVersion = 1;

std::uint64_t mix(std::uint64_t h, const void* data, size_t n) {
  const auto* c = static_cast<const unsigned char*>(data);
  size_t i = 0;
  // every step is a bijection of h for a fixed word and of the word for a fixed h: any single changed
  // word changes the result
  for (; i + 8 <= n; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, c + i, 8);
    h = (h ^ w) * 0x100000001b3ULL;
    h ^= h >> 29;
  }
  for (; i < n; ++i) h = (h ^ c[i]) * 0x100000001b3ULL;
  return h;
}
constexpr std::uint64_t kSeed = 0xcbf29ce484222325ULL;

template <class T>
void put(std::string& s, const T& v) {
  s.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

/// Header fields that must equal those of (orb, opt), in file order: {what, bytes}.
std::vector<std::pair<const char*, std::string>> expected_header(const Basis& orb, double omega, double tau) {
  std::vector<std::pair<const char*, std::string>> h;
  h.push_back({"not a bite StoredJK file (magic)", std::string(kMagic, 8)});
  std::string s;
  put(s, kVersion);
  h.push_back({"format version differs", s});
  s.clear();
  put(s, std::uint32_t{0x01020304});
  h.push_back({"endianness differs", s});
  s.clear();
  put(s, static_cast<std::uint32_t>(sizeof(double)));
  put(s, static_cast<std::uint32_t>(sizeof(size_t)));
  h.push_back({"sizeof(double) / sizeof(size_t) differ", s});
  std::string fp;
  put(fp, static_cast<std::uint8_t>(orb.angular()));
  put(fp, static_cast<std::uint8_t>(orb.normalization()));
  put(fp, static_cast<uint64_t>(orb.nshell()));
  for (const Shell& sh : orb.input_shells()) {
    put(fp, static_cast<std::int32_t>(sh.l));
    put(fp, static_cast<std::int32_t>(sh.ncontr));
    put(fp, static_cast<uint64_t>(sh.exponents.size()));
    put(fp, static_cast<uint64_t>(sh.coefficients.size()));
    fp.append(reinterpret_cast<const char*>(sh.center.data()), 3 * sizeof(double));
    fp.append(reinterpret_cast<const char*>(sh.exponents.data()), sh.exponents.size() * sizeof(double));
    fp.append(reinterpret_cast<const char*>(sh.coefficients.data()), sh.coefficients.size() * sizeof(double));
  }
  s.clear();
  put(s, static_cast<uint64_t>(fp.size()));
  h.push_back({"basis fingerprint differs (size)", s});
  h.push_back({"basis fingerprint differs (geometry, exponents, coefficients, angular type or normalisation)", fp});
  s.clear();
  put(s, omega);
  h.push_back({"omega differs", s});
  s.clear();
  put(s, tau);
  h.push_back({"screening threshold differs", s});
  s.clear();
  put(s, static_cast<uint64_t>(orb.nbf()));
  h.push_back({"nbf differs", s});
  return h;
}

std::nullopt_t fail(std::string* reason, const std::string& why) {
  if (reason) *reason = why;
  return std::nullopt;
}

std::optional<std::string> buffer_too_small(const StoredJK::Impl& m, size_t buffer_bytes) {
  const size_t need = m.max_block() * sizeof(double);
  if (buffer_bytes >= need) return std::nullopt;
  return "streaming buffer of " + std::to_string(buffer_bytes) + " bytes is smaller than the largest shell-quartet block (" +
         std::to_string(need) + " bytes)";
}

/// Writes header, index, the values (values(w) calls w(data, bytes) in file order) and the checksum to
/// "<path>.tmp", renames it to path and returns the byte offset of the values.
template <class Values>
uint64_t write_file(const std::filesystem::path& path, const StoredJK::Impl& m, Values&& values) {
  const auto hdr = expected_header(m.basis, m.omega, m.tau_b);
  const uint64_t np = m.pairs.size();
  uint64_t val_off = 0;
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("bite::StoredJK: cannot open " + tmp.string());
    std::uint64_t h = kSeed;
    auto w = [&](const void* data, size_t len) {
      h = mix(h, data, len);
      f.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    };
    // shortcut: checksum and write are single-threaded (~GB/s); fine for the small systems this is for
    for (const auto& seg : hdr) w(seg.second.data(), seg.second.size());  // same pieces as load() hashes
    w(&np, sizeof(np));
    w(&m.nval, sizeof(m.nval));
    w(m.pairs.data(), m.pairs.size() * sizeof(PairIJ));
    w(m.q.data(), m.q.size() * sizeof(double));
    w(m.nq.data(), m.nq.size() * sizeof(uint64_t));
    val_off = static_cast<uint64_t>(f.tellp());
    values(w);  // pieces of whole doubles: the checksum does not depend on how the values are split
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    f.close();
    if (!f) {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
      throw std::runtime_error("bite::StoredJK: write failed: " + tmp.string());
    }
  }
  std::filesystem::rename(tmp, path);  // throws std::filesystem_error (a std::runtime_error)
  return val_off;
}

}  // namespace

/// Block (p, q) = deg * (ab|cd) into dst (deg, a power of two, is the kernel's output scale: exact).
static void compute_block(const StoredJK::Impl& c, const PairTable& tab, const std::vector<std::uint32_t>& orig,
                          size_t p, size_t q, kernel::Workspace& ws, double* dst) {
  const PairIJ bra = c.pairs[p], ket = c.pairs[q];
  const double deg = (bra.i != bra.j ? 2.0 : 1.0) * (ket.i != ket.j ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0);
  kernel::coulomb_4c(tab.d[orig[p]], tab.d[orig[q]], c.omega, ws, dst, kernel::kQuartetThreshold, deg);
}

StoredJK::StoredJK(std::unique_ptr<Impl> p) : p_(std::move(p)) {}
StoredJK::StoredJK(StoredJK&&) noexcept = default;
StoredJK& StoredJK::operator=(StoredJK&&) noexcept = default;
StoredJK::~StoredJK() = default;

size_t StoredJK::bytes() const noexcept { return p_->bytes(); }
size_t StoredJK::nbf() const noexcept { return p_->basis.nbf(); }
bool StoredJK::streaming() const noexcept { return !p_->file.empty(); }
size_t StoredJK::peak_buffer_bytes() const noexcept { return p_->peak.load(); }

size_t StoredJK::bytes_needed(const Basis& orb, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::StoredJK::bytes_needed");
  Impl m(orb);
  m.omega = effective_omega(opt);
  m.tau_b = screen_threshold(opt);
  const Shells O(orb);
  std::vector<PairIJ> all;
  std::vector<std::uint32_t> orig;
  plan_storage(m, O, opt.nthreads, all, orig);
  return m.bytes();
}

size_t StoredJK::min_stream_buffer_bytes(const Basis& orb, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::StoredJK::min_stream_buffer_bytes");
  Impl m(orb);
  m.omega = effective_omega(opt);
  m.tau_b = screen_threshold(opt);
  const Shells O(orb);
  std::vector<PairIJ> all;
  std::vector<std::uint32_t> orig;
  plan_storage(m, O, opt.nthreads, all, orig);
  return m.max_block() * sizeof(double);
}

std::optional<StoredJK> StoredJK::create(const Basis& orb, const ExecOptions& opt, size_t budget_bytes,
                                         std::string* reason) {
  drv::check_exec(opt, "bite::StoredJK::create");
  auto m = std::make_unique<Impl>(orb);
  m->omega = effective_omega(opt);
  m->tau_b = screen_threshold(opt);
  const Shells O(m->basis);  // views into the object's own copy
  std::vector<PairIJ> all;
  std::vector<std::uint32_t> orig;
  const auto tab = plan_storage(*m, O, opt.nthreads, all, orig);
  if (m->bytes() > budget_bytes) {
    return fail(reason, "stored integrals need " + std::to_string(m->bytes()) + " bytes, budget is " +
                            std::to_string(budget_bytes));
  }
  m->val = alloc_values(m->nval);
  const Impl& c = *m;
  const size_t np = c.pairs.size();
  std::vector<double> pcost(np);
  for (size_t p = 0; p < np; ++p) pcost[p] = O.cost(c.pairs[p].i) * O.cost(c.pairs[p].j);
  const std::vector<drv::Task> tasks = drv::plan_tasks(
      np, opt.nthreads, [&](size_t p) { return std::pair<size_t, size_t>(0, c.nq[p]); },
      [&](size_t p, size_t q) { return pcost[p] * pcost[q]; });
  double* val = m->val.get();
  parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
    const drv::Task tk = tasks[t];
    for (size_t q = tk.begin; q < tk.end; ++q)
      compute_block(c, *tab, orig, tk.row, q, st.ws, val + c.rowoff[tk.row] + (c.cum[tk.row + 1] - c.cum[tk.row]) * c.cum[q]);
  });
  return StoredJK(std::move(m));
}

std::optional<StoredJK> StoredJK::create_streaming(const std::filesystem::path& path, const Basis& orb,
                                                   const ExecOptions& opt, size_t buffer_bytes, std::string* reason) {
  drv::check_exec(opt, "bite::StoredJK::create_streaming");
  auto m = std::make_unique<Impl>(orb);
  m->omega = effective_omega(opt);
  m->tau_b = screen_threshold(opt);
  const Shells O(m->basis);
  std::vector<PairIJ> all;
  std::vector<std::uint32_t> orig;
  const auto tab = plan_storage(*m, O, opt.nthreads, all, orig);
  if (auto why = buffer_too_small(*m, buffer_bytes)) return fail(reason, *why);
  const Impl& c = *m;
  const uint64_t cap = std::min<uint64_t>(buffer_bytes / sizeof(double), c.nval);
  std::vector<double> buf(static_cast<size_t>(cap));
  std::vector<std::pair<size_t, size_t>> blocks;
  m->val_off = write_file(path, c, [&](const auto& w) {
    size_t p = 0, q = 0;
    uint64_t lo = 0;
    while (p < c.pairs.size()) {
      blocks.clear();
      const uint64_t n = c.take_blocks(p, q, c.pairs.size(), cap, &blocks);
      // shortcut: one parallel loop per window (threads idle at its end); fine unless the buffer is tiny
      parallel_tasks(blocks.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
        const auto [bp, bq] = blocks[t];
        compute_block(c, *tab, orig, bp, bq, st.ws,
                      buf.data() + (c.rowoff[bp] + (c.cum[bp + 1] - c.cum[bp]) * c.cum[bq] - lo));
      });
      w(buf.data(), static_cast<size_t>(n) * sizeof(double));
      lo += n;
    }
  });
  m->file = path;
  m->buffer_bytes = buffer_bytes;
  return StoredJK(std::move(m));
}

namespace {
inline double dot4(const double* x, const double* y, size_t n) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += x[i] * y[i];
    s1 += x[i + 1] * y[i + 1];
    s2 += x[i + 2] * y[i + 2];
    s3 += x[i + 3] * y[i + 3];
  }
  for (; i < n; ++i) s0 += x[i] * y[i];
  return (s0 + s1) + (s2 + s3);
}

/// a * b + c, fused where the target has hardware FMA (the rule of math/simd.hpp's fmadd)
inline double madd(double a, double b, double c) {
#if BITE_SIMD_HW_FMA
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}
/// dot4's four partial sums with madd; one sum below four terms (no additions of zero partial sums)
template <size_t N>
inline double dot4_madd(const double* x, const double* y) {
  if constexpr (N < 4) {
    double s = x[0] * y[0];
    for (size_t i = 1; i < N; ++i) s = madd(x[i], y[i], s);
    return s;
  } else {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= N; i += 4) {
      s0 = madd(x[i], y[i], s0);
      s1 = madd(x[i + 1], y[i + 1], s1);
      s2 = madd(x[i + 2], y[i + 2], s2);
      s3 = madd(x[i + 3], y[i + 3], s3);
    }
    for (; i < N; ++i) s0 = madd(x[i], y[i], s0);
    return (s0 + s1) + (s2 + s3);
  }
}

/// Four doubles (GNU vector extension; a plain array elsewhere): the lanes of the row_one kernels. Every lane
/// is an independent accumulator with the operation order of the scalar code, so results do not depend on it.
#if defined(__clang__) || defined(__GNUC__)
typedef double v4d __attribute__((vector_size(32)));
BITE_SIMD_INLINE v4d v4_set1(double x) { return v4d{x, x, x, x}; }
BITE_SIMD_INLINE v4d v4_madd(v4d a, v4d b, v4d c) {
#if BITE_SIMD_HW_FMA
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(a, b, c);
#else
  v4d r;
  for (int l = 0; l < 4; ++l) r[l] = __builtin_fma(a[l], b[l], c[l]);
  return r;
#endif
#else
  return a * b + c;
#endif
}
BITE_SIMD_INLINE v4d v4_add(v4d a, v4d b) { return a + b; }
BITE_SIMD_INLINE v4d v4_mul(v4d a, v4d b) { return a * b; }
BITE_SIMD_INLINE v4d v4_make(double a, double b, double c, double d) { return v4d{a, b, c, d}; }
#else
struct v4d {
  double l[4];
  double& operator[](size_t i) { return l[i]; }
  double operator[](size_t i) const { return l[i]; }
};
inline v4d v4_set1(double x) { return v4d{{x, x, x, x}}; }
inline v4d v4_madd(v4d a, v4d b, v4d c) {
  for (int i = 0; i < 4; ++i) c.l[i] = madd(a.l[i], b.l[i], c.l[i]);
  return c;
}
inline v4d v4_add(v4d a, v4d b) {
  for (int i = 0; i < 4; ++i) a.l[i] += b.l[i];
  return a;
}
inline v4d v4_make(double a, double b, double c, double d) { return v4d{{a, b, c, d}}; }
inline v4d v4_mul(v4d a, v4d b) {
  for (int i = 0; i < 4; ++i) a.l[i] *= b.l[i];
  return a;
}
#endif
/// Four consecutive doubles (may read up to three past the last one used: the value store is padded)
BITE_SIMD_INLINE v4d v4_load(const double* p) {
  v4d r;
  std::memcpy(&r, p, sizeof r);
  return r;
}
BITE_SIMD_INLINE void v4_store(double* p, v4d v) { std::memcpy(p, &v, sizeof v); }
/// dot4_madd's final (s0 + s1) + (s2 + s3) of four rows, lane r from S_r
BITE_SIMD_INLINE v4d v4_sum4(v4d S0, v4d S1, v4d S2, v4d S3) {
  const v4d lo = v4_make(S0[0] + S0[1], S1[0] + S1[1], S2[0] + S2[1], S3[0] + S3[1]);
  const v4d hi = v4_make(S0[2] + S0[3], S1[2] + S1[3], S2[2] + S2[3], S3[2] + S3[3]);
  return v4_add(lo, hi);
}

/// Calls f.template operator()<FI, FJ, FK, FL>() for shape key = ((i * 3 + j) * 3 + k) * 3 + l, each index
/// selecting a dimension 1, 3 or 5 (one jump table).
template <class F>
inline void dispatch_shape(size_t key, F& f) {
#define BITE_SJK_L(i, j, k, l) \
  case ((i * 3 + j) * 3 + k) * 3 + l: f.template operator()<2 * i + 1, 2 * j + 1, 2 * k + 1, 2 * l + 1>(); break;
#define BITE_SJK_K(i, j, k) BITE_SJK_L(i, j, k, 0) BITE_SJK_L(i, j, k, 1) BITE_SJK_L(i, j, k, 2)
#define BITE_SJK_J(i, j) BITE_SJK_K(i, j, 0) BITE_SJK_K(i, j, 1) BITE_SJK_K(i, j, 2)
#define BITE_SJK_I(i) BITE_SJK_J(i, 0) BITE_SJK_J(i, 1) BITE_SJK_J(i, 2)
  switch (key) {
    BITE_SJK_I(0)
    BITE_SJK_I(1)
    BITE_SJK_I(2)
    default: break;
  }
#undef BITE_SJK_I
#undef BITE_SJK_J
#undef BITE_SJK_K
#undef BITE_SJK_L
}

/// What the kernels need of ket pair q, built once per contraction: block offset cum[q], first functions of its
/// shells, shape (kshape). The screening pass copies the records of the kets that pass, so a kernel reads one
/// record instead of the pair, the shell offsets and cum (a dependent chain right after the shape jump).
struct KetRec {
  uint32_t cq, ok, ol, shape;
};

/// One bra row of the single-density in-memory path (see row_one): everything the ket loop reads, resolved once
/// per row instead of through the contraction's captures per quartet.
struct RowCtx {
  const double* v0;         // stored values of the row; ket block q at v0 + f_p * cum[q]
  const KetRec* krec;       // ket pair q: cum[q], first functions, shape
  const PairIJ* pairs;      // kept shell pairs
  const double* qv;         // Schwarz factors of the pairs
  const double* Dpair;      // screening: Dmax of the ket pair (J)
  const double* Mp;         // screening: max(Dmax[i][k], Dmax[j][k]) per shell k (K)
  double qp, wb, tau;       // bra Schwarz factor, bra density bound (J), threshold
  bool scr, wantJ, wantK;
  const double* Dp;         // pair-packed density
  double* Jacc;             // pair-packed J accumulator of the chunk
  size_t cp;                // cum[p]
  const double* D;          // density (n x n)
  double* Kacc;             // K accumulator of the chunk (n x n)
  size_t n, oi, oj;         // nbf, first function of the bra shells
  KetRec* keep;             // scratch: the kets of the row that pass the screening test
  size_t* touched;          // raised to the end (cum) of the last ket block that ran (contract_impl's write extent)
};

/// Functions of a ket block of compiled shape kshape (= dimensions r * c, shape (r / 2) * 3 + c / 2)
constexpr unsigned char kShapeSize[9] = {1, 3, 5, 3, 9, 15, 5, 15, 25};

/// Kets q, q+1, ... of one bra row of shape FI x FJ, up to `end` or the first ket whose shape is not compiled
/// (kshape 255); returns where it stopped. kshape[q] = shape(rows) * 3 + shape(cols) of ket pair q. One symmetric
/// density, values in memory. Exactly the arithmetic of contract_impl's compiled-shape quartet update for density 0
/// (bit-identical): the same operations on every accumulator in the same order, with independent accumulators in
/// the lanes of four-double vectors (J: the four partial sums of the dot product, four bra rows' sums at a time, the
/// column sums over c d; K: K[a][d], K[b][d] over d, K[a][c], K[b][c] over c). The screening test runs over the
/// whole ket range first (no branch per ket; four kets at a time in vector lanes, the same comparisons per lane)
/// and the kernels over the records of the kets that pass; r.scr is false for a row whose kets all pass (then no
/// test at all). The row data is resolved once per row and the ket shape switch is a jump per quartet into
/// kernels inlined here.
template <size_t FI, size_t FJ>
BITE_SIMD_INLINE size_t row_one_body(const RowCtx& r, const unsigned char* kshape, size_t q, size_t end) {
  constexpr size_t FP = FI * FJ;
  const bool scr = r.scr, wantJ = r.wantJ, wantK = r.wantK;
  const double qp = r.qp, wb = r.wb, tau = r.tau;
  const size_t n = r.n, oi = r.oi, oj = r.oj;
  const double* const Db = wantJ ? r.Dp + r.cp : nullptr;
  double* const Jb = wantJ ? r.Jacc + r.cp : nullptr;
  const double* const Dd = r.D;
  double* const Ka = r.Kacc;
  auto quartet = [&]<size_t FK, size_t FL>(const KetRec& kr) BITE_SJK_ALWAYS_INLINE {
    constexpr size_t SKL = FK * FL;
    const size_t ok = kr.ok, ol = kr.ol, cq = kr.cq;  // screened by the caller
    const double* v = r.v0 + FP * cq;
    if (wantJ) {
      const double* Dk = r.Dp + cq;
      double* Jk = r.Jacc + cq;
      // J[a][b] += sum_cd (ab|cd) D[c][d] (dot4_madd's order) for four bra rows at a time, the row sums in lanes;
      // J[c][d] += sum_ab (ab|cd) D[a][b] in order of ab, lanes over cd
      constexpr size_t NF = SKL / 4, NT = (SKL + 3) / 4, TL = SKL - 4 * NF;
      v4d dk[NF > 0 ? NF : 1], dkt[TL > 0 ? TL : 1];
      for (size_t t = 0; t < NF; ++t) dk[t] = v4_load(Dk + 4 * t);
      for (size_t i = 0; i < TL; ++i) dkt[i] = v4_make(Dk[4 * NF + i], 0.0, 0.0, 0.0);
      // dot4_madd<SKL> (SKL >= 4) in the lanes of S: s0 .. s3 with the tail in s0 (x and D lanes 1-3 zero: adds
      // 0 * 0 = +0 to partial sums that are never -0, so they are unchanged, also for a non-finite density)
      auto dotv = [&](const double* row) BITE_SJK_ALWAYS_INLINE {
        v4d S = v4_set1(0.0);
        for (size_t t = 0; t < NF; ++t) S = v4_madd(v4_load(row + 4 * t), dk[t], S);
        for (size_t i = 0; i < TL; ++i) S = v4_madd(v4_make(row[4 * NF + i], 0.0, 0.0, 0.0), dkt[i], S);
        return S;
      };
      if constexpr (SKL == 1) {
        double tj = 0.0;
        const v4d d0 = v4_set1(Dk[0]);
        size_t ab = 0;
        for (; ab + 4 <= FP; ab += 4) {
          v4_store(Jb + ab, v4_add(v4_load(Jb + ab), v4_mul(v4_load(v + ab), d0)));
          for (size_t i = 0; i < 4; ++i) tj = madd(v[ab + i], Db[ab + i], tj);
        }
        for (; ab < FP; ++ab) {
          Jb[ab] += v[ab] * Dk[0];
          tj = madd(v[ab], Db[ab], tj);
        }
        Jk[0] += tj;
      } else if constexpr (SKL < 4) {
        v4d tj = v4_set1(0.0);
        const v4d d0 = v4_set1(Dk[0]), d1 = v4_set1(Dk[1]), d2 = v4_set1(Dk[2]);
        size_t ab = 0;
        for (; ab + 4 <= FP; ab += 4) {
          const double* x = v + ab * 3;
          v4d s = v4_mul(v4_make(x[0], x[3], x[6], x[9]), d0);
          s = v4_madd(v4_make(x[1], x[4], x[7], x[10]), d1, s);
          s = v4_madd(v4_make(x[2], x[5], x[8], x[11]), d2, s);
          v4_store(Jb + ab, v4_add(v4_load(Jb + ab), s));
          for (size_t i = 0; i < 4; ++i) tj = v4_madd(v4_load(x + 3 * i), v4_set1(Db[ab + i]), tj);
        }
        for (; ab < FP; ++ab) {
          const double* row = v + ab * 3;
          Jb[ab] += dot4_madd<3>(row, Dk);
          tj = v4_madd(v4_load(row), v4_set1(Db[ab]), tj);
        }
        for (size_t cd = 0; cd < 3; ++cd) Jk[cd] += tj[cd];
      } else {
        v4d tj[NT];
        for (size_t t = 0; t < NT; ++t) tj[t] = v4_set1(0.0);
        auto col = [&](const double* row, double dab) BITE_SJK_ALWAYS_INLINE {
          const v4d d = v4_set1(dab);
          for (size_t t = 0; t < NT; ++t) tj[t] = v4_madd(v4_load(row + 4 * t), d, tj[t]);
        };
        size_t ab = 0;
        for (; ab + 4 <= FP; ab += 4) {
          const double* row = v + ab * SKL;
          const v4d S0 = dotv(row), S1 = dotv(row + SKL), S2 = dotv(row + 2 * SKL), S3 = dotv(row + 3 * SKL);
          for (size_t i = 0; i < 4; ++i) col(row + i * SKL, Db[ab + i]);
          v4_store(Jb + ab, v4_add(v4_load(Jb + ab), v4_sum4(S0, S1, S2, S3)));
        }
        for (; ab < FP; ++ab) {
          const double* row = v + ab * SKL;
          const v4d S = dotv(row);
          col(row, Db[ab]);
          Jb[ab] += (S[0] + S[1]) + (S[2] + S[3]);
        }
        for (size_t cd = 0; cd < SKL; ++cd) Jk[cd] += tj[cd / 4][cd % 4];
      }
    }
    if (!wantK) return;
    double dac[FI][FK], dad[FI][FL], dbc[FJ][FK], dbd[FJ][FL];
    for (size_t a = 0; a < FI; ++a) {
      for (size_t cc = 0; cc < FK; ++cc) dac[a][cc] = Dd[(oi + a) * n + ok + cc];
      for (size_t dd = 0; dd < FL; ++dd) dad[a][dd] = Dd[(oi + a) * n + ol + dd];
    }
    for (size_t b = 0; b < FJ; ++b) {
      for (size_t cc = 0; cc < FK; ++cc) dbc[b][cc] = Dd[(oj + b) * n + ok + cc];
      for (size_t dd = 0; dd < FL; ++dd) dbd[b][dd] = Dd[(oj + b) * n + ol + dd];
    }
    constexpr size_t NL = (FL + 3) / 4, NK = (FK + 3) / 4;
    // K[a][d], K[b][d]: lanes over d (FL > 1), scalar for FL = 1
    v4d kadv[FI][NL], kbdv[FJ][NL];
    double kad1[FI] = {}, kbd1[FJ] = {};
    // K[a][c], K[b][c]: lanes over c (FK > 1), scalar for FK = 1
    v4d kacv[FI][NK], kbcv[FJ][NK];
    double kac1[FI] = {}, kbc1[FJ] = {};
    for (size_t a = 0; a < FI; ++a)
      for (size_t t = 0; t < NL; ++t) kadv[a][t] = v4_set1(0.0);
    for (size_t b = 0; b < FJ; ++b)
      for (size_t t = 0; t < NL; ++t) kbdv[b][t] = v4_set1(0.0);
    for (size_t a = 0; a < FI; ++a)
      for (size_t t = 0; t < NK; ++t) kacv[a][t] = v4_set1(0.0);
    for (size_t b = 0; b < FJ; ++b)
      for (size_t t = 0; t < NK; ++t) kbcv[b][t] = v4_set1(0.0);
    for (size_t a = 0; a < FI; ++a)
      for (size_t b = 0; b < FJ; ++b) {
        const double* vab = v + (a * FJ + b) * SKL;
        for (size_t cc = 0; cc < FK; ++cc) {
          if constexpr (FL == 1) {
            const double x = vab[cc];
            kbd1[b] = madd(x, dac[a][cc], kbd1[b]);  // K[b][d] += (ab|cd) D[a][c]
            kad1[a] = madd(x, dbc[b][cc], kad1[a]);  // K[a][d] += (ab|cd) D[b][c]
          } else {
            const v4d xac = v4_set1(dac[a][cc]), xbc = v4_set1(dbc[b][cc]);
            for (size_t t = 0; t < NL; ++t) {
              const v4d x = v4_load(vab + cc * FL + 4 * t);
              kbdv[b][t] = v4_madd(x, xac, kbdv[b][t]);
              kadv[a][t] = v4_madd(x, xbc, kadv[a][t]);
            }
          }
        }
        if constexpr (FK == 1) {
          double sac = 0.0, sbc = 0.0;
          for (size_t dd = 0; dd < FL; ++dd) {
            const double x = vab[dd];
            sac = madd(x, dbd[b][dd], sac);  // K[a][c] += (ab|cd) D[b][d]
            sbc = madd(x, dad[a][dd], sbc);  // K[b][c] += (ab|cd) D[a][d]
          }
          kac1[a] += sac;
          kbc1[b] += sbc;
        } else {
          for (size_t t = 0; t < NK; ++t) {
            v4d sac = v4_set1(0.0), sbc = v4_set1(0.0);
            for (size_t dd = 0; dd < FL; ++dd) {
              v4d x;
              for (size_t l = 0; l < 4; ++l) x[l] = 4 * t + l < FK ? vab[(4 * t + l) * FL + dd] : 0.0;
              sac = v4_madd(x, v4_set1(dbd[b][dd]), sac);
              sbc = v4_madd(x, v4_set1(dad[a][dd]), sbc);
            }
            kacv[a][t] = v4_add(kacv[a][t], sac);
            kbcv[b][t] = v4_add(kbcv[b][t], sbc);
          }
        }
      }
    auto kac = [&](size_t a, size_t cc) { return FK == 1 ? kac1[a] : kacv[a][cc / 4][cc % 4]; };
    auto kbc = [&](size_t b, size_t cc) { return FK == 1 ? kbc1[b] : kbcv[b][cc / 4][cc % 4]; };
    auto kad = [&](size_t a, size_t dd) { return FL == 1 ? kad1[a] : kadv[a][dd / 4][dd % 4]; };
    auto kbd = [&](size_t b, size_t dd) { return FL == 1 ? kbd1[b] : kbdv[b][dd / 4][dd % 4]; };
    for (size_t a = 0; a < FI; ++a) {
      double* Kr = Ka + (oi + a) * n;
      for (size_t cc = 0; cc < FK; ++cc) Kr[ok + cc] += kac(a, cc);
      for (size_t dd = 0; dd < FL; ++dd) Kr[ol + dd] += kad(a, dd);
    }
    for (size_t b = 0; b < FJ; ++b) {
      double* Kr = Ka + (oj + b) * n;
      for (size_t cc = 0; cc < FK; ++cc) Kr[ok + cc] += kbc(b, cc);
      for (size_t dd = 0; dd < FL; ++dd) Kr[ol + dd] += kbd(b, dd);
    }
  };
  auto one_ket = [&](const KetRec& k) BITE_SJK_ALWAYS_INLINE {
    switch (k.shape) {
      case 0: quartet.template operator()<1, 1>(k); break;
      case 1: quartet.template operator()<1, 3>(k); break;
      case 2: quartet.template operator()<1, 5>(k); break;
      case 3: quartet.template operator()<3, 1>(k); break;
      case 4: quartet.template operator()<3, 3>(k); break;
      case 5: quartet.template operator()<3, 5>(k); break;
      case 6: quartet.template operator()<5, 1>(k); break;
      case 7: quartet.template operator()<5, 3>(k); break;
      case 8: quartet.template operator()<5, 5>(k); break;
      default: break;
    }
  };
  // the end of the last ket block that ran: the chunk's J writes stay below it (kets run in increasing order)
  auto touch = [&](const KetRec& last) BITE_SJK_ALWAYS_INLINE {
    *r.touched = std::max<size_t>(*r.touched, static_cast<size_t>(last.cq) + kShapeSize[last.shape]);
  };
  size_t e = q;
  if (!scr) {
    for (; e < end && kshape[e] != 255; ++e) one_ket(r.krec[e]);
    if (e > q) touch(r.krec[e - 1]);
    return e;
  }
  // the screening test of the per-quartet path, for every ket first, then the kernels for the kets that pass
  KetRec* const keep = r.keep;
  size_t nk = 0;
  size_t stop = e;
  while (stop < end && kshape[stop] != 255) ++stop;
#if defined(__clang__) || defined(__GNUC__)
  {
    // per lane exactly the scalar test below (std::max(a, b) = a < b ? b : a, std::min(1, w) = w < 1 ? w : 1,
    // qp * qv first): the same decisions, also for NaN
    const v4d vwb = v4_set1(wb), vqp = v4_set1(qp), one = v4_set1(1.0), vtau = v4_set1(tau);
    for (; e + 4 <= stop; e += 4) {
      v4d w = v4_set1(0.0);
      if (wantJ) {
        const v4d dp = v4_load(r.Dpair + e);
        w = vwb < dp ? dp : vwb;
      }
      if (wantK) {
        const PairIJ k0 = r.pairs[e], k1 = r.pairs[e + 1], k2 = r.pairs[e + 2], k3 = r.pairs[e + 3];
        const v4d mi = v4_make(r.Mp[k0.i], r.Mp[k1.i], r.Mp[k2.i], r.Mp[k3.i]);
        const v4d mj = v4_make(r.Mp[k0.j], r.Mp[k1.j], r.Mp[k2.j], r.Mp[k3.j]);
        w = w < mi ? mi : w;
        w = w < mj ? mj : w;
      }
      const v4d t = vqp * v4_load(r.qv + e) * (w < one ? w : one);
      const auto fail = t < vtau;
      for (size_t l = 0; l < 4; ++l) {
        keep[nk] = r.krec[e + l];
        nk += fail[l] ? 0 : 1;
      }
    }
  }
#endif
  for (; e < stop; ++e) {
    const PairIJ ket = r.pairs[e];
    double w = 0.0;
    if (wantJ) w = std::max(wb, r.Dpair[e]);
    if (wantK) w = std::max(std::max(w, r.Mp[ket.i]), r.Mp[ket.j]);
    keep[nk] = r.krec[e];
    nk += qp * r.qv[e] * std::min(1.0, w) < tau ? 0 : 1;
  }
  for (size_t i = 0; i < nk; ++i) one_ket(keep[i]);
  if (nk > 0) touch(keep[nk - 1]);
  return e;
}

template <size_t FI, size_t FJ>
size_t row_one(const RowCtx& r, const unsigned char* kshape, size_t q, size_t end) {
  return row_one_body<FI, FJ>(r, kshape, q, end);
}

using RowOne = size_t (*)(const RowCtx&, const unsigned char*, size_t, size_t);
/// row_one for bra shape key i * 3 + j (dimension 2 i + 1 by 2 j + 1)
constexpr std::array<RowOne, 9> kRowOne = {&row_one<1, 1>, &row_one<1, 3>, &row_one<1, 5>, &row_one<3, 1>, &row_one<3, 3>,
                                           &row_one<3, 5>, &row_one<5, 1>, &row_one<5, 3>, &row_one<5, 5>};

#if BITE_SJK_AVX512
/// row_one compiled for AVX-512 (x86-64-v4): 32 vector registers, at most 256-bit vectors (no 512-bit clock
/// penalty). The same source and operations, so the results are bit-identical to row_one.
template <size_t FI, size_t FJ>
BITE_SJK_TARGET_V4 size_t row_one_v4(const RowCtx& r, const unsigned char* kshape, size_t q, size_t end) {
  return row_one_body<FI, FJ>(r, kshape, q, end);
}
constexpr std::array<RowOne, 9> kRowOneV4 = {&row_one_v4<1, 1>, &row_one_v4<1, 3>, &row_one_v4<1, 5>,
                                             &row_one_v4<3, 1>, &row_one_v4<3, 3>, &row_one_v4<3, 5>,
                                             &row_one_v4<5, 1>, &row_one_v4<5, 3>, &row_one_v4<5, 5>};

/// AVX-512 F/CD/BW/DQ/VL (x86-64-v4) on this CPU with their register state enabled by the OS (CPUID leaf 7,
/// XCR0 bits 1, 2, 5-7)
bool cpu_x86_64_v4() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;  // OSXSAVE
  unsigned lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  (void)hi;
  if ((lo & 0xE6u) != 0xE6u) return false;
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
  const unsigned need = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
  return (b & need) == need;
}
#endif

/// The row_one table for this CPU (the AVX-512 clones where the CPU has them; same results)
const RowOne* row_one_table() {
#if BITE_SJK_AVX512
  static const bool v4 = cpu_x86_64_v4();
  if (v4) return kRowOneV4.data();
#endif
  return kRowOne.data();
}


/// Streamed values of one contraction chunk: values lo .. hi-1 are in buf (counted in m.held while alive).
struct ValueWindow {
  const StoredJK::Impl& m;
  std::vector<double> buf;
  uint64_t lo = 0, hi = 0;
  std::ifstream f;
  explicit ValueWindow(const StoredJK::Impl& impl) : m(impl) {}
  ~ValueWindow() { m.held -= buf.size() * sizeof(double); }
};

/// OrderedFold (drivers/contracted_detail.hpp) restricted to the parts of each chunk buffer that the chunk wrote
/// (handed in with the buffer, [begin, end) in doubles). The folder adds only those parts and clears them behind
/// itself, so a buffer is all zero whenever it is handed out and needs no clearing pass of its own. Outside the
/// parts a buffer holds exact zeros, and adding +0.0 never changes the target (it starts at +0.0, and a
/// round-to-nearest sum is -0.0 only if both terms are): bit-identical to folding whole buffers, at the traffic of
/// the parts (about half of the buffer on the P1_test molecule with a full density, nearly nothing for a small
/// difference density).
class PartFold {
 public:
  using Part = std::pair<size_t, size_t>;
  PartFold(size_t nchunks, size_t len, double* target)
      : len_(len), target_(target), parts_(nchunks), slot_(nchunks, nullptr) {}

  /// An all-zero buffer of len doubles (a new one is allocated outside the lock, see OrderedFold::acquire).
  double* acquire() {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        double* b = free_.back();
        free_.pop_back();
        return b;
      }
    }
    auto fresh = std::make_unique<double[]>(len_);  // value-initialised: zero
    double* b = fresh.get();
    std::lock_guard<std::mutex> lk(m_);
    store_.push_back(std::move(fresh));
    return b;
  }

  /// Hands in the finished buffer of chunk c and the parts of it the chunk wrote (every other double of buf is
  /// +0.0); as OrderedFold::submit (one folder at a time, chunk order).
  void submit(size_t c, double* buf, std::vector<Part>&& parts) {
    std::unique_lock<std::mutex> lk(m_);
    parts_[c] = std::move(parts);
    slot_[c] = buf;
    if (folding_) return;
    folding_ = true;
    while (next_ < slot_.size() && slot_[next_] != nullptr) {
      double* src = slot_[next_];
      const std::vector<Part> todo = std::move(parts_[next_]);
      lk.unlock();
      for (const Part& pt : todo)
        for (size_t i = pt.first; i < pt.second; ++i) {
          target_[i] += src[i];
          src[i] = 0.0;
        }
      lk.lock();
      free_.push_back(src);
      slot_[next_] = nullptr;
      ++next_;
    }
    folding_ = false;
  }

 private:
  size_t len_;
  double* target_;
  std::vector<std::vector<Part>> parts_;  // of the submitted chunks not folded yet
  std::mutex m_;
  std::vector<double*> slot_;
  size_t next_ = 0;
  bool folding_ = false;
  std::vector<std::unique_ptr<double[]>> store_;
  std::vector<double*> free_;
};
}  // namespace

// Fixed accumulation orders per mode: bit-identical per thread count.
static void contract_impl(const StoredJK::Impl& m, size_t ndens, const double* D, double* J, double* K,
                          const ExecOptions& opt) {
  const Shells O(m.basis);
  const size_t n = O.nbf, n2 = n * n;
  require_ptr(D, ndens * n2, "density");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || (!wantJ && !wantK)) return;
  const int nt = opt.nthreads;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;

  const JKDensityParts densities(D, ndens, n, wantK && opt.nonsymmetric_k);
  const size_t ndk = densities.count;
  const auto& Ds = densities.values;
  const size_t ns = O.size();
  std::vector<double> Dmax(scr ? ns * ns : 0, 0.0);
  if (scr)
    parallel_for(ns, nt, [&](size_t I, ThreadState&) {
      for (size_t Jn = 0; Jn < ns; ++Jn) {
        double w = 0.0;
        for (size_t d = 0; d < ndk; ++d)
          for (size_t a = 0; a < O.dim[I]; ++a) {
            const double* row = Ds.data() + d * n2 + (O.v[I].offset + a) * n + O.v[Jn].offset;
            for (size_t b = 0; b < O.dim[Jn]; ++b) w = std::max(w, std::fabs(row[b]));
          }
        Dmax[I * ns + Jn] = w;
      }
    });
  // screening lookups: per bra row Mp[k] = max(Dmax[i][k], Dmax[j][k]) and per pair Dpair[q] = Dmax[k.i][k.j]
  std::vector<double> Dpair;
  if (scr && wantJ) {
    Dpair.resize(m.pairs.size());
    for (size_t q = 0; q < m.pairs.size(); ++q) Dpair[q] = Dmax[m.pairs[q].i * ns + m.pairs[q].j];
  }
  const double density_bound = scr ? std::min(1.0, *std::max_element(Dmax.begin(), Dmax.end())) : 1.0;
  const bool shorten_prefix = scr && (density_bound < 1.0 || tau > m.tau_b);

  // Keep the Schwarz order and group adjacent ket blocks of the same shape. Every bra row is
  // a prefix of this list, so the boundaries need to be found only once per contraction.
  struct KetRun {
    size_t end, rows, cols;
  };
  std::vector<KetRun> ket_runs;
  for (size_t q = 0; q < m.pairs.size(); ++q) {
    const auto pair = m.pairs[q];
    const size_t rows = O.dim[pair.i], cols = O.dim[pair.j];
    if (!ket_runs.empty() && ket_runs.back().rows == rows && ket_runs.back().cols == cols)
      ket_runs.back().end = q + 1;
    else
      ket_runs.push_back({q + 1, rows, cols});
  }

  // One symmetric density with the values in memory: rows of compiled shapes go through row_one (same arithmetic).
  // shortcut: several densities, non-symmetric ones and streamed values keep the per-run kernels below
  // (KetRec holds cum and function offsets in 32 bits: always true for a store that fits in memory)
  const bool one = m.file.empty() && ndens == 1 && ndk == 1 && m.cum.back() <= UINT32_MAX && n <= UINT32_MAX;
  const RowOne* const row_fns = one ? row_one_table() : nullptr;
  std::vector<unsigned char> kshape(one ? m.pairs.size() : 0);
  for (size_t q = 0; q < kshape.size(); ++q) {
    const size_t r = O.dim[m.pairs[q].i], c = O.dim[m.pairs[q].j];
    const bool compiled = (r == 1 || r == 3 || r == 5) && (c == 1 || c == 3 || c == 5);
    kshape[q] = compiled ? static_cast<unsigned char>((r / 2) * 3 + c / 2) : 255;
  }
  std::vector<KetRec> krec(kshape.size());
  for (size_t q = 0; q < krec.size(); ++q)
    krec[q] = KetRec{static_cast<uint32_t>(m.cum[q]), static_cast<uint32_t>(O.v[m.pairs[q].i].offset),
                     static_cast<uint32_t>(O.v[m.pairs[q].j].offset), kshape[q]};

  // fixed chunks of whole bra rows, from the stored sizes only (thread-count and density independent)
  // shortcut: a chunk is at least one bra row (coarse balance if a few rows dominate), split rows if needed
  const size_t np = m.pairs.size();
  std::vector<double> rowcost(np);
  for (size_t p = 0; p < np; ++p) rowcost[p] = 1.0 + static_cast<double>(m.rowoff[p + 1] - m.rowoff[p]);
  const std::vector<size_t> bounds = fixed_chunks(rowcost, std::min<size_t>(np, 128));
  const size_t nch = bounds.size() - 1;

  // new J: accumulated in pair-packed layout (pair p at cum[p], a*dj+b), S = sum f_p doubles per density
  const size_t S = static_cast<size_t>(m.cum.back());
  std::vector<double> Dp;
  if (wantJ) {
    Dp.resize(ndens * S);
    for (size_t d = 0; d < ndens; ++d)
      for (size_t p = 0; p < np; ++p) {
        const size_t di = O.dim[m.pairs[p].i], dj = O.dim[m.pairs[p].j];
        const double* src = Ds.data() + d * n2 + O.v[m.pairs[p].i].offset * n + O.v[m.pairs[p].j].offset;
        double* dst = Dp.data() + d * S + m.cum[p];
        for (size_t a = 0; a < di; ++a)
          for (size_t b = 0; b < dj; ++b) dst[a * dj + b] = src[a * n + b];
      }
  }
  const size_t lenJ = wantJ ? ndens * S : 0, lenK = wantK ? ndk * n2 : 0;

  // Ket prefix of every bra row: the stored one, shortened where even the largest density weight cannot pass
  // the screening test (the ket factors decrease along the prefix, so the dropped tail would fail every test).
  std::vector<size_t> row_end(np);
  for (size_t p = 0; p < np; ++p) {
    size_t end = static_cast<size_t>(m.nq[p]);
    if (shorten_prefix && end != 0) {
      auto possible = [&](double qk) { return !(m.q[p] * qk * density_bound < tau); };
      if (!possible(m.q[end - 1])) {
        const auto it = std::partition_point(m.q.begin(), m.q.begin() + static_cast<std::ptrdiff_t>(end), possible);
        end = static_cast<size_t>(it - m.q.begin());
      }
    }
    row_end[p] = end;
  }
  std::vector<double> acc(lenJ + lenK, 0.0);
  PartFold fold(nch, lenJ + lenK, acc.data());
  std::mutex wmtx;
  std::condition_variable wcv;
  std::vector<char> finished(nch, 0);
  size_t folded = 0;
  bool aborted = false;
  // streaming: each running chunk reads its blocks through a window of at most cap doubles, so at most
  // nt_run * cap <= buffer_bytes of values are in memory; fewer threads if the buffer is small
  const bool stream = !m.file.empty();
  int nt_run = nt;
  uint64_t cap = 0;
  if (stream) {
    const size_t per = m.buffer_bytes / sizeof(double), mb = std::max<size_t>(1, m.max_block());
    nt_run = static_cast<int>(std::clamp<size_t>(per / mb, 1, static_cast<size_t>(drv::resolve_threads(nt))));
    cap = per / static_cast<size_t>(nt_run);
    m.held = 0;
    m.peak = 0;
  }
  // window on the chunks started ahead of the in-order fold (decides only WHEN a chunk runs): at most buffer_bytes
  // of chunk buffers as in build_jk, and at most 16 MiB of them or two chunks per thread (the larger), so that fast
  // (screened) chunks do not run far ahead of the fold and each take a fresh buffer; small buffers (small bases)
  // are not held back (with two chunks per thread alone, J of water cc-pVTZ at 8 threads took 1.26 times as long)
  const size_t buf_bytes = std::max<size_t>(1, (lenJ + lenK) * sizeof(double));
  const size_t ahead =
      std::max<size_t>(2 * static_cast<size_t>(drv::resolve_threads(nt_run)), (size_t{16} << 20) / buf_bytes);
  const size_t window = std::clamp<size_t>(opt.buffer_bytes / buf_bytes, 1, ahead);
  auto chunk_body = [&](size_t c) {
    ValueWindow win(m);
    // block (p, q) of this chunk; streaming reads whole blocks from (p, q) on, in file order, when it is not in the window
    auto values = [&](size_t p, size_t q) -> const double* {
      const uint64_t off = m.rowoff[p] + (m.cum[p + 1] - m.cum[p]) * m.cum[q];
      if (!stream) return m.val.get() + off;
      if (off >= win.lo && off + m.block(p, q) <= win.hi) return win.buf.data() + (off - win.lo);
      const size_t pe = bounds[c + 1];
      if (win.buf.empty()) {
        win.buf.resize(static_cast<size_t>(std::min<uint64_t>(cap, m.rowoff[pe] - off)));
        const size_t now = m.held += win.buf.size() * sizeof(double);
        size_t pk = m.peak.load();
        while (pk < now && !m.peak.compare_exchange_weak(pk, now)) {
        }
        win.f.open(m.file, std::ios::binary);
      }
      size_t pp = p, qq = q;
      const uint64_t n = m.take_blocks(pp, qq, pe, win.buf.size());
      if (!win.f.seekg(static_cast<std::streamoff>(m.val_off + off * sizeof(double))) ||
          !win.f.read(reinterpret_cast<char*>(win.buf.data()), static_cast<std::streamsize>(n * sizeof(double))))
        throw std::runtime_error("bite::StoredJK::contract: read failed: " + m.file.string());
      win.lo = off;
      win.hi = off + n;
      return win.buf.data();
    };
    double* buf = fold.acquire();
    std::vector<double> Mp(scr && wantK ? ns : 0);
    // row_one's list of passing kets, as long as the longest ket prefix of the chunk's rows (not initialised;
    // nothing allocated when every row is screened out)
    std::unique_ptr<KetRec[]> keep;
    if (one) {
      size_t longest = 0;
      for (size_t p = bounds[c]; p < bounds[c + 1]; ++p) longest = std::max(longest, row_end[p]);
      if (longest > 0) keep.reset(new KetRec[longest]);
    }
    // what the chunk writes: J of the ket blocks below jk_hi and of the bra pairs jb_lo .. jb_hi - 1 (of the rows
    // in which a quartet ran), K in the rows of those rows' bra shells (krow; all columns)
    size_t jk_hi = 0, jb_lo = SIZE_MAX, jb_hi = 0;
    std::vector<char> krow(wantK ? n : 0);
    for (size_t p = bounds[c]; p < bounds[c + 1]; ++p) {
      const size_t end = row_end[p];
      if (end == 0) continue;  // no ket can pass the screening test
      const PairIJ bra = m.pairs[p];
      const size_t I = bra.i, Jn = bra.j, di = O.dim[I], dj = O.dim[Jn];
      const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, fp = di * dj;
      double wb = 0.0;
      size_t touched = 0;  // end (cum) of the last ket block that ran in this row; 0: none ran
      if (scr) {
        if (wantJ) wb = Dmax[I * ns + Jn];
        for (size_t k = 0; k < Mp.size(); ++k) Mp[k] = std::max(Dmax[I * ns + k], Dmax[Jn * ns + k]);
      }
      // FI != 0: bra shape FI x FJ and ket shape FK x FL (s, p and spherical d shells) are compile-time
      // constants. The block's J and K contributions are summed in local (register / stack) accumulators
      // and added to the chunk buffer once per block, with the density pieces gathered once per block;
      // products are fused where the target has FMA. That is another summation order and rounding than
      // the general path (~1e-16 relative). FI == 0: general path
      // (build_jk's per-element update), with the last ket dimension fixed when FL != 0.
      auto quartet = [&]<size_t FI, size_t FJ, size_t FK, size_t FL>(size_t q) {
        const PairIJ ket = m.pairs[q];
        if (scr) {
          double w = 0.0;
          if (wantJ) w = std::max(wb, Dpair[q]);
          if (wantK) w = std::max(std::max(w, Mp[ket.i]), Mp[ket.j]);
          if (m.q[p] * m.q[q] * std::min(1.0, w) < tau) return;
        }
        touched = std::max(touched, static_cast<size_t>(m.cum[q + 1]));
        const size_t Kn = ket.i, Ln = ket.j, dk = O.dim[Kn], dl = FL ? FL : O.dim[Ln];
        const size_t ok = O.v[Kn].offset, ol = O.v[Ln].offset, skl = dk * dl;
        // in memory: the address inline (no call per quartet, which would spill the live FP registers)
        const double* v = stream ? values(p, q) : m.val.get() + (m.rowoff[p] + fp * m.cum[q]);
        if constexpr (FI != 0) {
          constexpr size_t FP = FI * FJ, SKL = FK * FL;
          if (wantJ)
            for (size_t d = 0; d < ndens; ++d) {
              const double* Db = Dp.data() + d * S + m.cum[p];
              const double* Dk = Dp.data() + d * S + m.cum[q];
              double* Jb = buf + d * S + m.cum[p];
              double* Jk = buf + d * S + m.cum[q];
              double tj[SKL] = {};
              for (size_t ab = 0; ab < FP; ++ab) {
                const double* row = v + ab * SKL;
                const double dab = Db[ab];
                const double s = dot4_madd<SKL>(row, Dk);
                for (size_t cd = 0; cd < SKL; ++cd) tj[cd] = madd(row[cd], dab, tj[cd]);
                Jb[ab] += s;
              }
              for (size_t cd = 0; cd < SKL; ++cd) Jk[cd] += tj[cd];
            }
          if (!wantK) return;
          for (size_t d = 0; d < ndk; ++d) {
            const double* Dd = Ds.data() + d * n2;
            double* Ka = buf + lenJ + d * n2;
            double dac[FI][FK], dad[FI][FL], dbc[FJ][FK], dbd[FJ][FL];
            for (size_t a = 0; a < FI; ++a) {
              for (size_t cc = 0; cc < FK; ++cc) dac[a][cc] = Dd[(oi + a) * n + ok + cc];
              for (size_t dd = 0; dd < FL; ++dd) dad[a][dd] = Dd[(oi + a) * n + ol + dd];
            }
            for (size_t b = 0; b < FJ; ++b) {
              for (size_t cc = 0; cc < FK; ++cc) dbc[b][cc] = Dd[(oj + b) * n + ok + cc];
              for (size_t dd = 0; dd < FL; ++dd) dbd[b][dd] = Dd[(oj + b) * n + ol + dd];
            }
            double kac[FI][FK] = {}, kad[FI][FL] = {}, kbc[FJ][FK] = {}, kbd[FJ][FL] = {};
            for (size_t a = 0; a < FI; ++a)
              for (size_t b = 0; b < FJ; ++b) {
                const double* vab = v + (a * FJ + b) * SKL;
                for (size_t cc = 0; cc < FK; ++cc) {
                  double sac = 0.0, sbc = 0.0;
                  for (size_t dd = 0; dd < FL; ++dd) {
                    const double x = vab[cc * FL + dd];
                    sac = madd(x, dbd[b][dd], sac);// K[a][c] += (ab|cd) D[b][d]
                    sbc = madd(x, dad[a][dd], sbc);// K[b][c] += (ab|cd) D[a][d]
                    kbd[b][dd] = madd(x, dac[a][cc], kbd[b][dd]);// K[b][d] += (ab|cd) D[a][c]
                    kad[a][dd] = madd(x, dbc[b][cc], kad[a][dd]);// K[a][d] += (ab|cd) D[b][c]
                  }
                  kac[a][cc] += sac;
                  kbc[b][cc] += sbc;
                }
              }
            for (size_t a = 0; a < FI; ++a) {
              double* Kr = Ka + (oi + a) * n;
              for (size_t cc = 0; cc < FK; ++cc) Kr[ok + cc] += kac[a][cc];
              for (size_t dd = 0; dd < FL; ++dd) Kr[ol + dd] += kad[a][dd];
            }
            for (size_t b = 0; b < FJ; ++b) {
              double* Kr = Ka + (oj + b) * n;
              for (size_t cc = 0; cc < FK; ++cc) Kr[ok + cc] += kbc[b][cc];
              for (size_t dd = 0; dd < FL; ++dd) Kr[ol + dd] += kbd[b][dd];
            }
          }
          return;
        }
        // build_jk's update (jk_direct.cpp), on deg * (ab|cd) as stored
        if (wantJ)
          for (size_t d = 0; d < ndens; ++d) {  // J as matrix-vector products over the stored block
            const double* Db = Dp.data() + d * S + m.cum[p];
            const double* Dk = Dp.data() + d * S + m.cum[q];
            double* Jb = buf + d * S + m.cum[p];
            double* Jk = buf + d * S + m.cum[q];
            for (size_t ab = 0; ab < fp; ++ab) {
              const double* row = v + ab * skl;
              const double dab = Db[ab];
              const double s = dot4(row, Dk, skl);
              for (size_t cd = 0; cd < skl; ++cd) Jk[cd] += row[cd] * dab;
              Jb[ab] += s;
            }
          }
        if (!wantK) return;
        for (size_t d = 0; d < ndk; ++d) {
          const double* Dd = Ds.data() + d * n2;
          double* Ka = buf + lenJ + d * n2;
          for (size_t a = 0; a < di; ++a) {
            const size_t ia = oi + a;
            for (size_t b = 0; b < dj; ++b) {
              const size_t ib = oj + b;
              const double* vab = v + (a * dj + b) * skl;
              const double* Da = Dd + ia * n;
              const double* Db = Dd + ib * n;
              double* Kra = Ka + ia * n;
              double* Krb = Ka + ib * n;
              for (size_t cc = 0; cc < dk; ++cc) {
                const size_t kc = ok + cc;
                const double* vr = vab + cc * dl;
                const double dac = Da[kc], dbc = Db[kc];
                double sac = 0.0, sbc = 0.0;
                for (size_t dd = 0; dd < dl; ++dd) {
                  const double x = vr[dd];
                  sac += x * Db[ol + dd];   // K[a][c] += (ab|cd) D[b][d]
                  sbc += x * Da[ol + dd];   // K[b][c] += (ab|cd) D[a][d]
                  Krb[ol + dd] += x * dac;  // K[b][d] += (ab|cd) D[a][c]
                  Kra[ol + dd] += x * dbc;  // K[a][d] += (ab|cd) D[b][c]
                }
                Kra[kc] += sac;
                Krb[kc] += sbc;
              }
            }
          }
        }
      };
      // shortcut: one compiled kernel per quartet; in Schwarz order the ket shape changes every ~1.4 kets, so
      // the per-quartet set-up (screening test, kernel switch, D gathers, J / K updates) is a large part of
      // the small blocks. SIMD over several kets of one shape would need shape-sorted storage.
      // shape index of a dimension: 1, 3, 5 -> 0, 1, 2; anything else -> general path
      auto shape = [](size_t f) -> int { return f == 1 ? 0 : f == 3 ? 1 : f == 5 ? 2 : -1; };
      const int sb = shape(di) < 0 || shape(dj) < 0 ? -1 : shape(di) * 3 + shape(dj);
      RowCtx row{};
      // With J every ket's weight is w >= wb and the ket factors decrease along the row, so if the last ket passes
      // the test with wb, all do (products of non-negative numbers round monotonically; a NaN wb gives min(1, w)
      // = 1 everywhere): row_one then skips the test (the same kets run, bit-identical)
      const bool all_pass = wantJ && end > 0 && !(m.q[p] * m.q[end - 1] * std::min(1.0, wb) < tau);
      if (one && sb >= 0)
        row = RowCtx{m.val.get() + m.rowoff[p], krec.data(), m.pairs.data(), m.q.data(), Dpair.data(), Mp.data(),
                     m.q[p], wb, tau, scr && !all_pass, wantJ, wantK, Dp.data(), buf, static_cast<size_t>(m.cum[p]),
                     Ds.data(), buf + lenJ, n, oi, oj, keep.get(), &touched};
      size_t q = 0;
      for (const KetRun& run : ket_runs) {
        if (q == end) break;
        if (q >= run.end) continue;  // taken by row_one
        const size_t last = std::min(run.end, end);
        auto sweep = [&]<size_t FI, size_t FJ, size_t FK, size_t FL>() {
          for (; q < last; ++q) quartet.template operator()<FI, FJ, FK, FL>(q);
        };
        const int sk = shape(run.rows) < 0 || shape(run.cols) < 0 ? -1 : shape(run.rows) * 3 + shape(run.cols);
        if (one && sb >= 0 && sk >= 0) {
          q = row_fns[static_cast<size_t>(sb)](row, kshape.data(), q, end);
        } else if (sb >= 0 && sk >= 0) {
          dispatch_shape(static_cast<size_t>(sb * 9 + sk), sweep);
        } else {
          // A fixed last dimension lets the compiler unroll the short exchange sum without
          // changing its accumulation order. Larger and general-contracted shells use the general loop.
          switch (run.cols) {
            case 1: sweep.template operator()<0, 0, 0, 1>(); break;
            case 3: sweep.template operator()<0, 0, 0, 3>(); break;
            case 5: sweep.template operator()<0, 0, 0, 5>(); break;
            default: sweep.template operator()<0, 0, 0, 0>(); break;
          }
        }
      }
      if (touched > 0) {
        jk_hi = std::max(jk_hi, touched);
        jb_lo = std::min(jb_lo, static_cast<size_t>(m.cum[p]));
        jb_hi = std::max(jb_hi, static_cast<size_t>(m.cum[p + 1]));
        if (wantK) {
          std::fill_n(krow.begin() + static_cast<std::ptrdiff_t>(oi), di, 1);
          std::fill_n(krow.begin() + static_cast<std::ptrdiff_t>(oj), dj, 1);
        }
      }
    }
    // the parts written (see above); every other double of buf is still +0.0
    std::vector<PartFold::Part> parts;
    if (wantJ && jb_hi > 0)
      for (size_t d = 0; d < ndens; ++d) {
        if (jk_hi >= jb_lo) {
          parts.push_back({d * S, d * S + std::max(jk_hi, jb_hi)});
        } else {
          parts.push_back({d * S, d * S + jk_hi});
          parts.push_back({d * S + jb_lo, d * S + jb_hi});
        }
      }
    if (wantK && jb_hi > 0)
      for (size_t d = 0; d < ndk; ++d)
        for (size_t a = 0; a < n;) {
          if (!krow[a]) {
            ++a;
            continue;
          }
          size_t b = a;
          while (b < n && krow[b]) ++b;
          parts.push_back({lenJ + d * n2 + a * n, lenJ + d * n2 + b * n});
          a = b;
        }
    fold.submit(c, buf, std::move(parts));
  };
  parallel_tasks(nch, nt_run, [&](size_t c, ThreadState&) {
    {
      std::unique_lock<std::mutex> lk(wmtx);
      wcv.wait(lk, [&] { return aborted || c < folded + window; });
      if (aborted) return;
    }
    try {
      chunk_body(c);
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(wmtx);
        aborted = true;
      }
      wcv.notify_all();
      throw;
    }
    {
      std::lock_guard<std::mutex> lk(wmtx);
      finished[c] = 1;
      while (folded < nch && finished[folded]) ++folded;
    }
    wcv.notify_all();
  });

  // the element-wise final steps, rows (pairs) spread over the threads (no sums across them)
  std::vector<double> Afull;  // new J: unpack the packed accumulators to the (lower shell pair) matrix positions
  if (wantJ) {
    Afull.assign(ndens * n2, 0.0);
    parallel_for(np, nt, [&](size_t p, ThreadState&) {
      const size_t di = O.dim[m.pairs[p].i], dj = O.dim[m.pairs[p].j];
      for (size_t d = 0; d < ndens; ++d)
        for (size_t a = 0; a < di; ++a)
          for (size_t b = 0; b < dj; ++b)
            Afull[d * n2 + (O.v[m.pairs[p].i].offset + a) * n + O.v[m.pairs[p].j].offset + b] = acc[d * S + m.cum[p] + a * dj + b];
    });
  }
  parallel_for(ndens * n, nt, [&](size_t da, ThreadState&) {
    const size_t d = da / n, a = da % n;
    const size_t plane = densities.antisymmetric_plane(d);
    const double* anti = plane == JKDensityParts::symmetric_only ? nullptr : acc.data() + lenJ + plane * n2;
    for (size_t b = 0; b < n; ++b) {
      if (wantJ) {
        const double* A = Afull.data() + d * n2;
        J[d * n2 + a * n + b] = 0.25 * (A[a * n + b] + A[b * n + a]);
      }
      if (wantK) {
        const double* A = acc.data() + lenJ + d * n2;
        K[d * n2 + a * n + b] = 0.125 * (A[a * n + b] + A[b * n + a]);
        if (anti) K[d * n2 + a * n + b] += 0.125 * (anti[a * n + b] - anti[b * n + a]);
      }
    }
  });
}

void StoredJK::contract(size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt) const {
  drv::check_screening(opt.screening, "bite::StoredJK::contract");
  contract_impl(*p_, ndens, D, J, K, opt);
}

void StoredJK::save(const std::filesystem::path& path) const {
  const Impl& m = *p_;
  if (!m.file.empty()) {  // streaming: copy the values through a buffer of the object's size
    std::ifstream in(m.file, std::ios::binary);
    if (!in || !in.seekg(static_cast<std::streamoff>(m.val_off)))
      throw std::runtime_error("bite::StoredJK::save: cannot read " + m.file.string());
    std::vector<double> buf(static_cast<size_t>(std::min<uint64_t>(m.buffer_bytes / sizeof(double), m.nval)));
    write_file(path, m, [&](const auto& w) {
      for (uint64_t done = 0; done < m.nval;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), m.nval - done));
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(double))))
          throw std::runtime_error("bite::StoredJK::save: read failed: " + m.file.string());
        w(buf.data(), n * sizeof(double));
        done += n;
      }
    });
    return;
  }
  write_file(path, m, [&](const auto& w) { w(m.val.get(), static_cast<size_t>(m.nval) * sizeof(double)); });
}

std::optional<StoredJK> StoredJK::load(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                       size_t budget_bytes, std::string* reason) {
  return open_file(path, orb, opt, budget_bytes, false, reason);
}

std::optional<StoredJK> StoredJK::open_streaming(const std::filesystem::path& path, const Basis& orb,
                                                 const ExecOptions& opt, size_t buffer_bytes, std::string* reason) {
  return open_file(path, orb, opt, buffer_bytes, true, reason);
}

/// load (stream = false: `bytes` is the budget for everything) or open_streaming (`bytes` = value buffer)
std::optional<StoredJK> StoredJK::open_file(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                            size_t bytes, bool stream, std::string* reason) {
  drv::check_exec(opt, stream ? "bite::StoredJK::open_streaming" : "bite::StoredJK::load");
  const size_t budget_bytes = stream ? SIZE_MAX : bytes;
  std::error_code ec;
  const uint64_t fsize = std::filesystem::file_size(path, ec);
  std::ifstream f(path, std::ios::binary);
  if (ec || !f) return fail(reason, "cannot open " + path.string());
  auto m = std::make_unique<Impl>(orb);
  m->omega = effective_omega(opt);
  m->tau_b = screen_threshold(opt);
  std::uint64_t h = kSeed;
  auto rd = [&](void* data, size_t len) {
    if (!f.read(static_cast<char*>(data), static_cast<std::streamsize>(len))) return false;
    h = mix(h, data, len);
    return true;
  };
  std::string got;
  for (const auto& [what, want] : expected_header(m->basis, m->omega, m->tau_b)) {
    got.resize(want.size());
    if (!rd(got.data(), got.size())) return fail(reason, "file truncated (header)");
    if (got != want) return fail(reason, what);
  }
  uint64_t np = 0, nval = 0;
  if (!rd(&np, 8) || !rd(&nval, 8)) return fail(reason, "file truncated (header)");
  const uint64_t ns = orb.nshell(), hdr = static_cast<uint64_t>(f.tellg());
  if (np > ns * (ns + 1) / 2 || nval > fsize / 8) return fail(reason, "corrupt sizes in header");
  const uint64_t per_pair = sizeof(PairIJ) + sizeof(double) + sizeof(uint64_t);
  if (fsize != hdr + np * per_pair + nval * sizeof(double) + sizeof(uint64_t))
    return fail(reason, "file size does not match the header (truncated or extended)");
  const size_t need = Impl::index_bytes(static_cast<size_t>(np)) + static_cast<size_t>(nval) * sizeof(double);
  if (need > budget_bytes)
    return fail(reason, "stored integrals need " + std::to_string(need) + " bytes, budget is " +
                            std::to_string(budget_bytes));
  m->pairs.resize(np);
  m->q.resize(np);
  m->nq.resize(np);
  if (!rd(m->pairs.data(), np * sizeof(PairIJ)) || !rd(m->q.data(), np * sizeof(double)) ||
      !rd(m->nq.data(), np * sizeof(uint64_t)))
    return fail(reason, "file truncated (payload)");
  if (stream) {  // checksum the values through a buffer of at most `bytes` (whole doubles, see write_file)
    m->file = path;
    m->val_off = static_cast<uint64_t>(f.tellg());
    m->buffer_bytes = bytes;
    std::vector<double> buf(static_cast<size_t>(std::min<uint64_t>(std::max<size_t>(1, bytes / sizeof(double)), nval)));
    for (uint64_t done = 0; done < nval;) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), nval - done));
      if (!rd(buf.data(), n * sizeof(double))) return fail(reason, "file truncated (payload)");
      done += n;
    }
  } else {
    m->val = alloc_values(nval);
    if (!rd(m->val.get(), nval * sizeof(double))) return fail(reason, "file truncated (payload)");
  }
  std::uint64_t stored = 0;
  if (!f.read(reinterpret_cast<char*>(&stored), sizeof(stored))) return fail(reason, "file truncated (payload)");
  if (stored != h) return fail(reason, "checksum mismatch (corrupted file)");
  for (uint64_t p = 0; p < np; ++p)
    if (m->pairs[p].i >= ns || m->pairs[p].j > m->pairs[p].i || m->nq[p] > p + 1 || !std::isfinite(m->q[p]) ||
        m->q[p] < 0.0 || (p > 0 && m->q[p] > m->q[p - 1]))
      return fail(reason, "inconsistent payload");
  const Shells O(m->basis);
  m->finish(O);
  if (m->nval != nval) return fail(reason, "inconsistent payload (value count)");
  if (stream)
    if (auto why = buffer_too_small(*m, bytes)) return fail(reason, *why);
  return StoredJK(std::move(m));
}

}  // namespace bite
