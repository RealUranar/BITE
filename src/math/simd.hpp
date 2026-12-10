// Thin portable SIMD layer for double precision (internal header).
//
// Width selection (compile time, doubles per vector):
//   BITE_SIMD_WIDTH = 1, 2, 4 or 8 forces a width (e.g. -DBITE_SIMD_WIDTH=1 for the scalar
//   build used in tests); otherwise: 4 with AVX/AVX2 (x86-64-v3), 2 with SSE2 or NEON
//   (x86-64 baseline, ARM64), 1 elsewhere and with compilers lacking GNU vector extensions.
//   AVX-512 is deliberately not used (width 8 only when forced; lowered to 2 x 256-bit).
//
// Types: vd = W doubles, vi = W int64 lanes, vmask = comparison result (all-ones / zero lanes).
// For W = 1 they are plain double / int64 / bool, so every routine written against this header
// compiles to ordinary scalar code.
//
// Rounding policy (the project compiles with -ffp-contract=off):
//   * fmadd(a, b, c)    : fused where the target has hardware FMA, a*b + c (two roundings)
//                         otherwise -- identical rule to math/boys.cpp so results can match the
//                         scalar code bit for bit.
//   * fma_exact(a, b, c): always fused (falls back to std::fma / a library call without FMA
//                         hardware); for error-free transformations only.
// Architecture-specific intrinsics are kept in this header.
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(BITE_SIMD_WIDTH)
#if !(defined(__clang__) || defined(__GNUC__))
#define BITE_SIMD_WIDTH 1
#elif defined(__AVX__)
#define BITE_SIMD_WIDTH 4
#elif defined(__SSE2__) || defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define BITE_SIMD_WIDTH 2
#else
#define BITE_SIMD_WIDTH 1
#endif
#endif

#if BITE_SIMD_WIDTH != 1 && BITE_SIMD_WIDTH != 2 && BITE_SIMD_WIDTH != 4 && BITE_SIMD_WIDTH != 8
#error "BITE_SIMD_WIDTH must be 1, 2, 4 or 8"
#endif
#if BITE_SIMD_WIDTH > 1 && !(defined(__clang__) || defined(__GNUC__))
#error "BITE_SIMD_WIDTH > 1 needs GNU vector extensions (clang or GCC)"
#endif

#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__) || defined(_M_ARM64)
#define BITE_SIMD_HW_FMA 1
#else
#define BITE_SIMD_HW_FMA 0
#endif

#if BITE_SIMD_WIDTH == 4 && defined(__AVX2__)
#include <immintrin.h>
#define BITE_SIMD_AVX2_GATHER 1
#else
#define BITE_SIMD_AVX2_GATHER 0
#endif

#if defined(__clang__) || defined(__GNUC__)
#define BITE_SIMD_INLINE inline __attribute__((always_inline))
#else
#define BITE_SIMD_INLINE inline
#endif

// Lambdas called in hot loops: GCC does not always inline them (large unrolled bodies exceed its growth limits),
// and the out-of-line copy reloads every by-reference capture after each store. Placed after `noexcept`.
// Empty for clang, which inlines them already (its code stays as it was).
#if defined(__GNUC__) && !defined(__clang__)
#define BITE_LAMBDA_INLINE __attribute__((always_inline))
#else
#define BITE_LAMBDA_INLINE
#endif

// Register tiles (accumulator arrays indexed by compile-time loop bounds): GCC 11 keeps such arrays in memory
// and stores every accumulator in each iteration of the reduction loop unless the constant-bound loops are
// unrolled early. Placed before those `for` statements. Empty for clang (its code stays as it was).
#if defined(__GNUC__) && !defined(__clang__)
#define BITE_UNROLL_FULL _Pragma("GCC unroll 16")
#else
#define BITE_UNROLL_FULL
#endif

// GCC fallbacks below (no __builtin_elementwise_*): AVX intrinsics with the same per-lane result, so a GCC build
// does not split vectors into scalar lanes. BITE_SIMD_GCC_AVX selects them; clang never takes these branches.
// shortcut: GCC 11 builds are still about 1.1-1.2x slower than clang for Boys mmax=0, the four-centre kernel on
// small molecules and a few small three-centre classes (not looked at; docs/optimization-backlog.md row 17, #31).
#if BITE_SIMD_WIDTH == 4 && defined(__AVX__) && !defined(__clang__)
#include <immintrin.h>
#define BITE_SIMD_GCC_AVX 1
#else
#define BITE_SIMD_GCC_AVX 0
#endif

#ifdef __has_builtin
#define BITE_SIMD_HAS_BUILTIN(x) __has_builtin(x)
#else
#define BITE_SIMD_HAS_BUILTIN(x) 0
#endif

namespace bite::simd {

inline constexpr int width = BITE_SIMD_WIDTH;
inline constexpr bool hw_fma = BITE_SIMD_HW_FMA != 0;

#if BITE_SIMD_WIDTH > 1
typedef double vd __attribute__((vector_size(8 * BITE_SIMD_WIDTH)));
typedef std::int64_t vi __attribute__((vector_size(8 * BITE_SIMD_WIDTH)));
using vmask = vi;
#else
using vd = double;
using vi = std::int64_t;
using vmask = bool;
#endif

// ---- construction / memory ----------------------------------------------------------------
BITE_SIMD_INLINE vd set1(double x) noexcept {
#if BITE_SIMD_GCC_AVX
  return vd{x, x, x, x};  // vbroadcastsd (the lane loop below gives an unpack + permute with GCC)
#elif BITE_SIMD_WIDTH > 1
  vd r;
  for (int l = 0; l < width; ++l) r[l] = x;
  return r;
#else
  return x;
#endif
}
BITE_SIMD_INLINE vi set1i(std::int64_t x) noexcept {
#if BITE_SIMD_WIDTH > 1
  vi r;
  for (int l = 0; l < width; ++l) r[l] = x;
  return r;
#else
  return x;
#endif
}
/// Unaligned load / store of W consecutive doubles.
BITE_SIMD_INLINE vd load(const double* p) noexcept {
  vd r;
  std::memcpy(&r, p, sizeof(vd));
  return r;
}
BITE_SIMD_INLINE void store(double* p, vd v) noexcept { std::memcpy(p, &v, sizeof(vd)); }
BITE_SIMD_INLINE double lane(vd v, int l) noexcept {
#if BITE_SIMD_WIDTH > 1
  return v[l];
#else
  (void)l;
  return v;
#endif
}
BITE_SIMD_INLINE std::int64_t lane(vi v, int l) noexcept {
#if BITE_SIMD_WIDTH > 1
  return v[l];
#else
  (void)l;
  return v;
#endif
}

// ---- arithmetic -------------------------------------------------------------------------------
BITE_SIMD_INLINE vd fma_exact(vd a, vd b, vd c) noexcept {
#if BITE_SIMD_WIDTH > 1
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(a, b, c);
#else
  vd r;
  for (int l = 0; l < width; ++l) r[l] = __builtin_fma(a[l], b[l], c[l]);
  return r;
#endif
#else
  return std::fma(a, b, c);
#endif
}
BITE_SIMD_INLINE vd fmadd(vd a, vd b, vd c) noexcept {
#if BITE_SIMD_HW_FMA
  return fma_exact(a, b, c);
#else
  return a * b + c;
#endif
}
BITE_SIMD_INLINE vd sqrt(vd a) noexcept {
#if BITE_SIMD_WIDTH > 1
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_sqrt)
  return __builtin_elementwise_sqrt(a);
#elif BITE_SIMD_AVX2_GATHER
  return _mm256_sqrt_pd(a);
#else
  vd r;
  for (int l = 0; l < width; ++l) r[l] = __builtin_sqrt(a[l]);
  return r;
#endif
#else
  return std::sqrt(a);
#endif
}
BITE_SIMD_INLINE vd floor(vd a) noexcept {
#if BITE_SIMD_WIDTH > 1
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_floor)
  return __builtin_elementwise_floor(a);
#elif BITE_SIMD_GCC_AVX
  return _mm256_round_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);  // the lane loop gives 4 vroundsd with GCC
#else
  vd r;
  for (int l = 0; l < width; ++l) r[l] = __builtin_floor(a[l]);
  return r;
#endif
#else
  return std::floor(a);
#endif
}

// ---- comparisons / masks ----------------------------------------------------------------------
BITE_SIMD_INLINE vmask lt(vd a, vd b) noexcept { return a < b; }
BITE_SIMD_INLINE vmask gt(vd a, vd b) noexcept { return a > b; }
BITE_SIMD_INLINE vd as_vd(vi v) noexcept {
#if BITE_SIMD_WIDTH > 1
  return (vd)v;
#else
  double d;
  std::memcpy(&d, &v, 8);
  return d;
#endif
}
BITE_SIMD_INLINE vi as_vi(vd v) noexcept {
#if BITE_SIMD_WIDTH > 1
  return (vi)v;
#else
  std::int64_t i;
  std::memcpy(&i, &v, 8);
  return i;
#endif
}
/// m ? a : b per lane (bitwise blend; exact for every value including NaN/Inf).
BITE_SIMD_INLINE vd select(vmask m, vd a, vd b) noexcept {
#if BITE_SIMD_WIDTH > 1
  return as_vd((as_vi(a) & m) | (as_vi(b) & ~m));
#else
  return m ? a : b;
#endif
}
BITE_SIMD_INLINE vmask mask_not(vmask m) noexcept {
#if BITE_SIMD_WIDTH > 1
  return ~m;
#else
  return !m;
#endif
}
BITE_SIMD_INLINE vd min(vd a, vd b) noexcept { return select(lt(b, a), b, a); }
BITE_SIMD_INLINE vd max(vd a, vd b) noexcept { return select(lt(a, b), b, a); }
BITE_SIMD_INLINE bool any(vmask m) noexcept {
#if BITE_SIMD_GCC_AVX
  return !_mm256_testz_si256((__m256i)m, (__m256i)m);  // some bit set == OR of the lanes != 0
#elif BITE_SIMD_WIDTH > 1
  std::int64_t r = 0;
  for (int l = 0; l < width; ++l) r |= m[l];
  return r != 0;
#else
  return m;
#endif
}
BITE_SIMD_INLINE bool all(vmask m) noexcept {
#if BITE_SIMD_GCC_AVX
  // comparison masks (lanes all-ones or zero): every lane set == every bit set
  return _mm256_testc_si256((__m256i)m, _mm256_set1_epi64x(-1));
#elif BITE_SIMD_WIDTH > 1
  std::int64_t r = -1;
  for (int l = 0; l < width; ++l) r &= m[l];
  return r != 0;
#else
  return m;
#endif
}
BITE_SIMD_INLINE double hsum(vd v) noexcept {
#if BITE_SIMD_WIDTH > 1
  double s = v[0];
  for (int l = 1; l < width; ++l) s += v[l];
  return s;
#else
  return v;
#endif
}

/// Integer-valued doubles 0 <= x < 2^51 -> int64 lanes (exact; no vector cvt instruction needed).
BITE_SIMD_INLINE vi to_int(vd x) noexcept {
  const double magic = 6755399441055744.0;  // 1.5 * 2^52
  return as_vi(x + set1(magic)) - as_vi(set1(magic));
}
/// 2^k for integer lanes -1022 <= k <= 1023.
BITE_SIMD_INLINE vd pow2i(vi k) noexcept { return as_vd((k + set1i(1023)) << 52); }

// ---- lane shuffles -----------------------------------------------------------------------------
// clang and GCC >= 12 have __builtin_shufflevector; older GCC only __builtin_shuffle (mask vector).
#if BITE_SIMD_WIDTH > 1
#if BITE_SIMD_HAS_BUILTIN(__builtin_shufflevector)
#define BITE_SHUF2(a, b, i0, i1) __builtin_shufflevector(a, b, i0, i1)
#define BITE_SHUF4(a, b, i0, i1, i2, i3) __builtin_shufflevector(a, b, i0, i1, i2, i3)
#else
#define BITE_SHUF2(a, b, i0, i1) __builtin_shuffle(a, b, (::bite::simd::vi){i0, i1})
#define BITE_SHUF4(a, b, i0, i1, i2, i3) __builtin_shuffle(a, b, (::bite::simd::vi){i0, i1, i2, i3})
#endif
#endif

// ---- table access ------------------------------------------------------------------------------
BITE_SIMD_INLINE void prefetch(const void* p) noexcept {
#if defined(__clang__) || defined(__GNUC__)
  __builtin_prefetch(p, 0, 3);
#else
  (void)p;
#endif
}

/// r[l] = base[idx[l]] (AVX2 gather; per-lane scalar loads elsewhere, e.g. NEON which has none).
BITE_SIMD_INLINE vd gather(const double* base, vi idx) noexcept {
#if BITE_SIMD_AVX2_GATHER
  return (vd)_mm256_i64gather_pd(base, (__m256i)idx, 8);
#elif BITE_SIMD_WIDTH > 1
  vd r;
  for (int l = 0; l < width; ++l) r[l] = base[idx[l]];
  return r;
#else
  return base[idx];
#endif
}

/// Loads 2 consecutive doubles from each of W row pointers and transposes:
///   out[c] lane l = rows[l][c],  c = 0, 1.
BITE_SIMD_INLINE void load2_transpose(const double* const* rows, vd* out) noexcept {
#if BITE_SIMD_GCC_AVX
  // two 128-bit loads per register (GCC compiles the memcpy halves below into stack stores and a 256-bit
  // reload, which stalls on store forwarding)
  const vd u0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(rows[0])), _mm_loadu_pd(rows[2]), 1);
  const vd u1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(rows[1])), _mm_loadu_pd(rows[3]), 1);
  out[0] = BITE_SHUF4(u0, u1, 0, 4, 2, 6);
  out[1] = BITE_SHUF4(u0, u1, 1, 5, 3, 7);
#elif BITE_SIMD_WIDTH == 4
  vd u0, u1;  // u0 = r0[0] r0[1] r2[0] r2[1], u1 = r1[0] r1[1] r3[0] r3[1]
  std::memcpy(reinterpret_cast<char*>(&u0), rows[0], 16);
  std::memcpy(reinterpret_cast<char*>(&u0) + 16, rows[2], 16);
  std::memcpy(reinterpret_cast<char*>(&u1), rows[1], 16);
  std::memcpy(reinterpret_cast<char*>(&u1) + 16, rows[3], 16);
  out[0] = BITE_SHUF4(u0, u1, 0, 4, 2, 6);
  out[1] = BITE_SHUF4(u0, u1, 1, 5, 3, 7);
#elif BITE_SIMD_WIDTH == 2
  const vd a0 = load(rows[0]), a1 = load(rows[1]);
  out[0] = BITE_SHUF2(a0, a1, 0, 2);
  out[1] = BITE_SHUF2(a0, a1, 1, 3);
#elif BITE_SIMD_WIDTH == 1
  out[0] = rows[0][0];
  out[1] = rows[0][1];
#else
  for (int c = 0; c < 2; ++c)
    for (int l = 0; l < width; ++l) out[c][l] = rows[l][c];
#endif
}

/// Loads 4 consecutive doubles from each of W row pointers and transposes:
///   out[c] lane l = rows[l][c],  c = 0..3.
/// (contiguous loads + in-register shuffles: the gather-free way to read W table rows.)
BITE_SIMD_INLINE void load4_transpose(const double* const* rows, vd* out) noexcept {
#if BITE_SIMD_WIDTH == 4
  const vd r0 = load(rows[0]), r1 = load(rows[1]), r2 = load(rows[2]), r3 = load(rows[3]);
  const vd t0 = BITE_SHUF4(r0, r1, 0, 4, 2, 6);  // r0[0] r1[0] r0[2] r1[2]
  const vd t1 = BITE_SHUF4(r0, r1, 1, 5, 3, 7);  // r0[1] r1[1] r0[3] r1[3]
  const vd t2 = BITE_SHUF4(r2, r3, 0, 4, 2, 6);
  const vd t3 = BITE_SHUF4(r2, r3, 1, 5, 3, 7);
  out[0] = BITE_SHUF4(t0, t2, 0, 1, 4, 5);
  out[1] = BITE_SHUF4(t1, t3, 0, 1, 4, 5);
  out[2] = BITE_SHUF4(t0, t2, 2, 3, 6, 7);
  out[3] = BITE_SHUF4(t1, t3, 2, 3, 6, 7);
#elif BITE_SIMD_WIDTH == 2
  const vd a0 = load(rows[0]), b0 = load(rows[0] + 2);
  const vd a1 = load(rows[1]), b1 = load(rows[1] + 2);
  out[0] = BITE_SHUF2(a0, a1, 0, 2);
  out[1] = BITE_SHUF2(a0, a1, 1, 3);
  out[2] = BITE_SHUF2(b0, b1, 0, 2);
  out[3] = BITE_SHUF2(b0, b1, 1, 3);
#elif BITE_SIMD_WIDTH == 1
  for (int c = 0; c < 4; ++c) out[c] = rows[0][c];
#else
  for (int c = 0; c < 4; ++c)
    for (int l = 0; l < width; ++l) out[c][l] = rows[l][c];
#endif
}

// ---- streaming (non-temporal) stores for large write-once outputs --------------------------------------
/// dst[0, n) = src[0, n). The whole 64-byte lines of dst are written with non-temporal stores (no read for
/// ownership, no cache pollution: about 1.5x the store bandwidth of ordinary stores for outputs much larger than
/// the caches); the partial lines at both ends with ordinary stores. Values are copied bit for bit. A thread
/// must call stream_fence() after its streaming stores before another thread may rely on them (the drivers do
/// so at the end of every task). Without GNU vector builtins: plain memcpy.
BITE_SIMD_INLINE void stream_copy(double* dst, const double* src, std::size_t n) noexcept {
#if (defined(__clang__) || defined(__GNUC__)) && BITE_SIMD_HAS_BUILTIN(__builtin_nontemporal_store)
  typedef double v4 __attribute__((vector_size(32)));
  std::size_t i = 0;
  while (i < n && (reinterpret_cast<std::uintptr_t>(dst + i) & 63u) != 0) {
    dst[i] = src[i];
    ++i;
  }
  for (; i + 8 <= n; i += 8) {
    v4 a, b;
    std::memcpy(&a, src + i, sizeof a);
    std::memcpy(&b, src + i + 4, sizeof b);
    __builtin_nontemporal_store(a, reinterpret_cast<v4*>(dst + i));
    __builtin_nontemporal_store(b, reinterpret_cast<v4*>(dst + i + 4));
  }
  for (; i < n; ++i) dst[i] = src[i];
#else
  std::memcpy(dst, src, n * sizeof(double));
#endif
}

/// Orders the calling thread's streaming stores before its later stores / synchronisation.
inline void stream_fence() noexcept { std::atomic_thread_fence(std::memory_order_seq_cst); }

}  // namespace bite::simd
