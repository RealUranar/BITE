// Internal portability helpers (not installed): compiler / OS differences in one place.
// Library code must not use _aligned_malloc, __declspec, <windows.h>, raw x86 intrinsics (only
// math/simd.hpp may) or compiler-specific restrict spellings directly; use these wrappers.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER) && !defined(__clang__)
#include <malloc.h>
#endif

// restrict qualifier: __restrict is accepted by GCC, Clang (incl. clang-cl, AppleClang) and MSVC.
#define GTOINT_RESTRICT __restrict

#if defined(__clang__) || defined(__GNUC__)
#define GTOINT_ALWAYS_INLINE inline __attribute__((always_inline))
#define GTOINT_NOINLINE __attribute__((noinline))
#define GTOINT_LIKELY(x) __builtin_expect(!!(x), 1)
#define GTOINT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define GTOINT_ALWAYS_INLINE __forceinline
#define GTOINT_NOINLINE __declspec(noinline)
#define GTOINT_LIKELY(x) (x)
#define GTOINT_UNLIKELY(x) (x)
#else
#define GTOINT_ALWAYS_INLINE inline
#define GTOINT_NOINLINE
#define GTOINT_LIKELY(x) (x)
#define GTOINT_UNLIKELY(x) (x)
#endif

namespace gtoint::detail {

/// Allocates `bytes` bytes aligned to `alignment` (a power of two, >= sizeof(void*)); nullptr on failure.
/// Release with aligned_free. (std::aligned_alloc is unavailable on MSVC and needs size % alignment == 0.)
inline void* aligned_malloc(std::size_t bytes, std::size_t alignment = 64) noexcept {
#if defined(_MSC_VER) || defined(_WIN32)
  return ::_aligned_malloc(bytes ? bytes : 1, alignment);
#else
  void* p = nullptr;
  if (::posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*) : alignment, bytes ? bytes : 1) != 0) return nullptr;
  return p;
#endif
}

inline void aligned_free(void* p) noexcept {
#if defined(_MSC_VER) || defined(_WIN32)
  ::_aligned_free(p);
#else
  std::free(p);
#endif
}

}  // namespace gtoint::detail
