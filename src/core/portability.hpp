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
#define BITE_RESTRICT __restrict

#if defined(__clang__) || defined(__GNUC__)
#define BITE_ALWAYS_INLINE inline __attribute__((always_inline))
#define BITE_NOINLINE __attribute__((noinline))
#define BITE_LIKELY(x) __builtin_expect(!!(x), 1)
#define BITE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define BITE_ALWAYS_INLINE __forceinline
#define BITE_NOINLINE __declspec(noinline)
#define BITE_LIKELY(x) (x)
#define BITE_UNLIKELY(x) (x)
#else
#define BITE_ALWAYS_INLINE inline
#define BITE_NOINLINE
#define BITE_LIKELY(x) (x)
#define BITE_UNLIKELY(x) (x)
#endif

namespace bite::detail {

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

/// Installed physical memory in bytes; SIZE_MAX if the system does not tell (core/portability.cpp).
/// A request above it can never succeed. Linux with overcommit grants it anyway and kills the process
/// while the block is filled, so callers that size a block from user input compare against this first.
std::size_t physical_memory_bytes() noexcept;

/// Smaller of installed memory and the process's Linux cgroup memory limit, sampled on first use.
std::size_t allocation_limit_bytes() noexcept;

inline void guard_double_allocation(std::size_t count) {
  if (count > allocation_limit_bytes() / sizeof(double)) throw std::bad_alloc();
}

}  // namespace bite::detail
