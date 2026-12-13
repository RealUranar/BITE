// Per-thread scratch arena for integral kernels (internal header).
//
// Stack discipline: take a mark, allocate any number of temporaries, release back to the mark.
// Pointers returned by alloc() stay valid until a release() to a mark taken before them (growth
// never moves existing allocations: new memory comes from an additional block). When the arena is
// released completely and it consists of several blocks, they are merged into one block of the
// combined size, so after a warm-up phase no heap allocation happens at all.
//
// All allocations are 64-byte aligned and sized in multiples of 8 doubles. Memory is NOT
// initialised (use alloc_zero). A Workspace is not thread-safe; use one per thread.
//
// Debug builds only: with -DBITE_POISON_WORKSPACE every alloc() fills its memory with a quiet NaN (value 1, or
// no value) or with -1.35e250 (-DBITE_POISON_WORKSPACE=2), so that a read of memory a kernel did not write (a
// stale or unset SIMD lane, a reused workspace) shows up as a wrong result instead of passing by chance.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace bite::kernel {

class Workspace {
 public:
  struct Mark {
    std::size_t block = 0;
    std::size_t used = 0;
  };

  Workspace() = default;
  explicit Workspace(std::size_t initial_doubles) { add_block(initial_doubles); }
  /// An arena whose first block is memory it does not own: n doubles at p (64-byte aligned, n a multiple of 8;
  /// it must outlive the arena and every pointer taken from it). Beyond it the arena grows by blocks of its own
  /// of max(request, grow_doubles) instead of doubling its capacity: for arenas sized by an estimate that are
  /// kept (PointPotentialPlan), where a request beyond the estimate should cost about its own size.
  Workspace(double* p, std::size_t n, std::size_t grow_doubles) : grow_(grow_doubles) {
    blocks_.reserve(4);
    blocks_.push_back(Block{p, n, false});
  }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& o) noexcept
      : blocks_(std::move(o.blocks_)),
        cur_(std::exchange(o.cur_, 0)),
        used_(std::exchange(o.used_, 0)),
        grow_(std::exchange(o.grow_, 0)) {}
  Workspace& operator=(Workspace&& o) noexcept {
    if (this != &o) {
      free_all();
      blocks_ = std::move(o.blocks_);
      cur_ = std::exchange(o.cur_, 0);
      used_ = std::exchange(o.used_, 0);
      grow_ = std::exchange(o.grow_, 0);
    }
    return *this;
  }
  ~Workspace() { free_all(); }

  /// n doubles, 64-byte aligned, uninitialised. Throws std::bad_alloc only while growing.
  double* alloc(std::size_t n) {
    // sizes beyond any addressable arena (e.g. a negative int cast to size_t) must not wrap around in the
    // rounding below or in n * sizeof(double): fail like an allocation failure instead
    if (n > kMaxDoubles) throw std::bad_alloc();
    n = (n + 7) & ~std::size_t{7};
    if (n == 0) n = 8;
    if (blocks_.empty() || blocks_[cur_].size - used_ < n) {
      // blocks after cur_ are unused (stack discipline): reuse the next one or replace them
      if (!blocks_.empty() && cur_ + 1 < blocks_.size() && blocks_[cur_ + 1].size >= n) {
        ++cur_;
      } else {
        const std::size_t keep = blocks_.empty() ? 0 : cur_ + 1;
        for (std::size_t b = keep; b < blocks_.size(); ++b) free_block(blocks_[b]);
        blocks_.resize(keep);
        std::size_t want = grow_ ? grow_ : 2 * capacity();
        if (want < n) want = n;
        if (want < kMinBlock && !grow_) want = kMinBlock;
        add_block(want);
        cur_ = blocks_.size() - 1;
      }
      used_ = 0;
    }
    double* p = blocks_[cur_].ptr + used_;
    used_ += n;
#ifdef BITE_POISON_WORKSPACE
    poison(p, n);
#endif
    return p;
  }

  double* alloc_zero(std::size_t n) {
    double* p = alloc(n);
    std::memset(p, 0, n * sizeof(double));
    return p;
  }

  Mark mark() const noexcept { return {cur_, used_}; }

  void release(Mark m) noexcept {
    cur_ = m.block;
    used_ = m.used;
    if (cur_ == 0 && used_ == 0 && blocks_.size() > 1) consolidate();
  }

  /// Total doubles owned.
  std::size_t capacity() const noexcept {
    std::size_t c = 0;
    for (const Block& b : blocks_) c += b.size;
    return c;
  }

  /// RAII mark/release.
  class Scope {
   public:
    explicit Scope(Workspace& ws) noexcept : ws_(ws), m_(ws.mark()) {}
    ~Scope() { ws_.release(m_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    Workspace& ws_;
    Mark m_;
  };

 private:
  struct Block {
    double* ptr = nullptr;
    std::size_t size = 0;
    bool owned = true;  // false: the borrowed first block of Workspace(p, n, grow)
  };
  static constexpr std::size_t kMinBlock = 1 << 14;  // 128 KiB
  static constexpr std::size_t kMaxDoubles = (std::size_t{1} << 58);  // 2 EiB: never satisfiable
  static constexpr std::align_val_t kAlign{64};

#ifdef BITE_POISON_WORKSPACE
  static void poison(double* p, std::size_t n) noexcept {
#if BITE_POISON_WORKSPACE + 0 == 2
    const std::uint64_t bits = 0xF3DE3C0B5E6A3C1FULL;  // -1.35e250: finite, overflows when squared
#else
    const std::uint64_t bits = 0x7FF8DEADBEEF0BADULL;  // quiet NaN with a recognisable payload
#endif
    for (std::size_t i = 0; i < n; ++i) std::memcpy(p + i, &bits, sizeof bits);
  }
#endif

  void add_block(std::size_t n) {
    // room in blocks_ first: once the block is allocated nothing may throw before blocks_ owns it (a
    // std::bad_alloc from growing blocks_ after the allocation leaked the block, i59)
    if (blocks_.size() == blocks_.capacity()) blocks_.reserve(blocks_.empty() ? 4 : 2 * blocks_.size());
    Block b;
    b.ptr = static_cast<double*>(::operator new(n * sizeof(double), kAlign));
    b.size = n;
    blocks_.push_back(b);  // cannot throw: capacity reserved above
  }
  static void free_block(Block& b) noexcept {
    if (b.ptr && b.owned) ::operator delete(b.ptr, kAlign);
    b.ptr = nullptr;
    b.size = 0;
  }
  void free_all() noexcept {
    for (Block& b : blocks_) free_block(b);
    blocks_.clear();
    cur_ = used_ = 0;
  }
  void consolidate() noexcept {
    const std::size_t total = capacity();
    double* p = static_cast<double*>(::operator new(total * sizeof(double), kAlign, std::nothrow));
    if (!p) return;  // keep the fragmented blocks; still correct
    free_all();
    blocks_.push_back(Block{p, total});
  }

  std::vector<Block> blocks_;
  std::size_t cur_ = 0;
  std::size_t used_ = 0;
  std::size_t grow_ = 0;  // 0: double the capacity when growing
};

}  // namespace bite::kernel
