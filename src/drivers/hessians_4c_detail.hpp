// Internal companion of coulomb_4c_hessian (src/drivers/jk_hessian.cpp): the same computation with a count of
// the screened quartets and the size of the pair data, for tests and measurements.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite::detail {

/// visited: unique shell quartets (8-fold symmetry) over all shell pairs, without the quartets on one atom (which
/// contribute nothing); computed: the quartets evaluated. Skip fraction of the screening = 1 - computed / visited.
/// pair_doubles: doubles of all views of every kept pair (what the resident mode holds for the whole call).
/// streamed: the views exceeded ExecOptions::buffer_bytes and were built per phase (block of ket tiles) and group of
/// chunks; held_doubles: the view doubles held at a time, at most (resident: pair_doubles; streamed: the largest ket
/// block plus the bra views of the groups running at once, <= max(buffer_bytes / 8, floor_doubles)); floor_doubles:
/// the views of the largest tile of 32 ket pairs plus the largest bra pair (streamed only); split_chunks: (phase,
/// chunk) pairs in which the chunk's bra views did not fit next to the ket block and were built per tile.
struct Hess4cCount {
  std::size_t visited = 0;
  std::size_t computed = 0;
  std::size_t pair_doubles = 0;
  std::size_t held_doubles = 0;
  std::size_t floor_doubles = 0;
  std::size_t split_chunks = 0;
  bool streamed = false;
};

/// coulomb_4c_hessian (bite/hessians.hpp; arguments, result and checks as there) with the quartet count.
Hess4cCount coulomb_4c_hessian_counted(const Basis& orb, std::size_t nterm, const double* Da, const double* Db,
                                       const double* cj, const double* ck, int natom, double* out,
                                       const ExecOptions& opt = {});

}  // namespace bite::detail
