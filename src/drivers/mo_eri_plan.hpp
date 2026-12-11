// Path choice of bite::mo_eri (src/drivers/mo_eri.cpp); internal header, unit-tested in
// tests/properties/test_mo_eri.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>

namespace bite::drv {

struct MoEriPlan {
  bool symmetric;          ///< one pass over the bra pairs a >= b; otherwise mo_eri_half plus the C1 product
  std::size_t batch_rows;  ///< AO rows per update of out on the symmetric pass
};

/// maxdim: largest shell's function count; n234 = nmo2 nmo3 nmo4, n134 = nmo1 nmo3 nmo4, out_size =
/// nmo1 n234. The symmetric pass holds batch_rows * (n234 + n134) doubles of row buffers where mo_eri_half
/// plus C1 holds maxdim * n234. Its high buffer (batch_rows * n134) is allowed at most
/// max(maxdim * n234, budget), budget = max(out_size / 2, 2^22) doubles, and n134 must be a BLAS int
/// (the high buffer's leading dimension). Otherwise (nmo1 much larger than nmo2) the shell-ordered
/// pass is used, with its memory and limits.
inline MoEriPlan mo_eri_plan(std::size_t maxdim, std::size_t n234, std::size_t n134, std::size_t out_size) {
  const std::size_t d = std::max<std::size_t>(maxdim, 1);
  const std::size_t budget = std::max(out_size / 2, std::size_t{1} << 22);
  const std::size_t batch_rows = std::max(d, std::min<std::size_t>(64, budget / (n234 + n134)));
  // batch_rows > d implies batch_rows * (n234 + n134) <= budget; at batch_rows == d the two terms below
  // bound d * n134 by d * n234 or by budget.
  const bool fits_int = n134 <= static_cast<std::size_t>(std::numeric_limits<int>::max());
  return {fits_int && (n134 <= n234 || n134 <= budget / d), batch_rows};
}

/// Slab of transform_fourth (src/drivers/mo_eri.cpp): at most this many AO functions of c shells per group for a
/// ket shell of nd functions (a group holds at least one shell, maxdim <= the cap). The slab holds
/// bra_size * group * nd <= maxdim^2 * max(maxdim^2, nbf * nmo4 / 8) doubles: one eighth of the
/// [bra row][AO][nmo4] scratch it is added to, or one maxdim^4 block when that is larger.
inline std::size_t mo_eri_slab_functions(std::size_t maxdim, std::size_t nbf, std::size_t nmo4, std::size_t nd) {
  const std::size_t d = std::max<std::size_t>(maxdim, 1), k = std::max<std::size_t>(nd, 1);
  return std::max(d, nbf / k * nmo4 / 8);
}

/// Bound of the slab in doubles (see mo_eri_slab_functions); with the scratch maxdim^2 * nbf * nmo4 it makes up the
/// per-thread memory of the fourth-index transform. The arguments must not overflow when multiplied (checked
/// by the caller).
inline std::size_t mo_eri_slab_bound(std::size_t maxdim, std::size_t nbf, std::size_t nmo4) {
  const std::size_t d = std::max<std::size_t>(maxdim, 1);
  return d * d * std::max(d * d, nbf * nmo4 / 8);
}

}  // namespace bite::drv
