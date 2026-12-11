// Screening of the auxiliary shells of one pair in the J-engine gamma driver (contracted_3c.cpp, aux_sel).
//
// A block (pair, auxiliary shell) is computed if (Q_ab Q_P) w >= tau (the expression of compute_block for the
// Coulomb metric). With Q_ab >= 0 and w > 0 this test is monotone in Q_P, so within an l group sorted by Q_P
// descending the kept shells are a prefix. NaN Q_P never passes the test; such shells are ordered last in their
// group (a NaN key in a plain '>' comparator would break the strict weak ordering of the sort), so the prefix
// scan stops before them and they are skipped exactly as before.
#pragma once

#include <cmath>

namespace bite::drv::ctr {

/// compute_block's test (Coulomb metric): (qab * q) * w >= tau
inline bool aux_block_kept(double qab, double q, double w, double tau) noexcept { return qab * q * w >= tau; }

/// Sort order of the gamma J-engine list: l ascending, then Q_P descending, NaN Q_P last in its l group
/// (a strict weak ordering for any values, infinities included).
inline bool gamma_aux_before(int la, double qa, int lb, double qb) noexcept {
  if (la != lb) return la < lb;
  const bool na = std::isnan(qa), nb = std::isnan(qb);
  if (na || nb) return !na && nb;
  return qa > qb;
}

}  // namespace bite::drv::ctr
