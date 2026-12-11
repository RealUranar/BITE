// Argument checks shared by the Hessian helpers (internal header, bite/hessians.hpp). Every failure is a
// std::invalid_argument with the message prefix "bite::<what>: ".
#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "bite/basis.hpp"
#include "integrals/deriv_kernels.hpp"

namespace bite::drv {

[[noreturn]] inline void hessian_arg_error(const char* what, const std::string& msg) {
  throw std::invalid_argument(std::string("bite::") + what + ": " + msg);
}

/// natom >= 0, and every shell of b on an atom in [0, natom) with l <= kernel::hess_max_l.
/// which: label of the basis in messages ("" or e.g. "auxiliary ").
inline void check_hessian_shells(const Basis& b, int natom, const char* what, const char* which = "") {
  if (natom < 0) hessian_arg_error(what, "natom must be >= 0");
  for (std::size_t i = 0; i < b.nshell(); ++i) {
    const ShellView v = b.shell(i);
    if (v.atom < 0 || v.atom >= natom)
      hessian_arg_error(what, std::string(which) + "shell " + std::to_string(i) + " atom index " +
                                  std::to_string(v.atom) + " outside [0, natom)");
    if (v.l > kernel::hess_max_l)
      hessian_arg_error(what, "second derivatives need shells with l <= " + std::to_string(kernel::hess_max_l));
  }
}

/// p must not be null when it addresses n > 0 elements.
inline void require_hessian_ptr(const void* p, std::size_t n, const char* what, const char* name) {
  if (n != 0 && p == nullptr) hessian_arg_error(what, std::string(name) + " is null");
}

/// natom of the vector overloads: 1 + the largest Shell::atom over the bases (0 without shells); a shell
/// without atom (Shell::atom < 0) is an error.
inline int hessian_natom(std::initializer_list<const Basis*> bases, const char* what) {
  int na = 0;
  for (const Basis* b : bases)
    for (std::size_t i = 0; i < b->nshell(); ++i) {
      const int a = b->shell(i).atom;
      if (a < 0)
        hessian_arg_error(what, "shell " + std::to_string(i) + " has no atom (Shell::atom < 0)");
      na = std::max(na, a + 1);
    }
  return na;
}

}  // namespace bite::drv
