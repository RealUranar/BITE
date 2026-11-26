// C++-safe libcint include wrapper (TEST/BENCH ONLY - never include from library code).
// cint.h is generated into the cint build tree; cint_funcs.h lives in the libcint source tree.
// <complex> must be included OUTSIDE extern "C" (cint.h uses std::complex when compiled as C++).
#pragma once
#include <complex>
#include <cstdlib>

extern "C" {
#include "cint.h"
#include "cint_funcs.h"

// not declared in cint_funcs.h (plain 2c2e / 3c2e / 3c1e families and their optimisers)
extern CINTIntegralFunction int2c2e_sph;
extern CINTIntegralFunction int2c2e_cart;
extern CINTIntegralFunction int3c2e_sph;
extern CINTIntegralFunction int3c2e_cart;
extern CINTIntegralFunction int3c1e_sph;
extern CINTIntegralFunction int3c1e_cart;
extern CINTOptimizerFunction int2c2e_optimizer;
extern CINTOptimizerFunction int3c2e_optimizer;
extern CINTOptimizerFunction int3c1e_optimizer;

// already declared in cint_funcs.h (kept here as documentation of what we rely on; the
// redeclaration is identical and therefore harmless):
//   int2c2e_ip1_sph, int3c2e_ip1_sph, int3c2e_ip2_sph, int2e_sph, int1e_ovlp_sph, int1e_r_sph
// and in cint.h: CINTgto_norm, CINTcgto_spheric, CINTcgto_cart, CINTdel_optimizer
extern CINTIntegralFunction int2c2e_ip1_sph;
extern CINTIntegralFunction int3c2e_ip1_sph;
extern CINTIntegralFunction int3c2e_ip2_sph;

// not declared in cint_funcs.h of every libcint version; identical redeclarations are harmless
extern CINTIntegralFunction int1e_pnucp_sph;
extern CINTIntegralFunction int1e_pnucp_cart;

// derivative references (reference/libcint_adapter_deriv.cpp): not declared in cint_funcs.h
extern CINTIntegralFunction int3c1e_ip1_sph;
extern CINTIntegralFunction int3c1e_ip1_cart;
}
