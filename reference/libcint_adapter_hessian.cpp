#include "libcint_adapter_hessian.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "ref/libcint_api.hpp"

namespace bite::ref {

namespace {

using Vec = std::vector<double>;

std::size_t nf(const CintEnv& env, ShellRef s) {
  return static_cast<std::size_t>(env.basis(s.first).shell(s.second).nfunc);
}

// 9-component two-centre libcint block -> [9][a][b] (libcint: column-major functions, a fastest)
Vec raw9(CintEnv& env, CINTIntegralFunction* fn, ShellRef a, ShellRef b) {
  int shls[2] = {env.shell_index(a.first, a.second), env.shell_index(b.first, b.second)};
  const std::size_t da = nf(env, a), db = nf(env, b), blk = da * db;
  Vec r(9 * blk, 0.0);
  // (env.atm)() etc.: cint.h defines function-like macros atm / bas / env
  fn(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(), const_cast<int*>((env.bas)().data()),
     env.nbas(), const_cast<double*>((env.env)().data()), nullptr, nullptr);
  Vec out(9 * blk);
  for (std::size_t k = 0; k < 9; ++k)
    for (std::size_t i = 0; i < da; ++i)
      for (std::size_t j = 0; j < db; ++j) out[k * blk + i * db + j] = r[k * blk + j * da + i];
  return out;
}

Vec raw9_omega(CintEnv& env, CINTIntegralFunction* fn, ShellRef a, ShellRef b, double omega) {
  if (omega >= 0.0) {
    env.set_omega(omega);
    Vec r = raw9(env, fn, a, b);
    env.set_omega(0.0);
    return r;
  }
  env.set_omega(0.0);
  Vec r = raw9(env, fn, a, b);
  env.set_omega(-omega);
  const Vec e = raw9(env, fn, a, b);
  env.set_omega(0.0);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
  return r;
}

}  // namespace

Vec coulomb_2c_ipip1_block(CintEnv& env, ShellRef a, ShellRef b, double omega) {
  return raw9_omega(env, env.angular() == Angular::Spherical ? int2c2e_ipip1_sph : int2c2e_ipip1_cart, a, b, omega);
}
Vec coulomb_2c_ip1ip2_block(CintEnv& env, ShellRef a, ShellRef b, double omega) {
  return raw9_omega(env, env.angular() == Angular::Spherical ? int2c2e_ip1ip2_sph : int2c2e_ip1ip2_cart, a, b, omega);
}

Vec coulomb_2c_hessian(const Basis& aux, const Vec& c, const Vec& c2, double omega) {
  if (c.size() != aux.nbf() || c2.size() != aux.nbf()) throw std::invalid_argument("ref::coulomb_2c_hessian: size");
  int natom = 0;
  for (std::size_t s = 0; s < aux.nshell(); ++s) {
    if (aux.shell(s).atom < 0) throw std::invalid_argument("ref::coulomb_2c_hessian: shell without atom");
    natom = std::max(natom, aux.shell(s).atom + 1);
  }
  const std::size_t n = 3 * static_cast<std::size_t>(natom);
  Vec H(n * n, 0.0);
  CintEnv env({&aux});
  for (std::size_t i = 0; i < aux.nshell(); ++i)
    for (std::size_t j = 0; j < aux.nshell(); ++j) {
      const ShellView P = aux.shell(i), Q = aux.shell(j);
      const std::size_t di = static_cast<std::size_t>(P.nfunc), dj = static_cast<std::size_t>(Q.nfunc), blk = di * dj;
      const Vec aa = coulomb_2c_ipip1_block(env, {0, i}, {0, j}, omega);   // d2/dP dP (P|Q)  [9][P][Q]
      const Vec bb = coulomb_2c_ipip1_block(env, {0, j}, {0, i}, omega);   // d2/dQ dQ (Q|P)  [9][Q][P]
      const Vec ab = coulomb_2c_ip1ip2_block(env, {0, i}, {0, j}, omega);  // d2/dP dQ (P|Q)  [9][P][Q]
      const std::size_t A = 3 * static_cast<std::size_t>(P.atom), B = 3 * static_cast<std::size_t>(Q.atom);
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t y = 0; y < 3; ++y) {
          const std::size_t k = 3 * x + y;
          double saa = 0.0, sbb = 0.0, sab = 0.0;
          for (std::size_t p = 0; p < di; ++p)
            for (std::size_t q = 0; q < dj; ++q) {
              const double w = c[P.offset + p] * c2[Q.offset + q];
              saa += w * aa[k * blk + p * dj + q];
              sbb += w * bb[k * blk + q * di + p];
              sab += w * ab[k * blk + p * dj + q];
            }
          H[(A + x) * n + A + y] += saa;
          H[(B + x) * n + B + y] += sbb;
          H[(A + x) * n + B + y] += sab;
          H[(B + y) * n + A + x] += sab;
        }
    }
  return H;
}

}  // namespace bite::ref
