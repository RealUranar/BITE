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

// 9-component three-centre libcint block -> [9][a][b][c] (libcint: a fastest, then b, then c)
Vec raw9_3(CintEnv& env, CINTIntegralFunction* fn, ShellRef a, ShellRef b, ShellRef c) {
  int shls[3] = {env.shell_index(a.first, a.second), env.shell_index(b.first, b.second),
                 env.shell_index(c.first, c.second)};
  const std::size_t da = nf(env, a), db = nf(env, b), dc = nf(env, c), blk = da * db * dc;
  Vec r(9 * blk, 0.0);
  fn(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(), const_cast<int*>((env.bas)().data()),
     env.nbas(), const_cast<double*>((env.env)().data()), nullptr, nullptr);
  Vec out(9 * blk);
  for (std::size_t k = 0; k < 9; ++k)
    for (std::size_t i = 0; i < da; ++i)
      for (std::size_t j = 0; j < db; ++j)
        for (std::size_t m = 0; m < dc; ++m) out[k * blk + (i * db + j) * dc + m] = r[k * blk + (m * db + j) * da + i];
  return out;
}

Vec raw9_3_omega(CintEnv& env, CINTIntegralFunction* fn, ShellRef a, ShellRef b, ShellRef c, double omega) {
  if (omega >= 0.0) {
    env.set_omega(omega);
    Vec r = raw9_3(env, fn, a, b, c);
    env.set_omega(0.0);
    return r;
  }
  env.set_omega(0.0);
  Vec r = raw9_3(env, fn, a, b, c);
  env.set_omega(-omega);
  const Vec e = raw9_3(env, fn, a, b, c);
  env.set_omega(0.0);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
  return r;
}

// [9][b][a][c] -> [9][a][b][c]
Vec swap_ab(const Vec& s, std::size_t da, std::size_t db, std::size_t dc) {
  const std::size_t blk = da * db * dc;
  Vec out(s.size());
  for (std::size_t k = 0; k < 9; ++k)
    for (std::size_t i = 0; i < da; ++i)
      for (std::size_t j = 0; j < db; ++j)
        for (std::size_t m = 0; m < dc; ++m) out[k * blk + (i * db + j) * dc + m] = s[k * blk + (j * da + i) * dc + m];
  return out;
}

constexpr int kSym6[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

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

namespace bite::ref {

Vec coulomb_3c_hess_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, double omega) {
  const bool sph = env.angular() == Angular::Spherical;
  const std::size_t da = nf(env, a), db = nf(env, b), dc = nf(env, c), blk = da * db * dc;
  const Vec aa = raw9_3_omega(env, sph ? int3c2e_ipip1_sph : int3c2e_ipip1_cart, a, b, c, omega);
  const Vec ab = raw9_3_omega(env, sph ? int3c2e_ipvip1_sph : int3c2e_ipvip1_cart, a, b, c, omega);
  const Vec ac = raw9_3_omega(env, sph ? int3c2e_ip1ip2_sph : int3c2e_ip1ip2_cart, a, b, c, omega);
  const Vec bb = swap_ab(raw9_3_omega(env, sph ? int3c2e_ipip1_sph : int3c2e_ipip1_cart, b, a, c, omega), da, db, dc);
  const Vec bc = swap_ab(raw9_3_omega(env, sph ? int3c2e_ip1ip2_sph : int3c2e_ip1ip2_cart, b, a, c, omega), da, db, dc);
  const Vec cc = raw9_3_omega(env, sph ? int3c2e_ipip2_sph : int3c2e_ipip2_cart, a, b, c, omega);
  Vec out;
  out.reserve(45 * blk);
  auto sym = [&](const Vec& v) {
    for (const auto& e : kSym6) {
      const auto at = v.begin() + (3 * e[0] + e[1]) * blk;
      out.insert(out.end(), at, at + blk);
    }
  };
  auto full = [&](const Vec& v) { out.insert(out.end(), v.begin(), v.end()); };
  sym(aa);
  full(ab);
  full(ac);
  sym(bb);
  full(bc);
  sym(cc);
  return out;
}

namespace {

// 9-component four-centre libcint block of the shells s[p[0]], s[p[1]], s[p[2]], s[p[3]] (p: a permutation of the
// centres a, b, c, d = 0..3) -> [9][a][b][c][d] (libcint: first shell fastest)
Vec raw9_4(CintEnv& env, CINTIntegralFunction* fn, const ShellRef* s, const int* p) {
  int shls[4];
  std::size_t dim[4], dp[4];
  for (int k = 0; k < 4; ++k) {
    shls[k] = env.shell_index(s[p[k]].first, s[p[k]].second);
    dim[k] = nf(env, s[k]);
  }
  for (int k = 0; k < 4; ++k) dp[k] = dim[p[k]];
  const std::size_t blk = dim[0] * dim[1] * dim[2] * dim[3];
  Vec r(9 * blk, 0.0);
  fn(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(), const_cast<int*>((env.bas)().data()),
     env.nbas(), const_cast<double*>((env.env)().data()), nullptr, nullptr);
  Vec out(9 * blk);
  std::size_t idx[4];
  for (std::size_t i = 0; i < dim[0]; ++i)
    for (std::size_t j = 0; j < dim[1]; ++j)
      for (std::size_t k = 0; k < dim[2]; ++k)
        for (std::size_t l = 0; l < dim[3]; ++l) {
          idx[0] = i;
          idx[1] = j;
          idx[2] = k;
          idx[3] = l;
          const std::size_t src = idx[p[0]] + dp[0] * (idx[p[1]] + dp[1] * (idx[p[2]] + dp[2] * idx[p[3]]));
          const std::size_t dst = ((i * dim[1] + j) * dim[2] + k) * dim[3] + l;
          for (std::size_t c = 0; c < 9; ++c) out[c * blk + dst] = r[c * blk + src];
        }
  return out;
}

Vec raw9_4_omega(CintEnv& env, CINTIntegralFunction* fn, const ShellRef* s, const int* p, double omega) {
  if (omega >= 0.0) {
    env.set_omega(omega);
    Vec r = raw9_4(env, fn, s, p);
    env.set_omega(0.0);
    return r;
  }
  env.set_omega(0.0);
  Vec r = raw9_4(env, fn, s, p);
  env.set_omega(-omega);
  const Vec e = raw9_4(env, fn, s, p);
  env.set_omega(0.0);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
  return r;
}

}  // namespace

Vec coulomb_4c_hess_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, ShellRef d, double omega) {
  const bool sph = env.angular() == Angular::Spherical;
  const ShellRef s[4] = {a, b, c, d};
  const std::size_t blk = nf(env, a) * nf(env, b) * nf(env, c) * nf(env, d);
  CINTIntegralFunction* ipip1 = sph ? int2e_ipip1_sph : int2e_ipip1_cart;
  CINTIntegralFunction* ipvip1 = sph ? int2e_ipvip1_sph : int2e_ipvip1_cart;
  CINTIntegralFunction* ip1ip2 = sph ? int2e_ip1ip2_sph : int2e_ip1ip2_cart;
  static const int pabcd[4] = {0, 1, 2, 3}, pbacd[4] = {1, 0, 2, 3}, pabdc[4] = {0, 1, 3, 2}, pbadc[4] = {1, 0, 3, 2},
                   pcdab[4] = {2, 3, 0, 1}, pdcab[4] = {3, 2, 0, 1};
  Vec out;
  out.reserve(78 * blk);
  auto sym = [&](const Vec& v) {
    for (const auto& e : kSym6) {
      const auto at = v.begin() + (3 * e[0] + e[1]) * blk;
      out.insert(out.end(), at, at + blk);
    }
  };
  auto full = [&](const Vec& v) { out.insert(out.end(), v.begin(), v.end()); };
  sym(raw9_4_omega(env, ipip1, s, pabcd, omega));    // AA
  full(raw9_4_omega(env, ipvip1, s, pabcd, omega));  // AB
  full(raw9_4_omega(env, ip1ip2, s, pabcd, omega));  // AC
  full(raw9_4_omega(env, ip1ip2, s, pabdc, omega));  // AD
  sym(raw9_4_omega(env, ipip1, s, pbacd, omega));    // BB
  full(raw9_4_omega(env, ip1ip2, s, pbacd, omega));  // BC
  full(raw9_4_omega(env, ip1ip2, s, pbadc, omega));  // BD
  sym(raw9_4_omega(env, ipip1, s, pcdab, omega));    // CC
  full(raw9_4_omega(env, ipvip1, s, pcdab, omega));  // CD
  sym(raw9_4_omega(env, ipip1, s, pdcab, omega));    // DD
  return out;
}

Vec coulomb_3c_hessian(const Basis& orb, const Basis& aux, const Vec& D, const Vec& c, double omega) {
  const std::size_t n = orb.nbf();
  if (D.size() != n * n || c.size() != aux.nbf()) throw std::invalid_argument("ref::coulomb_3c_hessian: size");
  int natom = 0;
  for (const Basis* b : {&orb, &aux})
    for (std::size_t s = 0; s < b->nshell(); ++s) {
      if (b->shell(s).atom < 0) throw std::invalid_argument("ref::coulomb_3c_hessian: shell without atom");
      natom = std::max(natom, b->shell(s).atom + 1);
    }
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  Vec H(g * g, 0.0);
  CintEnv env({&orb, &aux});
  // centre pairs of the block layout: (first centre, second centre, offset, symmetric)
  struct CP {
    int c0, c1, off;
    bool sym;
  };
  const CP cps[6] = {{0, 0, 0, true}, {0, 1, 6, false}, {0, 2, 15, false},
                     {1, 1, 24, true}, {1, 2, 30, false}, {2, 2, 39, true}};
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j < orb.nshell(); ++j)
      for (std::size_t k = 0; k < aux.nshell(); ++k) {
        const ShellView A = orb.shell(i), B = orb.shell(j), C = aux.shell(k);
        const std::size_t da = static_cast<std::size_t>(A.nfunc), db = static_cast<std::size_t>(B.nfunc),
                          dc = static_cast<std::size_t>(C.nfunc), blk = da * db * dc;
        const Vec h = coulomb_3c_hess_block(env, {0, i}, {0, j}, {1, k}, omega);
        const std::size_t at[3] = {3 * static_cast<std::size_t>(A.atom), 3 * static_cast<std::size_t>(B.atom),
                                   3 * static_cast<std::size_t>(C.atom)};
        for (const CP& cp : cps) {
          const int ncomp = cp.sym ? 6 : 9;
          for (int e = 0; e < ncomp; ++e) {
            const std::size_t x = cp.sym ? kSym6[e][0] : static_cast<std::size_t>(e / 3);
            const std::size_t y = cp.sym ? kSym6[e][1] : static_cast<std::size_t>(e % 3);
            const double* blkp = h.data() + static_cast<std::size_t>(cp.off + e) * blk;
            double s = 0.0;
            for (std::size_t p = 0; p < da; ++p)
              for (std::size_t q = 0; q < db; ++q) {
                const double d = D[(A.offset + p) * n + B.offset + q];
                for (std::size_t r = 0; r < dc; ++r) s += d * c[C.offset + r] * blkp[(p * db + q) * dc + r];
              }
            const std::size_t r0 = at[cp.c0] + x, c0 = at[cp.c1] + y;
            H[r0 * g + c0] += s;
            if (cp.sym) {
              if (x != y) H[(at[cp.c0] + y) * g + at[cp.c1] + x] += s;
            } else {
              H[c0 * g + r0] += s;
            }
          }
        }
      }
  return H;
}

}  // namespace bite::ref
