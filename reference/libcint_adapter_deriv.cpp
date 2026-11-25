#include "libcint_adapter_deriv.hpp"

#include <array>
#include <stdexcept>

#include "ref/libcint_api.hpp"

namespace gtoint::ref {

namespace {

using Vec = std::vector<double>;

enum class Ip { Ovlp, Kin, Rinv, C2, C3ip1, C3ip2, O3ip1, C4ip1 };

CINTIntegralFunction* fn_of(Ip op, Angular ang) {
  const bool s = ang == Angular::Spherical;
  switch (op) {
    case Ip::Ovlp: return s ? int1e_ipovlp_sph : int1e_ipovlp_cart;
    case Ip::Kin: return s ? int1e_ipkin_sph : int1e_ipkin_cart;
    case Ip::Rinv: return s ? int1e_iprinv_sph : int1e_iprinv_cart;
    case Ip::C2: return s ? int2c2e_ip1_sph : int2c2e_ip1_cart;
    case Ip::C3ip1: return s ? int3c2e_ip1_sph : int3c2e_ip1_cart;
    case Ip::C3ip2: return s ? int3c2e_ip2_sph : int3c2e_ip2_cart;
    case Ip::O3ip1: return s ? int3c1e_ip1_sph : int3c1e_ip1_cart;
    case Ip::C4ip1: return s ? int2e_ip1_sph : int2e_ip1_cart;
  }
  throw std::logic_error("bad Ip");
}

std::size_t nfunc(const CintEnv& env, ShellRef s) {
  return static_cast<std::size_t>(env.basis(s.first).shell(s.second).nfunc);
}

// libcint ip block -> gtoint layout [3][d0]...[d_{n-1}], converted to d/d(centre of the first shell) (sign).
Vec raw(CintEnv& env, Ip op, const ShellRef* sh, std::size_t n) {
  int shls[4] = {0, 0, 0, 0};
  std::size_t dim[4] = {1, 1, 1, 1}, total = 1;
  for (std::size_t i = 0; i < n; ++i) {
    shls[i] = env.shell_index(sh[i].first, sh[i].second);
    dim[i] = nfunc(env, sh[i]);
    total *= dim[i];
  }
  Vec r(3 * total, 0.0);
  fn_of(op, env.angular())(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(),
                           const_cast<int*>((env.bas)().data()), env.nbas(), const_cast<double*>((env.env)().data()),
                           nullptr, nullptr);
  std::size_t rm[4] = {1, 1, 1, 1}, cm[4] = {1, 1, 1, 1};
  for (std::size_t i = n - 1; i-- > 0;) rm[i] = rm[i + 1] * dim[i + 1];
  for (std::size_t i = 1; i < n; ++i) cm[i] = cm[i - 1] * dim[i - 1];
  Vec out(3 * total);
  for (std::size_t f = 0; f < total; ++f) {
    std::size_t col = 0;
    for (std::size_t i = 0; i < n; ++i) col += ((f / rm[i]) % dim[i]) * cm[i];
    for (std::size_t c = 0; c < 3; ++c) out[c * total + f] = -r[c * total + col];
  }
  return out;
}

// omega handling for the Coulomb classes: erfc = full - erf
Vec raw_omega(CintEnv& env, Ip op, const ShellRef* sh, std::size_t n, double omega) {
  if (omega >= 0.0) {
    env.set_omega(omega);
    Vec r = raw(env, op, sh, n);
    env.set_omega(0.0);
    return r;
  }
  env.set_omega(0.0);
  Vec r = raw(env, op, sh, n);
  env.set_omega(-omega);
  const Vec e = raw(env, op, sh, n);
  env.set_omega(0.0);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
  return r;
}

// [3][src dims...] -> [3][dst dims...] with dst axis i = src axis perm[i]
Vec permute(const Vec& src, const std::size_t* sdim, const int* perm, std::size_t n) {
  std::size_t total = 1;
  for (std::size_t i = 0; i < n; ++i) total *= sdim[i];
  std::size_t ddim[4] = {1, 1, 1, 1}, sst[4] = {1, 1, 1, 1}, dst[4] = {1, 1, 1, 1};
  for (std::size_t i = 0; i < n; ++i) ddim[i] = sdim[perm[i]];
  for (std::size_t i = n - 1; i-- > 0;) sst[i] = sst[i + 1] * sdim[i + 1];
  for (std::size_t i = n - 1; i-- > 0;) dst[i] = dst[i + 1] * ddim[i + 1];
  Vec out(src.size());
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t f = 0; f < total; ++f) {
      std::size_t s = 0;
      for (std::size_t i = 0; i < n; ++i) s += ((f / dst[i]) % ddim[i]) * sst[perm[i]];
      out[c * total + f] = src[c * total + s];
    }
  return out;
}

void append(Vec& dst, const Vec& src, double f = 1.0) {
  for (double x : src) dst.push_back(f * x);
}

// two-centre block with libcint function op: A from (a, b), B from (b, a) transposed
Vec two_centre(CintEnv& env, Ip op, ShellRef a, ShellRef b, double omega) {
  const ShellRef ab[2] = {a, b}, ba[2] = {b, a};
  const Vec A = raw_omega(env, op, ab, 2, omega);
  const Vec Bs = raw_omega(env, op, ba, 2, omega);
  const std::size_t sd[2] = {nfunc(env, b), nfunc(env, a)};
  const int perm[2] = {1, 0};
  Vec out = A;
  append(out, permute(Bs, sd, perm, 2));
  return out;
}

std::array<double, 3> rinv_origin(const CintEnv& env) {
  return {(env.env)()[PTR_RINV_ORIG], (env.env)()[PTR_RINV_ORIG + 1], (env.env)()[PTR_RINV_ORIG + 2]};
}

}  // namespace

Vec overlap_deriv_block(CintEnv& env, ShellRef a, ShellRef b) { return two_centre(env, Ip::Ovlp, a, b, 0.0); }
Vec kinetic_deriv_block(CintEnv& env, ShellRef a, ShellRef b) { return two_centre(env, Ip::Kin, a, b, 0.0); }
Vec coulomb_2c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, double omega) {
  return two_centre(env, Ip::C2, a, b, omega);
}

Vec nuclear_deriv_block(CintEnv& env, ShellRef a, ShellRef b, std::span<const PointCharge> q) {
  const std::array<double, 3> saved = rinv_origin(env);
  const std::size_t blk = nfunc(env, a) * nfunc(env, b);
  Vec A(3 * blk, 0.0), B(3 * blk, 0.0), C;
  for (const PointCharge& pc : q) {
    env.set_rinv_origin(pc.position);
    const Vec tab = two_centre(env, Ip::Rinv, a, b, 0.0);  // d/dA, d/dB of <a|1/|r-C||b>
    for (std::size_t e = 0; e < 3 * blk; ++e) {
      const double ta = -pc.charge * tab[e], tb = -pc.charge * tab[3 * blk + e];
      A[e] += ta;
      B[e] += tb;
      C.push_back(-(ta + tb));
    }
  }
  env.set_rinv_origin(saved);
  Vec out = A;
  append(out, B);
  append(out, C);
  return out;
}

Vec coulomb_3c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, double omega) {
  const ShellRef abc[3] = {a, b, c}, bac[3] = {b, a, c};
  Vec out = raw_omega(env, Ip::C3ip1, abc, 3, omega);
  const std::size_t sd[3] = {nfunc(env, b), nfunc(env, a), nfunc(env, c)};
  const int perm[3] = {1, 0, 2};
  append(out, permute(raw_omega(env, Ip::C3ip1, bac, 3, omega), sd, perm, 3));
  append(out, raw_omega(env, Ip::C3ip2, abc, 3, omega));
  return out;
}

Vec overlap_3c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c) {
  const ShellRef abc[3] = {a, b, c}, bac[3] = {b, a, c};
  const Vec A = raw(env, Ip::O3ip1, abc, 3);
  const std::size_t sd[3] = {nfunc(env, b), nfunc(env, a), nfunc(env, c)};
  const int perm[3] = {1, 0, 2};
  const Vec B = permute(raw(env, Ip::O3ip1, bac, 3), sd, perm, 3);
  Vec out = A;
  append(out, B);
  for (std::size_t e = 0; e < A.size(); ++e) out.push_back(-(A[e] + B[e]));  // no int3c1e_ip2: invariance
  return out;
}

Vec coulomb_4c_deriv_block(CintEnv& env, ShellRef a, ShellRef b, ShellRef c, ShellRef d, double omega) {
  const std::size_t na = nfunc(env, a), nb = nfunc(env, b), nc = nfunc(env, c), nd = nfunc(env, d);
  const ShellRef s_abcd[4] = {a, b, c, d}, s_bacd[4] = {b, a, c, d}, s_cdab[4] = {c, d, a, b}, s_dcab[4] = {d, c, a, b};
  Vec out = raw_omega(env, Ip::C4ip1, s_abcd, 4, omega);
  {
    const std::size_t sd[4] = {nb, na, nc, nd};
    const int perm[4] = {1, 0, 2, 3};
    append(out, permute(raw_omega(env, Ip::C4ip1, s_bacd, 4, omega), sd, perm, 4));
  }
  {
    const std::size_t sd[4] = {nc, nd, na, nb};
    const int perm[4] = {2, 3, 0, 1};
    append(out, permute(raw_omega(env, Ip::C4ip1, s_cdab, 4, omega), sd, perm, 4));
  }
  {
    const std::size_t sd[4] = {nd, nc, na, nb};
    const int perm[4] = {2, 3, 1, 0};
    append(out, permute(raw_omega(env, Ip::C4ip1, s_dcab, 4, omega), sd, perm, 4));
  }
  return out;
}

// ---- whole tensors ---------------------------------------------------------------------------------------

namespace {

// loops over all shell tuples (slot i over basis bno[i]); blk(ids) returns [3][dims]; scatter into [3][N...]
template <class F>
Vec assemble3(const CintEnv& env, std::vector<int> bno, F&& blk) {
  const std::size_t n = bno.size();
  std::size_t N[4] = {1, 1, 1, 1}, nsh[4] = {1, 1, 1, 1}, gs[4] = {1, 1, 1, 1}, total = 1;
  for (std::size_t i = 0; i < n; ++i) {
    N[i] = env.basis(bno[i]).nbf();
    nsh[i] = env.basis(bno[i]).nshell();
    total *= N[i];
  }
  for (std::size_t i = n - 1; i-- > 0;) gs[i] = gs[i + 1] * N[i + 1];
  Vec out(3 * total, 0.0);
  if (total == 0) return out;
  std::size_t sidx[4] = {0, 0, 0, 0};
  for (;;) {
    ShellRef ids[4];
    std::size_t dim[4] = {1, 1, 1, 1}, off[4] = {0, 0, 0, 0}, bt = 1;
    for (std::size_t i = 0; i < n; ++i) {
      ids[i] = {bno[i], sidx[i]};
      const ShellView v = env.basis(bno[i]).shell(sidx[i]);
      dim[i] = static_cast<std::size_t>(v.nfunc);
      off[i] = v.offset;
      bt *= dim[i];
    }
    const Vec b = blk(ids);
    std::size_t rm[4] = {1, 1, 1, 1};
    for (std::size_t i = n - 1; i-- > 0;) rm[i] = rm[i + 1] * dim[i + 1];
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t f = 0; f < bt; ++f) {
        std::size_t g = 0;
        for (std::size_t i = 0; i < n; ++i) g += (off[i] + (f / rm[i]) % dim[i]) * gs[i];
        out[c * total + g] = b[c * bt + f];
      }
    std::size_t k = n;
    for (;;) {
      if (k == 0) return out;
      --k;
      if (++sidx[k] < nsh[k]) break;
      sidx[k] = 0;
    }
  }
}

}  // namespace

Vec overlap_deriv(const Basis& b) {
  CintEnv e({&b});
  return assemble3(e, {0, 0}, [&](const ShellRef* s) { return raw(e, Ip::Ovlp, s, 2); });
}
Vec kinetic_deriv(const Basis& b) {
  CintEnv e({&b});
  return assemble3(e, {0, 0}, [&](const ShellRef* s) { return raw(e, Ip::Kin, s, 2); });
}
Vec nuclear_deriv(const Basis& b, std::span<const PointCharge> q) {
  CintEnv e({&b});
  return assemble3(e, {0, 0}, [&](const ShellRef* s) {
    const std::size_t blk = nfunc(e, s[0]) * nfunc(e, s[1]);
    Vec r(3 * blk, 0.0);
    for (const PointCharge& pc : q) {
      e.set_rinv_origin(pc.position);
      const Vec t = raw(e, Ip::Rinv, s, 2);
      for (std::size_t i = 0; i < r.size(); ++i) r[i] -= pc.charge * t[i];
    }
    return r;
  });
}
Vec nuclear_charge_deriv(const Basis& b, std::span<const PointCharge> q) {
  const std::size_t n = b.nbf();
  Vec out;
  out.reserve(q.size() * 3 * n * n);
  for (const PointCharge& pc : q) {
    const PointCharge one[1] = {pc};
    const Vec T = nuclear_deriv(b, one);  // d/dA_mu of -q <mu|1/|r-C||nu>
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          out.push_back(-(T[(x * n + mu) * n + nu] + T[(x * n + nu) * n + mu]));
  }
  return out;
}
Vec coulomb_2c_deriv(const Basis& aux, double omega) {
  CintEnv e({&aux});
  return assemble3(e, {0, 0}, [&](const ShellRef* s) { return raw_omega(e, Ip::C2, s, 2, omega); });
}
Vec coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, double omega) {
  CintEnv e({&orb, &aux});
  return assemble3(e, {0, 0, 1}, [&](const ShellRef* s) { return raw_omega(e, Ip::C3ip1, s, 3, omega); });
}
Vec coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, double omega) {
  CintEnv e({&orb, &aux});
  return assemble3(e, {0, 0, 1}, [&](const ShellRef* s) { return raw_omega(e, Ip::C3ip2, s, 3, omega); });
}
Vec overlap_3c_deriv_orb(const Basis& orb, const Basis& aux) {
  CintEnv e({&orb, &aux});
  return assemble3(e, {0, 0, 1}, [&](const ShellRef* s) { return raw(e, Ip::O3ip1, s, 3); });
}
Vec coulomb_4c_deriv(const Basis& orb, double omega) {
  CintEnv e({&orb});
  return assemble3(e, {0, 0, 0, 0}, [&](const ShellRef* s) { return raw_omega(e, Ip::C4ip1, s, 4, omega); });
}

}  // namespace gtoint::ref
