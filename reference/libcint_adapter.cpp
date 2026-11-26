#include "libcint_adapter.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

#include "ref/libcint_api.hpp"

namespace gtoint::ref {

int ncomp(RefOp op) {
  switch (op) {
    case RefOp::Dipole: return 3;
    case RefOp::SecondMoment: return 9;
    default: return 1;
  }
}

int arity(RefOp op) {
  switch (op) {
    case RefOp::Coulomb3c:
    case RefOp::Overlap3c: return 3;
    case RefOp::Coulomb4c: return 4;
    default: return 2;
  }
}

double cart_fac_sp(int l) {
  constexpr double pi = 3.14159265358979323846;
  if (l == 0) return std::sqrt(1.0 / (4.0 * pi));
  if (l == 1) return std::sqrt(3.0 / (4.0 * pi));
  return 1.0;
}

namespace {
CINTIntegralFunction* select_fn(RefOp op, Angular ang) {
  const bool sph = ang == Angular::Spherical;
  switch (op) {
    case RefOp::Overlap: return sph ? int1e_ovlp_sph : int1e_ovlp_cart;
    case RefOp::Kinetic: return sph ? int1e_kin_sph : int1e_kin_cart;
    case RefOp::Rinv: return sph ? int1e_rinv_sph : int1e_rinv_cart;
    case RefOp::Dipole: return sph ? int1e_r_sph : int1e_r_cart;
    case RefOp::SecondMoment: return sph ? int1e_rr_sph : int1e_rr_cart;
    case RefOp::Coulomb2c: return sph ? int2c2e_sph : int2c2e_cart;
    case RefOp::Coulomb3c: return sph ? int3c2e_sph : int3c2e_cart;
    case RefOp::Overlap3c: return sph ? int3c1e_sph : int3c1e_cart;
    case RefOp::Coulomb4c: return sph ? int2e_sph : int2e_cart;
  }
  throw std::logic_error("bad RefOp");
}
}  // namespace

CintEnv::CintEnv(std::initializer_list<const Basis*> bases) : bases_(bases), angular_(Angular::Spherical) {
  if (bases_.empty() || bases_.size() > 4) throw std::invalid_argument("CintEnv: need 1..4 bases");
  angular_ = bases_[0]->angular();
  env_.assign(PTR_ENV_START, 0.0);
  env_[PTR_EXPCUTOFF] = 100.0;
  for (const Basis* b : bases_) {
    if (b->angular() != angular_) throw std::invalid_argument("CintEnv: mixed Angular");
    first_shell_.push_back(atm_.size() / ATM_SLOTS);
    for (std::size_t s = 0; s < b->nshell(); ++s) {
      const ShellView v = b->shell(s);
      const std::size_t ia = atm_.size() / ATM_SLOTS;
      atm_.resize(atm_.size() + ATM_SLOTS, 0);
      atm_[ia * ATM_SLOTS + CHARGE_OF] = 0;
      atm_[ia * ATM_SLOTS + PTR_COORD] = static_cast<int>(env_.size());
      env_.insert(env_.end(), v.center, v.center + 3);
      bas_.resize(bas_.size() + BAS_SLOTS, 0);
      int* p = &bas_[ia * BAS_SLOTS];
      p[ATOM_OF] = static_cast<int>(ia);
      p[ANG_OF] = v.l;
      p[NPRIM_OF] = v.nprim;
      p[NCTR_OF] = v.ncontr;
      p[PTR_EXP] = static_cast<int>(env_.size());
      env_.insert(env_.end(), v.exps, v.exps + v.nprim);
      p[PTR_COEFF] = static_cast<int>(env_.size());
      const double f = angular_ == Angular::Cartesian ? 1.0 / cart_fac_sp(v.l) : 1.0;
      for (int i = 0; i < v.ncontr * v.nprim; ++i) env_.push_back(v.coefs[i] * f);
    }
  }
}

int CintEnv::shell_index(int basis_no, std::size_t ishell) const {
  if (basis_no < 0 || static_cast<std::size_t>(basis_no) >= bases_.size() ||
      ishell >= bases_[static_cast<std::size_t>(basis_no)]->nshell())
    throw std::out_of_range("CintEnv::shell_index");
  return static_cast<int>(first_shell_[static_cast<std::size_t>(basis_no)] + ishell);
}

void CintEnv::set_omega(double omega) { env_[PTR_RANGE_OMEGA] = omega; }
void CintEnv::set_common_origin(const std::array<double, 3>& o) {
  for (int i = 0; i < 3; ++i) env_[PTR_COMMON_ORIG + i] = o[static_cast<std::size_t>(i)];
}
void CintEnv::set_rinv_origin(const std::array<double, 3>& o) {
  for (int i = 0; i < 3; ++i) env_[PTR_RINV_ORIG + i] = o[static_cast<std::size_t>(i)];
}

std::vector<double> CintEnv::block(RefOp op,
                                   std::initializer_list<std::pair<int, std::size_t>> shells) const {
  return block_n(op, shells.begin(), shells.size());
}

std::vector<double> CintEnv::block_n(RefOp op, const std::pair<int, std::size_t>* sh,
                                     std::size_t n) const {
  if (static_cast<int>(n) != arity(op)) throw std::invalid_argument("CintEnv::block: wrong shell count");
  int shls[4] = {0, 0, 0, 0};
  std::size_t dim[4] = {1, 1, 1, 1};
  std::size_t total = 1;
  for (std::size_t i = 0; i < n; ++i) {
    shls[i] = shell_index(sh[i].first, sh[i].second);
    dim[i] = static_cast<std::size_t>(bases_[static_cast<std::size_t>(sh[i].first)]->shell(sh[i].second).nfunc);
    total *= dim[i];
  }
  const std::size_t nc = static_cast<std::size_t>(ncomp(op));
  std::vector<double> raw(nc * total, 0.0);  // libcint may skip writing screened-out blocks
  select_fn(op, angular_)(raw.data(), nullptr, shls, const_cast<int*>(atm_.data()), natm(),
                          const_cast<int*>(bas_.data()), nbas(), env_.data(), nullptr, nullptr);
  // libcint: column-major (first shell fastest), component slowest -> gtoint row-major
  std::size_t rm[4] = {1, 1, 1, 1}, cm[4] = {1, 1, 1, 1};
  for (std::size_t i = n - 1; i-- > 0;) rm[i] = rm[i + 1] * dim[i + 1];
  for (std::size_t i = 1; i < n; ++i) cm[i] = cm[i - 1] * dim[i - 1];
  std::vector<double> out(nc * total);
  for (std::size_t f = 0; f < total; ++f) {
    std::size_t col = 0;
    for (std::size_t i = 0; i < n; ++i) col += ((f / rm[i]) % dim[i]) * cm[i];
    for (std::size_t c = 0; c < nc; ++c) out[c * total + f] = raw[c * total + col];
  }
  return out;
}

std::vector<double> CintEnv::nuclear_block(std::pair<int, std::size_t> a, std::pair<int, std::size_t> b,
                                           std::span<const PointCharge> charges) const {
  const std::array<double, 3> saved{env_[PTR_RINV_ORIG], env_[PTR_RINV_ORIG + 1], env_[PTR_RINV_ORIG + 2]};
  std::vector<double> sum;
  const std::pair<int, std::size_t> sh[2] = {a, b};
  for (const PointCharge& c : charges) {
    for (int i = 0; i < 3; ++i) env_[PTR_RINV_ORIG + i] = c.position[static_cast<std::size_t>(i)];
    std::vector<double> blk = block_n(RefOp::Rinv, sh, 2);
    if (sum.empty()) sum.assign(blk.size(), 0.0);
    for (std::size_t i = 0; i < blk.size(); ++i) sum[i] -= c.charge * blk[i];
  }
  if (sum.empty()) {
    const std::size_t na = static_cast<std::size_t>(bases_[static_cast<std::size_t>(a.first)]->shell(a.second).nfunc);
    const std::size_t nb = static_cast<std::size_t>(bases_[static_cast<std::size_t>(b.first)]->shell(b.second).nfunc);
    sum.assign(na * nb, 0.0);
  }
  for (int i = 0; i < 3; ++i) env_[PTR_RINV_ORIG + i] = saved[static_cast<std::size_t>(i)];
  return sum;
}

namespace {
using ShellId = std::pair<int, std::size_t>;
using BlockFn = std::function<std::vector<double>(const ShellId*, std::size_t)>;

// Loop over all shell tuples (slot i runs over basis bno[i]) and scatter blocks into the
// full [comp][mu]... tensor.
std::vector<double> assemble(const CintEnv& env, std::vector<int> bno, int nc, const BlockFn& fn) {
  const std::size_t n = bno.size();
  std::size_t nbf[4] = {1, 1, 1, 1}, nsh[4] = {1, 1, 1, 1}, gs[4] = {1, 1, 1, 1};
  std::size_t total = 1;
  for (std::size_t i = 0; i < n; ++i) {
    nbf[i] = env.basis(bno[i]).nbf();
    nsh[i] = env.basis(bno[i]).nshell();
    total *= nbf[i];
  }
  for (std::size_t i = n - 1; i-- > 0;) gs[i] = gs[i + 1] * nbf[i + 1];
  std::vector<double> out(static_cast<std::size_t>(nc) * total, 0.0);
  std::size_t sidx[4] = {0, 0, 0, 0};
  for (;;) {
    ShellId ids[4];
    std::size_t dim[4] = {1, 1, 1, 1}, off[4] = {0, 0, 0, 0}, btotal = 1;
    for (std::size_t i = 0; i < n; ++i) {
      ids[i] = {bno[i], sidx[i]};
      const ShellView v = env.basis(bno[i]).shell(sidx[i]);
      dim[i] = static_cast<std::size_t>(v.nfunc);
      off[i] = v.offset;
      btotal *= dim[i];
    }
    const std::vector<double> blk = fn(ids, n);
    std::size_t rm[4] = {1, 1, 1, 1};
    for (std::size_t i = n - 1; i-- > 0;) rm[i] = rm[i + 1] * dim[i + 1];
    for (int c = 0; c < nc; ++c)
      for (std::size_t f = 0; f < btotal; ++f) {
        std::size_t g = 0;
        for (std::size_t i = 0; i < n; ++i) g += (off[i] + (f / rm[i]) % dim[i]) * gs[i];
        out[static_cast<std::size_t>(c) * total + g] = blk[static_cast<std::size_t>(c) * btotal + f];
      }
    std::size_t k = n;  // odometer increment
    for (;;) {
      if (k == 0) return out;
      --k;
      if (++sidx[k] < nsh[k]) break;
      sidx[k] = 0;
    }
  }
}

std::vector<double> assemble_op(const CintEnv& env, RefOp op, std::vector<int> bno) {
  return assemble(env, std::move(bno), ncomp(op),
                  [&](const ShellId* s, std::size_t n) { return env.block_n(op, s, n); });
}
}  // namespace

std::vector<double> overlap(const Basis& b) {
  CintEnv e({&b});
  return assemble_op(e, RefOp::Overlap, {0, 0});
}
std::vector<double> overlap(const Basis& b1, const Basis& b2) {
  CintEnv e({&b1, &b2});
  return assemble_op(e, RefOp::Overlap, {0, 1});
}
std::vector<double> kinetic(const Basis& b) {
  CintEnv e({&b});
  return assemble_op(e, RefOp::Kinetic, {0, 0});
}
std::vector<double> nuclear(const Basis& b, std::span<const PointCharge> charges) {
  CintEnv e({&b});
  return assemble(e, {0, 0}, 1, [&](const ShellId* s, std::size_t) {
    return e.nuclear_block(s[0], s[1], charges);
  });
}
std::vector<double> pnucp(const Basis& b, std::span<const PointCharge> charges) {
  CintEnv e({&b});
  std::vector<int> atm = (e.atm)();
  std::vector<double> envv = (e.env)();
  for (const PointCharge& c : charges) {
    if (c.charge != std::round(c.charge)) throw std::invalid_argument("ref::pnucp: charges must be integers");
    const std::size_t ia = atm.size() / ATM_SLOTS;
    atm.resize(atm.size() + ATM_SLOTS, 0);
    atm[ia * ATM_SLOTS + CHARGE_OF] = static_cast<int>(c.charge);
    atm[ia * ATM_SLOTS + PTR_COORD] = static_cast<int>(envv.size());
    envv.insert(envv.end(), c.position.begin(), c.position.end());
  }
  const std::size_t n = b.nbf();
  std::vector<double> out(n * n, 0.0), raw;
  auto* fn = b.angular() == Angular::Spherical ? int1e_pnucp_sph : int1e_pnucp_cart;
  std::vector<int> bas = (e.bas)();
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView vi = b.shell(i), vj = b.shell(j);
      int shls[2] = {static_cast<int>(i), static_cast<int>(j)};
      const std::size_t di = static_cast<std::size_t>(vi.nfunc), dj = static_cast<std::size_t>(vj.nfunc);
      raw.assign(di * dj, 0.0);
      fn(raw.data(), nullptr, shls, atm.data(), static_cast<int>(atm.size() / ATM_SLOTS), bas.data(), e.nbas(),
         envv.data(), nullptr, nullptr);
      for (std::size_t x = 0; x < di; ++x)  // libcint block is column-major
        for (std::size_t y = 0; y < dj; ++y) out[(vi.offset + x) * n + vj.offset + y] = raw[y * di + x];
    }
  return out;
}
std::vector<double> dipole(const Basis& b, const std::array<double, 3>& origin) {
  CintEnv e({&b});
  e.set_common_origin(origin);
  return assemble_op(e, RefOp::Dipole, {0, 0});
}
std::vector<double> second_moment(const Basis& b, const std::array<double, 3>& origin) {
  CintEnv e({&b});
  e.set_common_origin(origin);
  return assemble_op(e, RefOp::SecondMoment, {0, 0});
}
std::vector<double> coulomb_2c(const Basis& aux, double omega) {
  CintEnv e({&aux});
  e.set_omega(omega);
  return assemble_op(e, RefOp::Coulomb2c, {0, 0});
}
std::vector<double> coulomb_3c(const Basis& orb, const Basis& aux, double omega) {
  CintEnv e({&orb, &aux});
  e.set_omega(omega);
  return assemble_op(e, RefOp::Coulomb3c, {0, 0, 1});
}
std::vector<double> overlap_3c(const Basis& orb, const Basis& aux) {
  CintEnv e({&orb, &aux});
  return assemble_op(e, RefOp::Overlap3c, {0, 0, 1});
}
std::vector<double> coulomb_4c(const Basis& orb, double omega) {
  CintEnv e({&orb});
  e.set_omega(omega);
  return assemble_op(e, RefOp::Coulomb4c, {0, 0, 0, 0});
}

}  // namespace gtoint::ref
