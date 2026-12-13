// StoredJK (bite/stored_jk.hpp): agreement with build_jk, screening, difference densities, thread
// independence, the memory budget, and the save / load file checks.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.hpp"
#include "bite/stored_jk.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

constexpr std::size_t kBig = std::size_t{1} << 34;

ExecOptions opts(double omega = 0.0, bool nsk = false) {
  ExecOptions o;
  o.omega = omega;
  o.nonsymmetric_k = nsk;
  return o;
}

StoredJK make(const Basis& b, const ExecOptions& o) {
  std::string why;
  auto s = StoredJK::create(b, o, kBig, &why);
  REQUIRE_MESSAGE(s.has_value(), why);
  return std::move(*s);
}

JKResult run(const StoredJK& s, const Vec& D, bool wj, bool wk, const ExecOptions& o) {
  const std::size_t n2 = s.nbf() * s.nbf(), nd = D.size() / n2;
  JKResult r;
  if (wj) r.J.assign(nd * n2, 0.0);
  if (wk) r.K.assign(nd * n2, 0.0);
  s.contract(nd, D.data(), wj ? r.J.data() : nullptr, wk ? r.K.data() : nullptr, o);
  return r;
}

Vec cat(const Vec& a, const Vec& b) {
  Vec r = a;
  r.insert(r.end(), b.begin(), b.end());
  return r;
}

bool exactly_symmetric(const Vec& M, std::size_t n) {
  for (std::size_t d = 0; d < M.size() / (n * n); ++d)
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < a; ++b)
        if (M[d * n * n + a * n + b] != M[d * n * n + b * n + a]) return false;
  return true;
}

double max_diff(const Vec& a, const Vec& b) {
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

/// documented bound nbf^2 * tau * max(1, max|D|)
double bound(const Basis& b, double tau, const Vec& D) {
  const double n = static_cast<double>(b.nbf());
  return n * n * tau * std::max(1.0, max_abs(D));
}

/// every mode of build_jk against the stored object for one basis and omega
void check_against_build_jk(const Basis& orb, double omega, std::uint64_t seed) {
  const StoredJK s = make(orb, opts(omega));
  const std::size_t n = orb.nbf();
  const Vec Dsym = cat(random_density(orb, seed), random_density(orb, seed + 1));
  const Vec Dns = cat(random_density(orb, seed + 2, false), random_density(orb, seed + 3, false));
  for (const Vec* D : {&Dsym, &Dns})
    for (bool nsk : {false, true}) {
      const ExecOptions o = opts(omega, nsk);
      INFO("omega " << omega << (D == &Dsym ? " symmetric" : " non-symmetric") << " nsk " << nsk);
      const JKResult ref = build_jk(orb, *D, true, true, o);
      const JKResult x = run(s, *D, true, true, o);
      CHECK(rel_err(x.J, ref.J) <= 1e-12);
      CHECK(rel_err(x.K, ref.K) <= 1e-12);
      CHECK(exactly_symmetric(x.J, n));
      if (!nsk || D == &Dsym) CHECK(exactly_symmetric(x.K, n));
      const JKResult j = run(s, *D, true, false, o), k = run(s, *D, false, true, o);
      CHECK(j.K.empty());
      CHECK(k.J.empty());
      CHECK(rel_err(j.J, build_jk(orb, *D, true, false, o).J) <= 1e-12);
      CHECK(rel_err(k.K, build_jk(orb, *D, false, true, o).K) <= 1e-12);
    }
}

Basis rebuilt(const Basis& b, std::vector<Shell> shells) { return Basis(std::move(shells), b.angular(), b.normalization()); }

std::filesystem::path temp_file(const char* stem) {
  return std::filesystem::temp_directory_path() / (std::string(stem) + "_" + std::to_string(std::random_device{}()) + ".gjk");
}

}  // namespace

TEST_CASE("StoredJK: agreement with build_jk (water, ammonia; def2-SVP, cc-pVTZ; omega 0, +-0.4)") {
  for (const auto& at : {water(), ammonia()}) {
    const Basis svp = load_basis(at, "def2-svp");
    for (double omega : {0.0, 0.4, -0.4}) check_against_build_jk(svp, omega, 7);
    check_against_build_jk(load_basis(at, "cc-pvtz"), 0.0, 17);
  }
}

TEST_CASE("StoredJK: random general contractions up to l = 4, spherical and cartesian") {
  std::mt19937_64 rng(99);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = random_basis(rng, {{0, 3, 2}, {1, 2, 2}, {2, 2, 1}, {3, 1, 2}, {4, 2, 1}, {1, 1, 1}}, ang, 1.5);
    INFO((ang == Angular::Spherical ? "spherical" : "cartesian"));
    for (double omega : {0.0, 0.4, -0.4}) check_against_build_jk(orb, omega, 23);
    // unscreened against the dense tensor
    ExecOptions off;
    off.screening = Screening::off();
    const StoredJK s = make(orb, off);
    const Vec D = random_density(orb, 5);
    Vec Jr, Kr;
    reference_jk(orb, 1, D.data(), Jr, Kr);
    const JKResult x = run(s, D, true, true, off);
    CHECK(rel_err(x.J, Jr) <= 1e-11);
    CHECK(rel_err(x.K, Kr) <= 1e-11);
  }
}

TEST_CASE("StoredJK: separated fragments drop pairs; results within the screening bound") {
  const Basis orb = load_basis(water_dimer_far(), "def2-svp");
  ExecOptions off;
  off.screening = Screening::off();
  for (double tau : {1e-14, 1e-10}) {
    ExecOptions o;
    o.screening.threshold = tau;
    const std::size_t screened = StoredJK::bytes_needed(orb, o), full = StoredJK::bytes_needed(orb, off);
    INFO("tau " << tau << " bytes " << screened << " of " << full);
    CHECK(screened < full);
    if (tau == 1e-10) CHECK(screened < full / 2);
    const StoredJK s = make(orb, o);
    CHECK(s.bytes() == screened);
    const Vec D = cat(random_density(orb, 31), random_density(orb, 32));
    const JKResult ref = build_jk(orb, D, true, true, off);
    const JKResult x = run(s, D, true, true, o), y = run(s, D, true, true, off);
    for (const JKResult* r : {&x, &y}) {
      CHECK(max_diff(r->J, ref.J) <= bound(orb, tau, D));
      CHECK(max_diff(r->K, ref.K) <= bound(orb, tau, D));
    }
    const JKResult bj = build_jk(orb, D, true, true, o);
    CHECK(rel_err(x.J, bj.J) <= 1e-12);
    CHECK(rel_err(x.K, bj.K) <= 1e-12);
  }
}

TEST_CASE("StoredJK: difference densities") {
  const auto at = water();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n2 = orb.nbf() * orb.nbf();
  const StoredJK s = make(orb, opts());
  const Vec D0 = core_density(orb, at);
  Vec dD = random_density(orb, 41);
  for (double& x : dD) x *= 1e-9;
  Vec D1(n2);
  for (std::size_t i = 0; i < n2; ++i) D1[i] = D0[i] + dD[i];
  ExecOptions off;
  off.screening = Screening::off();
  for (double tau : {1e-14, 1e-11}) {
    ExecOptions o;
    o.screening.threshold = tau;
    INFO("tau " << tau);
    const JKResult a = run(s, D0, true, true, o), b = run(s, dD, true, true, o);
    const JKResult ref = build_jk(orb, D1, true, true, off);
    Vec J(n2), K(n2);
    for (std::size_t i = 0; i < n2; ++i) {
      J[i] = a.J[i] + b.J[i];
      K[i] = a.K[i] + b.K[i];
    }
    // skipping error of both calls plus rounding of the (large) D0 part
    const double tolJ = 2.0 * bound(orb, tau, D1) + 1e-13 * max_abs(ref.J);
    const double tolK = 2.0 * bound(orb, tau, D1) + 1e-13 * max_abs(ref.K);
    CHECK(max_diff(J, ref.J) <= tolJ);
    CHECK(max_diff(K, ref.K) <= tolK);
    // the skipped part of the difference build alone is within the bound
    const JKResult bx = run(s, dD, true, true, off);
    CHECK(max_diff(b.J, bx.J) <= bound(orb, tau, dD));
    CHECK(max_diff(b.K, bx.K) <= bound(orb, tau, dD));
    CHECK(max_diff(run(s, dD, true, false, o).J, bx.J) <= bound(orb, tau, dD));
    CHECK(max_diff(run(s, dD, false, true, o).K, bx.K) <= bound(orb, tau, dD));
    if (tau == 1e-11) CHECK(max_diff(b.J, bx.J) > 0.0);  // something really was skipped
  }
  const Vec Z(n2, 0.0);
  for (const ExecOptions& o : {opts(), off}) {
    const JKResult z = run(s, Z, true, true, o);
    CHECK(max_abs(z.J) == 0.0);
    CHECK(max_abs(z.K) == 0.0);
  }
}

TEST_CASE("StoredJK: bit-identical for 1 and 4 threads (build and contraction)") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  ExecOptions o1 = opts(0.4, true), o4 = o1;
  o1.nthreads = 1;
  o4.nthreads = 4;
  const StoredJK s1 = make(orb, o1), s4 = make(orb, o4);
  const Vec D = cat(random_density(orb, 51, false), random_density(orb, 52));
  const JKResult a = run(s1, D, true, true, o1), b = run(s1, D, true, true, o4), c = run(s4, D, true, true, o4);
  CHECK(bit_equal(a.J, b.J));
  CHECK(bit_equal(a.K, b.K));
  CHECK(bit_equal(a.J, c.J));
  CHECK(bit_equal(a.K, c.K));
}

TEST_CASE("StoredJK: partly screened difference densities fold exactly the parts their chunks write") {
  // Two waters 10 A apart: a difference density on one of them (and much smaller or none on the other) leaves
  // whole bra rows and parts of others without a quartet, so the chunks write (and the fold adds) only a part of
  // their buffers, which are reused by later chunks and calls. Bit-identical for every thread count and window
  // (buffer_bytes 8: one chunk ahead of the fold), equal to build_jk with the same screening, the same bits in
  // repeated calls on one object and through the streaming form (per-quartet path).
  const auto at = water_dimer_far();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n, h = n / 2;  // functions of the first water: 0 .. h-1
  const StoredJK s = make(orb, opts());
  const Vec D0 = core_density(orb, at);
  auto part = [&](double fa, double fb) {
    Vec d(n2, 0.0);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) d[a * n + b] = D0[a * n + b] * (a < h && b < h ? fa : a >= h && b >= h ? fb : 0.0);
    return d;
  };
  const Vec dA = part(1e-8, 0.0), dAB = part(1e-6, 1e-12), tiny = part(1e-30, 1e-30);
  const auto file = temp_file("sjk_part");
  std::string why;
  auto str = StoredJK::create_streaming(file, orb, opts(), StoredJK::min_stream_buffer_bytes(orb, opts()) * 4, &why);
  REQUIRE_MESSAGE(str.has_value(), why);
  for (const Vec* dD : {&dA, &dAB, &tiny})
    for (int nd : {1, 2})
      for (bool nsk : {false, true}) {
        Vec D = *dD;
        if (nd == 2) D = cat(*dD, part(0.0, 1e-9));
        if (nsk) D[1] += 1e-10;  // non-symmetric
        ExecOptions o1 = opts(0.0, nsk), o4 = o1, o3 = o1;
        o1.screening.threshold = o4.screening.threshold = o3.screening.threshold = 1e-11;
        o1.nthreads = 1;
        o4.nthreads = 4;
        o3.nthreads = 3;
        o3.buffer_bytes = 8;
        for (int what = 0; what < 3; ++what) {
          const bool wj = what != 1, wk = what != 0;
          INFO("density " << (dD == &dA ? "A" : dD == &dAB ? "AB" : "tiny") << " nd " << nd << " nsk " << nsk << " J " << wj
                          << " K " << wk);
          const JKResult a = run(s, D, wj, wk, o1), b = run(s, D, wj, wk, o4), c = run(s, D, wj, wk, o3);
          run(s, D0, true, true, o4);  // a full call in between: buffers written everywhere
          const JKResult d = run(s, D, wj, wk, o4), e = run(*str, D, wj, wk, o4);
          for (const JKResult* x : {&b, &c, &d, &e}) {
            CHECK(bit_equal(a.J, x->J));
            CHECK(bit_equal(a.K, x->K));
          }
          const JKResult ref = build_jk(orb, D, wj, wk, o4);
          if (dD == &tiny && nd == 1 && !nsk) {  // every quartet skipped
            CHECK(max_abs(a.J) == 0.0);
            CHECK(max_abs(a.K) == 0.0);
          } else {
            if (wj) CHECK(rel_err(a.J, ref.J) <= 1e-12);
            if (wk) CHECK(rel_err(a.K, ref.K) <= 1e-12);
          }
        }
      }
  str.reset();
  std::filesystem::remove(file);
}

TEST_CASE("StoredJK: bytes_needed and the memory budget") {
  const Basis orb = load_basis(water(), "def2-svp");
  for (const ExecOptions& o : {opts(), opts(-0.4)}) {
    const std::size_t need = StoredJK::bytes_needed(orb, o);
    std::string why;
    auto s = StoredJK::create(orb, o, need, &why);
    REQUIRE(s.has_value());
    CHECK(s->bytes() == need);
    CHECK(!StoredJK::create(orb, o, need - 1, &why).has_value());
    CHECK(why.find("budget") != std::string::npos);
  }
}

TEST_CASE("StoredJK: save / load round trip and rejection of foreign files") {
  const auto at = water();
  const Basis orb = load_basis(at, "def2-svp");
  const ExecOptions o = opts(0.4);
  const StoredJK s = make(orb, o);
  const auto path = temp_file("bite_stored_jk");
  s.save(path);
  auto tmp = path;
  tmp += ".tmp";
  CHECK(!std::filesystem::exists(tmp));
  const Vec D = random_density(orb, 61, false);
  std::string why;
  {
    auto l = StoredJK::load(path, orb, o, kBig, &why);
    REQUIRE_MESSAGE(l.has_value(), why);
    CHECK(l->bytes() == s.bytes());
    const JKResult a = run(s, D, true, true, opts(0.4, true)), b = run(*l, D, true, true, opts(0.4, true));
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
    CHECK(!StoredJK::load(path, orb, o, s.bytes() - 1, &why).has_value());
  }
  auto rejected = [&](const Basis& b, const ExecOptions& op, const std::filesystem::path& p, const char* what) {
    why.clear();
    INFO(std::string(what));
    CHECK(!StoredJK::load(p, b, op, kBig, &why).has_value());
    CHECK(!why.empty());
    MESSAGE((std::string(what) + ": " + why));
  };
  std::vector<Shell> sh(orb.input_shells().begin(), orb.input_shells().end());
  {
    auto g = sh;
    for (Shell& x : g)
      if (x.atom == 1) x.center[0] += 1e-6;
    rejected(rebuilt(orb, g), o, path, "changed geometry");
  }
  {
    auto e = sh;
    e[2].exponents[0] *= 1.0 + 1e-12;
    rejected(rebuilt(orb, e), o, path, "changed exponent");
  }
  rejected(load_basis(at, "def2-svp", Angular::Cartesian), o, path, "changed angular type");
  rejected(orb, opts(0.41), path, "changed omega");
  {
    ExecOptions t = o;
    t.screening.threshold = 1e-12;
    rejected(orb, t, path, "changed threshold");
  }
  rejected(orb, o, path.string() + ".missing", "missing file");
  // damaged copies
  std::vector<char> bytes(std::filesystem::file_size(path));
  {
    std::ifstream f(path, std::ios::binary);
    f.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  const auto bad = temp_file("bite_stored_jk_bad");
  auto write = [&](const std::vector<char>& v) {
    std::ofstream f(bad, std::ios::binary | std::ios::trunc);
    f.write(v.data(), static_cast<std::streamsize>(v.size()));
  };
  {
    auto t = bytes;
    t.resize(t.size() - 1000);
    write(t);
    rejected(orb, o, bad, "truncated payload");
  }
  {
    auto t = bytes;
    t[t.size() / 2] ^= 0x10;
    write(t);
    rejected(orb, o, bad, "flipped payload byte");
  }
  {
    auto t = bytes;
    t.push_back(0);
    write(t);
    rejected(orb, o, bad, "extended file");
  }
  std::filesystem::remove(bad);
  std::filesystem::remove(path);
}

TEST_CASE("StoredJK: symmetric input with nonsymmetric_k takes the default path; J agrees with build_jk") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  const StoredJK s = make(orb, opts());
  const Vec Dsym = cat(random_density(orb, 61), random_density(orb, 62));
  const JKResult a = run(s, Dsym, true, true, opts(0.0, false)), b = run(s, Dsym, true, true, opts(0.0, true));
  CHECK(bit_equal(a.J, b.J));
  CHECK(bit_equal(a.K, b.K));
  const JKResult ref = build_jk(orb, Dsym, true, true, opts());
  CHECK(rel_err(a.J, ref.J) <= 1e-12);
  CHECK(rel_err(a.K, ref.K) <= 1e-12);
}

TEST_CASE("direct and stored JK handle mixed symmetric and nonsymmetric densities") {
  const Basis orb({{0, {0.0, 0.1, 0.0}, {0.7}, {1.0}},
                   {1, {1.5, 0.0, 0.3}, {1.3}, {1.0}}}, Angular::Spherical);
  const Vec D = cat(cat(random_density(orb, 71), random_density(orb, 72, false)),
                    cat(random_density(orb, 73), random_density(orb, 74, false)));
  const std::size_t n2 = orb.nbf() * orb.nbf();
  ExecOptions one = opts(0.0, true);
  one.screening = Screening::off();
  one.nthreads = 1;
  ExecOptions many = one;
  many.nthreads = 4;
  const StoredJK stored = make(orb, one);
  const JKResult direct = build_jk(orb, D, true, true, one);
  const JKResult direct_many = build_jk(orb, D, true, true, many);
  const JKResult cached = run(stored, D, true, true, one);
  const JKResult cached_many = run(stored, D, true, true, many);
  CHECK(bit_equal(direct.J, direct_many.J));
  CHECK(bit_equal(direct.K, direct_many.K));
  CHECK(bit_equal(cached.J, cached_many.J));
  CHECK(bit_equal(cached.K, cached_many.K));
  CHECK(rel_err(direct.J, cached.J) <= 1e-12);
  CHECK(rel_err(direct.K, cached.K) <= 1e-12);
  for (std::size_t d = 0; d < 4; ++d) {
    const Vec single(D.begin() + static_cast<std::ptrdiff_t>(d * n2),
                     D.begin() + static_cast<std::ptrdiff_t>((d + 1) * n2));
    const JKResult x = build_jk(orb, single, true, true, one);
    const JKResult y = run(stored, single, true, true, one);
    const auto offset = static_cast<std::ptrdiff_t>(d * n2);
    CHECK(std::equal(x.J.begin(), x.J.end(), direct.J.begin() + offset));
    CHECK(std::equal(x.K.begin(), x.K.end(), direct.K.begin() + offset));
    CHECK(std::equal(y.J.begin(), y.J.end(), cached.J.begin() + offset));
    CHECK(std::equal(y.K.begin(), y.K.end(), cached.K.begin() + offset));
  }
}

TEST_CASE("StoredJK streaming: bit-identical to the in-memory form, values in memory bounded by the buffer") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  const ExecOptions o = opts(0.4);
  const StoredJK mem = make(orb, o);
  const auto path = temp_file("bite_stored_jk_stream");
  mem.save(path);
  const std::size_t fsize = std::filesystem::file_size(path);
  const std::size_t blk = StoredJK::min_stream_buffer_bytes(orb, o);
  REQUIRE(blk > 0);
  std::string why;
  CHECK(!StoredJK::open_streaming(path, orb, o, blk - 1, &why).has_value());  // smaller than one block
  CHECK(why.find(std::to_string(blk)) != std::string::npos);
  CHECK(!StoredJK::create_streaming(path.string() + ".c", orb, o, blk - 1, &why).has_value());

  const Vec D = cat(random_density(orb, 81, false), random_density(orb, 82));
  Vec dD = random_density(orb, 83);
  for (double& x : dD) x *= 1e-9;
  ExecOptions o1 = opts(0.4), o4 = opts(0.4, true), tight = opts(0.4);
  o1.nthreads = 1;
  o4.nthreads = 4;
  tight.screening.threshold = 1e-11;  // skips most quartets of dD: windows start inside chunks
  struct Call {
    const Vec* D;
    bool j, k;
    ExecOptions op;
  };
  const std::vector<Call> calls = {{&D, true, true, o1}, {&D, true, true, o4}, {&D, true, false, o4},
                                   {&D, false, true, o1}, {&dD, true, true, tight}};
  // one block exactly, a few blocks (less than the largest bra row), more than the whole file
  for (std::size_t buffer : {blk, 3 * blk, 2 * fsize}) {
    INFO("buffer " << buffer << ", block " << blk << ", file " << fsize);
    auto s = StoredJK::open_streaming(path, orb, o, buffer, &why);
    REQUIRE_MESSAGE(s.has_value(), why);
    CHECK(s->streaming());
    CHECK(s->bytes() < mem.bytes());
    for (const Call& c : calls) {
      const JKResult a = run(mem, *c.D, c.j, c.k, c.op), b = run(*s, *c.D, c.j, c.k, c.op);
      CHECK(bit_equal(a.J, b.J));
      CHECK(bit_equal(a.K, b.K));
      CHECK(s->peak_buffer_bytes() > 0);
      CHECK(s->peak_buffer_bytes() <= buffer);
    }
    CHECK(mem.peak_buffer_bytes() == 0);
  }

  // create_streaming writes save()'s file byte for byte, through a one-block window
  const auto cpath = temp_file("bite_stored_jk_create");
  {
    ExecOptions c4 = o;
    c4.nthreads = 4;
    auto c = StoredJK::create_streaming(cpath, orb, c4, blk, &why);
    REQUIRE_MESSAGE(c.has_value(), why);
    const JKResult a = run(mem, D, true, true, o4), b = run(*c, D, true, true, o4);
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
    CHECK(c->peak_buffer_bytes() <= blk);
  }
  auto slurp = [](const std::filesystem::path& p) {
    std::vector<char> v(std::filesystem::file_size(p));
    std::ifstream f(p, std::ios::binary);
    f.read(v.data(), static_cast<std::streamsize>(v.size()));
    return v;
  };
  CHECK(slurp(cpath) == slurp(path));
  std::filesystem::remove(cpath);
  std::filesystem::remove(path);
}

// The row kernels (one symmetric density, values in memory) against the per-run kernels of the streaming form
// (the scalar order of the same arithmetic) with a non-finite density: +inf, -inf or NaN at one symmetric pair of
// positions, all positions in turn, so also at the tail of the 5 / 9 / 15 / 25-value ket blocks of the J dot product
// (an unused vector lane must not turn 0 * inf into NaN). NaNs compare as NaN (payloads may differ), the rest bit
// for bit.
TEST_CASE("StoredJK: row kernels bit-identical to the scalar order with inf / NaN in the density") {
  std::mt19937_64 rng(7);
  const Basis orb = random_basis(rng, {{2, 1, 1}, {1, 2, 1}, {0, 2, 1}, {2, 2, 1}}, Angular::Spherical, 1.0);
  const std::size_t n = orb.nbf();
  ExecOptions o;
  o.nthreads = 1;
  const StoredJK mem = make(orb, o);
  const auto path = temp_file("bite_stored_jk_nonfinite");
  mem.save(path);
  std::string why;
  auto st = StoredJK::open_streaming(path, orb, o, 2 * std::filesystem::file_size(path), &why);
  REQUIRE_MESSAGE(st.has_value(), why);
  auto same = [](const Vec& a, const Vec& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (!(std::isnan(a[i]) && std::isnan(b[i])) && std::memcmp(&a[i], &b[i], sizeof(double)) != 0) return false;
    return true;
  };
  const Vec D0 = random_density(orb, 5);
  int bad = 0, nonfinite = 0;
  for (const double z : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i; j < n; ++j) {
        Vec D = D0;
        D[i * n + j] = D[j * n + i] = z;
        for (const int nt : {1, 4}) {
          ExecOptions c = o;
          c.nthreads = nt;
          const JKResult a = run(mem, D, true, true, c), b = run(*st, D, true, true, c);
          if (!same(a.J, b.J) || !same(a.K, b.K)) ++bad;
          for (double x : a.J) nonfinite += std::isfinite(x) ? 0 : 1;
        }
      }
  CHECK(nonfinite > 0);
  CHECK(bad == 0);
  std::filesystem::remove(path);
}
