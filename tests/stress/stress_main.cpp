// gtoint_stress - differential stress tool for gtoint (see docs/verification.md).
//
//   gtoint_stress [--class NAME|all|list] [--seed S] [--count N] [--first K] [--case K] [--maxl L]
//                 [--tol T] [--max-print N] [--verbose] [--smoke]
//
// Every case k of a class is generated from (seed, class, k) alone, so the line
//   gtoint_stress --class C --seed S --case K --maxl L
// printed with every failure reproduces it exactly. Exit code: 0 = no failure, 1 = failures, 2 = usage.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "stress_common.hpp"

namespace stress {
std::vector<ClassDef>& registry() {
  static std::vector<ClassDef> r;
  return r;
}
}  // namespace stress

using namespace stress;

namespace {

void usage() {
  std::printf(
      "usage: gtoint_stress [--class NAME|all|list] [--seed S] [--count N] [--first K] [--case K] [--maxl L]\n"
      "                     [--tol T] [--max-print N] [--verbose] [--smoke] [--dump FILE (with --case)] [--omega W (class erfc)]\n");
}

void print_summary(const ClassStats& st, double secs) {
  std::printf("SUMMARY %-14s cases %8ld  failed %6ld  (%.1f s)\n", st.name.c_str(), st.cases, st.failed_cases, secs);
  for (const auto& [route, rs] : st.routes) {
    std::printf("  route %-18s fails %6ld  worst:", route.c_str(), rs.fails);
    for (int b = 0; b < 5; ++b) {
      if (rs.n[b] == 0) {
        std::printf("  %s -", band_name(b));
      } else {
        std::printf("  %s %.1e(n=%ld)", band_name(b), rs.worst[b], rs.n[b]);
      }
    }
    std::printf("\n");
  }
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--class") opt.cls = next();
    else if (a == "--seed") opt.seed = std::strtoull(next(), nullptr, 10);
    else if (a == "--count") opt.count = std::strtol(next(), nullptr, 10);
    else if (a == "--first") opt.first_case = std::strtol(next(), nullptr, 10);
    else if (a == "--case") opt.only_case = std::strtol(next(), nullptr, 10);
    else if (a == "--maxl") opt.maxl = std::atoi(next());
    else if (a == "--tol") opt.tol = std::strtod(next(), nullptr);
    else if (a == "--max-print") opt.max_print = std::atoi(next());
    else if (a == "--verbose") opt.verbose = true;
    else if (a == "--smoke") opt.smoke = true;
    else if (a == "--dump") opt.dump = next();
    else if (a == "--omega") opt.omega = std::strtod(next(), nullptr);
    else {
      usage();
      return 2;
    }
  }
  if (opt.cls == "list") {
    for (const ClassDef& c : registry()) std::printf("%s\n", c.name.c_str());
    return 0;
  }
  bool any_fail = false, found = false;
  for (const ClassDef& c : registry()) {
    if (opt.cls != "all" && opt.cls != c.name) continue;
    found = true;
    ClassStats st;
    st.name = c.name;
    long first = opt.first_case, last = opt.first_case + opt.count;
    if (opt.only_case >= 0) {
      first = opt.only_case;
      last = first + 1;
    } else if (opt.smoke) {
      last = first + std::max<long>(1, static_cast<long>(opt.count / c.cost));
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (long k = first; k < last; ++k) {
      Ctx cx;
      cx.opt = &opt;
      cx.st = &st;
      cx.cls = c.name;
      cx.k = k;
      Rng rng(case_seed(opt.seed, c.name, k));
      try {
        c.fn(cx, rng);
      } catch (const std::exception& e) {
        cx.fail_msg("exception", std::string("unexpected exception: ") + e.what());
      }
      if (opt.verbose) std::printf("case %ld: %s\n", k, cx.desc.c_str());
      ++st.cases;
      if (cx.failed) ++st.failed_cases;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    print_summary(st, secs);
    any_fail |= st.failed_cases > 0;
  }
  if (!found) {
    std::printf("unknown class '%s' (use --class list)\n", opt.cls.c_str());
    return 2;
  }
  std::printf("RESULT %s\n", any_fail ? "FAIL" : "PASS");
  return any_fail ? 1 : 0;
}
