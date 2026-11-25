#include "doctest.h"
#include "gtoint/gtoint.hpp"

#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if GTOINT_HAVE_MKL
#include <mkl_cblas.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <cctype>
#endif

TEST_CASE("version string is non-empty") {
  CHECK(std::strlen(gtoint::version_string()) > 0);
  const auto v = gtoint::version();
  CHECK(v.major >= 0);
  CHECK(std::string(gtoint::version_string()) ==
        std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch));
  MESSAGE("build: " << std::string(gtoint::build_info()));
}

#if GTOINT_HAVE_MKL
TEST_CASE("MKL cblas_ddot") {
  const double x[4] = {1, 2, 3, 4};
  const double y[4] = {5, 6, 7, 8};
  CHECK(cblas_ddot(4, x, 1, y, 1) == doctest::Approx(70.0));
}
#endif

#if GTOINT_HAVE_OPENMP
TEST_CASE("OpenMP parallel region sees more than one thread") {
  if (std::thread::hardware_concurrency() < 2) {
    MESSAGE("single hardware thread, skipping");
    return;
  }
  int n = 0;
#pragma omp parallel
  {
#pragma omp atomic
    ++n;
  }
  CHECK(n > 1);
}
#endif

#ifdef _WIN32
TEST_CASE("exactly one OpenMP runtime module is loaded") {
  std::vector<HMODULE> mods(1024);
  DWORD needed = 0;
  REQUIRE(K32EnumProcessModules(GetCurrentProcess(), mods.data(),
                                static_cast<DWORD>(mods.size() * sizeof(HMODULE)), &needed));
  const size_t count = needed / sizeof(HMODULE);
  std::vector<std::string> found;
  for (size_t i = 0; i < count && i < mods.size(); ++i) {
    char path[MAX_PATH] = {};
    if (!K32GetModuleFileNameExA(GetCurrentProcess(), mods[i], path, MAX_PATH)) continue;
    std::string name(path);
    name = name.substr(name.find_last_of("\\/") + 1);
    for (auto& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (name.rfind("libiomp5md", 0) == 0 || name.rfind("libomp", 0) == 0 ||
        name.rfind("vcomp", 0) == 0)
      found.push_back(name);
  }
  std::string list;
  for (auto& f : found) list += f + " ";
  INFO("OpenMP runtime modules: " << list);
  CHECK(found.size() <= 1);
  if (GTOINT_HAVE_OPENMP) CHECK(found.size() == 1);
#if GTOINT_HAVE_OPENMP
  if (std::string(GTOINT_OPENMP_KIND) == "IOMP") {
    REQUIRE(found.size() == 1);
    CHECK(found[0] == "libiomp5md.dll");
  }
#endif
}
#endif
