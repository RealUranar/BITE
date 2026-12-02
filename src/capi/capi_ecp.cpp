#include "capi/capi_common.hpp"

struct bite_ecp_set {
  bite::EcpSet set;
};

using namespace bite::capi;

extern "C" {

int bite_load_gaussian94_ecp(bite_ecp_set** out, const char* path) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    std::string message;
    try {
      *out = new bite_ecp_set{bite::load_gaussian94_ecp(path)};
    } catch (const std::runtime_error& e) {
      message = e.what();
    }
    if (!*out) fail(BITE_ERR_IO, std::move(message));
  });
}

int bite_ecp_set_destroy(bite_ecp_set* set) {
  delete set;
  return BITE_OK;
}

int bite_make_ecp(bite_ecp_centers** out, const bite_ecp_set* set, int64_t natom, const int* Z, const double* xyz) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(set != nullptr, "ECP set handle is NULL");
    const std::size_t n = count(natom, "natom");
    require(natom <= std::numeric_limits<int>::max(), "natom too large");
    if (mul(n, 3) != 0) require(Z != nullptr && xyz != nullptr, "Z / xyz array is NULL");
    std::vector<bite::Atom> atoms;
    atoms.reserve(n);
    for (std::size_t a = 0; a < n; ++a) {
      require(Z[a] >= 1 && Z[a] <= 118, "atomic number must be in [1, 118]");
      atoms.push_back({Z[a], {xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]}});
    }
    *out = new bite_ecp_centers{bite::make_ecp(atoms, set->set)};
  });
}

int bite_ecp_centers_destroy(bite_ecp_centers* centers) {
  delete centers;
  return BITE_OK;
}

int bite_ecp(const bite_basis* basis, const bite_ecp_centers* centers, double* out, int64_t nout,
             const bite_exec_options* opts) {
  return guard([&] {
    const bite::Basis& b = B(basis);
    const auto& c = ecp_centers_of(centers);
    const bite::ExecOptions op = exec_of(opts);
    check_out(out, nout, mul(b.nbf(), b.nbf()));
    bite::ecp(b, c, out, op);
  });
}

}  // extern "C"
