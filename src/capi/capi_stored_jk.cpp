#include "capi/capi_common.hpp"

#include <optional>

struct bite_stored_jk {
  bite::StoredJK stored;
};

using namespace bite::capi;

namespace {

const bite::StoredJK& stored_of(const bite_stored_jk* handle) {
  require(handle != nullptr, "stored J/K handle is NULL");
  return handle->stored;
}

}  // namespace

extern "C" {

int bite_stored_jk_bytes_needed(const bite_basis* orb, int64_t* bytes, const bite_exec_options* opts) {
  return guard([&] {
    require(bytes != nullptr, "bytes is NULL");
    const auto n = bite::StoredJK::bytes_needed(B(orb), exec_of(opts));
    require(n <= static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()), "byte count exceeds int64_t");
    *bytes = static_cast<int64_t>(n);
  });
}

int bite_stored_jk_create(bite_stored_jk** out, const bite_basis* orb, int64_t budget_bytes,
                          const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    std::string reason;
    auto stored = bite::StoredJK::create(B(orb), exec_of(opts), count(budget_bytes, "budget_bytes"), &reason);
    if (!stored) fail(BITE_ERR_OUT_OF_MEMORY, std::move(reason));
    *out = new bite_stored_jk{std::move(*stored)};
  });
}

int bite_stored_jk_destroy(bite_stored_jk* stored) {
  delete stored;
  return BITE_OK;
}

int bite_stored_jk_contract(const bite_stored_jk* stored, int64_t ndens, const double* D, int64_t nD,
                            double* J, int64_t nJ, double* K, int64_t nK, int nonsymmetric_k,
                            const bite_exec_options* opts) {
  return guard([&] {
    const auto& jk = stored_of(stored);
    const std::size_t nd = count(ndens, "ndens"), needed = mul(nd, jk.nbf(), jk.nbf());
    bite::ExecOptions op = exec_of(opts);
    op.nonsymmetric_k = nonsymmetric_k != 0;
    check_in(D, nD, needed, "D");
    if (J) check_out(J, nJ, needed, "J buffer");
    else require(nJ == 0, "J capacity must be zero when J is NULL");
    if (K) check_out(K, nK, needed, "K buffer");
    else require(nK == 0, "K capacity must be zero when K is NULL");
    jk.contract(nd, D, J, K, op);
  });
}

int bite_stored_jk_save(const bite_stored_jk* stored, const char* path) {
  return guard([&] {
    require(path != nullptr, "path is NULL");
    const auto& jk = stored_of(stored);
    bool failed = false;
    std::string message;
    try {
      jk.save(path);
    } catch (const std::runtime_error& e) {
      failed = true;
      message = e.what();
    }
    if (failed) fail(BITE_ERR_IO, std::move(message));
  });
}

int bite_stored_jk_load(bite_stored_jk** out, const char* path, const bite_basis* orb, int64_t budget_bytes,
                        const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    std::string reason;
    auto stored = bite::StoredJK::load(path, B(orb), exec_of(opts), count(budget_bytes, "budget_bytes"), &reason);
    if (!stored) fail(BITE_ERR_IO, std::move(reason));
    *out = new bite_stored_jk{std::move(*stored)};
  });
}

int bite_stored_jk_open_streaming(bite_stored_jk** out, const char* path, const bite_basis* orb, int64_t buffer_bytes,
                                  const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    std::string reason;
    auto stored =
        bite::StoredJK::open_streaming(path, B(orb), exec_of(opts), count(buffer_bytes, "buffer_bytes"), &reason);
    if (!stored) fail(BITE_ERR_IO, std::move(reason));
    *out = new bite_stored_jk{std::move(*stored)};
  });
}

int bite_stored_jk_create_streaming(bite_stored_jk** out, const char* path, const bite_basis* orb,
                                    int64_t buffer_bytes, const bite_exec_options* opts) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(path != nullptr, "path is NULL");
    const std::size_t nbuf = count(buffer_bytes, "buffer_bytes");
    const bite::Basis& basis = B(orb);
    const bite::ExecOptions op = exec_of(opts);
    std::string reason, message;
    std::optional<bite::StoredJK> stored;
    try {  // I/O failures only; argument errors above keep their codes
      stored = bite::StoredJK::create_streaming(path, basis, op, nbuf, &reason);
    } catch (const std::runtime_error& e) {
      message = e.what();
    }
    if (!message.empty()) fail(BITE_ERR_IO, std::move(message));
    if (!stored) fail(BITE_ERR_INVALID_ARGUMENT, std::move(reason));
    *out = new bite_stored_jk{std::move(*stored)};
  });
}

}  // extern "C"
