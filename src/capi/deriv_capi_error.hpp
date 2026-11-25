// Shared error state of the C API translation units (internal header).
// capi.cpp owns the thread-local message returned by gtoint_last_error(); the other C-API translation units
// (capi_deriv.cpp) report through set_last_error so that every C function uses the same message.
#pragma once

#include <string>

namespace gtoint::capi {

/// Sets the thread-local message returned by gtoint_last_error() (defined in capi.cpp).
void set_last_error(std::string msg);

}  // namespace gtoint::capi
