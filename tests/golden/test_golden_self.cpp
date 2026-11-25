// Golden data from the validated gtoint prototype itself (high angular momentum, where libcint is
// not accurate enough): regression / self-consistency values, tolerance 1e-11 max|block| + 1e-13.
// Not an independent check; guards the optimisation phase against unintended numerical changes.
#include "golden_common.hpp"

using namespace gtoint::testing::golden;

TEST_CASE("golden: gtoint-self sampled data sets") {
  run_group("gtoint-self sampled",
            [](const Dataset& d) { return d.source == "gtoint-self" && d.storage != "blocks"; }, 5);
}
