// Random-shell blocks (shell parameters stored with the data; fixed seed at generation time) up to
// (6,6|8) three-centre and (6,6|6,6) four-centre classes, 500 sampled elements per block.
// Source gtoint-self: tolerance 1e-11 max|block| + 1e-13.
#include "golden_common.hpp"

using namespace gtoint::testing::golden;

TEST_CASE("golden: random-shell blocks") {
  run_group("blocks", [](const Dataset& d) { return d.storage == "blocks"; }, 6);
}
