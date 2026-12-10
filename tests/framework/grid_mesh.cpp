#include "global.h"

#include "utils/comparators.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "metrics/minkowski.h"

#include "framework/domain/mesh.h"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

auto main(int argc, char* argv[]) -> int {
  using namespace ntt;
  using namespace metric;
  GlobalInitialize(argc, argv);
  try {
    const auto res = std::vector<ncells_t> { 10, 10, 10 };
    const auto ext = boundaries_t<real_t> {
      { -1.0, 1.0 },
      { -1.0, 1.0 },
      { -1.0, 1.0 }
    };
    auto mesh = Mesh<Minkowski<Dim::_3D>>(res, ext, {});
    for (const auto& d : { in::x1, in::x2, in::x3 }) {
      raise::ErrorIf(mesh.i_min(d) != N_GHOSTS, "i_min != N_GHOSTS", HERE);
      raise::ErrorIf(mesh.i_max(d) != res[(dim_t)d] + N_GHOSTS,
                     "i_max != res+N_GHOSTS",
                     HERE);
      raise::ErrorIf(mesh.n_active(d) != res[(dim_t)d], "n_active != res", HERE);
      raise::ErrorIf(mesh.n_all(d) != res[(dim_t)d] + 2 * N_GHOSTS,
                     "n_all != res+2*N_GHOSTS",
                     HERE);
      raise::ErrorIf(mesh.extent(d) != ext[(dim_t)d], "extent != ext", HERE);
    }
    raise::ErrorIf(
      not cmp::AlmostEqual(mesh.metric.dxMin(), (real_t)(0.2 / std::sqrt(3.0))),
      "dxMin wrong",
      HERE);

    // A rebalanced local extent with the Harris run's grid spacing. In
    // single precision the inverse transform gives 82.0000076 at the upper
    // face, so an unclipped ceil would launch a boundary kernel out of bounds.
    const real_t                cell_size = static_cast<real_t>(250.0 / 512.0);
    const std::vector<ncells_t> local_res { 82, 82 };
    const boundaries_t<real_t>  local_ext {
      { ZERO, 82 * cell_size },
      { ZERO, 82 * cell_size }
    };
    auto local_mesh = Mesh<Minkowski<Dim::_2D>>(local_res, local_ext, {});
    for (const bool lower_ghosts : { false, true }) {
      for (const bool upper_ghosts : { false, true }) {
        const boundaries_t<bool> ghosts {
          { lower_ghosts, upper_ghosts },
          { lower_ghosts, upper_ghosts }
        };
        const auto range = local_mesh.ExtentToRange(local_ext, ghosts);
        for (unsigned int d = 0; d < 2; ++d) {
          raise::ErrorIf(range[d].first != (lower_ghosts ? 0 : N_GHOSTS),
                         "physical lower face exceeds mesh bounds",
                         HERE);
          raise::ErrorIf(range[d].second !=
                           local_res[d] + (upper_ghosts ? 2 : 1) * N_GHOSTS,
                         "physical upper face exceeds mesh bounds",
                         HERE);
        }
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }
  GlobalFinalize();
  return 0;
}
