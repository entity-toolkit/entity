#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/numeric.h"
#include "utils/param_container.h"

#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "framework/specialization_registry.h"

#include <vector>

namespace ntt {

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::WriteMesh(const prm::Parameters& params,
                                   Domain<S, M>&          domain) {
    const auto incl_ghosts = params.template get<bool>("output.debug.ghosts");
    const auto dwn         = params.template get<std::vector<unsigned int>>(
      "output.fields.downsampling");
    auto off_ncells_with_ghosts = domain.offset_ncells();
    auto loc_shape_with_ghosts  = domain.mesh.n_active();
    { // compute positions/sizes of meshblocks in cells in all dimensions
      const auto off_ndomains = domain.offset_ndomains();
      if (incl_ghosts) {
        for (auto d { 0 }; d < M::Dim; ++d) {
          off_ncells_with_ghosts[d] += 2 * N_GHOSTS * off_ndomains[d];
          loc_shape_with_ghosts[d]  += 2 * N_GHOSTS;
        }
      }
    }
    // Refresh the writer's cached per-rank slab so that field/mesh writes
    // pick up the (possibly rebalanced) current local layout.
    g_writer.setLocalLayout(off_ncells_with_ghosts, loc_shape_with_ghosts);
    for (auto dim { 0u }; dim < M::Dim; ++dim) {
      const auto l_size   = domain.mesh.n_active()[dim];
      const auto l_offset = domain.offset_ncells()[dim];
      const auto g_size   = mesh().n_active()[dim];

      const auto dwn_in_dim = dwn[dim];

      const double n = l_size;
      const double d = dwn_in_dim;
      const double l = l_offset;
      const double f = math::ceil(l / d) * d - l;

      const auto first_cell = static_cast<ncells_t>(f);
      const auto l_size_dwn = static_cast<ncells_t>(math::ceil((n - f) / d));

      const auto is_last = l_offset + l_size == g_size;

      const auto add_ghost = (incl_ghosts ? 2 * N_GHOSTS : 0);
      const auto add_last  = (is_last ? 1 : 0);

      const array_t<real_t*> xc { "Xc", l_size_dwn + add_ghost };
      const array_t<real_t*> xe { "Xe", l_size_dwn + add_ghost + add_last };

      const auto offset = (incl_ghosts ? N_GHOSTS : 0);
      const auto ncells = l_size_dwn;

      const auto& metric = domain.mesh.metric;

      Kokkos::parallel_for(
        "GenerateMesh",
        ncells,
        Lambda(cellidx_t i_dwn) {
          const auto      i  = first_cell + i_dwn * dwn_in_dim;
          const auto      i_ = static_cast<real_t>(i);
          coord_t<M::Dim> x_Cd { ZERO }, x_Ph { ZERO };
          x_Cd[dim] = i_ + HALF;
          // TODO : change to convert by component
          metric.template convert<Crd::Cd, Crd::Ph>(x_Cd, x_Ph);
          xc(offset + i_dwn) = x_Ph[dim];
          x_Cd[dim]          = i_;
          metric.template convert<Crd::Cd, Crd::Ph>(x_Cd, x_Ph);
          xe(offset + i_dwn) = x_Ph[dim];
          if (is_last && i_dwn == ncells - 1) {
            x_Cd[dim] = i_ + ONE;
            metric.template convert<Crd::Cd, Crd::Ph>(x_Cd, x_Ph);
            xe(offset + i_dwn + 1) = x_Ph[dim];
          }
        });
      g_writer.writeMesh(
        dim,
        xc,
        xe,
        { off_ncells_with_ghosts[dim], loc_shape_with_ghosts[dim] });
    }
  }

  // NOLINTBEGIN(bugprone-macro-parentheses)
#define METADOMAIN_OUTPUT(S, M, D)                                             \
  template void Metadomain<S, M<D>>::WriteMesh(const prm::Parameters&,         \
                                               Domain<S, M<D>>&);

  NTT_FOREACH_SPECIALIZATION(METADOMAIN_OUTPUT)

#undef METADOMAIN_OUTPUT
  // NOLINTEND(bugprone-macro-parentheses)

} // namespace ntt
