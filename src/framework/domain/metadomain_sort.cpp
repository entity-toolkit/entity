#include "enums.h"
#include "global.h"

#include "traits/metric.h"

#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "framework/parameters/parameters.h"
#include "framework/specialization_registry.h"

#include <Kokkos_Core.hpp>

namespace ntt {

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::SortParticles(simtime_t,
                                       timestep_t step,
                                       const SimulationParams&,
                                       Domain<S, M>& domain) const {
    for (auto& species : domain.species) {
      const auto clearing_interval        = species.clearing_interval();
      const auto spatial_sorting_interval = species.spatial_sorting_interval();
#if defined(TILED_DEPOSIT)
      // The tiled sort drops the dead particles itself. A separate removal
      // would compact the arrays in thread order and break the tile order the
      // deposit and the pusher rely on until the next sort, so it is skipped
      // whenever the species is sorted at least as often as it is cleared.
      const auto sort_removes_dead = (spatial_sorting_interval > 0u) and
                                     (spatial_sorting_interval <=
                                      clearing_interval);
#else
      const auto sort_removes_dead = false;
#endif
      if ((clearing_interval > 0u) and (step % clearing_interval == 0u) and
          (step > 0u) and (not sort_removes_dead)) {
        species.RemoveDead();
      }
      if ((spatial_sorting_interval > 0u) and
          (step % spatial_sorting_interval == 0u)) {
        species.SortSpatially(domain.mesh);
      }
    }
  }

  // NOLINTBEGIN(bugprone-macro-parentheses)
#define METADOMAIN_COMM(S, M, D)                                               \
  template void Metadomain<S, M<D>>::SortParticles(simtime_t,                  \
                                                   timestep_t,                 \
                                                   const SimulationParams&,    \
                                                   Domain<S, M<D>>&) const;

  NTT_FOREACH_SPECIALIZATION(METADOMAIN_COMM)
#undef METADOMAIN_COMM
  // NOLINTEND(bugprone-macro-parentheses)

} // namespace ntt
