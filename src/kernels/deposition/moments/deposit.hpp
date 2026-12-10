/**
 * @file kernels/deposition/moments/deposit.hpp
 * @brief Deposit moments from particle species to buffers
 * @implements
 *   - DepositMoment<> -> void
 * @namespaces:
 *   - ntt::
 */

#ifndef KERNELS_DEPOSITION_MOMENTS_DEPOSIT_HPP
#define KERNELS_DEPOSITION_MOMENTS_DEPOSIT_HPP

#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "framework/containers/particles.h"
#include "framework/domain/mesh.h"
#include "kernels/deposition/moments/kernel.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <concepts>
#include <vector>

namespace ntt {

  template <kernel::moments::MomentFunctor MF, MetricClass M, class Buffer, class... Args>
    requires std::constructible_from<MF, const Particles<M::Dim, M::CoordType>&, const Args&...>
  void DepositMoment(const Mesh<M>& mesh,
                     const std::vector<Particles<M::Dim, M::CoordType>>& prtl_species,
                     const std::vector<spidx_t>&            species,
                     Buffer&                                buffer,
                     const Kokkos::Array<idx_t, MF::N>&     buff_indices,
                     const kernel::moments::DepositOptions& opts,
                     const Args&... functor_args) {
    for (auto c { 0u }; c < MF::N; ++c) {
      // check that the buffer index is in range, and zero it
      raise::ErrorIf(buff_indices[c] >= buffer.extent(buffer.rank() - 1),
                     "Buffer index out of range",
                     HERE);
      Kokkos::deep_copy(subview_from_components(buffer, buff_indices[c]), ZERO);
    }
    auto scatter_buffer = Kokkos::Experimental::create_scatter_view(buffer);
    for (const auto& species_idx : species) {
      const auto& prtls = prtl_species[species_idx - 1];
      MF          functor { prtls, functor_args... };
      Kokkos::parallel_for(
        "DepositMoment",
        prtls.rangeActiveParticles(),
        kernel::moments::Deposit_kernel<M, n_components<Buffer>, MF>(
          functor,
          scatter_buffer,
          buff_indices,
          mesh.metric,
          mesh.flds_bc(),
          mesh.n_active(in::x2),
          opts));
    }
    Kokkos::Experimental::contribute(buffer, scatter_buffer);
  }

} // namespace ntt

#endif // KERNELS_DEPOSITION_MOMENTS_DEPOSIT_HPP
