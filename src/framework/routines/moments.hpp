/**
 * @file framework/routines/moments.hpp
 * @brief Routines for depositing and reducing particle distribution moments.
 * @implements
 *   - ntt::DepositMomentByID
 *   - ntt::DepositMoment
 *   - ntt::ReduceMoment
 *   - ntt::NormalizeBulkVelocity
 * @namespaces:
 *   - ntt::
 */

#ifndef FRAMEWORK_ROUTINES_MOMENTS_HPP
#define FRAMEWORK_ROUTINES_MOMENTS_HPP

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "framework/containers/particles.h"
#include "framework/domain/mesh.h"
#include "kernels/deposition/moments/functors.h"
#include "kernels/deposition/moments/kernel.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ntt {

  namespace moments_hidden {

    template <std::size_t N>
    auto toArray(const std::vector<idx_t>& indices) -> Kokkos::Array<idx_t, N> {
      raise::ErrorIf(indices.size() != N, "Wrong number of buffer indices", HERE);
      Kokkos::Array<idx_t, N> arr {};
      for (auto i { 0u }; i < N; ++i) {
        arr[i] = indices[i];
      }
      return arr;
    }

    template <std::size_t NC>
    auto toComponentPairs(const std::vector<std::vector<std::uint8_t>>& comps)
      -> Kokkos::Array<Kokkos::pair<std::uint8_t, std::uint8_t>, NC> {
      raise::ErrorIf(comps.size() != NC, "Wrong number of T components", HERE);
      Kokkos::Array<Kokkos::pair<std::uint8_t, std::uint8_t>, NC> pairs {};
      for (auto i { 0u }; i < NC; ++i) {
        raise::ErrorIf(comps[i].size() != 2, "T components must be index pairs", HERE);
        pairs[i] = { comps[i][0], comps[i][1] };
      }
      return pairs;
    }

    template <class P>
    concept ParticleSpeciesClass = requires(const P& p) {
      { p.index() } -> std::convertible_to<spidx_t>;
      { p.mass() } -> std::convertible_to<float>;
    };

  } // namespace moments_hidden

  /**
   * @brief Deposits the moment specified by the functor `MF` for the given species into the buffer.
   *
   * @tparam MF Moment functor type (must satisfy the `kernel::moments::MomentFunctor` concept)
   * @tparam M Metric type
   * @tparam Buffer Type of the buffer to deposit into (must be a ndfield_t)
   * @tparam Args Additional arguments to pass to the functor constructor
   *
   * @param mesh Mesh object
   * @param prtl_species Vector of particle species objects
   * @param species Vector of species indices to include in the calculation
   * @param buffer Buffer to save the computed moment
   * @param buff_indices Vector of buffer indices corresponding to the components of the moment
   * @param opts Deposit options (smoothing, normalization, etc.)
   * @param functor_args Additional arguments to pass to the functor constructor
   */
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
      raise::ErrorIf(species_idx == 0 or species_idx > prtl_species.size(),
                     "Invalid species index",
                     HERE);
      const auto& prtls = prtl_species[species_idx - 1];
      if (prtls.npart() == 0) {
        continue;
      }
      MF functor { prtls, functor_args... };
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

  /**
   * @brief Sums the single-component moment specified by the functor `MF` over
   * all particles of the given species (see `kernel::moments::Reduce_kernel`).
   *
   * @tparam MF Moment functor type with a single component (must satisfy the
   * `kernel::moments::MomentFunctor` concept)
   * @tparam M Metric type
   * @tparam Args Additional arguments to pass to the functor constructor
   *
   * @param mesh Mesh object
   * @param prtl_species Vector of particle species objects
   * @param species Vector of species indices to include in the calculation
   * @param use_weights Whether to multiply the contributions by the particle weights
   * @param functor_args Additional arguments to pass to the functor constructor
   * @returns The sum over the local domain (not reduced across MPI ranks)
   */
  template <kernel::moments::MomentFunctor MF, MetricClass M, class... Args>
    requires(MF::N == 1) &&
            std::constructible_from<MF, const Particles<M::Dim, M::CoordType>&, const Args&...>
  auto ReduceMoment(const Mesh<M>& mesh,
                    const std::vector<Particles<M::Dim, M::CoordType>>& prtl_species,
                    const std::vector<spidx_t>& species,
                    bool                        use_weights,
                    const Args&... functor_args) -> real_t {
    real_t total = ZERO;
    for (const auto& species_idx : species) {
      raise::ErrorIf(species_idx == 0 or species_idx > prtl_species.size(),
                     "Invalid species index",
                     HERE);
      const auto& prtls = prtl_species[species_idx - 1];
      if (prtls.npart() == 0) {
        continue;
      }
      MF     functor { prtls, functor_args... };
      real_t partial = ZERO;
      Kokkos::parallel_reduce(
        "ReduceMoment",
        prtls.rangeActiveParticles(),
        kernel::moments::Reduce_kernel<M, MF>(functor, mesh.metric, use_weights),
        partial);
      total += partial;
    }
    return total;
  }

  /**
   * @brief Converts the mass flux N^μ deposited by `MassFlux` (at buff_indices[0..3])
   * into the bulk velocity, in place. Call it after the ghost cells have been synchronized.
   *   SR: V^i = N^i / N^0 (3-velocity, tetrad basis); N^0 = rho stays at buff_indices[0]
   *   GR: U^μ = N^μ / sqrt(-N_ν N^ν), spatial part in the physical basis
   */
  template <SimEngine::type S, MetricClass M, class Buffer>
  void NormalizeBulkVelocity(const Mesh<M>&                 mesh,
                             Buffer&                        buffer,
                             const Kokkos::Array<idx_t, 4>& idx) {
    constexpr auto N = n_components<Buffer>;
    const auto     c = [&](int i) {
      return static_cast<std::uint8_t>(idx[i]);
    };
    if constexpr (S == SimEngine::SRPIC) {
      Kokkos::parallel_for(
        "NormalizeBulkVelocity",
        mesh.rangeActiveCells(),
        kernel::moments::NormalizeVectorByRho_kernel<M::Dim, N>(buffer,
                                                                buffer,
                                                                c(0),
                                                                c(1),
                                                                c(2),
                                                                c(3)));
    } else if constexpr (S == SimEngine::GRPIC) {
      Kokkos::parallel_for(
        "NormalizeBulkVelocity",
        mesh.rangeActiveCells(),
        kernel::moments::Normalize4VelocityByNorm_kernel<M::Dim, M, N>(buffer,
                                                                       buffer,
                                                                       c(0),
                                                                       c(1),
                                                                       c(2),
                                                                       c(3),
                                                                       mesh.metric));
      Kokkos::parallel_for(
        "BulkVelocityToPhysical",
        mesh.rangeActiveCells(),
        kernel::moments::Transform4VelocitySpatialToPhysical_kernel<M::Dim, M, N>(
          buffer,
          c(1),
          c(2),
          c(3),
          mesh.metric));
    } else {
      raise::Error("Unknown simulation engine", HERE);
    }
  }

  /**
   * @brief Deposits the moment specified by `id` for the given species into the buffer.
   *
   * @tparam S Simulation engine type
   * @tparam M Metric type
   * @tparam Buffer Type of the buffer to deposit into (must be a ndfield_t)
   *
   * @param id Moment ID (FldsID::Rho, FldsID::Charge, FldsID::N, FldsID::Nppc, FldsID::V, FldsID::T)
   * @param comps Vector of vectors specifying the components to deposit for each
   * moment (e.g. {} for N, {{0, 1}, {0, 2}, {0, 3}} for T, etc.)
   * @param mesh Mesh object
   * @param particles Vector of particle objects
   * @param species Vector of species indices to include in the calculation
   * @param buffer Buffer to save the computed moment
   * @param buff_indices Vector of buffer indices corresponding to the components of the moment
   * @param opts Deposit options (smoothing, normalization, etc.)
   */
  template <SimEngine::type S, MetricClass M, class Buffer>
  void DepositMomentByID(FldsID                                        id,
                         const std::vector<std::vector<std::uint8_t>>& comps,
                         const Mesh<M>&                                mesh,
                         const std::vector<Particles<M::Dim, M::CoordType>>& particles,
                         const std::vector<spidx_t>&            species,
                         Buffer&                                buffer,
                         const std::vector<idx_t>&              buff_indices,
                         const kernel::moments::DepositOptions& opts) {
    const auto deposit = [&]<class MF>(std::type_identity<MF>, const auto&... args) {
      if constexpr (MF::N <= n_components<Buffer>) {
        DepositMoment<MF, M>(mesh,
                             particles,
                             species,
                             buffer,
                             moments_hidden::toArray<MF::N>(buff_indices),
                             opts,
                             args...);
      } else {
        raise::Error("Buffer has fewer components than the moment", HERE);
      }
    };
    const auto depositT = [&]<std::uint8_t NC>(
                            std::integral_constant<std::uint8_t, NC>) {
      deposit(std::type_identity<kernel::moments::StressEnergy<S, M, NC>> {},
              mesh.metric,
              moments_hidden::toComponentPairs<NC>(comps));
    };
    switch (id.val) {
      case FldsID::Rho:
        deposit(std::type_identity<kernel::moments::Rho> {});
        break;
      case FldsID::Charge:
        deposit(std::type_identity<kernel::moments::Charge> {});
        break;
      case FldsID::N:
        deposit(std::type_identity<kernel::moments::Number> {});
        break;
      case FldsID::Nppc:
        deposit(std::type_identity<kernel::moments::Nppc> {});
        break;
      case FldsID::V:
        deposit(std::type_identity<kernel::moments::MassFlux<S, M>> {},
                mesh.metric);
        break;
      case FldsID::T:
        switch (comps.size()) {
          case 1:
            depositT(std::integral_constant<std::uint8_t, 1> {});
            break;
          case 3:
            depositT(std::integral_constant<std::uint8_t, 3> {});
            break;
          case 6:
            depositT(std::integral_constant<std::uint8_t, 6> {});
            break;
          default:
            raise::Error("T requires 1, 3 or 6 components", HERE);
            return;
        }
        break;
      default:
        raise::Error("Unknown moment ID", HERE);
    }
  }

} // namespace ntt

#endif // FRAMEWORK_ROUTINES_MOMENTS_HPP
