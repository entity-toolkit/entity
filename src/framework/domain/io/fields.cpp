#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/numeric.h"
#include "utils/param_container.h"

#include "framework/domain/domain.h"
#include "framework/domain/io/moments.h"
#include "framework/domain/mesh.h"
#include "framework/domain/metadomain.h"
#include "framework/specialization_registry.h"
#include "kernels/divergences.hpp"
#include "kernels/fields_to_phys.hpp"

#include "framework/routines/moments.hpp"

#include <Kokkos_Core.hpp>

#if defined(MPI_ENABLED)
  #include <mpi.h>
#endif // MPI_ENABLED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace ntt {

  template <SimEngine::type S, MetricClass M>
  void computeVectorPotential(ndfield_t<M::Dim, 6>& buffer,
                              ndfield_t<M::Dim, 6>& EM,
                              unsigned short        buff_idx,
                              const Mesh<M>&        mesh) {
    if constexpr (M::Dim == Dim::_2D) {
      const auto metric = mesh.metric;
      Kokkos::parallel_for(
        "ComputeVectorPotential",
        mesh.rangeActiveCells(),
        Lambda(cellidx_t i1, cellidx_t i2) {
          const real_t   i1_ { COORD(i1) };
          const ncells_t k_min = 0;
          const ncells_t k_max = i2 - N_GHOSTS;
          real_t         A3    = ZERO;
          for (auto k { k_min }; k <= k_max; ++k) {
            const real_t k_ = static_cast<real_t>(k);
            const real_t sqrt_detH_ij1 { metric.sqrt_det_h({ i1_, k_ - HALF }) };
            const real_t sqrt_detH_ij2 { metric.sqrt_det_h({ i1_, k_ + HALF }) };
            const auto k1 { k + N_GHOSTS };
            A3 += HALF * (sqrt_detH_ij1 * EM(i1, k1 - 1, em::bx1) +
                          sqrt_detH_ij2 * EM(i1, k1, em::bx1));
          }
          buffer(i1, i2, buff_idx) = A3;
        });

      // @TODO: Implementation with team policies works on AMD, but not on NVIDIA GPUs
      //
      // using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
      // const auto nx1   = mesh.n_active(in::x1);
      // const auto nx2   = mesh.n_active(in::x2);
      //
      // TeamPolicy policy(nx1, Kokkos::AUTO);
      //
      // Kokkos::parallel_for(
      //   "ComputeVectorPotential",
      //   policy,
      //   Lambda(const TeamPolicy::member_type& team_member) {
      //     cellidx_t i1 = team_member.league_rank();
      //     Kokkos::parallel_scan(
      //       Kokkos::TeamThreadRange(team_member, nx2),
      //       [=](cellidx_t i2, real_t& update, const bool final_pass) {
      //         const auto i1_ { static_cast<real_t>(i1) };
      //         const auto i2_ { static_cast<real_t>(i2) };
      //         const real_t sqrt_detH_ijM { metric.sqrt_det_h({ i1_, i2_ - HALF }) };
      //         const real_t sqrt_detH_ijP { metric.sqrt_det_h({ i1_, i2_ + HALF }) };
      //         const auto input_val =
      //           HALF *
      //           (sqrt_detH_ijM * EM(i1 + N_GHOSTS, i2 + N_GHOSTS - 1, em::bx1) +
      //            sqrt_detH_ijP * EM(i1 + N_GHOSTS, i2 + N_GHOSTS, em::bx1));
      //         if (final_pass) {
      //           buffer(i1 + N_GHOSTS, i2 + N_GHOSTS, buff_idx) = update;
      //         }
      //         update += input_val;
      //       });
      //   });
    } else {
      raise::KernelError(
        HERE,
        "ComputeVectorPotential: 2D implementation called for D != 2");
    }
  }

  template <Dimension D, int N, int M>
  void DeepCopyFields(ndfield_t<D, N>&    fld_from,
                      ndfield_t<D, M>&    fld_to,
                      const cell_range_t& from,
                      const cell_range_t& to) {
    for (auto d { 0u }; d < D; ++d) {
      raise::ErrorIf(fld_from.extent(d) != fld_to.extent(d),
                     "Fields have different sizes " +
                       std::to_string(fld_from.extent(d)) +
                       " != " + std::to_string(fld_to.extent(d)),
                     HERE);
    }
    if constexpr (D == Dim::_1D) {
      Kokkos::deep_copy(Kokkos::subview(fld_to, Kokkos::ALL, to),
                        Kokkos::subview(fld_from, Kokkos::ALL, from));
    } else if constexpr (D == Dim::_2D) {
      Kokkos::deep_copy(Kokkos::subview(fld_to, Kokkos::ALL, Kokkos::ALL, to),
                        Kokkos::subview(fld_from, Kokkos::ALL, Kokkos::ALL, from));
    } else if constexpr (D == Dim::_3D) {
      Kokkos::deep_copy(
        Kokkos::subview(fld_to, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, to),
        Kokkos::subview(fld_from, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, from));
    }
  }

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::WriteCustomFields(
    Domain<S, M>&                domain,
    timestep_t                   finished_step,
    simtime_t                    finished_time,
    const custom_field_output_t& CustomFieldOutput) {
    auto&       buffer = domain.fields.bckp;
    const idx_t buff_idx { 0u };
    for (const auto& fld : g_writer.fieldWriters()) {
      if (not fld.is_custom()) {
        continue;
      }
      raise::ErrorIf(not CustomFieldOutput,
                     "Custom output requested but no function provided",
                     HERE);
      Kokkos::deep_copy(buffer, ZERO);
      CustomFieldOutput(fld.name().substr(1),
                        buffer,
                        buff_idx,
                        finished_step,
                        finished_time,
                        domain);
      SynchronizeFields(domain, Comm::Bckp, { buff_idx, buff_idx + 1 });
      g_writer.writeField<M::Dim, 6>({ fld.name() }, buffer, { buff_idx });
    }
  }

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::WriteFields(const prm::Parameters& params,
                                     Domain<S, M>&          domain) {
    const auto output_asis = params.template get<bool>("output.debug.as_is");
    auto&      buffer      = domain.fields.bckp;
    const auto moment_opts = OutputMomentDepositOptions(params);
    for (const auto& fld : g_writer.fieldWriters()) {
      std::vector<std::string> names;
      std::vector<idx_t>       addresses;
      if (fld.is_moment()) {
        const auto         output_species = OutputMomentSpecies(domain.species,
                                                        fld.species);
        const auto         n              = (fld.id() == FldsID::V)
                                              ? 4u
                                              : std::max<std::size_t>(fld.comp.size(), 1u);
        std::vector<idx_t> buff_indices(n);
        std::iota(buff_indices.begin(), buff_indices.end(), idx_t { 0 });
        DepositMomentByID<S, M>(fld.id(),
                                fld.comp,
                                domain.mesh,
                                domain.species,
                                output_species,
                                buffer,
                                buff_indices,
                                moment_opts);
        SynchronizeFields(domain,
                          Comm::Bckp,
                          { buff_indices.front(), buff_indices.back() + 1 });

        if (fld.id() == FldsID::V) {
          NormalizeBulkVelocity<S, M>(domain.mesh, buffer, { 0, 1, 2, 3 });
          if (S == SimEngine::GRPIC) {
            addresses = { 0, 1, 2, 3 };
          } else {
            addresses = { 1, 2, 3 };
          }
        } else {
          addresses = buff_indices;
        }
      } else if (fld.is_divergence()) {
        // @TODO: is this correct for GR too? not em0?
        const idx_t buff_idx { 0u };
        Kokkos::parallel_for(
          "ComputeDivergence",
          domain.mesh.rangeActiveCells(),
          kernel::ComputeDivergence_kernel<M, 6>(domain.mesh.metric,
                                                 domain.fields.em,
                                                 buffer,
                                                 { buff_idx }));
        addresses.push_back(buff_idx);
      } else if (fld.is_custom()) {
        continue;
      } else if (fld.is_vpotential()) {
        const idx_t buff_idx { 0u };
        if constexpr (S == SimEngine::GRPIC && M::Dim == Dim::_2D) {
          computeVectorPotential<S, M>(buffer,
                                       domain.fields.em,
                                       buff_idx,
                                       domain.mesh);
#if defined(MPI_ENABLED)
          CommunicateVectorPotential(buff_idx);
#endif
        } else {
          raise::Error("Vector potential can only be computed for GRPIC in 2D",
                       HERE);
        }
        addresses.push_back(buff_idx);
      } else if (fld.is_current() or fld.is_field()) {
        // raw components -> {0,1,2}, then converted -> {3,4,5}; as-is: raw straight to {3,4,5}
        const auto raw = output_asis ? cell_range_t { 3, 6 }
                                     : cell_range_t { 0, 3 };
        if (fld.is_current()) {
          DeepCopyFields<M::Dim, 3, 6>(domain.fields.cur,
                                       buffer,
                                       { cur::jx1, cur::jx3 + 1 },
                                       raw);
        } else if (S == SimEngine::GRPIC && fld.is_gr_aux_field()) {
          if (fld.is_efield()) {
            // GR: E
            DeepCopyFields<M::Dim, 6, 6>(domain.fields.aux,
                                         buffer,
                                         { em::ex1, em::ex3 + 1 },
                                         raw);
          } else {
            // GR: H
            DeepCopyFields<M::Dim, 6, 6>(domain.fields.aux,
                                         buffer,
                                         { em::hx1, em::hx3 + 1 },
                                         raw);
          }
        } else {
          if (fld.is_efield()) {
            // GR/SR: D/E
            DeepCopyFields<M::Dim, 6, 6>(domain.fields.em,
                                         buffer,
                                         { em::ex1, em::ex3 + 1 },
                                         raw);
          } else {
            // GR/SR: B
            DeepCopyFields<M::Dim, 6, 6>(domain.fields.em,
                                         buffer,
                                         { em::bx1, em::bx3 + 1 },
                                         raw);
          }
        }
        if (not output_asis) {
          // converting to proper basis and properly interpolating
          DeepCopyFields<M::Dim, 6, 6>(buffer, buffer, { 0, 3 }, { 3, 6 });
          list_t<std::uint8_t, 3> comp_from { 0, 1, 2 }, comp_to { 3, 4, 5 };
          Kokkos::parallel_for("FieldsToPhys",
                               domain.mesh.rangeActiveCells(),
                               kernel::FieldsToPhys_kernel<M, 6, 6>(
                                 buffer,
                                 buffer,
                                 comp_from,
                                 comp_to,
                                 fld.interp_flag | fld.prepare_flag,
                                 domain.mesh.metric));
        }
        addresses = { 3, 4, 5 };
      } else {
        raise::Error("Wrong field requested for output", HERE);
      }

      if (fld.comp.size() <= 1) {
        names.push_back(fld.name());
      } else {
        for (auto i = 0u; i < fld.comp.size(); ++i) {
          names.push_back(fld.name(i));
        }
      }
      g_writer.writeField<M::Dim, 6>(names, buffer, addresses);
    }
  }

  // NOLINTBEGIN(bugprone-macro-parentheses)
#define METADOMAIN_OUTPUT(S, M, D)                                             \
  template void Metadomain<S, M<D>>::WriteFields(const prm::Parameters&,       \
                                                 Domain<S, M<D>>&);            \
  template void Metadomain<S, M<D>>::WriteCustomFields(                        \
    Domain<S, M<D>>&,                                                          \
    timestep_t,                                                                \
    simtime_t,                                                                 \
    const custom_field_output_t&);

  NTT_FOREACH_SPECIALIZATION(METADOMAIN_OUTPUT)

#undef METADOMAIN_OUTPUT
  // NOLINTEND(bugprone-macro-parentheses)

} // namespace ntt
