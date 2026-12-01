#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/engine.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "framework/containers/particles.h"
#include "framework/domain/domain.h"
#include "framework/domain/mesh.h"
#include "framework/domain/metadomain.h"
#include "framework/parameters/parameters.h"
#include "framework/specialization_registry.h"
#include "kernels/divergences.hpp"
#include "kernels/fields_to_phys.hpp"
#include "kernels/particle_moments.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>
#include <Kokkos_StdAlgorithms.hpp>

#if defined(MPI_ENABLED)
  #include <mpi.h>
#endif // MPI_ENABLED

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ntt {

  template <SimEngine::type S, MetricClass M, FldsID::type F>
  void ComputeMoments(const SimulationParams& params,
                      const Mesh<M>&          mesh,
                      const std::vector<Particles<M::Dim, M::CoordType>>& prtl_species,
                      const std::vector<spidx_t>& species,
                      const std::vector<uint8_t>& components,
                      ndfield_t<M::Dim, 6>&       buffer,
                      idx_t                       buff_idx) {
    std::vector<spidx_t> specs = species;
    if (specs.empty()) {
      // if no species specified, take all massive species
      for (auto& sp : prtl_species) {
        if (sp.mass() > 0) {
          specs.push_back(sp.index());
        }
      }
    }
    for (const auto& sp : specs) {
      raise::ErrorIf((sp > prtl_species.size()) or (sp == 0),
                     "Invalid species index " + std::to_string(sp),
                     HERE);
    }
    auto scatter_buff = Kokkos::Experimental::create_scatter_view(buffer);

    // some parameters
    const auto use_weights = params.template get<bool>("particles.use_weights");
    const auto ni2         = mesh.n_active(in::x2);
    const auto inv_n0      = ONE / params.template get<real_t>("scales.n0");
    const auto smooth_order = params.template get<unsigned short>(
      "output.fields.smoothing.order");
    const auto smooth_method = OutputSmoothingType::from_string(
      params.template get<std::string>("output.fields.smoothing.method"));
    // 1/c^2 of the hybrid ions (u = gamma v); unused by SRPIC/GRPIC
    const auto inv_c2 = (S == SimEngine::HYBRID)
                          ? params.template get<real_t>("hybrid.inv_c2")
                          : ZERO;

    for (const auto& sp : specs) {
      auto& prtl_spec = prtl_species[sp - 1];
      Kokkos::parallel_for(
        "ComputeMoments",
        prtl_spec.rangeActiveParticles(),
        kernel::ParticleMoments_kernel<S, M, F, 6>(components,
                                                   scatter_buff,
                                                   buff_idx,
                                                   prtl_spec,
                                                   use_weights,
                                                   mesh.metric,
                                                   mesh.flds_bc(),
                                                   ni2,
                                                   inv_n0,
                                                   smooth_order,
                                                   smooth_method,
                                                   inv_c2));
    }
    Kokkos::Experimental::contribute(buffer, scatter_buff);
  }

  template <SimEngine::type S, MetricClass M>
  void ComputeVectorPotential(ndfield_t<M::Dim, 6>& buffer,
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
          const ncells_t k_max = (i2 - (N_GHOSTS));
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
  void Metadomain<S, M>::WriteFields(const SimulationParams& params,
                                     Domain<S, M>*           local_domain,
                                     timestep_t              current_step,
                                     timestep_t              finished_step,
                                     simtime_t               current_time,
                                     simtime_t               finished_time,
                                     const custom_field_output_t& CustomFieldOutput) {
    g_writer.beginWriting(WriteMode::Fields, current_step, current_time);
    const auto incl_ghosts = params.template get<bool>("output.debug.ghosts");
    const auto dwn         = params.template get<std::vector<unsigned int>>(
      "output.fields.downsampling");

    auto off_ncells_with_ghosts = local_domain->offset_ncells();
    auto loc_shape_with_ghosts  = local_domain->mesh.n_active();
    { // compute positions/sizes of meshblocks in cells in all dimensions
      const auto off_ndomains = local_domain->offset_ndomains();
      if (incl_ghosts) {
        for (auto d { 0 }; d <= M::Dim; ++d) {
          off_ncells_with_ghosts[d] += 2 * N_GHOSTS * off_ndomains[d];
          loc_shape_with_ghosts[d]  += 2 * N_GHOSTS;
        }
      }
    }
    // Refresh the writer's cached per-rank slab so that field/mesh writes
    // pick up the (possibly rebalanced) current local layout.
    g_writer.setLocalLayout(off_ncells_with_ghosts, loc_shape_with_ghosts);
    for (auto dim { 0u }; dim < M::Dim; ++dim) {
      const auto l_size   = local_domain->mesh.n_active()[dim];
      const auto l_offset = local_domain->offset_ncells()[dim];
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

      const auto& metric = local_domain->mesh.metric;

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
    const auto output_asis = params.template get<bool>("output.debug.as_is");
    // !TODO: this can probably be optimized to dump things at once
    for (auto& fld : g_writer.fieldWriters()) {
      Kokkos::deep_copy(local_domain->fields.bckp, ZERO);
      std::vector<std::string> names;
      std::vector<size_t>      addresses;
      if (fld.comp.empty() || fld.comp.size() == 1) { // scalar
        names.push_back(fld.name());
        addresses.push_back(0);
        if (fld.is_moment()) {
          // output a particle distribution moment (single component)
          // this includes T, Rho, Charge, N, Nppc
          const auto c = static_cast<idx_t>(addresses.back());
          if (fld.id() == FldsID::T) {
            raise::ErrorIf(fld.comp.size() != 1,
                           "Wrong # of components requested for T output",
                           HERE);
            ComputeMoments<S, M, FldsID::T>(params,
                                            local_domain->mesh,
                                            local_domain->species,
                                            fld.species,
                                            fld.comp[0],
                                            local_domain->fields.bckp,
                                            c);
          } else if (fld.id() == FldsID::Rho) {
            ComputeMoments<S, M, FldsID::Rho>(params,
                                              local_domain->mesh,
                                              local_domain->species,
                                              fld.species,
                                              {},
                                              local_domain->fields.bckp,
                                              c);
          } else if (fld.id() == FldsID::Charge) {
            ComputeMoments<S, M, FldsID::Charge>(params,
                                                 local_domain->mesh,
                                                 local_domain->species,
                                                 fld.species,
                                                 {},
                                                 local_domain->fields.bckp,
                                                 c);
          } else if (fld.id() == FldsID::N) {
            ComputeMoments<S, M, FldsID::N>(params,
                                            local_domain->mesh,
                                            local_domain->species,
                                            fld.species,
                                            {},
                                            local_domain->fields.bckp,
                                            c);
          } else if (fld.id() == FldsID::Nppc) {
            ComputeMoments<S, M, FldsID::Nppc>(params,
                                               local_domain->mesh,
                                               local_domain->species,
                                               fld.species,
                                               {},
                                               local_domain->fields.bckp,
                                               c);
          } else {
            raise::Error("Wrong moment requested for output", HERE);
          }
        } else if (fld.is_divergence()) {
          // @TODO: is this correct for GR too? not em0?
          const auto c = static_cast<idx_t>(addresses.back());
          Kokkos::parallel_for(
            "ComputeDivergence",
            local_domain->mesh.rangeActiveCells(),
            kernel::ComputeDivergence_kernel<M, 6>(local_domain->mesh.metric,
                                                   local_domain->fields.em,
                                                   local_domain->fields.bckp,
                                                   c));
        } else if (fld.is_custom()) {
          if (CustomFieldOutput) {
            CustomFieldOutput(fld.name().substr(1),
                              local_domain->fields.bckp,
                              addresses.back(),
                              finished_step,
                              finished_time,
                              *local_domain);
          } else {
            raise::Error("Custom output requested but no function provided", HERE);
          }
        } else if (fld.is_vpotential()) {
          if constexpr (::traits::engine::IsGR<S> && M::Dim == Dim::_2D) {
            const auto c = static_cast<uint8_t>(addresses.back());
            ComputeVectorPotential<S, M>(local_domain->fields.bckp,
                                         local_domain->fields.em,
                                         c,
                                         local_domain->mesh);
#if defined(MPI_ENABLED)
            CommunicateVectorPotential(c);
#endif
          } else {
            raise::Error(
              "Vector potential can only be computed for GRPIC in 2D",
              HERE);
          }
        } else {
          raise::Error("Wrong # of components requested for "
                       "non-moment/non-custom output",
                       HERE);
        }
        SynchronizeFields(*local_domain,
                          Comm::Bckp,
                          { addresses.back(), addresses.back() + 1 });
      } else if (fld.comp.size() == 3) { // vector
        for (auto i = 0; i < 3; ++i) {
          names.push_back(fld.name(i));
          addresses.push_back(i + 3);
        }
        if (fld.is_moment()) {
          for (auto i = 0; i < 3; ++i) {
            const auto c = static_cast<idx_t>(addresses[i]);
            if (fld.id() == FldsID::T) {
              raise::ErrorIf(fld.comp[i].size() != 2,
                             "Wrong # of components requested for moment",
                             HERE);
              ComputeMoments<S, M, FldsID::T>(params,
                                              local_domain->mesh,
                                              local_domain->species,
                                              fld.species,
                                              fld.comp[i],
                                              local_domain->fields.bckp,
                                              c);
            } else if (fld.id() == FldsID::V) {
              raise::ErrorIf(fld.comp[i].size() != 1,
                             "Wrong # of components requested for 3vel",
                             HERE);
              ComputeMoments<S, M, FldsID::V>(params,
                                              local_domain->mesh,
                                              local_domain->species,
                                              fld.species,
                                              fld.comp[i],
                                              local_domain->fields.bckp,
                                              c);
            } else {
              raise::Error("Wrong moment requested for output", HERE);
            }
          }
          raise::ErrorIf(addresses[1] - addresses[0] != addresses[2] - addresses[1],
                         "Indices for the backup are not contiguous",
                         HERE);
          SynchronizeFields(*local_domain,
                            Comm::Bckp,
                            { addresses[0], addresses[2] + 1 });
          if constexpr (::traits::engine::IsSR<S>) {
            if (fld.id() == FldsID::V) {
              // normalize 3vel * rho (combuted above) by rho
              ComputeMoments<S, M, FldsID::Rho>(params,
                                                local_domain->mesh,
                                                local_domain->species,
                                                fld.species,
                                                {},
                                                local_domain->fields.bckp,
                                                0u);
              SynchronizeFields(*local_domain, Comm::Bckp, { 0, 1 });
              Kokkos::parallel_for("NormalizeVectorByRho",
                                   local_domain->mesh.rangeActiveCells(),
                                   kernel::NormalizeVectorByRho_kernel<M::Dim, 6>(
                                     local_domain->fields.bckp,
                                     local_domain->fields.bckp,
                                     0,
                                     addresses[0],
                                     addresses[1],
                                     addresses[2]));
            }
          }
        } else {
          // copy fields to bckp (:, 0, 1, 2)
          // if as-is specified ==> copy directly to 3, 4, 5
          cell_range_t copy_to = { 0, 3 };
          if (output_asis) {
            copy_to = { 3, 6 };
          }
          if (fld.is_current()) {
            DeepCopyFields<M::Dim, 3, 6>(local_domain->fields.cur,
                                         local_domain->fields.bckp,
                                         { cur::jx1, cur::jx3 + 1 },
                                         copy_to);
          } else if (fld.is_field()) {
            if (::traits::engine::IsGR<S> && fld.is_gr_aux_field()) {
              if (fld.is_efield()) {
                // GR: E
                DeepCopyFields<M::Dim, 6, 6>(local_domain->fields.aux,
                                             local_domain->fields.bckp,
                                             { em::ex1, em::ex3 + 1 },
                                             copy_to);
              } else {
                // GR: H
                DeepCopyFields<M::Dim, 6, 6>(local_domain->fields.aux,
                                             local_domain->fields.bckp,
                                             { em::hx1, em::hx3 + 1 },
                                             copy_to);
              }
            } else {
              if (fld.is_efield()) {
                // GR/SR: D/E
                DeepCopyFields<M::Dim, 6, 6>(local_domain->fields.em,
                                             local_domain->fields.bckp,
                                             { em::ex1, em::ex3 + 1 },
                                             copy_to);
              } else {
                // GR/SR: B
                DeepCopyFields<M::Dim, 6, 6>(local_domain->fields.em,
                                             local_domain->fields.bckp,
                                             { em::bx1, em::bx3 + 1 },
                                             copy_to);
              }
            }
          } else {
            raise::Error("Wrong field requested for output", HERE);
          }
          if (not output_asis) {
            // copy fields from bckp(:, 0, 1, 2) -> bckp(:, 3, 4, 5)
            // converting to proper basis and properly interpolating
            list_t<uint8_t, 3> comp_from = { 0, 1, 2 };
            list_t<uint8_t, 3> comp_to   = { 3, 4, 5 };
            DeepCopyFields<M::Dim, 6, 6>(local_domain->fields.bckp,
                                         local_domain->fields.bckp,
                                         { 0, 3 },
                                         { 3, 6 });
            Kokkos::parallel_for("FieldsToPhys",
                                 local_domain->mesh.rangeActiveCells(),
                                 kernel::FieldsToPhys_kernel<M, 6, 6>(
                                   local_domain->fields.bckp,
                                   local_domain->fields.bckp,
                                   comp_from,
                                   comp_to,
                                   fld.interp_flag | fld.prepare_flag,
                                   local_domain->mesh.metric));
          }
        }
      } else if (fld.comp.size() == 4) { // 4-vector
        if constexpr (::traits::engine::IsGR<S>) {
          if (fld.is_moment() && fld.id() == FldsID::V) {
            // Compute 4-velocity: V^μ (u^0, u^1, u^2, u^3)
            for (auto i = 0; i < 4; ++i) {
              names.push_back(fld.name(i));
              addresses.push_back(i);
              const auto c = static_cast<idx_t>(addresses[i]);
              raise::ErrorIf(fld.comp[i].size() != 1,
                             "Wrong # of components requested for 4-velocity",
                             HERE);
              ComputeMoments<S, M, FldsID::V>(params,
                                              local_domain->mesh,
                                              local_domain->species,
                                              fld.species,
                                              fld.comp[i],
                                              local_domain->fields.bckp,
                                              c);
            }
            // Synchronize all 4 components
            SynchronizeFields(*local_domain,
                              Comm::Bckp,
                              { addresses[0], addresses[3] + 1 });
            // Normalize 4-momentum flux: V^μ = N^μ / sqrt(-N_ν N^ν)
            // (computed in coordinate contravariant basis)
            Kokkos::parallel_for(
              "Normalize4VelocityByNorm",
              local_domain->mesh.rangeActiveCells(),
              kernel::Normalize4VelocityByNorm_kernel<M::Dim, M, 6>(
                local_domain->fields.bckp,
                local_domain->fields.bckp,
                addresses[0], // c_u0 (column for u^0)
                addresses[1], // c_u1 (column for u^1)
                addresses[2], // c_u2 (column for u^2)
                addresses[3], // c_u3 (column for u^3)
                local_domain->mesh.metric));
            // Transform spatial components to physical basis for output
            // u^0 (Gamma/alpha) remains unitless, only u^i transform
            Kokkos::parallel_for(
              "Transform4VelocitySpatialToPhysical",
              local_domain->mesh.rangeActiveCells(),
              kernel::Transform4VelocitySpatialToPhysical_kernel<M::Dim, M, 6>(
                local_domain->fields.bckp,
                addresses[1], // c_u1 (column for u^1)
                addresses[2], // c_u2 (column for u^2)
                addresses[3], // c_u3 (column for u^3)
                local_domain->mesh.metric));
          } else {
            raise::Error("4-vector output only supported for V (bulk "
                         "velocity) moment in GRPIC",
                         HERE);
          }
        } else {
          raise::Error("4-vector output only supported for GRPIC", HERE);
        }
      } else if (fld.comp.size() == 6) { // tensor
        raise::ErrorIf(not fld.is_moment() or fld.id() != FldsID::T,
                       "Only T tensor has 6 components",
                       HERE);
        for (auto i = 0; i < 6; ++i) {
          names.push_back(fld.name(i));
          addresses.push_back(i);
          const auto c = static_cast<idx_t>(addresses.back());
          raise::ErrorIf(fld.comp[i].size() != 2,
                         "Wrong # of components requested for moment",
                         HERE);
          ComputeMoments<S, M, FldsID::T>(params,
                                          local_domain->mesh,
                                          local_domain->species,
                                          fld.species,
                                          fld.comp[i],
                                          local_domain->fields.bckp,
                                          c);
        }
        SynchronizeFields(*local_domain,
                          Comm::Bckp,
                          { addresses[0], addresses[5] + 1 });
      } else {
        raise::Error("Wrong # of components requested for output", HERE);
      }
      g_writer.writeField<M::Dim, 6>(names, local_domain->fields.bckp, addresses);
    }
    g_writer.endWriting(WriteMode::Fields);
  }

  // NOLINTBEGIN(bugprone-macro-parentheses)
#define METADOMAIN_OUTPUT(S, M, D)                                             \
  template void Metadomain<S, M<D>>::WriteFields(const SimulationParams&,      \
                                                 Domain<S, M<D>>*,             \
                                                 timestep_t,                   \
                                                 timestep_t,                   \
                                                 simtime_t,                    \
                                                 simtime_t,                    \
                                                 const custom_field_output_t&);

  NTT_FOREACH_SPECIALIZATION(METADOMAIN_OUTPUT)

#undef METADOMAIN_OUTPUT
  // NOLINTEND(bugprone-macro-parentheses)

} // namespace ntt
