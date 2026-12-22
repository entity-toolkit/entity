/**
 * @file engines/srpic/particles_bcs.h
 * @brief Particle boundary condition routines for the SRPIC engine
 * @implements
 *   - ntt::srpic::AtmosphereParticlesIn<> -> void
 *   - ntt::srpic::ParticleInjector<> -> void
 * @namespaces:
 *   - ntt::srpic::
 */

#ifndef ENGINES_SRPIC_PARTICLES_BCS_H
#define ENGINES_SRPIC_PARTICLES_BCS_H

#include "enums.h"
#include "global.h"

#include "arch/directions.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/numeric.h"
#include "utils/param_container.h"

#include "archetypes/energy_dist.h"
#include "archetypes/particle_injector.h"
#include "archetypes/spatial_dist.h"
#include "engines/srpic/utils.h"
#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "kernels/deposition/moments/functors.h"

#include "framework/routines/moments.hpp"

#include <utility>

namespace ntt::srpic {

  template <SRMetricClass M>
  void AtmosphereParticlesIn(const dir::direction_t<M::Dim>&  direction,
                             Metadomain<SimEngine::SRPIC, M>& metadomain,
                             Domain<SimEngine::SRPIC, M>&     domain,
                             const prm::Parameters&           params,
                             InjTags                          tags) {
    const auto [sign, dim, xg_min, xg_max] = srpic::GetAtmosphereExtent(
      direction,
      metadomain.mesh().metric,
      metadomain.mesh(),
      params);

    const auto x_surf = sign > 0 ? xg_min : xg_max;
    const auto ds     = params.template get<real_t>(
      "grid.boundaries.atmosphere.ds");
    const auto temp = params.template get<real_t>(
      "grid.boundaries.atmosphere.temperature");
    const auto height = params.template get<real_t>(
      "grid.boundaries.atmosphere.height");
    const auto species = params.template get<std::pair<spidx_t, spidx_t>>(
      "grid.boundaries.atmosphere.species");
    const auto nmax = params.template get<real_t>(
      "grid.boundaries.atmosphere.density");

    const auto use_weights = M::CoordType != Coord::Cartesian;
    const auto inv_n0      = ONE / params.template get<real_t>("scales.n0");

    // compute the number density of the two species
    if (not(tags & Inj::AssumeEmpty)) {
      DepositMoment<kernel::moments::Number, M>(
        domain.mesh,
        domain.species,
        { species.first, species.second },
        domain.fields.bckp,
        { 0 },
        { .inv_n0 = inv_n0, .use_weights = use_weights });
      for (const auto sp : { species.first, species.second }) {
        if (domain.species[sp - 1].npart() > 0) {
          domain.species[sp - 1].set_unsorted();
        }
      }
      metadomain.SynchronizeFields(domain, Comm::Bckp, { 0, 1 });
    }

    const auto maxwellian = arch::energy_dist::Maxwellian<M::Dim, M::CoordType> {
      domain.random_pool(),
      temp
    };

    auto do_inject = [&]<bool P, in O> {
      auto target_density =
        arch::AtmosphereDensityProfile<M::Dim, M::CoordType, P, O> { nmax,
                                                                     height,
                                                                     x_surf,
                                                                     ds };
      const auto spatial_dist =
        arch::spatial_dist::Replenish<M, 6, decltype(target_density)> {
          domain.mesh.metric,
          domain.fields.bckp,
          0,
          target_density,
          nmax
        };
      arch::InjectNonUniform<SimEngine::SRPIC,
                             M,
                             decltype(maxwellian),
                             decltype(maxwellian),
                             decltype(spatial_dist)>(
        params,
        domain,
        { species.first, species.second },
        { maxwellian, maxwellian },
        spatial_dist,
        nmax,
        use_weights);
    };

    if (dim == in::x1) {
      sign > 0 ? do_inject.template operator()<true, in::x1>()
               : do_inject.template operator()<false, in::x1>();
    } else if (dim == in::x2) {
      sign > 0 ? do_inject.template operator()<true, in::x2>()
               : do_inject.template operator()<false, in::x2>();
    } else if (dim == in::x3) {
      sign > 0 ? do_inject.template operator()<true, in::x3>()
               : do_inject.template operator()<false, in::x3>();
    } else {
      raise::Error("Invalid dimension", HERE);
    }
  }

  template <SRMetricClass M>
  void ParticleInjector(Metadomain<SimEngine::SRPIC, M>& metadomain,
                        Domain<SimEngine::SRPIC, M>&     domain,
                        const prm::Parameters&           params,
                        InjTags                          tags = Inj::None) {
    for (auto& direction : dir::Directions<M::Dim>::orth) {
      if (metadomain.mesh().prtl_bc_in(direction) == PrtlBC::ATMOSPHERE) {
        AtmosphereParticlesIn(direction, metadomain, domain, params, tags);
      }
    }
  }

} // namespace ntt::srpic

#endif // ENGINES_SRPIC_PARTICLES_BCS_H
