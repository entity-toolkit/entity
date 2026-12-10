/**
 * @file framework/parameters/particles.h
 * @brief Auxiliary functions for reading in particle species parameters
 * @implements
 *   - ntt::params::GetParticleSpecies -> ParticleSpecies
 * @cpp:
 *   - particles.cpp
 * @namespaces:
 *   - ntt::params::
 */
#ifndef FRAMEWORK_PARAMETERS_PARTICLES_H
#define FRAMEWORK_PARAMETERS_PARTICLES_H

#include "enums.h"
#include "global.h"

#include "utils/param_container.h"

#include "framework/containers/species.h"

#include <toml11/toml.hpp>

namespace ntt::params {

  auto GetParticleSpecies(prm::Parameters*,
                          const SimEngine&,
                          spidx_t,
                          const toml::value&,
                          timestep_t,
                          timestep_t) -> ParticleSpecies;

} // namespace ntt::params

#endif // FRAMEWORK_PARAMETERS_PARTICLES_H
