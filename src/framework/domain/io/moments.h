/**
 * @file framework/domain/io/moments.h
 * @brief Auxiliary functions for preparing the particle moment deposition for output
 * @implements
 *   - ntt::OutputMomentSpecies
 *   - ntt::OutputMomentDepositOptions
 * @namespaces:
 *   - ntt::
 */

#ifndef FRAMEWORK_DOMAIN_IO_MOMENTS_H
#define FRAMEWORK_DOMAIN_IO_MOMENTS_H

#include "enums.h"
#include "global.h"

#include "utils/numeric.h"
#include "utils/param_container.h"

#include "kernels/deposition/moments/kernel.hpp"

#include "framework/routines/moments.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace ntt {

  template <moments_hidden::ParticleSpeciesClass P>
  auto OutputMomentSpecies(const std::vector<P>&       prtl_species,
                           const std::vector<spidx_t>& requested)
    -> std::vector<spidx_t> {
    std::vector<spidx_t> specs = requested;
    if (specs.empty()) {
      for (auto& sp : prtl_species) {
        if (sp.mass() > 0) {
          specs.push_back(sp.index());
        }
      }
    }
    return specs;
  }

  inline auto OutputMomentDepositOptions(const prm::Parameters& params)
    -> kernel::moments::DepositOptions {
    const auto inv_n0      = ONE / params.template get<real_t>("scales.n0");
    const auto use_weights = params.template get<bool>("particles.use_weights");
    const auto smooth_method = OutputSmoothingType::from_string(
      params.get<std::string>("output.fields.smoothing.method"));
    const auto smooth_order = static_cast<std::uint8_t>(
      params.get<unsigned short>("output.fields.smoothing.order"));

    return { .inv_n0           = inv_n0,
             .use_weights      = use_weights,
             .smoothing_order  = smooth_order,
             .smoothing_method = smooth_method };
  }

} // namespace ntt

#endif // FRAMEWORK_DOMAIN_IO_MOMENTS_H
