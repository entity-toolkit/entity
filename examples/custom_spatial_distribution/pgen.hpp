#ifndef PROBLEM_GENERATOR_H
#define PROBLEM_GENERATOR_H

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/pgen.h"
#include "utils/numeric.h"

#include "archetypes/energy_dist.h"
#include "archetypes/particle_injector.h"
#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "framework/parameters/parameters.h"

namespace user {
  using namespace ntt;

  template <Dimension Dim>
  struct CustomSpatialDistribution {
    static constexpr auto D = Dim;

    CustomSpatialDistribution() {}

    // the only requirement for the spatial distribution is to have this operator()
    //   that takes in a position and returns the number density in that region (in units of n0)
    Inline auto operator()(const coord_t<D>& x_Ph) const
      -> Kokkos::pair<real_t, real_t> {
      const auto ndens = ONE -
                         (SQR(x_Ph[1] - math::pow(math::abs(x_Ph[0]), THIRD)) +
                          SQR(x_Ph[0]));
      if (ndens < ZERO) {
        return { ZERO, ZERO };
      }
      const auto rad = math::sqrt(SQR(x_Ph[0]) + SQR(x_Ph[1] - HALF));
      return { ndens, rad };
    }
  };

  template <SimEngine::type S, class M>
  struct PGen {
    static constexpr auto engines {
      ::traits::pgen::compatible_with<SimEngine::SRPIC> {}
    };
    static constexpr auto metrics {
      ::traits::pgen::compatible_with<Metric::Minkowski> {}
    };
    static constexpr auto dimensions {
      ::traits::pgen::compatible_with<Dim::_2D, Dim::_3D> {}
    };
    const SimulationParams& params;

    PGen(const SimulationParams& p, const Metadomain<S, M>& /*metadomain*/)
      : params { p } {}

    void InitPrtls(Domain<S, M>& domain) {
      const auto sdist = CustomSpatialDistribution<M::Dim> {};
      const auto edist = arch::energy_dist::Maxwellian<M::Dim, M::CoordType>(
        domain.random_pool(),
        static_cast<real_t>(0.1));

      // distributions are then passed to the nonuniform particle injector
      // function (same energy distribution is used for both species)
      arch::InjectNonUniform<S, M, decltype(edist), decltype(edist), decltype(sdist)>(
        params,
        domain,
        { 1u, 2u },
        { edist, edist },
        sdist,
        ONE,
        true);
    }
  };

} // namespace user

#endif
