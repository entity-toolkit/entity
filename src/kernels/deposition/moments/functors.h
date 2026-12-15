/**
 * @file kernels/deposition/moments/functors.h
 * @brief Functors that compute the contribution of a single particle to a moment
 * @implements
 *   - kernel::moments::ParticleClass (concept)
 *   - kernel::moments::MomentFunctorBase
 *   - kernel::moments::Rho
 *   - kernel::moments::Charge
 *   - kernel::moments::Number
 *   - kernel::moments::Nppc
 *   - kernel::moments::StressEnergy
 *   - kernel::moments::MassFlux
 *
 * @namespaces:
 *   - kernel::moments::
 */

#ifndef KERNELS_DEPOSITION_MOMENTS_FUNCTORS_H
#define KERNELS_DEPOSITION_MOMENTS_FUNCTORS_H

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/log.h"
#include "utils/numeric.h"

#include "framework/containers/particles.h"

#include <Kokkos_Core.hpp>

#include <concepts>
#include <cstdint>

namespace kernel::moments {
  using namespace ntt;

  namespace moments_hidden {

    template <class P>
    concept ParticleClass = std::derived_from<P, ParticleArrays> &&
                            requires(const P& p) {
                              { p.mass() } -> std::convertible_to<float>;
                              { p.charge() } -> std::convertible_to<float>;
                            };

    struct MomentFunctorBase {
      const ParticleArrays particles;
      const float          mass, charge;
      const bool           massless;

      template <ParticleClass P>
      MomentFunctorBase(const P& species)
        : particles { static_cast<const ParticleArrays&>(species) }
        , mass { species.mass() }
        , charge { species.charge() }
        , massless { (mass == 0.0f) } {}

#define i_di_to_Xi(I, DI) (static_cast<real_t>((I)) + static_cast<real_t>((DI)))

      /**
       * cartesian -> code units position D-dimensional
       * 2D spherical -> code units position 3-dimensional
       */
      template <MetricClass M>
      Inline void get_position(prtlidx_t p, coord_t<M::PrtlDim>& pos) const {
        if constexpr (M::PrtlDim == Dim::_1D or M::PrtlDim == Dim::_2D or
                      M::PrtlDim == Dim::_3D) {
          pos[0] = i_di_to_Xi(particles.i1(p), particles.dx1(p));
        }
        if constexpr (M::PrtlDim == Dim::_2D or M::PrtlDim == Dim::_3D) {
          pos[1] = i_di_to_Xi(particles.i2(p), particles.dx2(p));
        }
        if constexpr (M::PrtlDim == Dim::_3D) {
          if constexpr (M::Dim == Dim::_3D) {
            pos[2] = i_di_to_Xi(particles.i3(p), particles.dx3(p));
          } else {
            pos[2] = particles.phi(p);
          }
        }
      }

#undef i_di_to_Xi

      /*
       * SR -> tetrad-basis 4-velocity u^hat{mu}
       * GR -> contravariant 4-velocity u^mu
       */
      template <SimEngine::type S, MetricClass M>
      Inline void get_four_velocity(const M&         metric,
                                    prtlidx_t        p,
                                    vec_t<Dim::_4D>& u_Ph) const {
        if constexpr (M::CoordType == Coord::Cartesian) {
          u_Ph[0] = massless
                      ? NORM(particles.ux1(p), particles.ux2(p), particles.ux3(p))
                      : U2GAMMA(particles.ux1(p),
                                particles.ux2(p),
                                particles.ux3(p));
          u_Ph[1] = particles.ux1(p);
          u_Ph[2] = particles.ux2(p);
          u_Ph[3] = particles.ux3(p);
        } else {
          coord_t<M::PrtlDim> x_Cd { ZERO };
          get_position<M>(p, x_Cd);
          if constexpr (S == SimEngine::SRPIC) {
            vec_t<Dim::_3D> u_T { ZERO };
            metric.template transform_xyz<Idx::XYZ, Idx::T>(
              x_Cd,
              { particles.ux1(p), particles.ux2(p), particles.ux3(p) },
              u_T);
            u_Ph[0] = massless ? NORM(u_T[0], u_T[1], u_T[2])
                               : U2GAMMA(u_T[0], u_T[1], u_T[2]);
            u_Ph[1] = u_T[0];
            u_Ph[2] = u_T[1];
            u_Ph[3] = u_T[2];
          } else if constexpr (S == SimEngine::GRPIC) {
            const real_t u_0_cov { metric.u_0(
              x_Cd,
              { particles.ux1(p), particles.ux2(p), particles.ux3(p) },
              massless ? ZERO : ONE) };
            metric.template transform_4d<Idx::D, Idx::U>(
              x_Cd,
              { u_0_cov, particles.ux1(p), particles.ux2(p), particles.ux3(p) },
              u_Ph);
          } else {
            raise::KernelError(HERE, "Unknown simulation engine");
          }
        }
      }
    };

  } // namespace moments_hidden

  struct Rho : public moments_hidden::MomentFunctorBase {
    static constexpr std::uint8_t N = 1;

    template <moments_hidden::ParticleClass P>
    Rho(const P& species) : MomentFunctorBase { species } {
      if (massless) {
        raise::Warning("Rho moment functor used for massless species", HERE);
      }
    }

    Inline void operator()(prtlidx_t /* p */, list_t<real_t, N>& out) const {
      out[0] = mass;
    }
  };

  struct Charge : public moments_hidden::MomentFunctorBase {
    static constexpr std::uint8_t N = 1;

    template <moments_hidden::ParticleClass P>
    Charge(const P& species) : MomentFunctorBase { species } {
      if (charge == 0.0f) {
        raise::Warning("Charge moment functor used for chargeless species", HERE);
      }
    }

    Inline void operator()(prtlidx_t /* p */, list_t<real_t, N>& out) const {
      out[0] = charge;
    }
  };

  struct Number : public moments_hidden::MomentFunctorBase {
    static constexpr std::uint8_t N = 1;
    using MomentFunctorBase::MomentFunctorBase;

    Inline void operator()(prtlidx_t /* p */, list_t<real_t, N>& out) const {
      out[0] = ONE;
    }
  };

  struct Nppc : public moments_hidden::MomentFunctorBase {
    static constexpr std::uint8_t N         = 1;
    static constexpr bool         normalize = false;
    using MomentFunctorBase::MomentFunctorBase;

    Inline void operator()(prtlidx_t /* p */, list_t<real_t, N>& out) const {
      out[0] = ONE;
    }
  };

  template <SimEngine::type S, MetricClass M, std::uint8_t NC>
  struct StressEnergy : public moments_hidden::MomentFunctorBase {
    M                                                           metric;
    Kokkos::Array<Kokkos::pair<std::uint8_t, std::uint8_t>, NC> comps;
    static constexpr std::uint8_t                               N = NC;

    template <moments_hidden::ParticleClass P>
    StressEnergy(
      const P& particles,
      const M& metric,
      const Kokkos::Array<Kokkos::pair<std::uint8_t, std::uint8_t>, NC>& comps)
      : MomentFunctorBase { particles }
      , metric { metric }
      , comps { comps } {}

    Inline void operator()(prtlidx_t p, list_t<real_t, N>& out) const {
      vec_t<Dim::_4D> u { ZERO };
      get_four_velocity<S, M>(metric, p, u);
      if constexpr (S == SimEngine::GRPIC) {
        coord_t<M::PrtlDim> x_Cd { ZERO };
        get_position<M>(p, x_Cd);
        vec_t<Dim::_3D> u_PU { ZERO };
        metric.template transform<Idx::U, Idx::PU>(x_Cd, { u[1], u[2], u[3] }, u_PU);
        u[1] = u_PU[0];
        u[2] = u_PU[1];
        u[3] = u_PU[2];
      }
      for (auto c = 0u; c < N; ++c) {
        const auto& [i, j] = comps[c];
        out[c]             = (massless ? ONE : mass) * u[i] * u[j] / u[0];
      }
    }
  };

  /*
   * massive: N^μ = m * u^μ / u^0
   * massless: N^μ = u^μ / u^0
   */
  template <SimEngine::type S, MetricClass M>
  struct MassFlux : public moments_hidden::MomentFunctorBase {
    static constexpr std::uint8_t N = 4;

    M metric;

    template <moments_hidden::ParticleClass P>
    MassFlux(const P& particles, const M& metric)
      : MomentFunctorBase { particles }
      , metric { metric } {}

    Inline void operator()(prtlidx_t p, list_t<real_t, N>& out) const {
      vec_t<Dim::_4D> u { ZERO };
      get_four_velocity<S, M>(metric, p, u);
      const auto mass_eff = massless ? ONE : mass;

      out[1] = mass_eff * u[1] / u[0];
      out[2] = mass_eff * u[2] / u[0];
      out[3] = mass_eff * u[3] / u[0];

      out[0] = mass_eff;
    }
  };

} // namespace kernel::moments

#endif // KERNELS_DEPOSITION_MOMENTS_FUNCTORS_H
