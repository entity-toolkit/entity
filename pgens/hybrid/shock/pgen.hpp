#ifndef PROBLEM_GENERATOR_H
#define PROBLEM_GENERATOR_H

/**
 * @file pgens/hybrid/shock/pgen.hpp
 * @brief Reflecting-wall shock for the HYBRID engine (1D/2D/3D)
 * @implements
 *   - user::ObliqueUnit -> vec3_t
 *   - user::BoostToLabFrame -> void
 *   - user::DriftMaxwellian<>
 *   - user::InitFields<>
 *   - user::StatsContext<>
 *   - user::AbsorbUpstreamB<>
 *   - user::AbsorbUpstreamBn<>
 *   - user::PGen<>
 *
 * A warm magnetized ion flow drifts in -x1 at the 3-velocity `drift_ux` (below
 * hybrid.c) into a reflecting wall at x1min (REFLECT particles, CONDUCTOR
 * fields); the reflected and incoming streams form a shock that moves back
 * into the upstream (+x1).
 * The box starts filled with the upstream plasma; the slab vacated at x1max by
 * the flow is re-injected every `injection_frequency` steps, and an optional
 * sponge of width `absorb_width` relaxes B towards the uniform B0 next to x1max
 * (rate `absorb_rate` at the wall, ramping linearly to 0 at its inner edge).
 * By default every component is relaxed pointwise, which changes div B where
 * the normal field varies across the ramp; `absorb_divfree = true` relaxes
 * the tangential components and updates the normal one so that the discrete
 * div B is unchanged.
 * B0 = Bmag (cos th, sin th sin ph, sin th cos ph) from Btheta, Bphi (degrees).
 * In the flow frame the ion 4-velocities are Gaussian with variance
 * `temperature` per component (the T << m c^2 limit of a Juttner
 * distribution); they are boosted to the lab frame by BoostToLabFrame.
 *
 * setup: drift_ux, temperature, Bmag, Btheta, Bphi, injection_frequency [int],
 *        absorb_width, absorb_rate, absorb_divfree [bool]
 *
 * custom stats (box averages; the stats writer sums the per-rank values):
 *   "ekin"             sum m (gamma - 1) c^2 = m u^2 / (gamma + 1) per unit
 *                      volume (-> 1/2 m v^2)                  [n0 m v_code^2]
 *   "px", "py", "pz"   momentum density sum m u_i
 *   "kxx","kyy","kzz"  momentum flux sum m u_i v_i = m u_i^2 / gamma per unit
 *                      volume
 *   "nbox"             mean particle density
 *   "emag"             magnetic energy density 1/2 (d0/rho0)^2 |B|^2 (face values)
 *   "eint"             electron internal energy theta0 N^gamma / (gamma - 1) (aux N)
 *   "dbsq"             < |B_c - B0|^2 > with cell-centered B
 *   "divb2"            < (div B dx)^2 > of the face-centered B
 */

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/pgen.h"
#include "utils/comparators.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "archetypes/energy_dist.h"
#include "archetypes/particle_injector.h"
#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "framework/parameters/parameters.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace user {
  using namespace ntt;
  using vec3_t = std::array<real_t, 3>;

  /**
   * Unit vector from a polar angle theta (from x1) and an azimuth phi (from x3
   * towards x2), both in degrees: (cos th, sin th sin ph, sin th cos ph).
   */
  inline auto ObliqueUnit(real_t theta_deg, real_t phi_deg) -> vec3_t {
    const auto th = theta_deg * static_cast<real_t>(convert::deg2rad);
    const auto ph = phi_deg * static_cast<real_t>(convert::deg2rad);
    return { std::cos(th), std::sin(th) * std::sin(ph), std::sin(th) * std::cos(ph) };
  }

  /**
   * Boost of a flow-frame 4-velocity u (code velocity units, gamma^2 =
   * 1 + u^2 inv_c2) into the lab frame, in which the plasma moves at the
   * 3-velocity (vx, vy, vz), |v| < c. The component of u along v is first
   * reversed with probability max(0, -v.u inv_c2 / gamma), the flipping method
   * of Zenitani (2015, Phys. Plasmas 22, 042116), so that the boosted particles
   * sample the moving plasma per unit lab-frame volume. inv_c2 = 0 gives the
   * Galilean shift u + v and draws no random number.
   */
  Inline void BoostToLabFrame(vec_t<Dim::_3D>&            u,
                              real_t                      vx,
                              real_t                      vy,
                              real_t                      vz,
                              real_t                      inv_c2,
                              const random_number_pool_t& pool) {
    if (inv_c2 == ZERO) {
      u[0] += vx;
      u[1] += vy;
      u[2] += vz;
      return;
    }
    const real_t v_sqr { NORM_SQR(vx, vy, vz) };
    if (v_sqr == ZERO) {
      return;
    }
    const real_t v_mag { math::sqrt(v_sqr) };
    const real_t nx { vx / v_mag }, ny { vy / v_mag }, nz { vz / v_mag };
    const real_t gamma_flow { ONE / math::sqrt(ONE - v_sqr * inv_c2) };
    const real_t gamma { math::sqrt(ONE + NORM_SQR(u[0], u[1], u[2]) * inv_c2) };
    const real_t u_par { DOT(u[0], u[1], u[2], nx, ny, nz) };
    auto         rand_gen = pool.get_state();
    const real_t rnd { Random<real_t>(rand_gen) };
    pool.free_state(rand_gen);
    const bool flip { -v_mag * u_par * inv_c2 > gamma * rnd };
    const real_t du_par { gamma_flow * ((flip ? -u_par : u_par) + v_mag * gamma) -
                          u_par };
    u[0] += du_par * nx;
    u[1] += du_par * ny;
    u[2] += du_par * nz;
  }

  /**
   * Plasma drifting at the 3-velocity (vx, vy, vz): 4-velocities Gaussian in
   * the flow frame with variance `temperature` per component, boosted to the
   * lab frame
   */
  template <Dimension D>
  struct DriftMaxwellian {
    DriftMaxwellian(random_number_pool_t& pool,
                    real_t                temperature,
                    const vec3_t&         v,
                    real_t                inv_c2)
      : pool { pool }
      , temperature { temperature }
      , vx { v[0] }
      , vy { v[1] }
      , vz { v[2] }
      , inv_c2 { inv_c2 } {}

    Inline void operator()(const coord_t<D>&, vec_t<Dim::_3D>& u) const {
      if (cmp::AlmostZero(temperature)) {
        u[0] = ZERO;
        u[1] = ZERO;
        u[2] = ZERO;
      } else {
        arch::energy_dist::NonRelMaxwellian(u, temperature, pool);
      }
      BoostToLabFrame(u, vx, vy, vz, inv_c2, pool);
    }

  private:
    random_number_pool_t pool;
    const real_t         temperature, vx, vy, vz, inv_c2;
  };

  // uniform background field B0 (physical components)
  template <Dimension D>
  struct InitFields {
    InitFields(const vec3_t& b0)
      : b0x { b0[0] }
      , b0y { b0[1] }
      , b0z { b0[2] } {}

    Inline auto bx1(const coord_t<D>&) const -> real_t {
      return b0x;
    }

    Inline auto bx2(const coord_t<D>&) const -> real_t {
      return b0y;
    }

    Inline auto bx3(const coord_t<D>&) const -> real_t {
      return b0z;
    }

  private:
    const real_t b0x, b0y, b0z;
  };

  /**
   * Reductions behind the custom stats. All results are box averages: the
   * per-domain sum divided by the global number of cells, so the stats writer's
   * sum over ranks gives the global average.
   */
  template <SimEngine::type S, class M>
  struct StatsContext {
    static constexpr auto D { M::Dim };

    const SimulationParams& params;
    double                  ncells_global;
    vec3_t                  b0;

    StatsContext(const SimulationParams&      params,
                 const std::vector<ncells_t>& global_ncells,
                 const vec3_t&                b0)
      : params { params }
      , ncells_global { 1.0 }
      , b0 { b0 } {
      for (const auto& c : global_ncells) {
        ncells_global *= static_cast<double>(c);
      }
    }

    // deposit weight of one (unit-weight) particle: 1 / (n0 sqrt(det h))
    auto DepositWeight(const Domain<S, M>& dom) const -> double {
      const auto inv_n0 = ONE / params.template get<real_t>("scales.n0");
      coord_t<D> xc { ZERO };
      return static_cast<double>(inv_n0 / dom.mesh.metric.sqrt_det_h(xc));
    }

    /**
     * sum over alive particles of all species of m f(u) w, u the 4-velocity (w
     * the deposit weight, times the particle weight if enabled); with unit_mass
     * the species mass is dropped (particle count)
     */
    template <class F>
    auto ParticleSum(const Domain<S, M>& dom, const F& f, bool unit_mass = false) const
      -> real_t {
      const auto use_weights = params.template get<bool>("particles.use_weights");
      double     total       = 0.0;
      for (const auto& sp : dom.species) {
        if (sp.npart() == 0) {
          continue;
        }
        const auto mass   = unit_mass ? 1.0 : static_cast<double>(sp.mass());
        const auto ux1    = sp.ux1;
        const auto ux2    = sp.ux2;
        const auto ux3    = sp.ux3;
        const auto tag    = sp.tag;
        const auto weight = sp.weight;
        double     sum    = 0.0;
        Kokkos::parallel_reduce(
          "ValidationParticleSum",
          sp.rangeActiveParticles(),
          Lambda(prtlidx_t p, double& acc) {
            if (tag(p) == ParticleTag::alive) {
              const double wp = use_weights ? static_cast<double>(weight(p)) : 1.0;
              acc += wp * f(static_cast<double>(ux1(p)),
                            static_cast<double>(ux2(p)),
                            static_cast<double>(ux3(p)));
            }
          },
          sum);
        total += mass * sum;
      }
      return static_cast<real_t>(total * DepositWeight(dom) / ncells_global);
    }

    /**
     * sum over active cells of f(x_c, Bx, By, Bz, N): cell-centered physical B
     * (face values averaged to the cell center, U-basis dx factors removed),
     * cell-center physical coordinate x_c, solver density N (aux comp 3)
     */
    template <class F>
    auto CellSum(const Domain<S, M>& dom, const F& f) const -> real_t {
      const auto EMf    = dom.fields.em;
      const auto aux    = dom.fields.aux;
      const auto metric = dom.mesh.metric;
      const auto dx     = metric.get_dx();
      const auto G      = static_cast<real_t>(N_GHOSTS);
      double     sum    = 0.0;
      if constexpr (D == Dim::_1D) {
        Kokkos::parallel_reduce(
          "ValidationCellSum",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, double& acc) {
            coord_t<D> xp { ZERO };
            metric.template convert<Crd::Cd, Crd::Ph>(
              { static_cast<real_t>(i1) - G + HALF },
              xp);
            const double bx = HALF * dx * (EMf(i1, em::bx1) + EMf(i1 + 1, em::bx1));
            const double by = EMf(i1, em::bx2);
            const double bz = EMf(i1, em::bx3);
            acc += f(xp, bx, by, bz, static_cast<double>(aux(i1, 3)));
          },
          sum);
      } else if constexpr (D == Dim::_2D) {
        Kokkos::parallel_reduce(
          "ValidationCellSum",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, double& acc) {
            coord_t<D> xp { ZERO };
            metric.template convert<Crd::Cd, Crd::Ph>(
              { static_cast<real_t>(i1) - G + HALF, static_cast<real_t>(i2) - G + HALF },
              xp);
            const double bx = HALF * dx *
                              (EMf(i1, i2, em::bx1) + EMf(i1 + 1, i2, em::bx1));
            const double by = HALF * dx *
                              (EMf(i1, i2, em::bx2) + EMf(i1, i2 + 1, em::bx2));
            const double bz = EMf(i1, i2, em::bx3);
            acc += f(xp, bx, by, bz, static_cast<double>(aux(i1, i2, 3)));
          },
          sum);
      } else {
        Kokkos::parallel_reduce(
          "ValidationCellSum",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, cellidx_t i3, double& acc) {
            coord_t<D> xp { ZERO };
            metric.template convert<Crd::Cd, Crd::Ph>(
              { static_cast<real_t>(i1) - G + HALF,
                static_cast<real_t>(i2) - G + HALF,
                static_cast<real_t>(i3) - G + HALF },
              xp);
            const double bx = HALF * dx *
                              (EMf(i1, i2, i3, em::bx1) + EMf(i1 + 1, i2, i3, em::bx1));
            const double by = HALF * dx *
                              (EMf(i1, i2, i3, em::bx2) + EMf(i1, i2 + 1, i3, em::bx2));
            const double bz = HALF * dx *
                              (EMf(i1, i2, i3, em::bx3) + EMf(i1, i2, i3 + 1, em::bx3));
            acc += f(xp, bx, by, bz, static_cast<double>(aux(i1, i2, i3, 3)));
          },
          sum);
      }
      return static_cast<real_t>(sum / ncells_global);
    }

    // 1/2 (d0/rho0)^2 <|B|^2> from the face values (each component at its own
    // Yee position)
    auto MagneticEnergy(const Domain<S, M>& dom) const -> real_t {
      const auto EMf = dom.fields.em;
      const auto dx  = dom.mesh.metric.get_dx();
      double     sum = 0.0;
      if constexpr (D == Dim::_1D) {
        Kokkos::parallel_reduce(
          "ValidationEmag",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, double& acc) {
            acc += SQR(static_cast<double>(dx * EMf(i1, em::bx1))) +
                   SQR(static_cast<double>(EMf(i1, em::bx2))) +
                   SQR(static_cast<double>(EMf(i1, em::bx3)));
          },
          sum);
      } else if constexpr (D == Dim::_2D) {
        Kokkos::parallel_reduce(
          "ValidationEmag",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, double& acc) {
            acc += SQR(static_cast<double>(dx * EMf(i1, i2, em::bx1))) +
                   SQR(static_cast<double>(dx * EMf(i1, i2, em::bx2))) +
                   SQR(static_cast<double>(EMf(i1, i2, em::bx3)));
          },
          sum);
      } else {
        Kokkos::parallel_reduce(
          "ValidationEmag",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, cellidx_t i3, double& acc) {
            acc += SQR(static_cast<double>(dx * EMf(i1, i2, i3, em::bx1))) +
                   SQR(static_cast<double>(dx * EMf(i1, i2, i3, em::bx2))) +
                   SQR(static_cast<double>(dx * EMf(i1, i2, i3, em::bx3)));
          },
          sum);
      }
      const auto va = static_cast<double>(
        params.template get<real_t>("scales.skindepth0") /
        params.template get<real_t>("scales.larmor0"));
      return static_cast<real_t>(0.5 * va * va * sum / ncells_global);
    }

    /**
     * <(div B dx)^2> with the discrete divergence of the face-centered B at
     * cell centers (U-basis: the in-plane stored components are B/dx, so
     * div B = sum of their index differences)
     */
    auto DivBSquare(const Domain<S, M>& dom) const -> real_t {
      const auto EMf = dom.fields.em;
      const auto dx  = static_cast<double>(dom.mesh.metric.get_dx());
      double     sum = 0.0;
      if constexpr (D == Dim::_1D) {
        Kokkos::parallel_reduce(
          "ValidationDivB",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, double& acc) {
            acc += SQR(dx * static_cast<double>(EMf(i1 + 1, em::bx1) - EMf(i1, em::bx1)));
          },
          sum);
      } else if constexpr (D == Dim::_2D) {
        Kokkos::parallel_reduce(
          "ValidationDivB",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, double& acc) {
            const double div = static_cast<double>(EMf(i1 + 1, i2, em::bx1)) -
                               static_cast<double>(EMf(i1, i2, em::bx1)) +
                               static_cast<double>(EMf(i1, i2 + 1, em::bx2)) -
                               static_cast<double>(EMf(i1, i2, em::bx2));
            acc += SQR(dx * div);
          },
          sum);
      } else {
        Kokkos::parallel_reduce(
          "ValidationDivB",
          dom.mesh.rangeActiveCells(),
          Lambda(cellidx_t i1, cellidx_t i2, cellidx_t i3, double& acc) {
            const double div = static_cast<double>(EMf(i1 + 1, i2, i3, em::bx1)) -
                               static_cast<double>(EMf(i1, i2, i3, em::bx1)) +
                               static_cast<double>(EMf(i1, i2 + 1, i3, em::bx2)) -
                               static_cast<double>(EMf(i1, i2, i3, em::bx2)) +
                               static_cast<double>(EMf(i1, i2, i3 + 1, em::bx3)) -
                               static_cast<double>(EMf(i1, i2, i3, em::bx3));
            acc += SQR(dx * div);
          },
          sum);
      }
      return static_cast<real_t>(sum / ncells_global);
    }

    /**
     * Value of a stat from the list in the file header, or nullopt if the
     * name is not one of them.
     */
    auto Value(const std::string& name, const Domain<S, M>& dom) const
      -> std::optional<real_t> {
      const double b0x = b0[0], b0y = b0[1], b0z = b0[2];
      // the ions carry u = gamma v, gamma^2 = 1 + u^2 inv_c2
      const double inv_c2 = static_cast<double>(
        params.template get<real_t>("hybrid.inv_c2"));
      if (name == "ekin") {
        return ParticleSum(dom, Lambda(double ux, double uy, double uz)->double {
          const double u_sqr = ux * ux + uy * uy + uz * uz;
          return u_sqr / (math::sqrt(1.0 + u_sqr * inv_c2) + 1.0);
        });
      } else if (name == "px") {
        return ParticleSum(dom, Lambda(double ux, double, double)->double {
          return ux;
        });
      } else if (name == "py") {
        return ParticleSum(dom, Lambda(double, double uy, double)->double {
          return uy;
        });
      } else if (name == "pz") {
        return ParticleSum(dom, Lambda(double, double, double uz)->double {
          return uz;
        });
      } else if (name == "kxx") {
        return ParticleSum(dom, Lambda(double ux, double uy, double uz)->double {
          const double u_sqr = ux * ux + uy * uy + uz * uz;
          return ux * ux / math::sqrt(1.0 + u_sqr * inv_c2);
        });
      } else if (name == "kyy") {
        return ParticleSum(dom, Lambda(double ux, double uy, double uz)->double {
          const double u_sqr = ux * ux + uy * uy + uz * uz;
          return uy * uy / math::sqrt(1.0 + u_sqr * inv_c2);
        });
      } else if (name == "kzz") {
        return ParticleSum(dom, Lambda(double ux, double uy, double uz)->double {
          const double u_sqr = ux * ux + uy * uy + uz * uz;
          return uz * uz / math::sqrt(1.0 + u_sqr * inv_c2);
        });
      } else if (name == "nbox") {
        return ParticleSum(
          dom,
          Lambda(double, double, double)->double { return 1.0; },
          true);
      } else if (name == "emag") {
        return MagneticEnergy(dom);
      } else if (name == "divb2") {
        return DivBSquare(dom);
      } else if (name == "eint") {
        const auto gamma = static_cast<double>(
          params.template get<real_t>("hybrid.gamma_ad"));
        const auto theta = static_cast<double>(
          params.template get<real_t>("hybrid.theta0"));
        if (std::abs(gamma - 1.0) < 1e-6) {
          return ZERO;
        }
        return CellSum(dom,
                       Lambda(const coord_t<D>&, double, double, double, double n)
                         ->double {
                           return theta * math::pow(math::max(n, 0.0), gamma) /
                                  (gamma - 1.0);
                         });
      } else if (name == "dbsq") {
        return CellSum(dom,
                       Lambda(const coord_t<D>&, double bx, double by, double bz, double)
                         ->double {
                           return SQR(bx - b0x) + SQR(by - b0y) + SQR(bz - b0z);
                         });
      }
      return std::nullopt;
    }
  };

  /**
   * Relaxes B towards the uniform background in the strip x1 > xbuf:
   * B += lambda (B0 - B), lambda ramping from 0 at xbuf to `rate` at xmax.
   * B0 is given in the stored (contravariant) basis. With relax_b1 = false the
   * face component B1 is left unchanged (see AbsorbUpstreamBn).
   */
  template <class M>
  struct AbsorbUpstreamB {
    static constexpr Dimension D { M::Dim };

    ndfield_t<D, 6> EM;
    const M         metric;
    const real_t    xbuf, xmax, rate;
    const real_t    b0u1, b0u2, b0u3;
    const bool      relax_b1;

    AbsorbUpstreamB(const ndfield_t<D, 6>& EM,
                    const M&               metric,
                    real_t                 xbuf,
                    real_t                 xmax,
                    real_t                 rate,
                    real_t                 b0u1,
                    real_t                 b0u2,
                    real_t                 b0u3,
                    bool                   relax_b1 = true)
      : EM { EM }
      , metric { metric }
      , xbuf { xbuf }
      , xmax { xmax }
      , rate { rate }
      , b0u1 { b0u1 }
      , b0u2 { b0u2 }
      , b0u3 { b0u3 }
      , relax_b1 { relax_b1 } {}

    Inline auto lambda(cellidx_t i1) const -> real_t {
      const real_t x1 = metric.template convert<1, Crd::Cd, Crd::Ph>(
        static_cast<real_t>(i1) - static_cast<real_t>(N_GHOSTS) + HALF);
      if (x1 <= xbuf) {
        return ZERO;
      }
      return rate * math::min(ONE, (x1 - xbuf) / (xmax - xbuf));
    }

    Inline void operator()(cellidx_t i1) const {
      const real_t lam = lambda(i1);
      if (lam > ZERO) {
        if (relax_b1) {
          EM(i1, em::bx1) += lam * (b0u1 - EM(i1, em::bx1));
        }
        EM(i1, em::bx2) += lam * (b0u2 - EM(i1, em::bx2));
        EM(i1, em::bx3) += lam * (b0u3 - EM(i1, em::bx3));
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      const real_t lam = lambda(i1);
      if (lam > ZERO) {
        if (relax_b1) {
          EM(i1, i2, em::bx1) += lam * (b0u1 - EM(i1, i2, em::bx1));
        }
        EM(i1, i2, em::bx2) += lam * (b0u2 - EM(i1, i2, em::bx2));
        EM(i1, i2, em::bx3) += lam * (b0u3 - EM(i1, i2, em::bx3));
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      const real_t lam = lambda(i1);
      if (lam > ZERO) {
        if (relax_b1) {
          EM(i1, i2, i3, em::bx1) += lam * (b0u1 - EM(i1, i2, i3, em::bx1));
        }
        EM(i1, i2, i3, em::bx2) += lam * (b0u2 - EM(i1, i2, i3, em::bx2));
        EM(i1, i2, i3, em::bx3) += lam * (b0u3 - EM(i1, i2, i3, em::bx3));
      }
    }
  };

  /**
   * Div-B-preserving update of the face component B1 in the sponge strip, to be
   * run before AbsorbUpstreamB with relax_b1 = false: B1 on the right face of
   * each cell changes by the running sum along x1 of lambda times the
   * transverse differences of the stored B2 (and B3 in 3D), so that relaxing
   * those by lambda leaves the discrete div B of every cell unchanged (the
   * combined update is minus the curl of an edge field). One thread per
   * transverse column; the sweep runs from i1_beg (no cell left of it may have
   * lambda > 0) through the last active cell, so the +x1 wall face is included.
   * Requires dx1 = dx2 = dx3 (stored in-plane components are B / dx).
   */
  template <class M>
  struct AbsorbUpstreamBn {
    static constexpr Dimension D { M::Dim };

    const AbsorbUpstreamB<M> sponge;
    const cellidx_t          i1_beg, i1_end;

    AbsorbUpstreamBn(const AbsorbUpstreamB<M>& sponge,
                     cellidx_t                 i1_beg,
                     cellidx_t                 i1_end)
      : sponge { sponge }
      , i1_beg { i1_beg }
      , i1_end { i1_end } {}

    Inline void operator()(cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        const auto& EM = sponge.EM;
        real_t      acc { ZERO };
        for (auto i1 { i1_beg }; i1 < i1_end; ++i1) {
          acc += sponge.lambda(i1) *
                 (EM(i1, i2 + 1, em::bx2) - EM(i1, i2, em::bx2));
          EM(i1 + 1, i2, em::bx1) += acc;
        }
      }
    }

    Inline void operator()(cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        const auto& EM = sponge.EM;
        real_t      acc { ZERO };
        for (auto i1 { i1_beg }; i1 < i1_end; ++i1) {
          acc += sponge.lambda(i1) *
                 ((EM(i1, i2 + 1, i3, em::bx2) - EM(i1, i2, i3, em::bx2)) +
                  (EM(i1, i2, i3 + 1, em::bx3) - EM(i1, i2, i3, em::bx3)));
          EM(i1 + 1, i2, i3, em::bx1) += acc;
        }
      }
    }
  };

  template <SimEngine::type S, class M>
  struct PGen {
    static constexpr auto D { M::Dim };
    static constexpr auto engines =
      ::traits::pgen::compatible_with<SimEngine::HYBRID> {};
    static constexpr auto metrics =
      ::traits::pgen::compatible_with<Metric::Minkowski> {};
    static constexpr auto dimensions =
      ::traits::pgen::compatible_with<Dim::_1D, Dim::_2D, Dim::_3D> {};

    using upstream_t = DriftMaxwellian<D>;

    const SimulationParams&  params;
    const real_t             global_xmin, global_xmax;
    const real_t             drift_ux, temperature;
    // 1/c^2 in code velocity units (0 for c = inf)
    const real_t             inv_c2;
    const vec3_t             b0;
    const StatsContext<S, M> stats;
    InitFields<D>            init_flds;
    const int                injection_frequency;
    const real_t             dt;
    const real_t             absorb_width, absorb_rate;
    const bool               absorb_divfree;

    static auto MakeB0(const SimulationParams& p) -> vec3_t {
      const auto bmag = p.template get<real_t>("setup.Bmag", ONE);
      const auto bhat = ObliqueUnit(p.template get<real_t>("setup.Btheta", ZERO),
                                    p.template get<real_t>("setup.Bphi", ZERO));
      return { bmag * bhat[0], bmag * bhat[1], bmag * bhat[2] };
    }

    PGen(const SimulationParams& p, const Metadomain<S, M>& m)
      : params { p }
      , global_xmin { m.mesh().extent(in::x1).first }
      , global_xmax { m.mesh().extent(in::x1).second }
      , drift_ux { p.template get<real_t>("setup.drift_ux") }
      , temperature { p.template get<real_t>("setup.temperature", ZERO) }
      , inv_c2 { p.template get<real_t>("hybrid.inv_c2") }
      , b0 { MakeB0(p) }
      , stats { p, m.mesh().n_active(), b0 }
      , init_flds { b0 }
      , injection_frequency { p.template get<int>("setup.injection_frequency", 1) }
      , dt { p.template get<real_t>("algorithms.timestep.dt") }
      , absorb_width { p.template get<real_t>("setup.absorb_width", ZERO) }
      , absorb_rate { p.template get<real_t>("setup.absorb_rate",
                                             static_cast<real_t>(0.5)) }
      , absorb_divfree { p.template get<bool>("setup.absorb_divfree", false) } {
      raise::ErrorIf(SQR(drift_ux) * inv_c2 >= ONE,
                     "shock: setup.drift_ux is a 3-velocity and must be below "
                     "hybrid.c",
                     HERE);
    }

    void InitPrtls(Domain<S, M>& domain) {
      const upstream_t upstream {
        domain.random_pool(),
        temperature,
        { -drift_ux, ZERO, ZERO },
        inv_c2
      };
      // unit ion density; the injector deposits half the requested number density
      arch::InjectUniform<S, M, upstream_t>(params, domain, 1u, upstream, TWO);
    }

    void CustomPostStep(timestep_t step, simtime_t, Domain<S, M>& domain) {
      if (absorb_width > ZERO and step > 0) {
        const real_t dx   = domain.mesh.metric.get_dx();
        const auto   ndim = static_cast<unsigned>(static_cast<dim_t>(D));
        // stored basis: components along resolved directions are B / dx
        const real_t b0u1 = b0[0] / dx;
        const real_t b0u2 = (ndim >= 2u) ? b0[1] / dx : b0[1];
        const real_t b0u3 = (ndim >= 3u) ? b0[2] / dx : b0[2];
        const AbsorbUpstreamB<M> sponge { domain.fields.em,
                                          domain.mesh.metric,
                                          global_xmax - absorb_width,
                                          global_xmax,
                                          absorb_rate,
                                          b0u1,
                                          b0u2,
                                          b0u3,
                                          not absorb_divfree };
        if (absorb_divfree) {
          AbsorbDivFree(domain, sponge);
        } else {
          Kokkos::parallel_for("AbsorbUpstreamB",
                               domain.mesh.rangeActiveCells(),
                               sponge);
        }
      }
      if (injection_frequency <= 0 or step == 0 or
          (static_cast<int>(step) % injection_frequency) != 0) {
        return;
      }
      // slab vacated by the flow since the last injection
      const real_t slab = drift_ux * static_cast<real_t>(injection_frequency) * dt;
      boundaries_t<real_t> box;
      box.emplace_back(math::max(global_xmin, global_xmax - slab), global_xmax);
      for (auto d { 1u }; d < static_cast<unsigned>(D); ++d) {
        box.push_back(Range::All);
      }
      const upstream_t upstream {
        domain.random_pool(),
        temperature,
        { -drift_ux, ZERO, ZERO },
        inv_c2
      };
      arch::InjectUniform<S, M, upstream_t>(params, domain, 1u, upstream, TWO, false, box);
    }

    /**
     * Div-B-preserving sponge: B1 from the running sum (AbsorbUpstreamBn), then
     * B2, B3 relaxed on the strip, transverse ghosts included so that they stay
     * the copies of the relaxed active cells. The strip must start inside the
     * domain that holds it.
     */
    void AbsorbDivFree(Domain<S, M>& domain, const AbsorbUpstreamB<M>& sponge) const {
      const auto n1      = domain.mesh.n_active(in::x1);
      const auto xbuf_cd = domain.mesh.metric.template convert<1, Crd::Ph, Crd::Cd>(
        sponge.xbuf);
      if (xbuf_cd >= static_cast<real_t>(n1)) {
        return;
      }
      raise::ErrorIf(xbuf_cd < ZERO,
                     "shock: absorb_divfree needs the sponge to start inside "
                     "the domain that holds it",
                     HERE);
      const auto i1_beg = static_cast<cellidx_t>(N_GHOSTS) +
                          static_cast<cellidx_t>(
                            math::max(ZERO, math::floor(xbuf_cd) - ONE));
      const auto i1_end = static_cast<cellidx_t>(N_GHOSTS + n1);
      if constexpr (D == Dim::_1D) {
        Kokkos::parallel_for("AbsorbUpstreamB",
                             CreateRangePolicy<Dim::_1D>({ i1_beg }, { i1_end }),
                             sponge);
      } else if constexpr (D == Dim::_2D) {
        const auto n2 = domain.mesh.n_all(in::x2);
        Kokkos::parallel_for("AbsorbUpstreamBn",
                             CreateRangePolicy<Dim::_1D>({ 0 }, { n2 - 1 }),
                             AbsorbUpstreamBn<M> { sponge, i1_beg, i1_end });
        Kokkos::parallel_for("AbsorbUpstreamB",
                             CreateRangePolicy<Dim::_2D>({ i1_beg, 0 }, { i1_end, n2 }),
                             sponge);
      } else if constexpr (D == Dim::_3D) {
        const auto n2 = domain.mesh.n_all(in::x2);
        const auto n3 = domain.mesh.n_all(in::x3);
        Kokkos::parallel_for("AbsorbUpstreamBn",
                             CreateRangePolicy<Dim::_2D>({ 0, 0 }, { n2 - 1, n3 - 1 }),
                             AbsorbUpstreamBn<M> { sponge, i1_beg, i1_end });
        Kokkos::parallel_for(
          "AbsorbUpstreamB",
          CreateRangePolicy<Dim::_3D>({ i1_beg, 0, 0 }, { i1_end, n2, n3 }),
          sponge);
      }
    }

    auto CustomStat(const std::string& name, timestep_t, simtime_t, const Domain<S, M>& dom)
      -> real_t {
      const auto v = stats.Value(name, dom);
      raise::ErrorIf(not v.has_value(), "shock: unknown custom stat " + name, HERE);
      return v.value();
    }
  };

} // namespace user

#endif
