#ifndef PROBLEM_GENERATOR_H
#define PROBLEM_GENERATOR_H

/**
 * @file pgens/hybrid/plasma/pgen.hpp
 * @brief Uniform multi-species plasma for the HYBRID engine (periodic,
 *        1D/2D/3D): thermal noise, temperature-anisotropy instabilities, ion
 *        beams and drifting-plasma (Galilean invariance) tests
 * @implements
 *   - user::MakeTriad -> void
 *   - user::ObliqueUnit -> vec3_t
 *   - user::BoostToLabFrame -> void
 *   - user::InitFields<>
 *   - user::DriftBiMaxwellian<>
 *   - user::PlasmaSetup
 *   - user::MakePlasmaSetup -> PlasmaSetup
 *   - user::StatsContext<>
 *   - user::PGen<>
 *
 * Uniform field B0 = Bmag bhat, bhat = (cos th, sin th sin ph, sin th cos ph)
 * from Btheta, Bphi in degrees. Species s (one entry per [[particles.species]])
 * is a bi-Maxwellian with temperatures tpar[s], tperp[s] parallel and
 * perpendicular to bhat, drifting with the 3-velocity
 * upar[s] bhat + (ux[s], uy[s], uz[s]) (below hybrid.c), density fraction
 * densities[s] (in units of n0). In the drift frame the 4-velocities are
 * Gaussian with variances tpar/m, tperp/m (the T << m c^2 limit of a Juttner
 * distribution); they are boosted to the lab frame by BoostToLabFrame.
 * Positions are random
 * (InjectUniform) or on a lattice (InjectLattice, quiet = true; then
 * ppc0 * densities[s] must be an integer).
 *
 * setup: Bmag, Btheta, Bphi, densities, tpar, tperp, upar, ux, uy, uz [floats],
 *        quiet [bool]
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
#include "utils/error.h"
#include "utils/numeric.h"

#include "archetypes/energy_dist.h"
#include "archetypes/particle_injector.h"
#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"
#include "framework/parameters/parameters.h"

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace user {
  using namespace ntt;
  using prmvec_t = std::vector<real_t>;
  using vec3_t   = std::array<real_t, 3>;

  /**
   * Right-handed orthonormal triad (khat, e1, e2): e1 = normalize(zhat x khat),
   * or e1 = xhat if khat || zhat; e2 = khat x e1.
   */
  inline void MakeTriad(const vec3_t& k, vec3_t& khat, vec3_t& e1, vec3_t& e2) {
    const auto kn = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
    raise::ErrorIf(kn <= ZERO, "MakeTriad: zero vector", HERE);
    khat = { k[0] / kn, k[1] / kn, k[2] / kn };
    // zhat x khat = (-khat_y, khat_x, 0)
    const auto pn = std::sqrt(khat[0] * khat[0] + khat[1] * khat[1]);
    if (pn < static_cast<real_t>(1e-6)) {
      e1 = { ONE, ZERO, ZERO };
    } else {
      e1 = { -khat[1] / pn, khat[0] / pn, ZERO };
    }
    e2 = { khat[1] * e1[2] - khat[2] * e1[1],
           khat[2] * e1[0] - khat[0] * e1[2],
           khat[0] * e1[1] - khat[1] * e1[0] };
  }

  /**
   * Unit vector from a polar angle theta (from x1) and an azimuth phi (from x3
   * towards x2), both in degrees: (cos th, sin th sin ph, sin th cos ph).
   */
  inline auto ObliqueUnit(real_t theta_deg, real_t phi_deg) -> vec3_t {
    const auto th = theta_deg * static_cast<real_t>(convert::deg2rad);
    const auto ph = phi_deg * static_cast<real_t>(convert::deg2rad);
    return { std::cos(th), std::sin(th) * std::sin(ph), std::sin(th) * std::cos(ph) };
  }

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
   * Drifting bi-Maxwellian: 4-velocity
   * sig_par g0 bhat + sig_perp (g1 e1 + g2 e2) in the drift frame, with
   * (bhat, e1, e2) an orthonormal triad and g a standard-normal 3-vector,
   * boosted to the lab frame where the plasma moves at the 3-velocity v.
   */
  template <Dimension D>
  struct DriftBiMaxwellian {
    DriftBiMaxwellian(random_number_pool_t& pool,
                      real_t                sig_par,
                      real_t                sig_perp,
                      const vec3_t&         bhat,
                      const vec3_t&         e1,
                      const vec3_t&         e2,
                      const vec3_t&         v,
                      real_t                inv_c2)
      : pool { pool }
      , sig_par { sig_par }
      , sig_perp { sig_perp }
      , bx { bhat[0] }
      , by { bhat[1] }
      , bz { bhat[2] }
      , e1x { e1[0] }
      , e1y { e1[1] }
      , e1z { e1[2] }
      , e2x { e2[0] }
      , e2y { e2[1] }
      , e2z { e2[2] }
      , vx { v[0] }
      , vy { v[1] }
      , vz { v[2] }
      , inv_c2 { inv_c2 } {}

    Inline void operator()(const coord_t<D>&, vec_t<Dim::_3D>& u) const {
      vec_t<Dim::_3D> g { ZERO };
      if (sig_par > ZERO or sig_perp > ZERO) {
        arch::energy_dist::NonRelMaxwellian(g, ONE, pool);
      }
      const auto a  = sig_par * g[0];
      const auto b1 = sig_perp * g[1];
      const auto b2 = sig_perp * g[2];
      u[0]          = a * bx + b1 * e1x + b2 * e2x;
      u[1]          = a * by + b1 * e1y + b2 * e2y;
      u[2]          = a * bz + b1 * e1z + b2 * e2z;
      BoostToLabFrame(u, vx, vy, vz, inv_c2, pool);
    }

  private:
    random_number_pool_t pool;
    const real_t         sig_par, sig_perp;
    const real_t         bx, by, bz, e1x, e1y, e1z, e2x, e2y, e2z, vx, vy, vz;
    const real_t         inv_c2;
  };

  struct PlasmaSetup {
    vec3_t b0, bhat, be1, be2;
  };

  inline auto MakePlasmaSetup(const SimulationParams& p) -> PlasmaSetup {
    PlasmaSetup s;
    const auto  bmag = p.template get<real_t>("setup.Bmag", ONE);
    s.bhat = ObliqueUnit(p.template get<real_t>("setup.Btheta", ZERO),
                         p.template get<real_t>("setup.Bphi", ZERO));
    s.b0   = { bmag * s.bhat[0], bmag * s.bhat[1], bmag * s.bhat[2] };
    vec3_t dummy;
    MakeTriad(s.bhat, dummy, s.be1, s.be2);
    return s;
  }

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

  template <SimEngine::type S, class M>
  struct PGen {
    static constexpr auto D { M::Dim };
    static constexpr auto engines =
      ::traits::pgen::compatible_with<SimEngine::HYBRID> {};
    static constexpr auto metrics =
      ::traits::pgen::compatible_with<Metric::Minkowski> {};
    static constexpr auto dimensions =
      ::traits::pgen::compatible_with<Dim::_1D, Dim::_2D, Dim::_3D> {};

    const SimulationParams&  params;
    const PlasmaSetup        setup;
    const StatsContext<S, M> stats;
    InitFields<D>            init_flds;

    PGen(const SimulationParams& p, const Metadomain<S, M>& m)
      : params { p }
      , setup { MakePlasmaSetup(p) }
      , stats { p, m.mesh().n_active(), setup.b0 }
      , init_flds { setup.b0 } {}

    void InitPrtls(Domain<S, M>& domain) {
      const auto nspec    = domain.species.size();
      auto       get_list = [&](const std::string& key, real_t def) {
        auto v = params.template get<prmvec_t>("setup." + key, prmvec_t {});
        if (v.empty()) {
          v = prmvec_t(nspec, def);
        }
        raise::ErrorIf(v.size() != nspec,
                       "plasma: setup." + key + " needs one entry per species",
                       HERE);
        return v;
      };
      const auto densities = get_list("densities", ONE / static_cast<real_t>(nspec));
      const auto tpar      = get_list("tpar", ZERO);
      const auto tperp     = get_list("tperp", ZERO);
      const auto upar      = get_list("upar", ZERO);
      const auto ux        = get_list("ux", ZERO);
      const auto uy        = get_list("uy", ZERO);
      const auto uz        = get_list("uz", ZERO);
      const auto quiet     = params.template get<bool>("setup.quiet", false);
      const auto inv_c2    = params.template get<real_t>("hybrid.inv_c2");
      for (auto s { 0u }; s < nspec; ++s) {
        const auto   mass = static_cast<real_t>(domain.species[s].mass());
        // drift 3-velocity
        const vec3_t v { upar[s] * setup.bhat[0] + ux[s],
                         upar[s] * setup.bhat[1] + uy[s],
                         upar[s] * setup.bhat[2] + uz[s] };
        raise::ErrorIf((SQR(v[0]) + SQR(v[1]) + SQR(v[2])) * inv_c2 >= ONE,
                       "plasma: the drift 3-velocity of species " +
                         std::to_string(s + 1u) + " must be below hybrid.c",
                       HERE);
        const auto ed = DriftBiMaxwellian<D> { domain.random_pool(),
                                               std::sqrt(tpar[s] / mass),
                                               std::sqrt(tperp[s] / mass),
                                               setup.bhat,
                                               setup.be1,
                                               setup.be2,
                                               v,
                                               inv_c2 };
        const auto   spidx = static_cast<spidx_t>(s + 1u);
        // the injectors deposit half the requested number density
        if (quiet) {
          arch::InjectLattice<S, M, decltype(ed)>(params,
                                                  domain,
                                                  spidx,
                                                  ed,
                                                  TWO * densities[s]);
        } else {
          arch::InjectUniform<S, M, decltype(ed)>(params,
                                                  domain,
                                                  spidx,
                                                  ed,
                                                  TWO * densities[s]);
        }
      }
    }

    auto CustomStat(const std::string& name, timestep_t, simtime_t, const Domain<S, M>& dom)
      -> real_t {
      const auto v = stats.Value(name, dom);
      raise::ErrorIf(not v.has_value(), "plasma: unknown custom stat " + name, HERE);
      return v.value();
    }
  };

} // namespace user

#endif
