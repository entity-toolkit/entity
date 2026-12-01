#ifndef PROBLEM_GENERATOR_H
#define PROBLEM_GENERATOR_H

/**
 * @file pgens/hybrid/wave/pgen.hpp
 * @brief Parallel circularly polarized eigenmode of the cold-ion hybrid
 *        dispersion relation for the HYBRID engine (periodic, 1D/2D/3D)
 * @implements
 *   - user::MakeTriad -> void
 *   - user::ModeWavevector -> vec3_t
 *   - user::Phase<> -> real_t
 *   - user::BoostToLabFrame -> void
 *   - user::InitFields<>
 *   - user::WaveEigenmode<>
 *   - user::WaveSetup
 *   - user::MakeWaveSetup -> WaveSetup
 *   - user::StatsContext<>
 *   - user::PGen<>
 *
 * The wavevector k = 2 pi (n1/L1, n2/L2, n3/L3) may point along any grid
 * direction; B0 = Bmag khat. With (khat, e1, e2) the triad of MakeTriad and
 * phi = k.x:
 *   B = B0 + amp (e1 sin phi + fac e2 cos phi)
 *   v = v_par khat - v_perp (e1 sin phi + fac e2 cos phi)
 * fac = +1 (dir = 1, R / whistler) or -1 (dir = 2, L / ion cyclotron), and
 *   omega / Omega_i = (k d_i)^2 / 2 (sqrt(1 + 4/(k d_i)^2) +- 1)
 *   v_perp          = amp v_A (k d_i) / (omega / Omega_i)
 * (v_A = Bmag d0/rho0, amp in units of the stored B). For an ion species of
 * charge q and mass m (the first [[particles.species]]) the ion density is 1/q
 * (electron density 1), and Omega_i, d_i, v_A become (q/m) Bmag/rho0,
 * d0 sqrt(m/q), Bmag (d0/rho0) sqrt(q/m). Ions are on a quiet lattice,
 * optionally with a thermal spread `temperature`. E is computed by the
 * engine's Ohm's law at step 0. The eigenmode is the non-relativistic one: v
 * is the local 3-velocity of the ion flow (|v_par| + v_perp < hybrid.c), and
 * the thermal 4-velocities, Gaussian in that flow frame with variance T/m per
 * component, are boosted to the lab frame by BoostToLabFrame.
 *
 * setup: kn [floats], Bmag, amp, dir [int], temperature, v_par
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
 *   "bp_re", "bp_im"   < b e^{-i k.x} >,  b = B_c.e1 + i B_c.e2 (cell-centered B)
 *   "bm_re", "bm_im"   < b e^{+i k.x} >
 */

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/pgen.h"
#include "utils/error.h"
#include "utils/formatting.h"
#include "utils/numeric.h"

#include "archetypes/energy_dist.h"
#include "archetypes/particle_injector.h"
#include "framework/containers/species.h"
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
   * Wavevector from mode numbers: k_d = 2 pi n_d / L_d (unresolved directions
   * get k_d = 0).
   */
  inline auto ModeWavevector(const prmvec_t& kn, const std::vector<real_t>& lengths)
    -> vec3_t {
    vec3_t k { ZERO, ZERO, ZERO };
    for (auto d { 0u }; d < kn.size() and d < lengths.size(); ++d) {
      k[d] = static_cast<real_t>(constant::TWO_PI) * kn[d] / lengths[d];
    }
    return k;
  }

  // phase k.x over the resolved directions
  template <Dimension D>
  Inline auto Phase(real_t k0, real_t k1, real_t k2, const coord_t<D>& x) -> real_t {
    real_t ph = k0 * x[0];
    if constexpr (D == Dim::_2D or D == Dim::_3D) {
      ph += k1 * x[1];
    }
    if constexpr (D == Dim::_3D) {
      ph += k2 * x[2];
    }
    return ph;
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
   * B(x) = B0 + amp (e1 sin(k.x) + fac e2 cos(k.x)), physical components; the
   * field setter evaluates each component at its own Yee position.
   */
  template <Dimension D>
  struct InitFields {
    InitFields(const vec3_t& b0,
               real_t        amp,
               real_t        fac,
               const vec3_t& k,
               const vec3_t& e1,
               const vec3_t& e2)
      : b0x { b0[0] }
      , b0y { b0[1] }
      , b0z { b0[2] }
      , amp { amp }
      , fac { fac }
      , k0 { k[0] }
      , k1 { k[1] }
      , k2 { k[2] }
      , e1x { e1[0] }
      , e1y { e1[1] }
      , e1z { e1[2] }
      , e2x { e2[0] }
      , e2y { e2[1] }
      , e2z { e2[2] } {}

    Inline auto bx1(const coord_t<D>& x) const -> real_t {
      const auto ph = Phase<D>(k0, k1, k2, x);
      return b0x + amp * (e1x * math::sin(ph) + fac * e2x * math::cos(ph));
    }

    Inline auto bx2(const coord_t<D>& x) const -> real_t {
      const auto ph = Phase<D>(k0, k1, k2, x);
      return b0y + amp * (e1y * math::sin(ph) + fac * e2y * math::cos(ph));
    }

    Inline auto bx3(const coord_t<D>& x) const -> real_t {
      const auto ph = Phase<D>(k0, k1, k2, x);
      return b0z + amp * (e1z * math::sin(ph) + fac * e2z * math::cos(ph));
    }

  private:
    const real_t b0x, b0y, b0z, amp, fac, k0, k1, k2;
    const real_t e1x, e1y, e1z, e2x, e2y, e2z;
  };

  /**
   * flow 3-velocity v = v_par khat - v_perp (e1 sin(k.x) + fac e2 cos(k.x));
   * 4-velocity sig g in the flow frame (g a standard-normal 3-vector), boosted
   * to the lab frame
   */
  template <Dimension D>
  struct WaveEigenmode {
    WaveEigenmode(random_number_pool_t& pool,
                  real_t                sig,
                  real_t                vpar,
                  real_t                vperp,
                  real_t                fac,
                  const vec3_t&         k,
                  const vec3_t&         khat,
                  const vec3_t&         e1,
                  const vec3_t&         e2,
                  real_t                inv_c2)
      : pool { pool }
      , sig { sig }
      , vpar { vpar }
      , vperp { vperp }
      , fac { fac }
      , k0 { k[0] }
      , k1 { k[1] }
      , k2 { k[2] }
      , khx { khat[0] }
      , khy { khat[1] }
      , khz { khat[2] }
      , e1x { e1[0] }
      , e1y { e1[1] }
      , e1z { e1[2] }
      , e2x { e2[0] }
      , e2y { e2[1] }
      , e2z { e2[2] }
      , inv_c2 { inv_c2 } {}

    Inline void operator()(const coord_t<D>& x, vec_t<Dim::_3D>& u) const {
      if (sig > ZERO) {
        arch::energy_dist::NonRelMaxwellian(u, SQR(sig), pool);
      } else {
        u[0] = ZERO;
        u[1] = ZERO;
        u[2] = ZERO;
      }
      const auto ph = Phase<D>(k0, k1, k2, x);
      const auto s  = math::sin(ph);
      const auto c  = fac * math::cos(ph);
      BoostToLabFrame(u,
                      vpar * khx - vperp * (e1x * s + e2x * c),
                      vpar * khy - vperp * (e1y * s + e2y * c),
                      vpar * khz - vperp * (e1z * s + e2z * c),
                      inv_c2,
                      pool);
    }

  private:
    random_number_pool_t pool;
    const real_t         sig, vpar, vperp, fac, k0, k1, k2;
    const real_t         khx, khy, khz, e1x, e1y, e1z, e2x, e2y, e2z;
    const real_t         inv_c2;
  };

  struct WaveSetup {
    vec3_t k, khat, e1, e2, b0;
    real_t Bmag, amp, fac, omega, vperp, vpar, temperature, q;
  };

  inline auto MakeWaveSetup(const SimulationParams&    p,
                            const std::vector<real_t>& lengths) -> WaveSetup {
    WaveSetup  s;
    const auto d0      = p.template get<real_t>("scales.skindepth0");
    const auto rho0    = p.template get<real_t>("scales.larmor0");
    const auto species = p.template get<std::vector<ParticleSpecies>>("particles.species");
    const auto m       = static_cast<real_t>(species[0].mass());
    s.q                = static_cast<real_t>(species[0].charge());
    s.k = ModeWavevector(p.template get<prmvec_t>("setup.kn"), lengths);
    MakeTriad(s.k, s.khat, s.e1, s.e2);
    const auto dir = p.template get<int>("setup.dir", 1);
    raise::ErrorIf(dir != 1 and dir != 2, "setup.dir must be 1 (R) or 2 (L)", HERE);
    s.Bmag        = p.template get<real_t>("setup.Bmag", ONE);
    s.amp         = p.template get<real_t>("setup.amp", static_cast<real_t>(0.01));
    s.vpar        = p.template get<real_t>("setup.v_par", ZERO);
    s.temperature = p.template get<real_t>("setup.temperature", ZERO);
    s.fac         = (dir == 1) ? ONE : -ONE;
    s.b0          = { s.Bmag * s.khat[0], s.Bmag * s.khat[1], s.Bmag * s.khat[2] };
    // ion inertial length, gyrofrequency and Alfven speed of the ion species
    const auto di = d0 * std::sqrt(m / s.q);
    const auto Om = (s.q / m) * s.Bmag / rho0;
    const auto vA = s.Bmag * (d0 / rho0) * std::sqrt(s.q / m);
    const auto kd = di * std::sqrt(SQR(s.k[0]) + SQR(s.k[1]) + SQR(s.k[2]));
    const auto w  = HALF * SQR(kd) * (std::sqrt(ONE + SQR(TWO / kd)) + s.fac);
    s.omega       = w * Om;
    s.vperp       = (s.amp / s.Bmag) * vA * kd / w;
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
    vec3_t                  k, e1, e2, b0;

    StatsContext(const SimulationParams&      params,
                 const std::vector<ncells_t>& global_ncells,
                 const vec3_t&                k,
                 const vec3_t&                e1,
                 const vec3_t&                e2,
                 const vec3_t&                b0)
      : params { params }
      , ncells_global { 1.0 }
      , k { k }
      , e1 { e1 }
      , e2 { e2 }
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
      const double k0 = k[0], k1 = k[1], k2 = k[2];
      const double e1x = e1[0], e1y = e1[1], e1z = e1[2];
      const double e2x = e2[0], e2y = e2[1], e2z = e2[2];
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
      } else if (name == "bp_re" or name == "bp_im" or name == "bm_re" or
                 name == "bm_im") {
        // b = B.e1 + i B.e2;  c+ = <b e^{-i k.x}>,  c- = <b e^{+i k.x}>
        const double sgn = (name[1] == 'p') ? -1.0 : 1.0;
        const bool   re  = (name[3] == 'r');
        return CellSum(
          dom,
          Lambda(const coord_t<D>& x, double bx, double by, double bz, double)
            ->double {
              double ph = k0 * x[0];
              if constexpr (D == Dim::_2D or D == Dim::_3D) {
                ph += k1 * x[1];
              }
              if constexpr (D == Dim::_3D) {
                ph += k2 * x[2];
              }
              const double br = bx * e1x + by * e1y + bz * e1z;
              const double bi = bx * e2x + by * e2y + bz * e2z;
              const double c  = math::cos(ph);
              const double s  = sgn * math::sin(ph);
              // (br + i bi)(c + i s)
              return re ? (br * c - bi * s) : (br * s + bi * c);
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
    const WaveSetup          setup;
    const StatsContext<S, M> stats;
    InitFields<D>            init_flds;

    static auto BoxLengths(const Metadomain<S, M>& m) -> std::vector<real_t> {
      std::vector<real_t> L;
      for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
        const auto ext = m.mesh().extent(static_cast<in>(d));
        L.push_back(ext.second - ext.first);
      }
      return L;
    }

    PGen(const SimulationParams& p, const Metadomain<S, M>& m)
      : params { p }
      , setup { MakeWaveSetup(p, BoxLengths(m)) }
      , stats { p, m.mesh().n_active(), setup.k, setup.e1, setup.e2, setup.b0 }
      , init_flds { setup.b0, setup.amp, setup.fac, setup.k, setup.e1, setup.e2 } {
      raise::ErrorIf(SQR(std::abs(setup.vpar) + setup.vperp) *
                         p.template get<real_t>("hybrid.inv_c2") >=
                       ONE,
                     "wave: |v_par| + v_perp must stay below hybrid.c",
                     HERE);
      raise::Warning(fmt::format("wave: omega = %.6e (code units), v_perp = %.6e",
                                 static_cast<double>(setup.omega),
                                 static_cast<double>(setup.vperp)),
                     HERE);
    }

    void InitPrtls(Domain<S, M>& domain) {
      const auto sig = std::sqrt(setup.temperature /
                                 static_cast<real_t>(domain.species[0].mass()));
      const auto ed  = WaveEigenmode<D> { domain.random_pool(),
                                          sig,
                                          setup.vpar,
                                          setup.vperp,
                                          setup.fac,
                                          setup.k,
                                          setup.khat,
                                          setup.e1,
                                          setup.e2,
                                          params.template get<real_t>(
                                            "hybrid.inv_c2") };
      // ion density 1/q (unit electron density); the injector deposits half
      // the requested number density
      arch::InjectLattice<S, M, decltype(ed)>(params, domain, 1u, ed, TWO / setup.q);
    }

    auto CustomStat(const std::string& name, timestep_t, simtime_t, const Domain<S, M>& dom)
      -> real_t {
      const auto v = stats.Value(name, dom);
      raise::ErrorIf(not v.has_value(), "wave: unknown custom stat " + name, HERE);
      return v.value();
    }
  };

} // namespace user

#endif
