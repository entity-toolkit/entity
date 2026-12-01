#ifndef PROBLEM_GENERATOR_H
#define PROBLEM_GENERATOR_H

/**
 * @file pgens/hybrid/landau/pgen.hpp
 * @brief Ion-acoustic standing wave (Landau damping) for the HYBRID engine,
 *        analogue of Pegasus src/prob/landau.c (periodic, 1D/2D/3D)
 * @implements
 *   - user::ObliqueUnit -> vec3_t
 *   - user::ModeWavevector -> vec3_t
 *   - user::Phase<> -> real_t
 *   - user::InitFields<>
 *   - user::LandauSetup
 *   - user::MakeLandauSetup -> LandauSetup
 *   - user::StatsContext<>
 *   - user::PGen<>
 *
 * A quiet-start Maxwellian (lattice positions, random thermal 4-velocities,
 * Gaussian with variance `temperature`/m per component, the T << m c^2 limit
 * of a Juttner distribution) whose positions are displaced by
 *   x -> x - (amp/|k|) khat sin(k.x),
 * i.e. a density perturbation N = 1 + amp cos(k.x) at zero bulk velocity, with
 * k = 2 pi (n1/L1, n2/L2, n3/L3). The electron temperature is hybrid.theta0
 * (gamma_ad = 1 for isothermal electrons). An optional uniform background field
 * Bmag (Btheta, Bphi) may be set; Bmag = 0 reproduces the Pegasus test.
 *
 * The displacement wraps periodically on the local domain, so the run must use
 * a single domain.
 *
 * setup: kn [floats], amp, temperature, Bmag, Btheta, Bphi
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
 *   "nk_re", "nk_im"   < N e^{-i k.x} > (solver density, aux comp 3)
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
   * Unit vector from a polar angle theta (from x1) and an azimuth phi (from x3
   * towards x2), both in degrees: (cos th, sin th sin ph, sin th cos ph).
   */
  inline auto ObliqueUnit(real_t theta_deg, real_t phi_deg) -> vec3_t {
    const auto th = theta_deg * static_cast<real_t>(convert::deg2rad);
    const auto ph = phi_deg * static_cast<real_t>(convert::deg2rad);
    return { std::cos(th), std::sin(th) * std::sin(ph), std::sin(th) * std::cos(ph) };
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

  struct LandauSetup {
    vec3_t k, khat, b0;
    real_t amp, temperature;
  };

  inline auto MakeLandauSetup(const SimulationParams&    p,
                              const std::vector<real_t>& lengths) -> LandauSetup {
    LandauSetup s;
    s.k = ModeWavevector(p.template get<prmvec_t>("setup.kn"), lengths);
    const auto kn = std::sqrt(s.k[0] * s.k[0] + s.k[1] * s.k[1] + s.k[2] * s.k[2]);
    raise::ErrorIf(kn <= ZERO, "landau: setup.kn gives a zero wavevector", HERE);
    s.khat        = { s.k[0] / kn, s.k[1] / kn, s.k[2] / kn };
    s.amp         = p.template get<real_t>("setup.amp", static_cast<real_t>(0.01));
    s.temperature = p.template get<real_t>("setup.temperature");
    const auto bmag = p.template get<real_t>("setup.Bmag", ZERO);
    const auto bhat = ObliqueUnit(p.template get<real_t>("setup.Btheta", ZERO),
                                  p.template get<real_t>("setup.Bphi", ZERO));
    s.b0 = { bmag * bhat[0], bmag * bhat[1], bmag * bhat[2] };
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
    vec3_t                  k, b0;

    StatsContext(const SimulationParams&      params,
                 const std::vector<ncells_t>& global_ncells,
                 const vec3_t&                k,
                 const vec3_t&                b0)
      : params { params }
      , ncells_global { 1.0 }
      , k { k }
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
      } else if (name == "nk_re" or name == "nk_im") {
        const bool re = (name[3] == 'r');
        return CellSum(dom,
                       Lambda(const coord_t<D>& x, double, double, double, double n)
                         ->double {
                           double ph = k0 * x[0];
                           if constexpr (D == Dim::_2D or D == Dim::_3D) {
                             ph += k1 * x[1];
                           }
                           if constexpr (D == Dim::_3D) {
                             ph += k2 * x[2];
                           }
                           // N e^{-i k.x}
                           return re ? n * math::cos(ph) : -n * math::sin(ph);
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

    const SimulationParams&     params;
    const std::vector<ncells_t> global_ncells;
    const LandauSetup           setup;
    const StatsContext<S, M>    stats;
    InitFields<D>               init_flds;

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
      , global_ncells { m.mesh().n_active() }
      , setup { MakeLandauSetup(p, BoxLengths(m)) }
      , stats { p, global_ncells, setup.k, setup.b0 }
      , init_flds { setup.b0 } {}

    void InitPrtls(Domain<S, M>& domain) {
      for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
        raise::ErrorIf(domain.mesh.n_active(static_cast<in>(d)) != global_ncells[d],
                       "landau: the displacement wraps periodically and needs "
                       "a single domain",
                       HERE);
      }
      // 4-velocities Gaussian with variance T/m; no drift, so no boost
      const auto ed = arch::energy_dist::MaxwellianNonRel<D> {
        domain.random_pool(),
        setup.temperature / static_cast<real_t>(domain.species[0].mass()),
        { ZERO, ZERO, ZERO }
      };
      const auto offset = domain.species[0].npart();
      // unit ion density; the injector deposits half the requested number density
      arch::InjectLattice<S, M, decltype(ed)>(params, domain, 1u, ed, TWO);
      Displace(domain, offset);
    }

    /**
     * Shift the particles [offset, npart) of species 1 by
     * -(amp/|k|) khat sin(k.x) (below one cell) and wrap them periodically.
     */
    void Displace(Domain<S, M>& domain, npart_t offset) {
      auto&        sp     = domain.species[0];
      const auto   npart  = sp.npart();
      const auto   metric = domain.mesh.metric;
      const auto   kmag = std::sqrt(SQR(setup.k[0]) + SQR(setup.k[1]) + SQR(setup.k[2]));
      const real_t shift = setup.amp / kmag;
      const real_t k0 = setup.k[0], k1 = setup.k[1], k2 = setup.k[2];
      const real_t kh0 = setup.khat[0], kh1 = setup.khat[1], kh2 = setup.khat[2];
      const int    ni1 = static_cast<int>(global_ncells[0]);
      const int    ni2 = (D == Dim::_1D) ? 1 : static_cast<int>(global_ncells[1]);
      const int    ni3 = (D == Dim::_3D) ? static_cast<int>(global_ncells[2]) : 1;
      auto         i1 = sp.i1, i2 = sp.i2, i3 = sp.i3;
      auto         dx1 = sp.dx1, dx2 = sp.dx2, dx3 = sp.dx3;
      Kokkos::parallel_for(
        "Displace",
        CreateParticleRangePolicy<Dim::_1D>({ offset }, { npart }),
        Lambda(prtlidx_t p) {
          // periodic rebucketing of a code coordinate into [0, ni)
          auto rebucket = [](real_t x, int ni, int& i, prtldx_t& f) {
            int    ii = static_cast<int>(math::floor(x));
            real_t fr = x - static_cast<real_t>(ii);
            if (fr < ZERO) {
              fr = ZERO;
            }
            if (ii < 0) {
              ii += ni;
            } else if (ii >= ni) {
              ii -= ni;
            }
            f = static_cast<prtldx_t>(fr);
            // the fraction can round up to exactly 1
            if (f >= static_cast<prtldx_t>(1)) {
              f  = static_cast<prtldx_t>(0);
              ii = (ii + 1 >= ni) ? 0 : ii + 1;
            }
            i = ii;
          };
          coord_t<D> xc { ZERO }, xp { ZERO };
          xc[0] = static_cast<real_t>(i1(p)) + static_cast<real_t>(dx1(p));
          if constexpr (D == Dim::_2D or D == Dim::_3D) {
            xc[1] = static_cast<real_t>(i2(p)) + static_cast<real_t>(dx2(p));
          }
          if constexpr (D == Dim::_3D) {
            xc[2] = static_cast<real_t>(i3(p)) + static_cast<real_t>(dx3(p));
          }
          metric.template convert<Crd::Cd, Crd::Ph>(xc, xp);
          const real_t ds = -shift * math::sin(Phase<D>(k0, k1, k2, xp));
          xp[0] += ds * kh0;
          if constexpr (D == Dim::_2D or D == Dim::_3D) {
            xp[1] += ds * kh1;
          }
          if constexpr (D == Dim::_3D) {
            xp[2] += ds * kh2;
          }
          metric.template convert<Crd::Ph, Crd::Cd>(xp, xc);
          int      ii { 0 };
          prtldx_t ff { 0 };
          rebucket(xc[0], ni1, ii, ff);
          i1(p)  = ii;
          dx1(p) = ff;
          if constexpr (D == Dim::_2D or D == Dim::_3D) {
            rebucket(xc[1], ni2, ii, ff);
            i2(p)  = ii;
            dx2(p) = ff;
          }
          if constexpr (D == Dim::_3D) {
            rebucket(xc[2], ni3, ii, ff);
            i3(p)  = ii;
            dx3(p) = ff;
          }
        });
    }

    auto CustomStat(const std::string& name, timestep_t, simtime_t, const Domain<S, M>& dom)
      -> real_t {
      const auto v = stats.Value(name, dom);
      raise::ErrorIf(not v.has_value(), "landau: unknown custom stat " + name, HERE);
      return v.value();
    }
  };

} // namespace user

#endif
