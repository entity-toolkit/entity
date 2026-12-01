/**
 * @file tests/kernels/hybrid_pusher.cpp
 * @brief Tests of the relativistic hybrid ion pusher, its fused moment deposit
 *        (`kernel::hybrid::Pusher_kernel`) and the HYBRID branches of the
 *        moment, stats and spectra kernels.
 *
 * The ions carry u = gamma v with gamma = sqrt(1 + u^2 inv_c2), inv_c2 = 1/c^2
 * in code velocity units; inv_c2 = 0 is the non-relativistic limit.
 *
 *   1. PUSH vs REFERENCE. Ions in uniform, non-parallel E and B, advanced with
 *      the corrector kernel, against an independent double-precision
 *      implementation of the Pegasus modified Boris step (Kunz, Stone & Bai
 *      2014, eq. 12) with the relativistic kick; at inv_c2 = 0 and at finite c.
 *      Also checks that the predictor pushes in registers only and deposits
 *      what the corrector deposits, and the totals N = sum q w, V = sum q w v.
 *   2. FREE STREAMING in 1D/2D/3D: x(t) = x0 + (u/gamma) t in every direction.
 *   3. GYRATION in a uniform B (E = 0) at gamma ~ 2.2 and ~ 10: gamma is
 *      conserved, the orbit frequency is the discrete Boris angle
 *      2 atan(Omega dt / (2 gamma)) per step (-> Omega/gamma), and the radius
 *      is u/Omega (the drift moves at u/gamma).
 *   4. ORDER OF ACCURACY with E != 0 against an RK4 reference: second order,
 *      which requires the rotation to use gamma of u^- (after the first
 *      electric half-kick).
 *   5. HYPERBOLIC MOTION in a uniform E: u = a t exactly, |v| < c, and the
 *      position converges at second order to (c^2/a)(sqrt(1 + (a t/c)^2) - 1).
 *   6. DEPOSIT of a relativistic beam: V/N = u/gamma (the bulk 3-velocity),
 *      N independent of u; the V moment of the output kernel agrees.
 *   7. DIAGNOSTICS: T^00 = m (1 + u^2/(gamma + 1)), T^0i = m u^i,
 *      T^ij = m u^i u^j / gamma (stats and field moments), V = m u/gamma, and
 *      the spectra energy (gamma - 1) c^2 = u^2/(gamma + 1); at inv_c2 = 0
 *      these are the Newtonian m (1 + v^2/2), m v^i, m v^i v^j, m v, v^2/2.
 */

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/numeric.h"

#include "metrics/minkowski.h"

#include "framework/containers/particles.h"
#include "kernels/hybrid/pusher.hpp"
#include "kernels/particle_energy_distribution.hpp"
#include "kernels/particle_moments.hpp"
#include "kernels/reduced_stats.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

  using namespace ntt;

  template <Dimension D>
  using metric_t = metric::Minkowski<D>;

  constexpr bool single_prec = (sizeof(real_t) == 4);

  constexpr double PI_D  = 3.14159265358979323846;
  constexpr double TWOPI = 2.0 * PI_D;

  void errorIf(bool condition, const std::string& message) {
    if (condition) {
      throw std::logic_error(message);
    }
  }

  // relative difference against a reference, with an absolute floor
  auto rel(double got, double expected, double floor = 1.0) -> double {
    return std::fabs(got - expected) / std::max(std::fabs(expected), floor);
  }

  // distance between two positions in a periodic box of length `period`
  auto periodic_dist(double a, double b, double period) -> double {
    const double d { a - b };
    return std::fabs(d - period * std::round(d / period));
  }

  // deterministic uniform numbers in [0, 1)
  struct Lcg {
    std::uint64_t state;

    auto operator()() -> double {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
  };

  template <typename T>
  void fill_host(const array_t<T*>& arr, const std::vector<T>& vals) {
    auto h = Kokkos::create_mirror_view(arr);
    Kokkos::deep_copy(h, arr);
    for (std::size_t q { 0 }; q < vals.size(); ++q) {
      h(q) = vals[q];
    }
    Kokkos::deep_copy(arr, h);
  }

  template <typename T>
  auto to_host(const array_t<T*>& arr) -> std::vector<T> {
    auto h = Kokkos::create_mirror_view(arr);
    Kokkos::deep_copy(h, arr);
    std::vector<T> out(h.extent(0));
    for (std::size_t q { 0 }; q < out.size(); ++q) {
      out[q] = h(q);
    }
    return out;
  }

  auto gamma_of(const double u[3], double inv_c2) -> double {
    return std::sqrt(1.0 + (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * inv_c2);
  }

  // pusher context: one place to construct it for every test
  auto make_ctx(float  mass,
                float  charge,
                real_t dt,
                real_t omegaB0,
                real_t inv_n0,
                bool   use_weights,
                int    ni1,
                int    ni2,
                int    ni3,
                real_t inv_c2) -> kernel::hybrid::PusherContext {
    return { mass,        charge, dt,  omegaB0, inv_n0,
             use_weights, ni1,    ni2, ni3,     inv_c2 };
  }

  template <Dimension D>
  auto make_ions(npart_t maxnpart, float mass, float charge)
    -> Particles<D, Coord::Cartesian> {
    return Particles<D, Coord::Cartesian> { 1u,
                                            "ions",
                                            mass,
                                            charge,
                                            maxnpart,
                                            0,
                                            0,
                                            ParticlePusher::NONE,
                                            false,
                                            RadiativeDrag::NONE,
                                            EmissionType::NONE,
                                            0,
                                            0 };
  }

  // nx cells of size `cell` per active direction
  template <Dimension D>
  auto make_metric(ncells_t nx, double cell = 1.0) -> metric_t<D> {
    std::vector<ncells_t> res(static_cast<std::size_t>(D), nx);
    boundaries_t<real_t>  ext;
    for (auto d { 0u }; d < static_cast<unsigned>(D); ++d) {
      ext.push_back({ ZERO, static_cast<real_t>(cell * static_cast<double>(nx)) });
    }
    return metric_t<D> { res, ext, {} };
  }

  template <Dimension D>
  auto periodic_bc() -> kernel::sr::PusherBoundaries<D> {
    boundaries_t<PrtlBC> prtl_bc;
    for (auto d { 0u }; d < static_cast<unsigned>(D); ++d) {
      prtl_bc.push_back({ PrtlBC::PERIODIC, PrtlBC::PERIODIC });
    }
    return kernel::sr::PusherBoundaries<D> { prtl_bc };
  }

  template <Dimension D, int N = 6>
  auto make_field(ncells_t nx, const char* name) -> ndfield_t<D, N> {
    const auto n = nx + 2u * N_GHOSTS;
    if constexpr (D == Dim::_1D) {
      return ndfield_t<D, N> { name, n };
    } else if constexpr (D == Dim::_2D) {
      return ndfield_t<D, N> { name, n, n };
    } else {
      return ndfield_t<D, N> { name, n, n, n };
    }
  }

  // uniform cell-centered gather field: Ec -> comps 0..2, Bc -> comps 3..5
  template <Dimension D>
  auto uniform_EB(ncells_t nx, const double e[3], const double b[3])
    -> ndfield_t<D, 6> {
    auto         EB = make_field<D>(nx, "EB");
    auto         h  = Kokkos::create_mirror_view(EB);
    const real_t vals[6] { static_cast<real_t>(e[0]), static_cast<real_t>(e[1]),
                           static_cast<real_t>(e[2]), static_cast<real_t>(b[0]),
                           static_cast<real_t>(b[1]), static_cast<real_t>(b[2]) };
    const auto   n = h.extent(0);
    for (std::size_t i { 0 }; i < n; ++i) {
      for (int c { 0 }; c < 6; ++c) {
        if constexpr (D == Dim::_1D) {
          h(i, c) = vals[c];
        } else if constexpr (D == Dim::_2D) {
          for (std::size_t j { 0 }; j < n; ++j) {
            h(i, j, c) = vals[c];
          }
        } else {
          for (std::size_t j { 0 }; j < n; ++j) {
            for (std::size_t k { 0 }; k < n; ++k) {
              h(i, j, k, c) = vals[c];
            }
          }
        }
      }
    }
    Kokkos::deep_copy(EB, h);
    return EB;
  }

  // sum over every cell of the first `NC` components of a field
  template <Dimension D, int N, int NC>
  auto field_totals(const ndfield_t<D, N>& fld) -> std::array<double, NC> {
    auto h = Kokkos::create_mirror_view(fld);
    Kokkos::deep_copy(h, fld);
    std::array<double, NC> tot {};
    const auto             n = h.extent(0);
    for (std::size_t i { 0 }; i < n; ++i) {
      for (int c { 0 }; c < NC; ++c) {
        if constexpr (D == Dim::_1D) {
          tot[c] += static_cast<double>(h(i, c));
        } else if constexpr (D == Dim::_2D) {
          for (std::size_t j { 0 }; j < n; ++j) {
            tot[c] += static_cast<double>(h(i, j, c));
          }
        } else {
          for (std::size_t j { 0 }; j < n; ++j) {
            for (std::size_t k { 0 }; k < n; ++k) {
              tot[c] += static_cast<double>(h(i, j, k, c));
            }
          }
        }
      }
    }
    return tot;
  }

  // ......................................................................
  // host reference of one Pegasus modified-Boris step with the relativistic
  // kick, in uniform fields and double precision; positions in cells (unit
  // cell size), gamma^2 = 1 + u^2 inv_c2:
  //   x += (dt/2) u/gamma;  u^- = u + eps E;  t = eps B / gamma(u^-);
  //   u^+ = u^- + s (u^- + u^- x t) x t, s = 2/(1+t^2);  u = u^+ + eps E;
  //   x += (dt/2) u/gamma
  // ......................................................................
  struct State {
    double x[3];
    double u[3];
  };

  void reference_step(State&       s,
                      const double e[3],
                      const double b[3],
                      double       eps,
                      double       dt,
                      double       inv_c2,
                      int          ndim) {
    double g { gamma_of(s.u, inv_c2) };
    for (int d { 0 }; d < ndim; ++d) {
      s.x[d] += 0.5 * dt * s.u[d] / g;
    }
    double um[3] { s.u[0] + eps * e[0], s.u[1] + eps * e[1], s.u[2] + eps * e[2] };
    const double gm { gamma_of(um, inv_c2) };
    const double t[3] { eps * b[0] / gm, eps * b[1] / gm, eps * b[2] / gm };
    const double t2 { t[0] * t[0] + t[1] * t[1] + t[2] * t[2] };
    const double sfac { 2.0 / (1.0 + t2) };
    const double up[3] { (um[0] + (um[1] * t[2] - um[2] * t[1])) * sfac,
                         (um[1] + (um[2] * t[0] - um[0] * t[2])) * sfac,
                         (um[2] + (um[0] * t[1] - um[1] * t[0])) * sfac };
    um[0] += up[1] * t[2] - up[2] * t[1];
    um[1] += up[2] * t[0] - up[0] * t[2];
    um[2] += up[0] * t[1] - up[1] * t[0];
    for (int c { 0 }; c < 3; ++c) {
      s.u[c] = um[c] + eps * e[c];
    }
    g = gamma_of(s.u, inv_c2);
    for (int d { 0 }; d < ndim; ++d) {
      s.x[d] += 0.5 * dt * s.u[d] / g;
    }
  }

  // stored particle position (cells) along direction d
  template <Dimension D>
  auto position(const Particles<D, Coord::Cartesian>& ions, int d)
    -> std::vector<double> {
    std::vector<int>      i;
    std::vector<prtldx_t> dx;
    if (d == 0) {
      i  = to_host(ions.i1);
      dx = to_host(ions.dx1);
    } else if (d == 1) {
      i  = to_host(ions.i2);
      dx = to_host(ions.dx2);
    } else {
      i  = to_host(ions.i3);
      dx = to_host(ions.dx3);
    }
    std::vector<double> x(i.size());
    for (std::size_t q { 0 }; q < x.size(); ++q) {
      x[q] = static_cast<double>(i[q]) + static_cast<double>(dx[q]);
    }
    return x;
  }

  // load `states` into the species (positions in cells, inside the box)
  template <Dimension D>
  void load_states(Particles<D, Coord::Cartesian>& ions,
                   const std::vector<State>&       states,
                   const std::vector<real_t>&      weights) {
    const auto            n = states.size();
    std::vector<int>      i[3] { std::vector<int>(n),
                                 std::vector<int>(n),
                                 std::vector<int>(n) };
    std::vector<prtldx_t> dx[3] { std::vector<prtldx_t>(n),
                                  std::vector<prtldx_t>(n),
                                  std::vector<prtldx_t>(n) };
    std::vector<real_t>   u[3] { std::vector<real_t>(n),
                                 std::vector<real_t>(n),
                                 std::vector<real_t>(n) };
    for (std::size_t q { 0 }; q < n; ++q) {
      for (int d { 0 }; d < 3; ++d) {
        const double fl = std::floor(states[q].x[d]);
        i[d][q]         = static_cast<int>(fl);
        dx[d][q]        = static_cast<prtldx_t>(states[q].x[d] - fl);
        u[d][q]         = static_cast<real_t>(states[q].u[d]);
      }
    }
    fill_host<int>(ions.i1, i[0]);
    fill_host<prtldx_t>(ions.dx1, dx[0]);
    if constexpr (D == Dim::_2D || D == Dim::_3D) {
      fill_host<int>(ions.i2, i[1]);
      fill_host<prtldx_t>(ions.dx2, dx[1]);
    }
    if constexpr (D == Dim::_3D) {
      fill_host<int>(ions.i3, i[2]);
      fill_host<prtldx_t>(ions.dx3, dx[2]);
    }
    fill_host<real_t>(ions.ux1, u[0]);
    fill_host<real_t>(ions.ux2, u[1]);
    fill_host<real_t>(ions.ux3, u[2]);
    fill_host<real_t>(ions.weight, weights);
    fill_host<short>(ions.tag, std::vector<short>(n, ParticleTag::alive));
    ions.set_npart(static_cast<npart_t>(n));
  }

  // round the reference start state to what the kernel sees (float sub-cell
  // offsets, real_t velocities)
  void round_like_storage(std::vector<State>& states, int ndim) {
    for (auto& s : states) {
      for (int d { 0 }; d < ndim; ++d) {
        const double fl = std::floor(s.x[d]);
        s.x[d] = fl + static_cast<double>(static_cast<prtldx_t>(s.x[d] - fl));
      }
      for (int c { 0 }; c < 3; ++c) {
        s.u[c] = static_cast<double>(static_cast<real_t>(s.u[c]));
      }
    }
  }

  // run `nsteps` pushes of all particles in mode `Mode`; aux holds the
  // moments of the last one
  template <Dimension D, kernel::hybrid::PushMode Mode>
  void run_kernel(Particles<D, Coord::Cartesian>&      ions,
                  const kernel::hybrid::PusherContext& ctx,
                  const ndfield_t<D, 6>&               EB,
                  ndfield_t<D, 6>&                     aux,
                  const metric_t<D>&                   metric,
                  int                                  nsteps) {
    const auto bc = periodic_bc<D>();
    for (int s { 0 }; s < nsteps; ++s) {
      Kokkos::deep_copy(aux, ZERO);
      auto scatter_aux = Kokkos::Experimental::create_scatter_view(aux);
      Kokkos::parallel_for(
        "HybridPush",
        ions.rangeActiveParticles(),
        kernel::hybrid::Pusher_kernel<metric_t<D>, Mode> { ctx,
                                                           bc,
                                                           ions,
                                                           EB,
                                                           scatter_aux,
                                                           metric });
      Kokkos::Experimental::contribute(aux, scatter_aux);
      Kokkos::fence("push");
    }
  }

  // ......................................................................
  // 1. push against the double-precision reference
  // ......................................................................
  void test_push_reference(double c_light) {
    constexpr auto     D  = Dim::_2D;
    constexpr ncells_t nx = 16u;
    constexpr int      np = 48;
    constexpr int      nsteps { 9 };

    const double inv_c2 { 1.0 / (c_light * c_light) };
    const float  mass { 1.3f }, charge { 1.7f };
    const double omegaB0 { 0.8 };
    const double dt { 0.05 };
    // species mass and charge are floats; the kernel divides them in float
    const double eps { 0.5 * static_cast<double>(charge / mass) * omegaB0 * dt };
    const double e[3] { 0.3, -0.2, 0.5 };
    const double b[3] { 0.4, 1.1, -0.7 };

    // velocities up to |u_i| = 8: at c = 6, gamma ranges from 1 to ~2.6
    Lcg                 rng { 12345u };
    std::vector<State>  ref(np);
    std::vector<real_t> w(np);
    for (int q { 0 }; q < np; ++q) {
      ref[q].x[0] = 2.0 + 12.0 * rng();
      ref[q].x[1] = 2.0 + 12.0 * rng();
      ref[q].x[2] = 0.0;
      for (int c { 0 }; c < 3; ++c) {
        ref[q].u[c] = 16.0 * (rng() - 0.5);
      }
      w[q] = static_cast<real_t>(0.5 + rng());
    }

    auto ions = make_ions<D>(np, mass, charge);
    load_states<D>(ions, ref, w);
    round_like_storage(ref, 2);

    const auto        metric = make_metric<D>(nx);
    const auto        EB     = uniform_EB<D>(nx, e, b);
    auto              aux    = make_field<D>(nx, "aux");
    const auto        ctx    = make_ctx(mass,
                              charge,
                              static_cast<real_t>(dt),
                              static_cast<real_t>(omegaB0),
                              ONE,
                              true,
                              static_cast<int>(nx),
                              static_cast<int>(nx),
                              1,
                              static_cast<real_t>(inv_c2));
    const std::string label { "[push c=" + std::to_string(c_light) + "] " };

    // predictor: one push in registers; the particle arrays stay untouched
    const auto u1_before = to_host(ions.ux1);
    const auto x1_before = position<D>(ions, 0);
    run_kernel<D, kernel::hybrid::PushMode::Predictor>(ions, ctx, EB, aux, metric, 1);
    const auto pred_tot = field_totals<D, 6, 4>(aux);
    errorIf(to_host(ions.ux1) != u1_before or position<D>(ions, 0) != x1_before,
            "hybrid_pusher" + label + "the predictor wrote the particle arrays");

    // corrector: the first step deposits what the predictor deposited
    run_kernel<D, kernel::hybrid::PushMode::Corrector>(ions, ctx, EB, aux, metric, 1);
    const auto corr_tot = field_totals<D, 6, 4>(aux);
    for (int c { 0 }; c < 4; ++c) {
      errorIf(corr_tot[c] != pred_tot[c],
              "hybrid_pusher" + label + "predictor and corrector deposits differ");
    }
    run_kernel<D, kernel::hybrid::PushMode::Corrector>(ions,
                                                       ctx,
                                                       EB,
                                                       aux,
                                                       metric,
                                                       nsteps - 1);

    double gmax { 1.0 };
    for (auto& s : ref) {
      for (int k { 0 }; k < nsteps; ++k) {
        reference_step(s, e, b, eps, dt, inv_c2, 2);
      }
      gmax = std::max(gmax, gamma_of(s.u, inv_c2));
    }

    const auto u1 = to_host(ions.ux1), u2 = to_host(ions.ux2),
               u3   = to_host(ions.ux3);
    const auto   x1 = position<D>(ions, 0), x2 = position<D>(ions, 1);
    const double tol_u { single_prec ? 2.0e-5 : 1.0e-12 };
    // the stored sub-cell offset is a float in every build
    const double tol_x { 2.0e-5 };
    double       err_u { 0.0 }, err_x { 0.0 };
    for (int q { 0 }; q < np; ++q) {
      err_u = std::max({ err_u,
                         rel(u1[q], ref[q].u[0]),
                         rel(u2[q], ref[q].u[1]),
                         rel(u3[q], ref[q].u[2]) });
      err_x = std::max(
        { err_x,
          periodic_dist(x1[q], ref[q].x[0], static_cast<double>(nx)),
          periodic_dist(x2[q], ref[q].x[1], static_cast<double>(nx)) });
    }
    std::cerr << "hybrid_pusher" << label << "max gamma = " << gmax
              << ", max rel |u - u_ref| = " << err_u
              << ", max |x - x_ref| = " << err_x << " cells\n";
    errorIf(err_u > tol_u,
            "hybrid_pusher" + label + "4-velocity differs from the reference");
    errorIf(err_x > tol_x,
            "hybrid_pusher" + label + "position differs from the reference");

    // deposit of the last step: N = sum q w, V = sum q w u/gamma (unit cells,
    // inv_n0 = 1)
    double N_exp { 0.0 }, V_exp[3] { 0.0, 0.0, 0.0 };
    for (int q { 0 }; q < np; ++q) {
      const double qw { static_cast<double>(charge) * static_cast<double>(w[q]) };
      const double g { gamma_of(ref[q].u, inv_c2) };
      N_exp    += qw;
      V_exp[0] += qw * ref[q].u[0] / g;
      V_exp[1] += qw * ref[q].u[1] / g;
      V_exp[2] += qw * ref[q].u[2] / g;
    }
    const auto   tot = field_totals<D, 6, 4>(aux);
    const double tol_d { single_prec ? 2.0e-5 : 1.0e-11 };
    errorIf(rel(tot[3], N_exp) > tol_d,
            "hybrid_pusher" + label + "deposited N != sum q w");
    for (int c { 0 }; c < 3; ++c) {
      errorIf(rel(tot[c], V_exp[c], N_exp) > tol_d,
              "hybrid_pusher" + label + "deposited V != sum q w u/gamma");
    }
  }

  // ......................................................................
  // 2. free streaming (E = B = 0) in every active direction
  // ......................................................................
  template <Dimension D>
  void test_free_streaming(double inv_c2) {
    constexpr ncells_t nx = 16u;
    constexpr int      nsteps { 12 };
    const int          ndim { static_cast<int>(D) };
    const double       dt { 0.1 };
    const double       zero3[3] { 0.0, 0.0, 0.0 };

    // every direction moves a different, sub-cell amount per step
    std::vector<State> ref(3);
    const double       us[3][3] {
      {  3.1, -2.3,  1.7 },
      { -4.4,  0.9, -3.6 },
      {  0.6,  5.2,  2.8 }
    };
    for (int q { 0 }; q < 3; ++q) {
      for (int c { 0 }; c < 3; ++c) {
        ref[q].x[c] = (c < ndim) ? 5.25 + 2.5 * q : 0.0;
        ref[q].u[c] = us[q][c];
      }
    }
    auto ions = make_ions<D>(3, 1.0f, 1.0f);
    load_states<D>(ions, ref, std::vector<real_t>(3, ONE));
    round_like_storage(ref, ndim);

    const auto metric = make_metric<D>(nx);
    const auto EB     = uniform_EB<D>(nx, zero3, zero3);
    auto       aux    = make_field<D>(nx, "aux");
    const auto ctx    = make_ctx(1.0f,
                              1.0f,
                              static_cast<real_t>(dt),
                              ONE,
                              ONE,
                              false,
                              static_cast<int>(nx),
                              (ndim > 1) ? static_cast<int>(nx) : 1,
                              (ndim > 2) ? static_cast<int>(nx) : 1,
                              static_cast<real_t>(inv_c2));
    run_kernel<D, kernel::hybrid::PushMode::Corrector>(ions, ctx, EB, aux, metric, nsteps);

    // the stored sub-cell offset is a float in every build
    const double tol_x { 1.0e-5 };
    for (int d { 0 }; d < ndim; ++d) {
      const auto x = position<D>(ions, d);
      for (int q { 0 }; q < 3; ++q) {
        const double g { gamma_of(ref[q].u, inv_c2) };
        const double x_exp { ref[q].x[d] + ref[q].u[d] / g * dt * nsteps };
        errorIf(periodic_dist(x[q], x_exp, static_cast<double>(nx)) > tol_x,
                "hybrid_pusher: free streaming (inv_c2 = " +
                  std::to_string(inv_c2) + ") in direction " +
                  std::to_string(d + 1) + " of " + std::to_string(ndim) +
                  "D moved " + std::to_string(x[q] - ref[q].x[d]) +
                  " cells, expected " + std::to_string(x_exp - ref[q].x[d]));
      }
    }
  }

  // ......................................................................
  // 3. relativistic gyration
  // ......................................................................
  struct GyroResult {
    double omega;       // measured angular frequency |dtheta/dt|
    double gamma0;      // initial Lorentz factor
    double gamma_drift; // max |gamma/gamma0 - 1| over the run
    double radius;      // measured orbit radius, in cells
  };

  // one ion at u = (u_perp, 0, 0) in B = Bz e_z, E = 0, pushed `nsteps` times
  auto run_gyration(double u_perp, double c_light, double dt, int nsteps)
    -> GyroResult {
    constexpr auto     D  = Dim::_2D;
    constexpr ncells_t nx = 128u;
    const double       inv_c2 { 1.0 / (c_light * c_light) };
    const double       zero3[3] { 0.0, 0.0, 0.0 };
    const double       bz[3] { 0.0, 0.0, 1.0 };

    std::vector<State> st(1);
    st[0] = State {
      {   64.5, 64.5, 0.0 },
      { u_perp,  0.0, 0.0 }
    };
    auto ions = make_ions<D>(1, 1.0f, 1.0f);
    load_states<D>(ions, st, { ONE });

    const auto metric = make_metric<D>(nx);
    const auto EB     = uniform_EB<D>(nx, zero3, bz);
    auto       aux    = make_field<D>(nx, "aux");
    // omegaB0 = 1, q/m = 1, Bz = 1: the rest-frame gyrofrequency is Omega = 1
    const auto ctx    = make_ctx(1.0f,
                              1.0f,
                              static_cast<real_t>(dt),
                              ONE,
                              ONE,
                              false,
                              static_cast<int>(nx),
                              static_cast<int>(nx),
                              1,
                              static_cast<real_t>(inv_c2));
    const auto bc     = periodic_bc<D>();

    auto h_ux1 = Kokkos::create_mirror_view(ions.ux1);
    auto h_ux2 = Kokkos::create_mirror_view(ions.ux2);
    auto h_ux3 = Kokkos::create_mirror_view(ions.ux3);
    auto h_i1  = Kokkos::create_mirror_view(ions.i1);
    auto h_i2  = Kokkos::create_mirror_view(ions.i2);
    auto h_dx1 = Kokkos::create_mirror_view(ions.dx1);
    auto h_dx2 = Kokkos::create_mirror_view(ions.dx2);

    const double u0[3] { static_cast<double>(static_cast<real_t>(u_perp)), 0.0, 0.0 };
    const double gamma0 { gamma_of(u0, inv_c2) };
    double       theta_prev { 0.0 }, theta_total { 0.0 }, gamma_drift { 0.0 };
    double       xmin { 0.0 }, xmax { 0.0 }, ymin { 0.0 }, ymax { 0.0 };
    for (int s { 0 }; s < nsteps; ++s) {
      auto scatter_aux = Kokkos::Experimental::create_scatter_view(aux);
      Kokkos::parallel_for(
        "HybridPush",
        ions.rangeActiveParticles(),
        kernel::hybrid::Pusher_kernel<metric_t<D>, kernel::hybrid::PushMode::Corrector> {
          ctx,
          bc,
          ions,
          EB,
          scatter_aux,
          metric });
      Kokkos::fence("push");
      Kokkos::deep_copy(h_ux1, ions.ux1);
      Kokkos::deep_copy(h_ux2, ions.ux2);
      Kokkos::deep_copy(h_ux3, ions.ux3);
      Kokkos::deep_copy(h_i1, ions.i1);
      Kokkos::deep_copy(h_i2, ions.i2);
      Kokkos::deep_copy(h_dx1, ions.dx1);
      Kokkos::deep_copy(h_dx2, ions.dx2);

      const double u[3] { static_cast<double>(h_ux1(0)),
                          static_cast<double>(h_ux2(0)),
                          static_cast<double>(h_ux3(0)) };
      gamma_drift = std::max(gamma_drift,
                             std::fabs(gamma_of(u, inv_c2) / gamma0 - 1.0));
      const double theta { std::atan2(u[1], u[0]) };
      if (s > 0) {
        double dtheta { theta - theta_prev };
        // unwrap: the per-step rotation is << pi
        while (dtheta > PI_D) {
          dtheta -= TWOPI;
        }
        while (dtheta < -PI_D) {
          dtheta += TWOPI;
        }
        theta_total += dtheta;
      }
      theta_prev = theta;

      const double x { static_cast<double>(h_i1(0)) +
                       static_cast<double>(h_dx1(0)) };
      const double y { static_cast<double>(h_i2(0)) +
                       static_cast<double>(h_dx2(0)) };
      if (s == 0) {
        xmin = xmax = x;
        ymin = ymax = y;
      } else {
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        ymin = std::min(ymin, y);
        ymax = std::max(ymax, y);
      }
    }
    return GyroResult { std::fabs(theta_total) /
                          (static_cast<double>(nsteps - 1) * dt),
                        gamma0,
                        gamma_drift,
                        0.25 * ((xmax - xmin) + (ymax - ymin)) };
  }

  void test_gyration(double u_perp, double c_light) {
    const double dt { 0.02 };
    const double u0[3] { u_perp, 0.0, 0.0 };
    const double gamma0 { gamma_of(u0, 1.0 / (c_light * c_light)) };
    // two relativistic gyro-orbits
    const auto   nsteps = static_cast<int>(2.0 * TWOPI * gamma0 / dt);
    const auto   res    = run_gyration(u_perp, c_light, dt, nsteps);

    const double Omega { 1.0 };
    // the discrete Boris rotation per step is an exact rotation by
    // 2 atan(Omega dt / (2 gamma)); its dt -> 0 limit is Omega/gamma
    const double omega_discrete { 2.0 * std::atan(Omega * dt / (2.0 * gamma0)) /
                                  dt };
    const double omega_rel { Omega / gamma0 };
    const double radius_exact { u_perp / Omega };

    std::cerr << "hybrid_pusher[gyration u=" << u_perp << " c=" << c_light
              << "] gamma=" << gamma0 << " steps=" << nsteps
              << "\n    gamma drift = " << res.gamma_drift
              << "\n    omega: measured=" << res.omega
              << " discrete-exact=" << omega_discrete
              << " Omega/gamma=" << omega_rel << " Omega=" << Omega
              << "\n    radius: measured=" << res.radius
              << " expected u/Omega=" << radius_exact << '\n';

    const double tol_gamma { single_prec ? 2.0e-5 : 1.0e-11 };
    const double tol_omega { single_prec ? 2.0e-4 : 1.0e-5 };
    errorIf(
      res.gamma_drift > tol_gamma,
      "hybrid_pusher: gamma is not conserved by the Boris rotation at E = 0");
    errorIf(rel(res.omega, omega_discrete) > tol_omega,
            "hybrid_pusher: orbit frequency does not match the discrete "
            "relativistic Boris rotation angle");
    errorIf(rel(res.omega, omega_rel) > 1.0e-3,
            "hybrid_pusher: orbit frequency is not Omega/gamma");
    errorIf(rel(res.omega, Omega) < 0.5 * (gamma0 - 1.0) / gamma0,
            "hybrid_pusher: orbit frequency is the non-relativistic Omega");
    errorIf(rel(res.radius, radius_exact) > 3.0e-3,
            "hybrid_pusher: orbit radius is not u/Omega; the half-drifts do "
            "not move the particle at v = u/gamma");
  }

  // gyrofrequency must scale as 1/gamma across energies
  void test_gyrofrequency_scaling(double c_light) {
    const double dt { 0.02 };
    const double u_lo { 2.0 * c_light }, u_hi { 10.0 * c_light };
    const double inv_c2 { 1.0 / (c_light * c_light) };
    const double ulo3[3] { u_lo, 0.0, 0.0 }, uhi3[3] { u_hi, 0.0, 0.0 };
    const double g_lo { gamma_of(ulo3, inv_c2) }, g_hi { gamma_of(uhi3, inv_c2) };
    const auto   lo = run_gyration(u_lo,
                                 c_light,
                                 dt,
                                 static_cast<int>(TWOPI * g_lo / dt));
    const auto   hi = run_gyration(u_hi,
                                 c_light,
                                 dt,
                                 static_cast<int>(TWOPI * g_hi / dt));
    const double ratio_meas { lo.omega / hi.omega };
    const double ratio_exact { g_hi / g_lo };
    std::cerr << "hybrid_pusher[gyrofreq scaling c=" << c_light << "] ratio "
              << ratio_meas << " expected gamma ratio " << ratio_exact << '\n';
    errorIf(rel(ratio_meas, ratio_exact) > 1.0e-3,
            "hybrid_pusher: gyrofrequency does not scale as 1/gamma");
  }

  // ......................................................................
  // 4. order of accuracy with E != 0
  // ......................................................................

  // RK4 reference for du/dt = (E + (u/gamma) x B), uniform fields
  auto rk4_reference(const double u0[3],
                     const double e[3],
                     const double b[3],
                     double       inv_c2,
                     double       time,
                     int          nsteps) -> std::vector<double> {
    const double        h { time / static_cast<double>(nsteps) };
    std::vector<double> u { u0[0], u0[1], u0[2] };
    auto rhs = [&](const std::vector<double>& uu, double out[3]) {
      const double g { gamma_of(uu.data(), inv_c2) };
      const double vx { uu[0] / g }, vy { uu[1] / g }, vz { uu[2] / g };
      out[0] = e[0] + vy * b[2] - vz * b[1];
      out[1] = e[1] + vz * b[0] - vx * b[2];
      out[2] = e[2] + vx * b[1] - vy * b[0];
    };
    for (int s { 0 }; s < nsteps; ++s) {
      double              k1[3], k2[3], k3[3], k4[3];
      std::vector<double> tmp(3);
      rhs(u, k1);
      for (int c { 0 }; c < 3; ++c) {
        tmp[c] = u[c] + 0.5 * h * k1[c];
      }
      rhs(tmp, k2);
      for (int c { 0 }; c < 3; ++c) {
        tmp[c] = u[c] + 0.5 * h * k2[c];
      }
      rhs(tmp, k3);
      for (int c { 0 }; c < 3; ++c) {
        tmp[c] = u[c] + h * k3[c];
      }
      rhs(tmp, k4);
      for (int c { 0 }; c < 3; ++c) {
        u[c] += (h / 6.0) * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
      }
    }
    return u;
  }

  // integrate one ion `nsteps` steps of dt; return |u - u_ref|
  auto push_error(const double               u0[3],
                  const double               e[3],
                  const double               b[3],
                  double                     inv_c2,
                  double                     dt,
                  int                        nsteps,
                  const std::vector<double>& u_ref) -> double {
    constexpr auto     D  = Dim::_2D;
    constexpr ncells_t nx = 64u;
    std::vector<State> st(1);
    st[0] = State {
      {  32.5,  32.5,   0.0 },
      { u0[0], u0[1], u0[2] }
    };
    auto ions = make_ions<D>(1, 1.0f, 1.0f);
    load_states<D>(ions, st, { ONE });
    const auto metric = make_metric<D>(nx);
    const auto EB     = uniform_EB<D>(nx, e, b);
    auto       aux    = make_field<D>(nx, "aux");
    const auto ctx    = make_ctx(1.0f,
                              1.0f,
                              static_cast<real_t>(dt),
                              ONE,
                              ONE,
                              false,
                              static_cast<int>(nx),
                              static_cast<int>(nx),
                              1,
                              static_cast<real_t>(inv_c2));
    run_kernel<D, kernel::hybrid::PushMode::Corrector>(ions, ctx, EB, aux, metric, nsteps);
    const auto u1 = to_host(ions.ux1), u2 = to_host(ions.ux2),
               u3 = to_host(ions.ux3);
    const double du[3] { static_cast<double>(u1[0]) - u_ref[0],
                         static_cast<double>(u2[0]) - u_ref[1],
                         static_cast<double>(u3[0]) - u_ref[2] };
    return std::sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2]);
  }

  void test_convergence_order(double c_light) {
    // Non-parallel E and B and a relativistic start over ~2 gyro-orbits, in
    // units scaled by c (u/c, E/c fixed): gamma enters the rotation, the
    // electric kicks are not along B, and gamma changes over a step, which
    // makes the substep at which the rotation's gamma is taken observable.
    // Taking gamma of u^(n) instead of u^- is first order, but its first- and
    // second-order errors cancel between 160 and 320 steps here, so a single
    // ratio can look like ~4 by accident: both successive ratios of three
    // resolutions must be ~4 (single-precision roundoff spoils finer steps)
    const double inv_c2 { 1.0 / (c_light * c_light) };
    const double e[3] { 0.0, 0.3 * c_light, 0.1 * c_light };
    const double b[3] { 1.0, 0.0, 5.0 };
    const double u0[3] { 1.0 * c_light, -0.5 * c_light, 0.7 * c_light };
    const double time { 4.0 };

    const auto u_ref = rk4_reference(u0, e, b, inv_c2, time, 80000);

    double err[3] { 0.0, 0.0, 0.0 };
    for (int k { 0 }; k < 3; ++k) {
      const int n { 80 << k };
      err[k] = push_error(u0, e, b, inv_c2, time / n, n, u_ref);
    }
    const double ratio[2] { err[0] / err[1], err[1] / err[2] };

    std::cerr << "hybrid_pusher[convergence c=" << c_light
              << "] |u - u_ref| at 80, 160, 320 steps: " << err[0] << ", "
              << err[1] << ", " << err[2] << "\n    ratios=" << ratio[0] << ", "
              << ratio[1] << '\n';
    errorIf(err[2] < 1.0e2 * c_light *
                       static_cast<double>(std::numeric_limits<real_t>::epsilon()),
            "hybrid_pusher: convergence test is roundoff-limited, tighten dt");
    for (const auto r : ratio) {
      errorIf(r < 3.5 or r > 4.6,
              "hybrid_pusher: the push is not second-order accurate (error "
              "ratio " +
                std::to_string(r) + ", expected ~4)");
    }
  }

  // ......................................................................
  // 5. hyperbolic motion in a uniform E along x1 (1D)
  // ......................................................................
  auto hyperbolic_error(double c_light, double a, double time, int nsteps, double& vmax)
    -> double {
    constexpr auto     D  = Dim::_1D;
    constexpr ncells_t nx = 64u;
    const double       inv_c2 { 1.0 / (c_light * c_light) };
    const double       dt { time / nsteps };
    const double       e[3] { a, 0.0, 0.0 };
    const double       zero3[3] { 0.0, 0.0, 0.0 };
    std::vector<State> st(1);
    st[0] = State {
      { 10.0, 0.0, 0.0 },
      {  0.0, 0.0, 0.0 }
    };
    auto ions = make_ions<D>(1, 1.0f, 1.0f);
    load_states<D>(ions, st, { ONE });
    const auto metric = make_metric<D>(nx);
    const auto EB     = uniform_EB<D>(nx, e, zero3);
    auto       aux    = make_field<D>(nx, "aux");
    const auto ctx    = make_ctx(1.0f,
                              1.0f,
                              static_cast<real_t>(dt),
                              ONE,
                              ONE,
                              false,
                              static_cast<int>(nx),
                              1,
                              1,
                              static_cast<real_t>(inv_c2));
    double     x_prev { 10.0 };
    vmax = 0.0;
    for (int s { 0 }; s < nsteps; ++s) {
      run_kernel<D, kernel::hybrid::PushMode::Corrector>(ions, ctx, EB, aux, metric, 1);
      const double x { position<D>(ions, 0)[0] };
      vmax   = std::max(vmax, (x - x_prev) / dt);
      x_prev = x;
    }
    const auto   u1 = to_host(ions.ux1);
    const double u_exact { a * time };
    // u accumulates 2 nsteps float half-kicks
    errorIf(
      rel(static_cast<double>(u1[0]), u_exact) > (single_prec ? 5.0e-5 : 1.0e-12),
      "hybrid_pusher: the electric kicks do not give u = a t in a uniform E");
    const double x_exact { 10.0 +
                           (c_light * c_light / a) *
                             (std::sqrt(1.0 + SQR(a * time / c_light)) - 1.0) };
    return std::fabs(x_prev - x_exact);
  }

  void test_hyperbolic_motion(double c_light) {
    const double a { 1.0 }, time { 8.0 };
    double       vmax_c { 0.0 }, vmax_f { 0.0 };
    const double err_c { hyperbolic_error(c_light, a, time, 80, vmax_c) };
    const double err_f { hyperbolic_error(c_light, a, time, 160, vmax_f) };
    const double ratio { err_c / err_f };
    std::cerr << "hybrid_pusher[hyperbolic c=" << c_light
              << "] |x - x_exact|: " << err_c << " -> " << err_f << " (ratio "
              << ratio << "), max step speed " << std::max(vmax_c, vmax_f)
              << " (c = " << c_light
              << ", u/c at the end = " << a * time / c_light << ")\n";
    errorIf(std::max(vmax_c, vmax_f) >= c_light,
            "hybrid_pusher: a particle moved faster than c");
    errorIf(
      ratio < 3.5 or ratio > 4.6,
      "hybrid_pusher: hyperbolic-motion position is not second order (ratio " +
        std::to_string(ratio) + ")");
  }

  // ......................................................................
  // 6. deposit of a relativistic beam (non-unit cells, charge != mass)
  // ......................................................................
  void test_deposit_beam(double u_beam, double c_light) {
    constexpr auto     D  = Dim::_2D;
    constexpr ncells_t nx = 32u;
    constexpr int      n  = 9;
    const double       inv_c2 { 1.0 / (c_light * c_light) };
    const double       cell { 1.25 };
    const float        mass { 1.3f }, charge { 1.7f };
    const real_t       inv_n0 { static_cast<real_t>(0.7) };

    std::vector<State>  st;
    std::vector<real_t> w;
    const int           bases[3] { 8, 16, 24 };
    for (int a { 0 }; a < 3; ++a) {
      for (int c { 0 }; c < 3; ++c) {
        st.push_back(State {
          { bases[a] + 0.3, bases[c] + 0.6, 0.0 },
          {         u_beam,            0.0, 0.0 }
        });
        w.push_back(static_cast<real_t>(0.5 + 0.1 * (3 * a + c)));
      }
    }
    auto ions = make_ions<D>(n, mass, charge);
    load_states<D>(ions, st, w);

    const double zero3[3] { 0.0, 0.0, 0.0 };
    const auto   metric = make_metric<D>(nx, cell);
    const auto   EB     = uniform_EB<D>(nx, zero3, zero3);
    auto         aux    = make_field<D>(nx, "aux");
    const auto   ctx    = make_ctx(mass,
                              charge,
                              static_cast<real_t>(0.01),
                              ONE,
                              inv_n0,
                              true,
                              static_cast<int>(nx),
                              static_cast<int>(nx),
                              1,
                              static_cast<real_t>(inv_c2));
    run_kernel<D, kernel::hybrid::PushMode::MomentsOnly>(ions, ctx, EB, aux, metric, 1);
    const auto fused = field_totals<D, 6, 4>(aux);

    // output V moment (mass-weighted) at NGP, so nothing spills into ghosts
    auto vbuff = make_field<D, 3>(nx, "vbuff");
    {
      auto scatter = Kokkos::Experimental::create_scatter_view(vbuff);
      Kokkos::parallel_for(
        "OutputMomentV",
        ions.rangeActiveParticles(),
        kernel::ParticleMoments_kernel<SimEngine::HYBRID, metric_t<D>, FldsID::V, 3>(
          { 1 },
          scatter,
          0,
          ions,
          true,
          metric,
          {},
          nx,
          inv_n0,
          0u,
          OutputSmoothingType::SPLINE,
          static_cast<real_t>(inv_c2)));
      Kokkos::Experimental::contribute(vbuff, scatter);
      Kokkos::fence("V moment");
    }
    const auto output = field_totals<D, 3, 1>(vbuff);

    double w_sum { 0.0 };
    for (const auto& wq : w) {
      w_sum += static_cast<double>(wq);
    }
    const double ub { static_cast<double>(static_cast<real_t>(u_beam)) };
    const double u3[3] { ub, 0.0, 0.0 };
    const double v_beam { ub / gamma_of(u3, inv_c2) };
    const double dV { cell * cell };
    const double N_exp { static_cast<double>(charge) *
                         static_cast<double>(inv_n0) * w_sum / dV };
    const double eps { single_prec ? 2.0e-5 : 1.0e-12 };
    std::cerr << "hybrid_pusher[deposit u=" << u_beam << " c=" << c_light
              << "] V/N = " << fused[0] / fused[3] << " (u/gamma = " << v_beam
              << ", u = " << ub << ")\n";
    errorIf(rel(fused[3], N_exp) > eps,
            "hybrid_pusher: deposited N is not sum(q w)/dV");
    errorIf(rel(fused[0], v_beam * N_exp, N_exp) > eps,
            "hybrid_pusher: deposited V is not q w u/gamma: V/N must be the "
            "bulk 3-velocity");
    errorIf(fused[1] != 0.0 or fused[2] != 0.0,
            "hybrid_pusher: transverse V must vanish for a beam along x1");
    const double Vm_exp { static_cast<double>(mass) * v_beam *
                          static_cast<double>(inv_n0) * w_sum / dV };
    errorIf(rel(output[0], Vm_exp, Vm_exp + 1.0) > eps,
            "hybrid_pusher: the output V moment is not m u/gamma");
  }

  // ......................................................................
  // 7. stress-energy, bulk-velocity and spectra kernels (HYBRID branches)
  // ......................................................................
  void test_diagnostics(double inv_c2) {
    constexpr auto     D  = Dim::_2D;
    constexpr ncells_t nx = 8u;
    const float        mass { 1.3f };
    const double       m { static_cast<double>(mass) };
    const std::string  label { "[diagnostics inv_c2=" + std::to_string(inv_c2) +
                              "] " };

    std::vector<State> st {
      State { { 1.5, 2.5, 0.0 },  { 2.0, -1.0, 0.5 } },
      State { { 4.5, 4.5, 0.0 }, { -0.3, 3.5, -2.0 } },
      State { { 6.5, 1.5, 0.0 },   { 0.0, 0.0, 6.9 } },
      State { { 3.5, 6.5, 0.0 },  { 0.25, 0.5, 0.0 } },
    };
    const int np { static_cast<int>(st.size()) };
    auto      ions = make_ions<D>(np, mass, 1.0f);
    load_states<D>(ions, st, std::vector<real_t>(np, ONE));
    round_like_storage(st, 2);
    const auto metric = make_metric<D>(nx);

    // analytic per-particle quantities
    auto T_exp = [&](int a, int b) {
      double sum { 0.0 };
      for (const auto& s : st) {
        const double g { gamma_of(s.u, inv_c2) };
        const double u2 { s.u[0] * s.u[0] + s.u[1] * s.u[1] + s.u[2] * s.u[2] };
        if (a == 0 and b == 0) {
          sum += m * (1.0 + u2 / (g + 1.0));
        } else if (a == 0 or b == 0) {
          sum += m * s.u[std::max(a, b) - 1];
        } else {
          sum += m * s.u[a - 1] * s.u[b - 1] / g;
        }
      }
      return sum;
    };
    const double tol { single_prec ? 2.0e-6 : 1.0e-13 };

    for (int a { 0 }; a < 4; ++a) {
      for (int b { 0 }; b < 4; ++b) {
        const std::vector<uint8_t> comps { static_cast<uint8_t>(a),
                                           static_cast<uint8_t>(b) };
        real_t                     stats { ZERO };
        Kokkos::parallel_reduce(
          "StatsT",
          ions.rangeActiveParticles(),
          kernel::ReducedParticleMoments_kernel<SimEngine::HYBRID, metric_t<D>, StatsID::T>(
            comps,
            ions,
            false,
            metric,
            static_cast<real_t>(inv_c2)),
          stats);

        auto tbuff = make_field<D, 3>(nx, "tbuff");
        {
          auto scatter = Kokkos::Experimental::create_scatter_view(tbuff);
          Kokkos::parallel_for(
            "OutputMomentT",
            ions.rangeActiveParticles(),
            kernel::ParticleMoments_kernel<SimEngine::HYBRID, metric_t<D>, FldsID::T, 3>(
              comps,
              scatter,
              0,
              ions,
              false,
              metric,
              {},
              nx,
              ONE,
              0u,
              OutputSmoothingType::SPLINE,
              static_cast<real_t>(inv_c2)));
          Kokkos::Experimental::contribute(tbuff, scatter);
          Kokkos::fence("T moment");
        }
        const double field { field_totals<D, 3, 1>(tbuff)[0] };
        const double expect { T_exp(a, b) };
        errorIf(rel(static_cast<double>(stats), expect) > tol,
                "hybrid_pusher" + label + "stats T" + std::to_string(a) +
                  std::to_string(b) + " = " + std::to_string(stats) +
                  ", expected " + std::to_string(expect));
        errorIf(rel(field, expect) > tol,
                "hybrid_pusher" + label + "field moment T" + std::to_string(a) +
                  std::to_string(b) + " = " + std::to_string(field) +
                  ", expected " + std::to_string(expect));
      }
    }

    // bulk 3-velocity moment: m u^c/gamma, and m |u|/gamma for c1 = 0
    for (int c { 0 }; c < 4; ++c) {
      auto vbuff = make_field<D, 3>(nx, "vbuff");
      {
        auto scatter = Kokkos::Experimental::create_scatter_view(vbuff);
        Kokkos::parallel_for(
          "OutputMomentV",
          ions.rangeActiveParticles(),
          kernel::ParticleMoments_kernel<SimEngine::HYBRID, metric_t<D>, FldsID::V, 3>(
            { static_cast<uint8_t>(c) },
            scatter,
            0,
            ions,
            false,
            metric,
            {},
            nx,
            ONE,
            0u,
            OutputSmoothingType::SPLINE,
            static_cast<real_t>(inv_c2)));
        Kokkos::Experimental::contribute(vbuff, scatter);
        Kokkos::fence("V moment");
      }
      double expect { 0.0 };
      for (const auto& s : st) {
        const double g { gamma_of(s.u, inv_c2) };
        expect += (c == 0) ? m *
                               std::sqrt(s.u[0] * s.u[0] + s.u[1] * s.u[1] +
                                         s.u[2] * s.u[2]) /
                               g
                           : m * s.u[c - 1] / g;
      }
      const double got { field_totals<D, 3, 1>(vbuff)[0] };
      errorIf(rel(got, expect) > tol,
              "hybrid_pusher" + label + "V" + std::to_string(c) + " = " +
                std::to_string(got) + ", expected " + std::to_string(expect));
    }

    // spectra: kinetic energy per unit mass (gamma - 1) c^2 = u^2/(gamma + 1),
    // in linear bins of width 0.5 over [0, 40)
    const std::size_t nbins { 80 };
    const kernel::EnergyBinning binning { ZERO, static_cast<real_t>(40.0), false, nbins };
    array_t<real_t*> dn { "dn", nbins };
    {
      auto scatter = Kokkos::Experimental::create_scatter_view(dn);
      Kokkos::parallel_for(
        "Spectra",
        ions.rangeActiveParticles(),
        kernel::ParticleDistribution_kernel<SimEngine::HYBRID, metric_t<D>> {
          ions,
          scatter,
          binning,
          metric,
          static_cast<real_t>(inv_c2) });
      Kokkos::Experimental::contribute(dn, scatter);
      Kokkos::fence("spectra");
    }
    const auto          hist = to_host(dn);
    std::vector<real_t> hist_exp(nbins, ZERO);
    for (const auto& s : st) {
      const double g { gamma_of(s.u, inv_c2) };
      const double u2 { s.u[0] * s.u[0] + s.u[1] * s.u[1] + s.u[2] * s.u[2] };
      const double en { u2 / (g + 1.0) };
      const auto bin  = std::min(static_cast<std::size_t>(en / 0.5), nbins - 1);
      hist_exp[bin]  += ONE;
    }
    errorIf(hist != hist_exp,
            "hybrid_pusher" + label + "spectra energies are not u^2/(gamma + 1)");
  }

} // namespace

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);
  try {
    // non-relativistic limit
    test_push_reference(std::numeric_limits<double>::infinity());
    test_free_streaming<Dim::_1D>(0.0);
    test_free_streaming<Dim::_2D>(0.0);
    test_free_streaming<Dim::_3D>(0.0);
    test_diagnostics(0.0);
    // finite speed of light (c in code velocity units, != 1 on purpose)
    test_push_reference(6.0);
    test_free_streaming<Dim::_1D>(1.0 / 16.0);
    test_free_streaming<Dim::_2D>(1.0 / 16.0);
    test_free_streaming<Dim::_3D>(1.0 / 16.0);
    test_gyration(6.0, 3.0);  // gamma ~ 2.24
    test_gyration(30.0, 3.0); // gamma ~ 10.05
    test_gyrofrequency_scaling(3.0);
    test_convergence_order(2.0);
    test_hyperbolic_motion(2.0);
    test_deposit_beam(3.0, 1.5);
    test_deposit_beam(0.0, 1.5);
    test_diagnostics(0.25);
  } catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
