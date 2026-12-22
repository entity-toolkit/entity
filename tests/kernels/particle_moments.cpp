#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/comparators.h"
#include "utils/formatting.h"
#include "utils/numeric.h"

#include "metrics/minkowski.h"

#include "framework/containers/particles.h"
#include "kernels/deposition/moments/functors.h"
#include "kernels/deposition/moments/kernel.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ntt;
using namespace metric;
namespace km = kernel::moments;

void errorIf(bool condition, const std::string& message) {
  if (condition) {
    throw std::runtime_error(message);
  }
}

template <typename T>
void put_value(array_t<T*>& arr, T v, prtlidx_t p) {
  auto h = Kokkos::create_mirror_view(arr);
  Kokkos::deep_copy(h, arr);
  h(p) = v;
  Kokkos::deep_copy(arr, h);
}

inline static constexpr auto epsilon = std::numeric_limits<real_t>::epsilon();

// sums the single-component moment `MF` over the first `npart` particles
template <MetricClass M, km::MomentFunctor MF>
auto reduce(const MF& functor, const M& metric, npart_t npart) -> real_t {
  real_t sum = ZERO;
  Kokkos::parallel_reduce("ReduceMoment",
                          npart,
                          km::Reduce_kernel<M, MF>(functor, metric, false),
                          sum);
  return sum;
}

template <SimEngine::type S, typename M>
void testParticleMoments(const std::vector<ncells_t>&         res,
                         const boundaries_t<real_t>&          ext,
                         const std::map<std::string, real_t>& params = {},
                         const real_t                         acc    = ONE) {
  static_assert(M::Dim == 2);
  errorIf(res.size() != M::Dim, "res.size() != M::Dim");

  boundaries_t<real_t> extent;
  if constexpr (M::CoordType == Coord::Cartesian) {
    extent = ext;
  } else {
    extent = {
      ext[0],
      { ZERO, constant::PI }
    };
  }

  M metric { res, extent, params };

  const auto nx1 = res[0];
  const auto nx2 = res[1];

  // T^00, T^01, T^02, T^03
  constexpr std::uint8_t NT = 4;

  ndfield_t<Dim::_2D, NT> buff { "buff", nx1 + 2 * N_GHOSTS, nx2 + 2 * N_GHOSTS };
  Particles<M::Dim, M::CoordType> particles { 1u,
                                              "test",
                                              1.0f,
                                              1.0f,
                                              10,
                                              0,
                                              0,
                                              ParticlePusher::NONE,
                                              false,
                                              RadiativeDrag::NONE,
                                              EmissionType::NONE,
                                              0,
                                              0 };
  const npart_t                   npart = 10;

  // two alive particles (#0 and #4) with |u|^2 = 14, i.e., gamma^2 = 15; the
  // rest are dead (tag defaults to 0)
  put_value<int>(particles.i1, 5, 0);
  put_value<int>(particles.i2, 4, 0);
  put_value<prtldx_t>(particles.dx1, static_cast<prtldx_t>(0.15), 0);
  put_value<prtldx_t>(particles.dx2, static_cast<prtldx_t>(0.85), 0);
  put_value<real_t>(particles.ux1, static_cast<real_t>(1.0), 0);
  put_value<real_t>(particles.ux2, static_cast<real_t>(-2.0), 0);
  put_value<real_t>(particles.ux3, static_cast<real_t>(3.0), 0);
  put_value<short>(particles.tag, ParticleTag::alive, 0);
  put_value<real_t>(particles.weight, 1.0, 0);

  put_value<int>(particles.i1, 2, 4);
  put_value<int>(particles.i2, 2, 4);
  put_value<prtldx_t>(particles.dx1, static_cast<prtldx_t>(0.22), 4);
  put_value<prtldx_t>(particles.dx2, static_cast<prtldx_t>(0.55), 4);
  put_value<real_t>(particles.ux1, static_cast<real_t>(-3.0), 4);
  put_value<real_t>(particles.ux2, static_cast<real_t>(2.0), 4);
  put_value<real_t>(particles.ux3, static_cast<real_t>(-1.0), 4);
  put_value<short>(particles.tag, ParticleTag::alive, 4);
  put_value<real_t>(particles.weight, 1.0, 4);

  auto boundaries = boundaries_t<FldsBC> {};
  if constexpr (M::CoordType != Coord::Cartesian) {
    boundaries = {
      { FldsBC::CUSTOM, FldsBC::CUSTOM },
      {   FldsBC::AXIS,   FldsBC::AXIS }
    };
  }

  using T_t = km::StressEnergy<S, M, NT>;
  const T_t t_functor { particles,
                        metric,
                        { { { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 } } } };
  const km::DepositOptions opts { .inv_n0          = ONE,
                                  .use_weights     = false,
                                  .smoothing_order = 1,
                                  .smoothing_method = OutputSmoothingType::SPLINE };

  auto scatter_buff = Kokkos::Experimental::create_scatter_view(buff);
  Kokkos::parallel_for("DepositMoment",
                       npart,
                       km::Deposit_kernel<M, NT, T_t>(t_functor,
                                                      scatter_buff,
                                                      { 0, 1, 2, 3 },
                                                      metric,
                                                      boundaries,
                                                      nx2,
                                                      opts));
  Kokkos::Experimental::contribute(buff, scatter_buff);

  const auto n           = reduce<M>(km::Number { particles }, metric, npart);
  const auto npart_alive = reduce<M>(km::Nppc { particles }, metric, npart);
  const auto rho         = reduce<M>(km::Rho { particles }, metric, npart);
  const auto charge      = reduce<M>(km::Charge { particles }, metric, npart);
  const auto t00         = reduce<M>(
    km::StressEnergy<S, M, 1> { particles, metric, { { { 0, 0 } } } },
    metric,
    npart);

  auto i1_h = Kokkos::create_mirror_view(particles.i1);
  auto i2_h = Kokkos::create_mirror_view(particles.i2);
  Kokkos::deep_copy(i1_h, particles.i1);
  Kokkos::deep_copy(i2_h, particles.i2);

  const auto h1 = metric.sqrt_det_h({ static_cast<real_t>(i1_h(0)) + HALF,
                                      static_cast<real_t>(i2_h(0)) + HALF });
  const auto h2 = metric.sqrt_det_h({ static_cast<real_t>(i1_h(4)) + HALF,
                                      static_cast<real_t>(i2_h(4)) + HALF });

  const auto check = [&](const std::string& what, real_t actual, real_t expected) {
    errorIf(not cmp::AlmostEqual_host(actual, expected, epsilon * acc),
            fmt::format("wrong %s %.12e %.12e for %dD %s",
                        what.c_str(),
                        actual,
                        expected,
                        metric.Dim,
                        metric.Label));
  };

  {
    // the smoothing spreads particle #4 (i1 = 2) over the active cells i1 =
    // 1..3, and particle #0 (i1 = 5) over i1 = 4..6: sum each over its cells
    auto buff_h = Kokkos::create_mirror_view(buff);
    Kokkos::deep_copy(buff_h, buff);
    real_t T0[2][NT] { { ZERO } };
    for (auto idx1 = 0u; idx1 < nx1 + 2 * N_GHOSTS; ++idx1) {
      const auto prtl = (static_cast<int>(idx1) - static_cast<int>(N_GHOSTS) < 4)
                          ? 1
                          : 0;
      const auto h = (prtl == 0) ? h1 : h2;
      for (auto idx2 = 0u; idx2 < nx2 + 2 * N_GHOSTS; ++idx2) {
        for (auto c = 0u; c < NT; ++c) {
          T0[prtl][c] += buff_h(idx1, idx2, c) * h;
        }
      }
    }

    const auto   gamma = static_cast<real_t>(math::sqrt(15.0));
    // T^{0mu} = m u^mu, with m = 1
    const real_t T0_expect[2][NT] {
      { gamma,  1.0, -2.0,  3.0 },
      { gamma, -3.0,  2.0, -1.0 }
    };
    for (auto prtl = 0u; prtl < 2; ++prtl) {
      for (auto c = 0u; c < NT; ++c) {
        check(fmt::format("deposited T0%u of particle #%u", c, prtl * 4),
              T0[prtl][c],
              T0_expect[prtl][c]);
      }
    }

    // m = q = 1 and unit weights
    check("n reduction", n, 2.0);
    check("npart reduction", npart_alive, 2.0);
    check("rho reduction", rho, 2.0);
    check("charge reduction", charge, 2.0);
    check("t00 reduction", t00, TWO * gamma);
  }
}

auto main(int argc, char* argv[]) -> int {
  GlobalInitialize(argc, argv);

  try {
    using namespace ntt;

    testParticleMoments<SimEngine::SRPIC, Minkowski<Dim::_2D>>(
      {
        10,
        10
    },
      { { 0.0, 10.0 }, { 0.0, 10.0 } },
      {},
      10);

  } catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }
  GlobalFinalize();
  return 0;
}
