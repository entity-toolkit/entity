#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/policies.h"
#include "utils/error.h"
#include "utils/formatting.h"
#include "utils/numeric.h"
#include "utils/plog.h"

#include "metrics/minkowski.h"

#include "framework/containers/particles.h"
#include "kernels/pushers/context.h"
#include "kernels/pushers/sr.hpp"
#include "kernels/pushers/sr_policies.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>
#include <plog/Appenders/ColorConsoleAppender.h>
#include <plog/Appenders/RollingFileAppender.h>
#include <plog/Formatters/TxtFormatter.h>
#include <plog/Init.h>
#include <plog/Log.h>
#include <plog/Severity.h>

#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

using namespace ntt;
using namespace metric;

void check_value(unsigned int       t,
                 real_t             target,
                 real_t             value,
                 real_t             eps,
                 const std::string& msg) {
  const auto msg_ = fmt::format("%s: %e != %e @ %u", msg.c_str(), target, value, t);
  const auto diff = math::abs(target - value);
  const auto sum  = HALF * (math::abs(target) + math::abs(value));
  raise::ErrorIf(((sum > eps) and (diff / sum > eps)) or
                   ((sum <= eps) and (diff > eps / 10.0)),
                 msg_ + ' ' + fmt::format("%.12e, %.12e", diff, sum),
                 HERE);
}

template <typename T>
void put_value(array_t<T*>& arr, T v, prtlidx_t p) {
  auto h = Kokkos::create_mirror_view(arr);
  Kokkos::deep_copy(h, arr);
  h(p) = v;
  Kokkos::deep_copy(arr, h);
}

// per-particle weight given to the two test particles; the indexed force
// setter reads it back from the particle arrays and scales the force by it
auto weight_of(prtlidx_t p) -> real_t {
  return (p == 0) ? ONE : TWO;
}

// force setter depending only on the position
struct Force {
  Force(real_t force) : force { force } {}

  Inline auto fx1(const coord_t<Dim::_3D>&) const -> real_t {
    return force * math::sin(ONE) * math::sin(ONE);
  }

  Inline auto fx2(const coord_t<Dim::_3D>&) const -> real_t {
    return force * math::sin(ONE) * math::cos(ONE);
  }

  Inline auto fx3(const coord_t<Dim::_3D>&) const -> real_t {
    return force * math::cos(ONE);
  }

private:
  const real_t force;
};

// force setter carrying its own copy of the particle arrays and reading
// per-particle properties through the particle index
struct IndexedForce {
  IndexedForce(real_t force, const ParticleArrays& prtls)
    : force { force }
    , prtls { prtls } {}

  Inline auto fx1(const coord_t<Dim::_3D>&, prtlidx_t p) const -> real_t {
    return prtls.weight(p) * force * math::sin(ONE) * math::sin(ONE);
  }

  Inline auto fx2(const coord_t<Dim::_3D>&, prtlidx_t p) const -> real_t {
    return prtls.weight(p) * force * math::sin(ONE) * math::cos(ONE);
  }

  Inline auto fx3(const coord_t<Dim::_3D>&, prtlidx_t p) const -> real_t {
    return prtls.weight(p) * force * math::cos(ONE);
  }

private:
  const real_t         force;
  const ParticleArrays prtls;
};

template <SimEngine::type S, typename M, bool Indexed>
void testPusher(const std::vector<ncells_t>& res) {
  static_assert(M::Dim == 3);
  raise::ErrorIf(res.size() != M::Dim, "res.size() != M::Dim", HERE);

  M metric {
    res,
    { { 0.0, static_cast<real_t>(res[0]) },
      { 0.0, static_cast<real_t>(res[1]) },
      { 0.0, static_cast<real_t>(res[2]) } },
    {}
  };

  const auto nx1 = static_cast<int>(res[0]);
  const auto nx2 = static_cast<int>(res[1]);
  const auto nx3 = static_cast<int>(res[2]);

  const auto range_ext = CreateRangePolicy<Dim::_3D>(
    { 0, 0, 0 },
    { res[0] + 2 * N_GHOSTS, res[1] + 2 * N_GHOSTS, res[2] + 2 * N_GHOSTS });

  auto emfield = ndfield_t<Dim::_3D, 6> { "emfield",
                                          res[0] + 2 * N_GHOSTS,
                                          res[1] + 2 * N_GHOSTS,
                                          res[2] + 2 * N_GHOSTS };

  const real_t x1_0 = 1.15, x2_0 = 1.85, x3_0 = 1.25;
  const real_t ux1_0 = 0.02, ux2_0 = -0.2, ux3_0 = 0.1;
  // const real_t gamma_0 = math::sqrt(ONE + NORM_SQR(ux1_0, ux2_0, ux3_0));
  const real_t omegaB0 = 1.0;
  const real_t dt      = 0.01;
  const real_t f_mag   = 0.01;

  Kokkos::parallel_for(
    "init 3D",
    range_ext,
    Lambda(cellidx_t i1, cellidx_t i2, cellidx_t i3) {
      emfield(i1, i2, i3, em::ex1) = ZERO;
      emfield(i1, i2, i3, em::ex2) = ZERO;
      emfield(i1, i2, i3, em::ex3) = ZERO;
      emfield(i1, i2, i3, em::bx1) = ZERO;
      emfield(i1, i2, i3, em::bx2) = ZERO;
      emfield(i1, i2, i3, em::bx3) = ZERO;
    });

  array_t<int*>      i1 { "i1", 2 };
  array_t<int*>      i2 { "i2", 2 };
  array_t<int*>      i3 { "i3", 2 };
  array_t<int*>      i1_prev { "i1_prev", 2 };
  array_t<int*>      i2_prev { "i2_prev", 2 };
  array_t<int*>      i3_prev { "i3_prev", 2 };
  array_t<prtldx_t*> dx1 { "dx1", 2 };
  array_t<prtldx_t*> dx2 { "dx2", 2 };
  array_t<prtldx_t*> dx3 { "dx3", 2 };
  array_t<prtldx_t*> dx1_prev { "dx1_prev", 2 };
  array_t<prtldx_t*> dx2_prev { "dx2_prev", 2 };
  array_t<prtldx_t*> dx3_prev { "dx3_prev", 2 };
  array_t<real_t*>   ux1 { "ux1", 2 };
  array_t<real_t*>   ux2 { "ux2", 2 };
  array_t<real_t*>   ux3 { "ux3", 2 };
  array_t<real_t*>   phi { "phi", 2 };
  array_t<real_t*>   weight { "weight", 2 };
  array_t<short*>    tag { "tag", 2 };

  put_value<int>(i1, static_cast<int>(x1_0), 0);
  put_value<int>(i2, static_cast<int>(x2_0), 0);
  put_value<int>(i3, static_cast<int>(x3_0), 0);
  put_value<prtldx_t>(dx1, (prtldx_t)(x1_0 - math::floor(x1_0)), 0);
  put_value<prtldx_t>(dx2, (prtldx_t)(x2_0 - math::floor(x2_0)), 0);
  put_value<prtldx_t>(dx3, (prtldx_t)(x3_0 - math::floor(x3_0)), 0);
  put_value<real_t>(ux1, ux1_0, 0);
  put_value<real_t>(ux2, ux2_0, 0);
  put_value<real_t>(ux3, ux3_0, 0);
  put_value<real_t>(weight, weight_of(0), 0);
  put_value<short>(tag, ParticleTag::alive, 0);

  put_value<int>(i1, static_cast<int>(x1_0), 1);
  put_value<int>(i2, static_cast<int>(x2_0), 1);
  put_value<int>(i3, static_cast<int>(x3_0), 1);
  put_value<prtldx_t>(dx1, (prtldx_t)(x1_0 - math::floor(x1_0)), 1);
  put_value<prtldx_t>(dx2, (prtldx_t)(x2_0 - math::floor(x2_0)), 1);
  put_value<prtldx_t>(dx3, (prtldx_t)(x3_0 - math::floor(x3_0)), 1);
  put_value<real_t>(ux1, -ux1_0, 1);
  put_value<real_t>(ux2, -ux2_0, 1);
  put_value<real_t>(ux3, -ux3_0, 1);
  put_value<real_t>(weight, weight_of(1), 1);
  put_value<short>(tag, ParticleTag::alive, 1);

  const real_t eps = std::is_same_v<real_t, float> ? 1e-4 : 1e-6;

  static plog::RollingFileAppender<plog::NttInfoFormatter> file_appender(
    "pusher_log.csv");
  plog::init(plog::verbose, &file_appender);
  PLOGD << "t,i1,i2,i3,dx1,dx2,dx3,ux1,ux2,ux3";

  const auto boundaries = kernel::sr::PusherBoundaries<M::Dim> {
    { { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
     { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
     { PrtlBC::PERIODIC, PrtlBC::PERIODIC } }
  };

  ntt::ParticleArrays pusher_arrays { 1u };
  pusher_arrays.i1       = i1;
  pusher_arrays.i2       = i2;
  pusher_arrays.i3       = i3;
  pusher_arrays.i1_prev  = i1_prev;
  pusher_arrays.i2_prev  = i2_prev;
  pusher_arrays.i3_prev  = i3_prev;
  pusher_arrays.dx1      = dx1;
  pusher_arrays.dx2      = dx2;
  pusher_arrays.dx3      = dx3;
  pusher_arrays.dx1_prev = dx1_prev;
  pusher_arrays.dx2_prev = dx2_prev;
  pusher_arrays.dx3_prev = dx3_prev;
  pusher_arrays.ux1      = ux1;
  pusher_arrays.ux2      = ux2;
  pusher_arrays.ux3      = ux3;
  pusher_arrays.phi      = phi;
  pusher_arrays.weight   = weight;
  pusher_arrays.tag      = tag;

  using ext_force_t    = std::conditional_t<Indexed, IndexedForce, Force>;
  const auto ext_force = [&]() -> ext_force_t {
    if constexpr (Indexed) {
      return { f_mag, pusher_arrays };
    } else {
      return { f_mag };
    }
  }();

  const auto pusher_policy =
    ::kernel::sr::PusherPolicy<Minkowski<Dim::_3D>,
                               ::traits::emission::NoPolicy_t,
                               ::traits::custom_prtl_update::NoPolicy_t,
                               decltype(ext_force),
                               false> { {}, {}, ext_force };

  for (auto t { 0u }; t < 100; ++t) {
    const real_t time = static_cast<real_t>(t) * dt;

    Kokkos::parallel_for(
      "pusher",
      CreateRangePolicy<Dim::_1D>({ 0 }, { 2 }),
      kernel::sr::Pusher_kernel<Minkowski<Dim::_3D>, decltype(pusher_policy)>(
        { 1u, ParticlePusher::BORIS, RadiativeDrag::NONE, 1.f, 1.f, time, dt, omegaB0, nx1, nx2, nx3 },
        boundaries,
        pusher_arrays,
        emfield,
        metric,
        pusher_policy));

    auto i1_prev_ = Kokkos::create_mirror_view(i1_prev);
    auto i2_prev_ = Kokkos::create_mirror_view(i2_prev);
    auto i3_prev_ = Kokkos::create_mirror_view(i3_prev);
    auto i1_      = Kokkos::create_mirror_view(i1);
    auto i2_      = Kokkos::create_mirror_view(i2);
    auto i3_      = Kokkos::create_mirror_view(i3);
    Kokkos::deep_copy(i1_prev_, i1_prev);
    Kokkos::deep_copy(i2_prev_, i2_prev);
    Kokkos::deep_copy(i3_prev_, i3_prev);
    Kokkos::deep_copy(i1_, i1);
    Kokkos::deep_copy(i2_, i2);
    Kokkos::deep_copy(i3_, i3);

    auto dx1_prev_ = Kokkos::create_mirror_view(dx1_prev);
    auto dx2_prev_ = Kokkos::create_mirror_view(dx2_prev);
    auto dx3_prev_ = Kokkos::create_mirror_view(dx3_prev);
    auto dx1_      = Kokkos::create_mirror_view(dx1);
    auto dx2_      = Kokkos::create_mirror_view(dx2);
    auto dx3_      = Kokkos::create_mirror_view(dx3);
    auto ux1_      = Kokkos::create_mirror_view(ux1);
    auto ux2_      = Kokkos::create_mirror_view(ux2);
    auto ux3_      = Kokkos::create_mirror_view(ux3);
    Kokkos::deep_copy(dx1_prev_, dx1_prev);
    Kokkos::deep_copy(dx2_prev_, dx2_prev);
    Kokkos::deep_copy(dx3_prev_, dx3_prev);
    Kokkos::deep_copy(dx1_, dx1);
    Kokkos::deep_copy(dx2_, dx2);
    Kokkos::deep_copy(dx3_, dx3);
    Kokkos::deep_copy(ux1_, ux1);
    Kokkos::deep_copy(ux2_, ux2);
    Kokkos::deep_copy(ux3_, ux3);

    PLOGD.printf("%e,%d,%d,%d,%e,%e,%e,%e,%e,%e",
                 time,
                 i1_(1),
                 i2_(1),
                 i3_(1),
                 dx1_(1),
                 dx2_(1),
                 dx3_(1),
                 ux1_(1),
                 ux2_(1),
                 ux3_(1));

    // the indexed setter scales the force by the particle weight
    const real_t scale_0 = Indexed ? weight_of(0) : ONE;
    const real_t scale_1 = Indexed ? weight_of(1) : ONE;

    {
      const real_t f = (time + dt) * f_mag * scale_0;

      const real_t ux1_expect = ux1_0 + f * std::sin(ONE) * std::sin(ONE);
      const real_t ux2_expect = ux2_0 + f * std::sin(ONE) * std::cos(ONE);
      const real_t ux3_expect = ux3_0 + f * std::cos(ONE);

      check_value(t, ux1_(0), ux1_expect, eps, "Particle #1 ux1");
      check_value(t, ux2_(0), ux2_expect, eps, "Particle #1 ux2");
      check_value(t, ux3_(0), ux3_expect, eps, "Particle #1 ux3");
    }

    {
      const real_t f = (time + dt) * f_mag * scale_1;

      const real_t ux1_expect = -ux1_0 + f * std::sin(ONE) * std::sin(ONE);
      const real_t ux2_expect = -ux2_0 + f * std::sin(ONE) * std::cos(ONE);
      const real_t ux3_expect = -ux3_0 + f * std::cos(ONE);

      check_value(t, ux1_(1), ux1_expect, eps, "Particle #2 ux1");
      check_value(t, ux2_(1), ux2_expect, eps, "Particle #2 ux2");
      check_value(t, ux3_(1), ux3_expect, eps, "Particle #2 ux3");
    }
  }
}

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);

  try {
    using namespace ntt;

    testPusher<SimEngine::SRPIC, Minkowski<Dim::_3D>, false>({ 10, 10, 10 });
    testPusher<SimEngine::SRPIC, Minkowski<Dim::_3D>, true>({ 10, 10, 10 });

  } catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
