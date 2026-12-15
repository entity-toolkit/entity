#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/comparators.h"
#include "utils/numeric.h"

#include "metrics/kerr_schild.h"
#include "metrics/kerr_schild_0.h"
#include "metrics/minkowski.h"
#include "metrics/qkerr_schild.h"
#include "metrics/qspherical.h"
#include "metrics/spherical.h"

#include "framework/containers/particles.h"
#include "kernels/deposition/currents/global.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

void errorIf(bool condition, const std::string& message) {
  if (condition) {
    throw std::runtime_error(message);
  }
}

Inline auto equal(real_t a, real_t b, const char* msg, real_t eps) -> bool {
  if ((a - b) >= eps * math::max(math::fabs(a), math::fabs(b))) {
    Kokkos::printf("%.12e != %.12e %s\n", a, b, msg);
    Kokkos::printf("%.12e >= %.12e %s\n",
                   a - b,
                   eps * math::max(math::fabs(a), math::fabs(b)),
                   msg);
    return false;
  }
  return true;
}

template <typename T>
void put_value(const array_t<T*>& arr, T value, int i) {
  auto arr_h = Kokkos::create_mirror_view(arr);
  arr_h(i)   = value;
  Kokkos::deep_copy(arr, arr_h);
}

template <typename M, ntt::SimEngine::type S, unsigned short O>
void testDeposit(const std::vector<ncells_t>&         res,
                 const boundaries_t<real_t>&          ext,
                 const std::map<std::string, real_t>& params,
                 const real_t                         eps) {
  static_assert(M::Dim == 2);
  errorIf(res.size() != M::Dim, "res.size() != M::Dim");
  using namespace ntt;

  auto extents = ext; // NOLINT(performance-unnecessary-copy-initialization)
  if constexpr (M::CoordType != Coord::Cartesian) {
    extents.emplace_back(ZERO, static_cast<real_t>(constant::PI));
  }

  M metric { res, extents, params };

  const auto nx1 = res[0];
  const auto nx2 = res[1];

  ndfield_t<M::Dim, 3> J { "J", nx1 + 2 * N_GHOSTS, nx2 + 2 * N_GHOSTS };
  array_t<int*>        i1 { "i1", 10 };
  array_t<int*>        i2 { "i2", 10 };
  array_t<int*>        i3 { "i3", 10 };
  array_t<int*>        i1_prev { "i1_prev", 10 };
  array_t<int*>        i2_prev { "i2_prev", 10 };
  array_t<int*>        i3_prev { "i3_prev", 10 };
  array_t<prtldx_t*>   dx1 { "dx1", 10 };
  array_t<prtldx_t*>   dx2 { "dx2", 10 };
  array_t<prtldx_t*>   dx3 { "dx3", 10 };
  array_t<prtldx_t*>   dx1_prev { "dx1_prev", 10 };
  array_t<prtldx_t*>   dx2_prev { "dx2_prev", 10 };
  array_t<prtldx_t*>   dx3_prev { "dx3_prev", 10 };
  array_t<real_t*>     ux1 { "ux1", 10 };
  array_t<real_t*>     ux2 { "ux2", 10 };
  array_t<real_t*>     ux3 { "ux3", 10 };
  array_t<real_t*>     phi { "phi", 10 };
  array_t<real_t*>     weight { "weight", 10 };
  array_t<short*>      tag { "tag", 10 };
  const real_t         charge { 1.0 }, inv_dt { 1.0 };

  const int    i0 = 25, j0 = 21;
  const int    i0f = 24, j0f = 20;
  const real_t uz = 2.5;

  // const prtldx_t dxi = 0.53, dxf = 0.47;
  // const prtldx_t dyi = 0.34, dyf = 0.52;
  const prtldx_t dxi = 0.65, dxf = 0.99;
  const prtldx_t dyi = 0.65, dyf = 0.80;
  const real_t   xi = (real_t)i0 + (real_t)dxi, xf = (real_t)i0f + (real_t)dxf;
  const real_t   yi = (real_t)j0 + (real_t)dyi, yf = (real_t)j0f + (real_t)dyf;

  const real_t xr = HALF * (xi + xf);
  const real_t yr = HALF * (yi + yf);

  const real_t Wx1 = HALF * (xi + xr) - (real_t)i0;
  const real_t Wx2 = HALF * (xf + xr) - (real_t)i0;

  const real_t Wy1 = HALF * (yi + yr) - (real_t)j0;
  const real_t Wy2 = HALF * (yf + yr) - (real_t)j0;

  const real_t Fx1 = (xr - xi);
  const real_t Fx2 = (xf - xr);

  const real_t Fy1 = (yr - yi);
  const real_t Fy2 = (yf - yr);

  const real_t Fz1 = HALF * uz / math::sqrt(ONE + uz * uz);
  const real_t Fz2 = HALF * uz / math::sqrt(ONE + uz * uz);

  const real_t Jx1 = Fx1 * (1 - Wy1) + Fx2 * (1 - Wy2);
  const real_t Jx2 = Fx1 * Wy1 + Fx2 * Wy2;

  const real_t Jy1 = Fy1 * (1 - Wx1) + Fy2 * (1 - Wx2);
  const real_t Jy2 = Fy1 * Wx1 + Fy2 * Wx2;

  const real_t Jz = Fz1 * (1 - Wx1) * (1 - Wy1) + Fz1 * Wx1 * (1 - Wy1) +
                    Fz1 * (1 - Wx1) * Wy1 + Fz1 * Wx1 * Wy1 +
                    Fz2 * (1 - Wx2) * (1 - Wy2) + Fz2 * Wx2 * (1 - Wy2) +
                    Fz2 * (1 - Wx2) * Wy2 + Fz2 * Wx2 * Wy2;

  put_value<int>(i1, i0f, 0);
  put_value<int>(i2, j0f, 0);
  put_value<int>(i1_prev, i0, 0);
  put_value<int>(i2_prev, j0, 0);
  put_value<prtldx_t>(dx1, dxf, 0);
  put_value<prtldx_t>(dx2, dyf, 0);
  put_value<prtldx_t>(dx1_prev, dxi, 0);
  put_value<prtldx_t>(dx2_prev, dyi, 0);
  put_value<real_t>(ux1, ZERO, 0);
  put_value<real_t>(ux2, ZERO, 0);
  put_value<real_t>(ux3, uz, 0);
  put_value<real_t>(weight, 1.0, 0);
  put_value<short>(tag, ParticleTag::alive, 0);

  auto J_scat = Kokkos::Experimental::create_scatter_view(J);

  // The deposit kernel now takes a `ParticleArrays` SoA struct instead of
  // the individual per-component arrays. Pack the per-test arrays into one;
  // payload (pld_*) members stay default (unused here).
  ParticleArrays pa;
  pa.i1 = i1, pa.i2 = i2, pa.i3 = i3;
  pa.i1_prev = i1_prev, pa.i2_prev = i2_prev, pa.i3_prev = i3_prev;
  pa.dx1 = dx1, pa.dx2 = dx2, pa.dx3 = dx3;
  pa.dx1_prev = dx1_prev, pa.dx2_prev = dx2_prev, pa.dx3_prev = dx3_prev;
  pa.ux1 = ux1, pa.ux2 = ux2, pa.ux3 = ux3;
  pa.phi = phi, pa.weight = weight, pa.tag = tag;

  // clang-format off
  Kokkos::parallel_for("CurrentsDeposit", 10,
                       kernel::DepositCurrents_kernel<S, M, O>(J_scat,
                                                            pa,
                                                            metric, charge, inv_dt));
  // clang-format on

  Kokkos::Experimental::contribute(J, J_scat);

  const auto range = Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
    { N_GHOSTS, N_GHOSTS },
    { nx1 + N_GHOSTS, nx2 + N_GHOSTS });

  real_t SumDivJ = ZERO, SumJx = ZERO, SumJy = ZERO, SumJz = ZERO;
  Kokkos::parallel_reduce(
    "SumDivJ",
    range,
    Lambda(const int i, const int j, real_t& sum) {
      sum += J(i, j, cur::jx1) - J(i - 1, j, cur::jx1) + J(i, j, cur::jx2) -
             J(i, j - 1, cur::jx2);
    },
    SumDivJ);

  Kokkos::parallel_reduce(
    "SumJx",
    range,
    Lambda(const int i, const int j, real_t& sum) { sum += J(i, j, cur::jx1); },
    SumJx);

  Kokkos::parallel_reduce(
    "SumJy",
    range,
    Lambda(const int i, const int j, real_t& sum) { sum += J(i, j, cur::jx2); },
    SumJy);

  Kokkos::parallel_reduce(
    "SumJy",
    range,
    Lambda(const int i, const int j, real_t& sum) { sum += J(i, j, cur::jx3); },
    SumJz);

  // auto J_h = Kokkos::create_mirror_view(J);
  // Kokkos::deep_copy(J_h, J);

  if (not cmp::AlmostZero(SumDivJ)) {
    throw std::logic_error("DepositCurrents_kernel::SumDivJ != 0");
  }

  if (not equal(SumJx, Jx1 + Jx2, "DepositCurrents_kernel::SumJx", eps)) {
    throw std::logic_error("DepositCurrents_kernel::SumJx mismatch");
  }

  if (not equal(SumJy, Jy1 + Jy2, "DepositCurrents_kernel::SumJy", eps)) {
    throw std::logic_error("DepositCurrents_kernel::SumJy mismatch");
  }

  if constexpr (M::CoordType == Coord::Cartesian) {
    if (not equal(SumJz, Jz, "DepositCurrents_kernel::SumJz", eps)) {
      throw std::logic_error("DepositCurrents_kernel::SumJz mismatch");
    }
  }
}

template <unsigned short O>
void testDepositForShapeOrder() {
  using namespace ntt;
  using namespace metric;
  testDeposit<Minkowski<Dim::_2D>, SimEngine::SRPIC, O>(
    {
      50,
      50
  },
    { { 0.0, 55.0 }, { 0.0, 55.0 } },
    {},
    500);

  testDeposit<Spherical<Dim::_2D>, SimEngine::SRPIC, O>(
    {
      50,
      50
  },
    { { 1.0, 100.0 } },
    {},
    500);

  testDeposit<QSpherical<Dim::_2D>, SimEngine::SRPIC, O>(
    {
      50,
      50
  },
    { { 1.0, 100.0 } },
    { { "r0", 0.0 }, { "h", 0.25 } },
    500);

  testDeposit<KerrSchild<Dim::_2D>, SimEngine::GRPIC, O>(
    {
      50,
      50
  },
    { { 1.0, 100.0 } },
    { { "a", 0.9 } },
    500);

  testDeposit<QKerrSchild<Dim::_2D>, SimEngine::GRPIC, O>(
    {
      50,
      50
  },
    { { 1.0, 100.0 } },
    { { "r0", 0.0 }, { "h", 0.25 }, { "a", 0.9 } },
    500);

  testDeposit<KerrSchild0<Dim::_2D>, SimEngine::GRPIC, O>(
    {
      50,
      50
  },
    { { 1.0, 100.0 } },
    { { "a", 0.9 } },
    500);
}

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);
  try {

    testDepositForShapeOrder<0u>();
    testDepositForShapeOrder<1u>();
    testDepositForShapeOrder<2u>();
    testDepositForShapeOrder<3u>();
    testDepositForShapeOrder<4u>();
    testDepositForShapeOrder<5u>();
    testDepositForShapeOrder<6u>();
    testDepositForShapeOrder<7u>();
    testDepositForShapeOrder<8u>();
    testDepositForShapeOrder<9u>();
    testDepositForShapeOrder<10u>();
    testDepositForShapeOrder<11u>();

  } catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
