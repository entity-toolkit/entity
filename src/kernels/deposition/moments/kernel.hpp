/**
 * @file kernels/deposition/moments/kernel.hpp
 * @brief Generic kernels that deposit per-particle quantities onto the grid, or
 * sum them over the domain
 * @implements
 *   - kernel::moments::MomentFunctor (concept)
 *   - kernel::moments::DepositOptions
 *   - kernel::moments::Deposit_kernel<>
 *   - kernel::moments::Reduce_kernel<>
 *   - kernel::moments::NormalizeVectorByRho_kernel<>
 *   - kernel::moments::Normalize4VelocityByNorm_kernel<>
 *   - kernel::moments::Transform4VelocitySpatialToPhysical_kernel<>
 * @namespaces:
 *   - kernel::moments::
 */

#ifndef KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP
#define KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/comparators.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "framework/containers/particles.h"
#include "kernels/particle_shapes.hpp"

#include <Kokkos_Core.hpp>

#include <concepts>
#include <cstdint>

namespace kernel::moments {
  using namespace ntt;

  /**
   * @brief A moment functor computes what a single particle contributes to a
   * moment, before any volume normalization, weighting or smoothing.
   *
   * Requirements:
   *   - `static constexpr std::uint8_t N`: number of components it computes;
   *   - `const ParticleArrays particles`: the particle container it works on;
   *   - `Inline void operator()(prtlidx_t             p,
   *                             list_t<real_t, N>&    out) const`
   *     fills `out` with the N components for particle `p`.
   *
   * Optional:
   *   - `static constexpr bool normalize`: if false, the contribution is
   *     deposited (or summed) as is, without the volume factor, n0 and the
   *     particle weight (e.g., to count particles per cell, or in total).
   *     Defaults to true.
   */
  template <class MF>
  concept MomentFunctor = requires {
    { MF::N } -> std::convertible_to<std::uint8_t>;
  } && (MF::N > 0) && requires(const MF& func, prtlidx_t p, list_t<real_t, MF::N>& out) {
    { func.particles } -> std::same_as<const ParticleArrays&>;
    { func(p, out) } -> std::same_as<void>;
  };

  template <MomentFunctor MF>
  constexpr auto is_normalized() -> bool {
    if constexpr (requires { MF::normalize; }) {
      return MF::normalize;
    } else {
      return true;
    }
  }

  /**
   * @brief Settings shared by all moments deposited in one output step.
   */
  struct DepositOptions {
    real_t                  inv_n0 { ONE };
    bool                    use_weights { false };
    std::uint8_t            smoothing_order { 0u };
    OutputSmoothingTypeFlag smoothing_method { OutputSmoothingType::NONE };
  };

  /**
   * @brief Deposits the contribution of every particle, as given by the
   * functor `MF`, onto the buffer.
   *
   * For each particle, the kernel:
   *   1. asks the functor for the `MF::N` raw components;
   *   2. divides them by the volume of the particle's cell and n0, and
   *      multiplies them by the particle weight (unless the functor opts out);
   *   3. spreads them over the neighboring cells with the smoothing shape
   *      function;
   *   4. folds the contributions that land beyond a polar axis back into the
   *      domain.
   * Component `c` of the functor goes to `buffer(..., buff_indices[c])`.
   *
   * @tparam M  Metric type
   * @tparam N  Number of components in the buffer (its last dimension)
   * @tparam MF Moment functor
   */
  template <MetricClass M, unsigned short N, MomentFunctor MF>
  class Deposit_kernel {
    static_assert(MF::N <= N, "Buffer has fewer components than the moment");

    static constexpr auto          D             = M::Dim;
    static constexpr std::uint32_t MaxStencil    = 2u * N_GHOSTS + 1u;
    static constexpr std::uint8_t  MaxShapeOrder = 11u;

    using values_t  = list_t<real_t, MF::N>;
    using weights_t = Kokkos::Array<real_t, MaxStencil>;

    const MF                          func;
    scatter_ndfield_t<D, N>           Buff;
    const Kokkos::Array<idx_t, MF::N> buff_indices;
    const M                           metric;
    const real_t                      inv_n0;
    const bool                        use_weights;
    const OutputSmoothingTypeFlag     smoothing_method;
    const std::uint8_t                smoothing_order;
    // the shape function covers the cells [-window, window] around the particle
    const int                         window;
    const int                         ni2;
    bool is_axis_i2min { false }, is_axis_i2max { false };

  public:
    Deposit_kernel(const MF&                          func,
                   const scatter_ndfield_t<D, N>&     scatter_buff,
                   const Kokkos::Array<idx_t, MF::N>& buff_indices,
                   const M&                           metric,
                   const boundaries_t<FldsBC>&        boundaries,
                   ncells_t                           ni2,
                   const DepositOptions&              opts)
      : func { func }
      , Buff { scatter_buff }
      , buff_indices { buff_indices }
      , metric { metric }
      , inv_n0 { opts.inv_n0 }
      , use_weights { opts.use_weights }
      , smoothing_method { opts.smoothing_method }
      , smoothing_order { opts.smoothing_order }
      , window { (opts.smoothing_method == OutputSmoothingType::NONE)
                   ? 0
                   : (opts.smoothing_order + 1) / 2 }
      , ni2 { static_cast<int>(ni2) } {
      for (auto c = 0u; c < MF::N; ++c) {
        raise::ErrorIf(buff_indices[c] >= N, "Buffer index out of range", HERE);
      }
      raise::ErrorIf(window > static_cast<int>(N_GHOSTS),
                     "Smoothing window is wider than the ghost layer",
                     HERE);
      raise::ErrorIf((smoothing_method == OutputSmoothingType::SPLINE) &&
                       (smoothing_order > MaxShapeOrder),
                     "Spline smoothing order must be <= 11",
                     HERE);
      if constexpr ((M::CoordType != Coord::Cartesian) && (D != Dim::_1D)) {
        raise::ErrorIf(boundaries.size() < 2, "boundaries defined incorrectly", HERE);
        is_axis_i2min = (boundaries[1].first == FldsBC::AXIS);
        is_axis_i2max = (boundaries[1].second == FldsBC::AXIS);
      }
    }

    Inline void operator()(prtlidx_t p) const {
      if (func.particles.tag(p) == ParticleTag::dead) {
        return;
      }
      values_t values { ZERO };
      func(p, values);
      if constexpr (is_normalized<MF>()) {
        const auto scale = normalization(p);
        for (auto c = 0u; c < MF::N; ++c) {
          values[c] *= scale;
        }
      }

      auto buff = Buff.access();
      if constexpr (D == Dim::_1D) {
        const auto S1 = shapeWeights(func.particles.dx1(p));
        for (auto di1 = -window; di1 <= window; ++di1) {
          add(buff, values, S1[di1 + window], cell_i1(p, di1));
        }
      } else if constexpr (D == Dim::_2D) {
        const auto S1 = shapeWeights(func.particles.dx1(p));
        const auto S2 = shapeWeights(func.particles.dx2(p));
        for (auto di2 = -window; di2 <= window; ++di2) {
          for (auto di1 = -window; di1 <= window; ++di1) {
            add(buff,
                values,
                S1[di1 + window] * S2[di2 + window],
                cell_i1(p, di1),
                cell_i2(p, di2));
          }
        }
      } else if constexpr (D == Dim::_3D) {
        const auto S1 = shapeWeights(func.particles.dx1(p));
        const auto S2 = shapeWeights(func.particles.dx2(p));
        const auto S3 = shapeWeights(func.particles.dx3(p));
        for (auto di3 = -window; di3 <= window; ++di3) {
          for (auto di2 = -window; di2 <= window; ++di2) {
            for (auto di1 = -window; di1 <= window; ++di1) {
              add(buff,
                  values,
                  S1[di1 + window] * S2[di2 + window] * S3[di3 + window],
                  cell_i1(p, di1),
                  cell_i2(p, di2),
                  cell_i3(p, di3));
            }
          }
        }
      }
    }

  private:
    // weight / (n0 * volume of the particle's cell)
    Inline auto normalization(prtlidx_t p) const -> real_t {
      coord_t<D> x_cell_center { ZERO };
      x_cell_center[0] = static_cast<real_t>(func.particles.i1(p)) + HALF;
      if constexpr (D == Dim::_2D || D == Dim::_3D) {
        x_cell_center[1] = static_cast<real_t>(func.particles.i2(p)) + HALF;
      }
      if constexpr (D == Dim::_3D) {
        x_cell_center[2] = static_cast<real_t>(func.particles.i3(p)) + HALF;
      }
      const auto weight = use_weights ? func.particles.weight(p) : ONE;
      return weight * inv_n0 / metric.sqrt_det_h(x_cell_center);
    }

    // shape weights along one axis for the cells [-window, window], given the
    // particle's displacement `dx` within its own cell
    Inline auto shapeWeights(prtldx_t dx) const -> weights_t {
      weights_t S {};
      for (auto di = -window; di <= window; ++di) {
        // distance from the particle to the center of cell `di`
        const auto dist = math::abs(
          static_cast<real_t>(dx) - (static_cast<real_t>(di) + HALF));
        S[di + window] = shape(dist);
      }
      return S;
    }

    Inline auto shape(real_t dist) const -> real_t {
      if (smoothing_method == OutputSmoothingType::CONST) {
        return ONE / static_cast<real_t>(2 * window + 1);
      }
      if (smoothing_method == OutputSmoothingType::NONE) {
        return ONE;
      }
      switch (smoothing_order) {
        case 0:
          return ONE;
        case 1:
          return prtl_shape::S1(dist);
        case 2:
          return prtl_shape::S2(dist);
        case 3:
          return prtl_shape::S3(dist);
        case 4:
          return prtl_shape::S4(dist);
        case 5:
          return prtl_shape::S5(dist);
        case 6:
          return prtl_shape::S6(dist);
        case 7:
          return prtl_shape::S7(dist);
        case 8:
          return prtl_shape::S8(dist);
        case 9:
          return prtl_shape::S9(dist);
        case 10:
          return prtl_shape::S10(dist);
        case 11:
          return prtl_shape::S11(dist);
        default:
          // unreachable: the order is validated in the constructor
          raise::KernelError(HERE, "Unsupported spline smoothing order");
          return ZERO;
      }
    }

    // buffer indices (incl. ghosts) of the cell displaced by `di` from the
    // particle's cell
    Inline auto cell_i1(prtlidx_t p, int di1) const -> int {
      return func.particles.i1(p) + di1 + static_cast<int>(N_GHOSTS);
    }

    // contributions past a polar axis are mirrored back into the domain
    Inline auto cell_i2(prtlidx_t p, int di2) const -> int {
      auto i2 = func.particles.i2(p) + di2;
      if constexpr (M::CoordType != Coord::Cartesian) {
        if (is_axis_i2min && (i2 < 0)) {
          i2 = -i2 - 1;
        } else if (is_axis_i2max && (i2 >= ni2)) {
          i2 = 2 * ni2 - i2 - 1;
        }
      }
      return i2 + static_cast<int>(N_GHOSTS);
    }

    Inline auto cell_i3(prtlidx_t p, int di3) const -> int {
      return func.particles.i3(p) + di3 + static_cast<int>(N_GHOSTS);
    }

    // adds the shape-weighted components to the buffer cell `cell...`
    template <class Access, class... Idx>
    Inline void add(Access&         buff,
                    const values_t& values,
                    real_t          shape_weight,
                    Idx... cell) const {
      for (auto c = 0u; c < MF::N; ++c) {
        buff(cell..., buff_indices[c]) += shape_weight * values[c];
      }
    }
  };

  /**
   * @brief Sums the contribution of every alive particle, as given by the
   * single-component functor `MF`, over the whole (local) domain.
   *
   * Each particle contributes `weight * sqrt(h) * out[0]`, i.e., its share of
   * the volume integral of the moment, with `sqrt(h)` evaluated at the particle
   * position. A functor that opts out of the normalization (see
   * `MomentFunctor`) contributes `out[0]` as is (e.g., to count particles).
   *
   * @tparam M  Metric type
   * @tparam MF Moment functor with a single component
   */
  template <MetricClass M, MomentFunctor MF>
    requires(MF::N == 1)
  class Reduce_kernel {
    static constexpr auto D = M::Dim;

    const MF   func;
    const M    metric;
    const bool use_weights;

  public:
    Reduce_kernel(const MF& func, const M& metric, bool use_weights)
      : func { func }
      , metric { metric }
      , use_weights { use_weights } {}

    Inline void operator()(prtlidx_t p, real_t& sum) const {
      if (func.particles.tag(p) != ParticleTag::alive) {
        return;
      }
      list_t<real_t, MF::N> value { ZERO };
      func(p, value);
      if constexpr (is_normalized<MF>()) {
        coord_t<D> x_Cd { ZERO };
        position(p, x_Cd);
        const auto weight  = use_weights ? func.particles.weight(p) : ONE;
        sum               += weight * metric.sqrt_det_h(x_Cd) * value[0];
      } else {
        sum += value[0];
      }
    }

  private:
    // code-unit position of the particle
    Inline void position(prtlidx_t p, coord_t<D>& x_Cd) const {
      x_Cd[0] = static_cast<real_t>(func.particles.i1(p)) +
                static_cast<real_t>(func.particles.dx1(p));
      if constexpr (D == Dim::_2D || D == Dim::_3D) {
        x_Cd[1] = static_cast<real_t>(func.particles.i2(p)) +
                  static_cast<real_t>(func.particles.dx2(p));
      }
      if constexpr (D == Dim::_3D) {
        x_Cd[2] = static_cast<real_t>(func.particles.i3(p)) +
                  static_cast<real_t>(func.particles.dx3(p));
      }
    }
  };

  template <Dimension D, std::uint8_t N>
  class NormalizeVectorByRho_kernel {
    const ndfield_t<D, N> Rho;
    ndfield_t<D, N>       Vector;
    const std::uint8_t    c_rho, c_v1, c_v2, c_v3;

  public:
    NormalizeVectorByRho_kernel(const ndfield_t<D, N>& rho,
                                const ndfield_t<D, N>& vector,
                                std::uint8_t           crho,
                                std::uint8_t           cv1,
                                std::uint8_t           cv2,
                                std::uint8_t           cv3)
      : Rho { rho }
      , Vector { vector }
      , c_rho { crho }
      , c_v1 { cv1 }
      , c_v2 { cv2 }
      , c_v3 { cv3 } {
      raise::ErrorIf(c_rho >= N or c_v1 >= N or c_v2 >= N or c_v3 >= N,
                     "Invalid component index",
                     HERE);
      raise::ErrorIf(c_rho == c_v1 or c_rho == c_v2 or c_rho == c_v3,
                     "Invalid component index",
                     HERE);
      raise::ErrorIf(c_v1 == c_v2 or c_v1 == c_v3 or c_v2 == c_v3,
                     "Invalid component index",
                     HERE);
    }

    Inline void operator()(cellidx_t i1) const {
      if constexpr (D == Dim::_1D) {
        if (not cmp::AlmostZero(Rho(i1, c_rho))) {
          Vector(i1, c_v1) /= Rho(i1, c_rho);
          Vector(i1, c_v2) /= Rho(i1, c_rho);
          Vector(i1, c_v3) /= Rho(i1, c_rho);
        }
      } else {
        raise::KernelError(
          HERE,
          "1D implementation of NormalizeVectorByRho_kernel called for non-1D");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        if (not cmp::AlmostZero(Rho(i1, i2, c_rho))) {
          Vector(i1, i2, c_v1) /= Rho(i1, i2, c_rho);
          Vector(i1, i2, c_v2) /= Rho(i1, i2, c_rho);
          Vector(i1, i2, c_v3) /= Rho(i1, i2, c_rho);
        }
      } else {
        raise::KernelError(
          HERE,
          "2D implementation of NormalizeVectorByRho_kernel called for non-2D");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        if (not cmp::AlmostZero(Rho(i1, i2, i3, c_rho))) {
          Vector(i1, i2, i3, c_v1) /= Rho(i1, i2, i3, c_rho);
          Vector(i1, i2, i3, c_v2) /= Rho(i1, i2, i3, c_rho);
          Vector(i1, i2, i3, c_v3) /= Rho(i1, i2, i3, c_rho);
        }
      } else {
        raise::KernelError(
          HERE,
          "3D implementation of NormalizeVectorByRho_kernel called for non-3D");
      }
    }
  };

  template <Dimension D, GRMetricClass M, std::uint8_t N>
  class Normalize4VelocityByNorm_kernel {
    // Normalizes 4-momentum flux to Eckart frame velocity
    // V^μ = N^μ / sqrt(-N_ν N^ν)
    const ndfield_t<D, N> Flux;                // momentum flux N^μ
    ndfield_t<D, N>       Vector;              // Eckart 4-velocity
    const std::uint8_t c_u0, c_u1, c_u2, c_u3; // 4-velocity component indices
    const M            metric;

  public:
    Normalize4VelocityByNorm_kernel(const ndfield_t<D, N>& flux,
                                    const ndfield_t<D, N>& vector,
                                    std::uint8_t           cu0,
                                    std::uint8_t           cu1,
                                    std::uint8_t           cu2,
                                    std::uint8_t           cu3,
                                    const M&               metric)
      : Flux { flux }
      , Vector { vector }
      , c_u0 { cu0 }
      , c_u1 { cu1 }
      , c_u2 { cu2 }
      , c_u3 { cu3 }
      , metric { metric } {
      raise::ErrorIf(c_u0 >= N or c_u1 >= N or c_u2 >= N or c_u3 >= N,
                     "Invalid component index",
                     HERE);
    }

    // ZAMO fallback for empty or pathological cells

    Inline void zamo_fallback_2d(cellidx_t         i1,
                                 cellidx_t         i2,
                                 const coord_t<D>& x_Code) const {
      if constexpr (D == Dim::_2D) {
        const real_t al      = metric.alpha(x_Code);
        Vector(i1, i2, c_u0) = ONE / al;
        Vector(i1, i2, c_u1) = -metric.beta1(x_Code) / al;
        Vector(i1, i2, c_u2) = ZERO;
        Vector(i1, i2, c_u3) = ZERO;
      } else {
        raise::KernelError(
          HERE,
          "2D fallback of Normalize4VelocityByNorm_kernel called for non-2D");
      }
    }

    Inline void zamo_fallback_3d(cellidx_t         i1,
                                 cellidx_t         i2,
                                 cellidx_t         i3,
                                 const coord_t<D>& x_Code) const {
      if constexpr (D == Dim::_3D) {
        const real_t al          = metric.alpha(x_Code);
        Vector(i1, i2, i3, c_u0) = ONE / al;
        Vector(i1, i2, i3, c_u1) = -metric.beta1(x_Code) / al;
        Vector(i1, i2, i3, c_u2) = ZERO;
        Vector(i1, i2, i3, c_u3) = ZERO;
      } else {
        raise::KernelError(
          HERE,
          "3D fallback of Normalize4VelocityByNorm_kernel called for non-3D");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        coord_t<D> x_Code { ZERO };
        x_Code[0] = COORD(i1) + HALF;
        x_Code[1] = COORD(i2) + HALF;

        vec_t<Dim::_4D> N_cntrv { ZERO, ZERO, ZERO, ZERO };
        N_cntrv[0] = Flux(i1, i2, c_u0);
        N_cntrv[1] = Flux(i1, i2, c_u1);
        N_cntrv[2] = Flux(i1, i2, c_u2);
        N_cntrv[3] = Flux(i1, i2, c_u3);

        // ZAMO fallback for empty cells or overflow (sqrt_det_h -> 0 near axis)
        if (cmp::AlmostZero(N_cntrv[0]) || not math::isfinite(N_cntrv[0])) {
          zamo_fallback_2d(i1, i2, x_Code);
          return;
        }

        vec_t<Dim::_4D> N_cov { ZERO, ZERO, ZERO, ZERO };
        // Compute N_i = g_ij N^j
        metric.template transform_4d<Idx::U, Idx::D>(x_Code, N_cntrv, N_cov);

        // Compute N_ν N^ν = g_μν N^μ N^ν (should be negative for timelike)
        real_t N_norm_sq { N_cov[0] * N_cntrv[0] + N_cov[1] * N_cntrv[1] +
                           N_cov[2] * N_cntrv[2] + N_cov[3] * N_cntrv[3] };

        // ZAMO fallback for spacelike, null, or NaN
        if (not(N_norm_sq < ZERO)) {
          zamo_fallback_2d(i1, i2, x_Code);
          return;
        }

        real_t norm = math::sqrt(-N_norm_sq);

        if (not cmp::AlmostZero(norm)) {
          Vector(i1, i2, c_u0) = N_cntrv[0] / norm;
          Vector(i1, i2, c_u1) = N_cntrv[1] / norm;
          Vector(i1, i2, c_u2) = N_cntrv[2] / norm;
          Vector(i1, i2, c_u3) = N_cntrv[3] / norm;
        } else {
          zamo_fallback_2d(i1, i2, x_Code);
        }
      } else {
        raise::KernelError(HERE, "2D implementation of Normalize4VelocityByNorm_kernel called for non-2D");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        coord_t<D> x_Code { ZERO };
        x_Code[0] = COORD(i1) + HALF;
        x_Code[1] = COORD(i2) + HALF;
        x_Code[2] = COORD(i3) + HALF;

        vec_t<Dim::_4D> N_cntrv { ZERO, ZERO, ZERO, ZERO };
        N_cntrv[0] = Flux(i1, i2, i3, c_u0); // N^0
        N_cntrv[1] = Flux(i1, i2, i3, c_u1); // N^1
        N_cntrv[2] = Flux(i1, i2, i3, c_u2); // N^2
        N_cntrv[3] = Flux(i1, i2, i3, c_u3); // N^3

        // ZAMO fallback for empty cells or overflow (sqrt_det_h -> 0 near axis)
        if (cmp::AlmostZero(N_cntrv[0]) || not math::isfinite(N_cntrv[0])) {
          zamo_fallback_3d(i1, i2, i3, x_Code);
          return;
        }

        vec_t<Dim::_4D> N_cov { ZERO };
        // Compute N_i = g_ij N^j
        metric.template transform_4d<Idx::U, Idx::D>(x_Code, N_cntrv, N_cov);

        // Compute N_ν N^ν = g_μν N^μ N^ν (should be negative for timelike)
        real_t N_norm_sq { N_cov[0] * N_cntrv[0] + N_cov[1] * N_cntrv[1] +
                           N_cov[2] * N_cntrv[2] + N_cov[3] * N_cntrv[3] };

        // ZAMO fallback for spacelike, null, or NaN
        if (not(N_norm_sq < ZERO)) {
          zamo_fallback_3d(i1, i2, i3, x_Code);
          return;
        }

        real_t norm = math::sqrt(-N_norm_sq);

        if (not cmp::AlmostZero(norm)) {
          Vector(i1, i2, i3, c_u0) = N_cntrv[0] / norm;
          Vector(i1, i2, i3, c_u1) = N_cntrv[1] / norm;
          Vector(i1, i2, i3, c_u2) = N_cntrv[2] / norm;
          Vector(i1, i2, i3, c_u3) = N_cntrv[3] / norm;
        } else {
          zamo_fallback_3d(i1, i2, i3, x_Code);
        }
      } else {
        raise::KernelError(HERE, "3D implementation of Normalize4VelocityByNorm_kernel called for non-3D");
      }
    }
  };

  template <Dimension D, GRMetricClass M, std::uint8_t N>
  class Transform4VelocitySpatialToPhysical_kernel {
    // Transforms spatial components of 4-velocity from coordinate to physical
    // basis u^0 (Gamma/alpha) remains unchanged as it's unitless
    ndfield_t<D, N>    Vector;
    const std::uint8_t c_u1, c_u2, c_u3;
    const M            metric;

  public:
    Transform4VelocitySpatialToPhysical_kernel(ndfield_t<D, N>& vector,
                                               std::uint8_t     cu1,
                                               std::uint8_t     cu2,
                                               std::uint8_t     cu3,
                                               const M&         metric)
      : Vector { vector }
      , c_u1 { cu1 }
      , c_u2 { cu2 }
      , c_u3 { cu3 }
      , metric { metric } {
      raise::ErrorIf(c_u1 >= N or c_u2 >= N or c_u3 >= N,
                     "Invalid component index",
                     HERE);
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        coord_t<D> x_Code { ZERO };
        x_Code[0] = COORD(i1) + HALF;
        x_Code[1] = COORD(i2) + HALF;

        vec_t<Dim::_3D> u_cntrv { Vector(i1, i2, c_u1),
                                  Vector(i1, i2, c_u2),
                                  Vector(i1, i2, c_u3) };

        vec_t<Dim::_3D> u_phys { ZERO };
        // Transform spatial components from coordinate contravariant to physical contravariant
        metric.template transform<Idx::U, Idx::PU>(x_Code, u_cntrv, u_phys);

        Vector(i1, i2, c_u1) = u_phys[0];
        Vector(i1, i2, c_u2) = u_phys[1];
        Vector(i1, i2, c_u3) = u_phys[2];
      } else {
        raise::KernelError(HERE, "2D implementation of Transform4VelocitySpatialToPhysical_kernel called for non-2D");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        coord_t<D> x_Code { ZERO };
        x_Code[0] = COORD(i1) + HALF;
        x_Code[1] = COORD(i2) + HALF;
        x_Code[2] = COORD(i3) + HALF;

        vec_t<Dim::_3D> u_cntrv { Vector(i1, i2, i3, c_u1),
                                  Vector(i1, i2, i3, c_u2),
                                  Vector(i1, i2, i3, c_u3) };

        vec_t<Dim::_3D> u_phys { ZERO };
        // Transform spatial components from coordinate contravariant to physical contravariant
        metric.template transform<Idx::U, Idx::PU>(x_Code, u_cntrv, u_phys);

        Vector(i1, i2, i3, c_u1) = u_phys[0];
        Vector(i1, i2, i3, c_u2) = u_phys[1];
        Vector(i1, i2, i3, c_u3) = u_phys[2];
      } else {
        raise::KernelError(HERE, "3D implementation of Transform4VelocitySpatialToPhysical_kernel called for non-3D");
      }
    }
  };

} // namespace kernel::moments

#endif // KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP
