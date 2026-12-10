/**
 * @file kernels/deposition/moments/kernel.hpp
 * @brief Generic kernel that deposits per-particle quantities onto the grid
 * @implements
 *   - kernel::moments::MomentFunctor (concept)
 *   - kernel::moments::DepositOptions
 *   - kernel::moments::Deposit_kernel<>
 * @namespaces:
 *   - kernel::moments::
 */

#ifndef KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP
#define KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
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
   *     deposited as is, without dividing by the cell volume and n0 and
   *     without multiplying by the particle weight (e.g., to count particles
   *     per cell). Defaults to true.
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
          i2 = -i2;
        } else if (is_axis_i2max && (i2 >= ni2)) {
          i2 = 2 * ni2 - i2;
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

} // namespace kernel::moments

#endif // KERNELS_DEPOSITION_MOMENTS_KERNEL_HPP
