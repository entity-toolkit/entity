/**
 * @file kernels/fields_shift.hpp
 * @brief Copy of a field into a field of another extent with an index shift
 * @implements
 *   - kernel::CopyShifted_kernel<>
 * @namespaces:
 *   - kernel::
 * @note Used by the load balancer when a subdomain boundary moves.
 */

#ifndef KERNELS_FIELDS_SHIFT_HPP
#define KERNELS_FIELDS_SHIFT_HPP

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <vector>

namespace kernel {
  using namespace ntt;

  /**
   * @brief Writes `dst(i, c) = src(i + delta, c)` for every cell `i` of `dst`
   *        whose shifted index lies inside `src`, and zero in every other cell.
   * @tparam D Dimension
   * @tparam NC Number of field components
   * @note Indices include the ghost cells; launch over all cells of `dst`.
   */
  template <Dimension D, unsigned short NC>
  class CopyShifted_kernel {
    const ndfield_t<D, NC> src;
    ndfield_t<D, NC>       dst;
    int                    d1 { 0 }, d2 { 0 }, d3 { 0 };
    int                    n1 { 0 }, n2 { 0 }, n3 { 0 };

  public:
    CopyShifted_kernel(const ndfield_t<D, NC>& src,
                       const ndfield_t<D, NC>& dst,
                       const std::vector<int>& delta)
      : src { src }
      , dst { dst } {
      raise::ErrorIf(delta.size() != static_cast<std::size_t>(D),
                     "CopyShifted_kernel: delta needs one entry per dimension",
                     HERE);
      d1 = delta[0];
      n1 = static_cast<int>(src.extent(0));
      if constexpr (D == Dim::_2D or D == Dim::_3D) {
        d2 = delta[1];
        n2 = static_cast<int>(src.extent(1));
      }
      if constexpr (D == Dim::_3D) {
        d3 = delta[2];
        n3 = static_cast<int>(src.extent(2));
      }
    }

    Inline void operator()(cellidx_t i1) const {
      if constexpr (D == Dim::_1D) {
        const int  o1     = static_cast<int>(i1) + d1;
        const bool inside = (o1 >= 0) and (o1 < n1);
        for (auto c { 0u }; c < NC; ++c) {
          dst(i1, c) = inside ? src(o1, c) : ZERO;
        }
      } else {
        raise::KernelError(
          HERE,
          "CopyShifted_kernel: 1D implementation called for D != 1");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        const int  o1     = static_cast<int>(i1) + d1;
        const int  o2     = static_cast<int>(i2) + d2;
        const bool inside = (o1 >= 0) and (o1 < n1) and (o2 >= 0) and (o2 < n2);
        for (auto c { 0u }; c < NC; ++c) {
          dst(i1, i2, c) = inside ? src(o1, o2, c) : ZERO;
        }
      } else {
        raise::KernelError(
          HERE,
          "CopyShifted_kernel: 2D implementation called for D != 2");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        const int  o1     = static_cast<int>(i1) + d1;
        const int  o2     = static_cast<int>(i2) + d2;
        const int  o3     = static_cast<int>(i3) + d3;
        const bool inside = (o1 >= 0) and (o1 < n1) and (o2 >= 0) and
                            (o2 < n2) and (o3 >= 0) and (o3 < n3);
        for (auto c { 0u }; c < NC; ++c) {
          dst(i1, i2, i3, c) = inside ? src(o1, o2, o3, c) : ZERO;
        }
      } else {
        raise::KernelError(
          HERE,
          "CopyShifted_kernel: 3D implementation called for D != 3");
      }
    }
  };

} // namespace kernel

#endif // KERNELS_FIELDS_SHIFT_HPP
