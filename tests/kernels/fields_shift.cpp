#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "kernels/fields_shift.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ntt;

namespace {

  void errorIf(bool condition, const std::string& message) {
    if (condition) {
      throw std::runtime_error(message);
    }
  }

  /**
   * Reference: the host loop that filled the shifted field in the load balancer
   * before the device kernel (copy of the old CopyShifted).
   */
  template <Dimension D, unsigned short NC>
  void CopyShiftedHost(const ndfield_mirror_t<D, NC>& src_h,
                       ndfield_t<D, NC>&              dst_dev,
                       const std::vector<int>&        delta) {
    auto dst_h = Kokkos::create_mirror_view(dst_dev);
    Kokkos::deep_copy(dst_h, ZERO);

    if constexpr (D == Dim::_1D) {
      const int new_n1 = static_cast<int>(dst_h.extent(0));
      const int old_n1 = static_cast<int>(src_h.extent(0));
      for (int i1 = 0; i1 < new_n1; ++i1) {
        const int oi1 = i1 + delta[0];
        if (oi1 < 0 or oi1 >= old_n1) {
          continue;
        }
        for (auto c { 0u }; c < NC; ++c) {
          dst_h(i1, c) = src_h(oi1, c);
        }
      }
    } else if constexpr (D == Dim::_2D) {
      const int new_n1 = static_cast<int>(dst_h.extent(0));
      const int new_n2 = static_cast<int>(dst_h.extent(1));
      const int old_n1 = static_cast<int>(src_h.extent(0));
      const int old_n2 = static_cast<int>(src_h.extent(1));
      for (int i1 = 0; i1 < new_n1; ++i1) {
        const int oi1 = i1 + delta[0];
        if (oi1 < 0 or oi1 >= old_n1) {
          continue;
        }
        for (int i2 = 0; i2 < new_n2; ++i2) {
          const int oi2 = i2 + delta[1];
          if (oi2 < 0 or oi2 >= old_n2) {
            continue;
          }
          for (auto c { 0u }; c < NC; ++c) {
            dst_h(i1, i2, c) = src_h(oi1, oi2, c);
          }
        }
      }
    } else if constexpr (D == Dim::_3D) {
      const int new_n1 = static_cast<int>(dst_h.extent(0));
      const int new_n2 = static_cast<int>(dst_h.extent(1));
      const int new_n3 = static_cast<int>(dst_h.extent(2));
      const int old_n1 = static_cast<int>(src_h.extent(0));
      const int old_n2 = static_cast<int>(src_h.extent(1));
      const int old_n3 = static_cast<int>(src_h.extent(2));
      for (int i1 = 0; i1 < new_n1; ++i1) {
        const int oi1 = i1 + delta[0];
        if (oi1 < 0 or oi1 >= old_n1) {
          continue;
        }
        for (int i2 = 0; i2 < new_n2; ++i2) {
          const int oi2 = i2 + delta[1];
          if (oi2 < 0 or oi2 >= old_n2) {
            continue;
          }
          for (int i3 = 0; i3 < new_n3; ++i3) {
            const int oi3 = i3 + delta[2];
            if (oi3 < 0 or oi3 >= old_n3) {
              continue;
            }
            for (auto c { 0u }; c < NC; ++c) {
              dst_h(i1, i2, i3, c) = src_h(oi1, oi2, oi3, c);
            }
          }
        }
      }
    }
    Kokkos::deep_copy(dst_dev, dst_h);
  }

  // launches the kernel over all cells of dst, as Metadomain::Rebalance does
  template <Dimension D, unsigned short NC>
  void CopyShiftedDevice(const ndfield_t<D, NC>& src,
                         const ndfield_t<D, NC>& dst,
                         const std::vector<int>& delta) {
    tuple_t<ncells_t, D> imin, imax;
    for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
      imin[d] = 0;
      imax[d] = static_cast<ncells_t>(dst.extent(d));
    }
    Kokkos::parallel_for("CopyShifted",
                         CreateRangePolicy<D>(imin, imax),
                         kernel::CopyShifted_kernel<D, NC> { src, dst, delta });
  }

  template <Dimension D, unsigned short NC>
  auto make_field(const std::string& name, const std::vector<ncells_t>& n_all)
    -> ndfield_t<D, NC> {
    if constexpr (D == Dim::_1D) {
      return ndfield_t<D, NC> { name, n_all[0] };
    } else if constexpr (D == Dim::_2D) {
      return ndfield_t<D, NC> { name, n_all[0], n_all[1] };
    } else {
      return ndfield_t<D, NC> { name, n_all[0], n_all[1], n_all[2] };
    }
  }

  // number of values that differ bitwise (sign of zero included)
  template <Dimension D, unsigned short NC>
  auto count_bitwise_diff(const ndfield_t<D, NC>& a, const ndfield_t<D, NC>& b)
    -> std::size_t {
    auto a_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
    auto b_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
    errorIf(a_h.span() != b_h.span(), "field sizes differ");
    std::size_t ndiff = 0;
    for (std::size_t k = 0; k < a_h.span(); ++k) {
      if (std::memcmp(a_h.data() + k, b_h.data() + k, sizeof(real_t)) != 0) {
        ++ndiff;
      }
    }
    return ndiff;
  }

  /**
   * Compares the kernel with the reference loop for one pair of active-cell
   * extents (old, new) and one shift; returns the number of differing values.
   * The kernel's target starts filled with a sentinel, so every cell it fails
   * to write shows up as a difference.
   */
  template <Dimension D, unsigned short NC>
  auto run_case(const std::vector<ncells_t>& n_old,
                const std::vector<ncells_t>& n_new,
                const std::vector<int>&      delta_ref,
                const std::vector<int>&      delta_test,
                random_number_pool_t&        pool) -> std::size_t {
    std::vector<ncells_t> all_old(D), all_new(D);
    for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
      all_old[d] = n_old[d] + 2u * N_GHOSTS;
      all_new[d] = n_new[d] + 2u * N_GHOSTS;
    }
    auto src = make_field<D, NC>("src", all_old);
    Kokkos::fill_random(src, pool, -ONE, ONE);

    auto ref = make_field<D, NC>("ref", all_new);
    auto src_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src);
    CopyShiftedHost<D, NC>(src_h, ref, delta_ref);

    auto dst = make_field<D, NC>("dst", all_new);
    Kokkos::deep_copy(dst, static_cast<real_t>(123.0));
    CopyShiftedDevice<D, NC>(src, dst, delta_test);
    Kokkos::fence();
    return count_bitwise_diff<D, NC>(ref, dst);
  }

  /**
   * All shifts in [-2, 2] per dimension, for old extents `n_old` and the new
   * extents n_old + dn with every dn in `dn_set` per dimension (1D, 2D) or the
   * same dn in all dimensions plus one mixed set (3D).
   */
  template <Dimension D, unsigned short NC>
  auto run_all(const std::vector<ncells_t>& n_old,
               const std::vector<int>&      dn_set,
               random_number_pool_t&        pool) -> std::size_t {
    std::vector<std::vector<int>> dns;
    if constexpr (D == Dim::_1D) {
      for (const auto a : dn_set) {
        dns.push_back({ a });
      }
    } else if constexpr (D == Dim::_2D) {
      for (const auto a : dn_set) {
        for (const auto b : dn_set) {
          dns.push_back({ a, b });
        }
      }
    } else {
      for (const auto a : dn_set) {
        dns.push_back({ a, a, a });
      }
      dns.push_back({ dn_set.front(), 0, dn_set.back() });
    }

    std::vector<std::vector<int>> deltas { {} };
    for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
      std::vector<std::vector<int>> next;
      for (const auto& dl : deltas) {
        for (int s = -2; s <= 2; ++s) {
          auto e = dl;
          e.push_back(s);
          next.push_back(e);
        }
      }
      deltas = next;
    }

    std::size_t ncases = 0, nfail = 0;
    for (const auto& dn : dns) {
      std::vector<ncells_t> n_new(D);
      for (auto d { 0u }; d < static_cast<unsigned int>(D); ++d) {
        n_new[d] = static_cast<ncells_t>(static_cast<int>(n_old[d]) + dn[d]);
      }
      for (const auto& delta : deltas) {
        const auto ndiff = run_case<D, NC>(n_old, n_new, delta, delta, pool);
        ++ncases;
        if (ndiff != 0) {
          ++nfail;
          std::cerr << "CopyShifted D=" << static_cast<int>(D) << " NC=" << NC
                    << ": " << ndiff << " values differ\n";
        }
      }
    }
    std::cout << "CopyShifted D=" << static_cast<int>(D) << " NC=" << NC
              << ": " << ncases << " cases, " << nfail << " failed\n";
    return nfail;
  }

} // namespace

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);
  try {
    random_number_pool_t pool { 12345u };
    std::size_t          nfail = 0;
    const std::vector<int> dn_set { -2, 0, 3 };

    nfail += run_all<Dim::_1D, 6>({ 13u }, dn_set, pool);
    nfail += run_all<Dim::_1D, 3>({ 13u }, dn_set, pool);
    nfail += run_all<Dim::_2D, 6>({ 11u, 9u }, dn_set, pool);
    nfail += run_all<Dim::_2D, 3>({ 11u, 9u }, dn_set, pool);
    nfail += run_all<Dim::_3D, 6>({ 9u, 7u, 8u }, dn_set, pool);
    nfail += run_all<Dim::_3D, 3>({ 9u, 7u, 8u }, dn_set, pool);
    errorIf(nfail != 0, "CopyShifted_kernel differs from the reference loop");

    // negative control: a wrong shift must be detected by the comparison
    const auto nctrl = run_case<Dim::_2D, 6>({ 11u, 9u },
                                             { 13u, 9u },
                                             { 1, -2 },
                                             { -1, 2 },
                                             pool);
    std::cout << "negative control (wrong shift): " << nctrl
              << " values differ\n";
    errorIf(nctrl == 0, "comparison does not detect a wrong shift");
  } catch (std::exception& e) {
    std::cerr << e.what() << std::endl;
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
