/**
 * @file tests/kernels/deposit_tiled_fixed.cpp
 * @brief Fixed-point tile scratch of the tiled current deposit against the
 *        double-precision sum of the same single-particle writes.
 *
 * One full tile of particles (64 per cell; random positions, displacements up
 * to 0.45 cells per axis, random 4-velocities and weights) is deposited in 2D
 * and 3D with the tiled kernel, once with the real_t scratch and once with the
 * fixed-point scratch. A reference kernel feeds the same `DepositOneParticle`
 * writes into a double-precision field. The test checks that
 *   - no single write exceeds the bound of `kernel::CurrentsWriteBound`,
 *   - the fixed-point result differs from the reference by at most the
 *     rounding of the scratch (at most K^2 B 2^-60 per write, with K particles
 *     in the tile and the bound B, at most K writes per value) plus half a unit
 *     in the last place of real_t from the flush,
 * and prints the largest difference of both scratch variants.
 *
 * Built only when `tiled_deposit=ON` (`-D TILED_DEPOSIT` defined).
 */

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"

#include "metrics/minkowski.h"

#include "kernels/deposition/currents/single-particle.hpp"
#include "kernels/deposition/currents/tiled.hpp"
#include "kernels/tiled_scatter.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

  using namespace ntt;

  /**
   * Accumulates every write in double precision, counts the writes above
   * `bound` and records the largest |write| / bound.
   */
  template <Dimension D>
  struct ReferenceSink {
    using field_t =
      std::conditional_t<D == Dim::_2D, Kokkos::View<double***>, Kokkos::View<double****>>;
    field_t               J;
    Kokkos::View<int*>    nexceed;
    Kokkos::View<double*> maxratio;
    real_t                bound;

    Inline void record(real_t v) const {
      const double r = static_cast<double>(math::abs(v)) /
                       static_cast<double>(bound);
      if (r > 1.0) {
        Kokkos::atomic_add(&nexceed(0), 1);
      }
      Kokkos::atomic_max(&maxratio(0), r);
    }

    Inline void operator()(int i1, int i2, int c, real_t v) const {
      Kokkos::atomic_add(&J(i1, i2, c), static_cast<double>(v));
      record(v);
    }

    Inline void operator()(int i1, int i2, int i3, int c, real_t v) const {
      Kokkos::atomic_add(&J(i1, i2, i3, c), static_cast<double>(v));
      record(v);
    }
  };

  template <Dimension D, unsigned short O>
  struct ReferenceDeposit {
    using metric_t = metric::Minkowski<D>;
    ParticleArrays   prtls;
    metric_t         metric;
    real_t           charge, inv_dt;
    ReferenceSink<D> sink;

    Inline void operator()(prtlidx_t p) const {
      kernel::DepositOneParticle<SimEngine::SRPIC, metric_t, O>(p,
                                                                prtls,
                                                                metric,
                                                                charge,
                                                                inv_dt,
                                                                sink);
    }
  };

  template <Dimension D, unsigned short O, unsigned short T>
  void run_case() {
    using metric_t          = metric::Minkowski<D>;
    constexpr int dim       = static_cast<int>(D);
    constexpr int nx        = 3 * static_cast<int>(T);
    constexpr int ppc       = 64;
    const real_t  dt        = static_cast<real_t>(0.45);
    const real_t  charge    = -ONE;
    const double  max_shift = 0.45;
    int           ncells    = 1;
    for (int d = 0; d < dim; ++d) {
      ncells *= static_cast<int>(T);
    }
    const npart_t K = static_cast<npart_t>(ncells * ppc);

    std::vector<ncells_t> res(dim, static_cast<ncells_t>(nx));
    boundaries_t<real_t>  extent(dim, { ZERO, static_cast<real_t>(nx) });
    const metric_t        metric { res, extent, {} };

    // particles in tile (1, 1[, 1]), i.e. cells [T, 2T) along every axis
    array_t<int*>      i[3], i_prev[3];
    array_t<prtldx_t*> dx[3], dx_prev[3];
    array_t<real_t*>   ux1 { "ux1", K }, ux2 { "ux2", K }, ux3 { "ux3", K };
    array_t<real_t*>   phi { "phi", K }, weight { "weight", K };
    array_t<short*>    tag { "tag", K };
    for (int d = 0; d < 3; ++d) {
      i[d]       = array_t<int*> { "i", K };
      i_prev[d]  = array_t<int*> { "i_prev", K };
      dx[d]      = array_t<prtldx_t*> { "dx", K };
      dx_prev[d] = array_t<prtldx_t*> { "dx_prev", K };
    }
    {
      std::mt19937_64                        rng { 20261206u + 31u * dim + O };
      std::uniform_real_distribution<double> unit(0.0, 1.0);
      std::uniform_real_distribution<double> shift(-max_shift, max_shift);
      std::uniform_real_distribution<double> four_vel(-5.0, 5.0);
      std::uniform_real_distribution<double> wgt(0.5, 2.0);
      array_mirror_t<int*>                   hi[3], hi_prev[3];
      array_mirror_t<prtldx_t*>              hdx[3], hdx_prev[3];
      for (int d = 0; d < 3; ++d) {
        hi[d]       = Kokkos::create_mirror_view(i[d]);
        hi_prev[d]  = Kokkos::create_mirror_view(i_prev[d]);
        hdx[d]      = Kokkos::create_mirror_view(dx[d]);
        hdx_prev[d] = Kokkos::create_mirror_view(dx_prev[d]);
      }
      auto       hux1  = Kokkos::create_mirror_view(ux1);
      auto       hux2  = Kokkos::create_mirror_view(ux2);
      auto       hux3  = Kokkos::create_mirror_view(ux3);
      auto       hw    = Kokkos::create_mirror_view(weight);
      auto       htag  = Kokkos::create_mirror_view(tag);
      // splits a position in cells into the cell index and the offset in [0, 1)
      const auto split = [](double x, int& ic, prtldx_t& off) {
        ic  = static_cast<int>(std::floor(x));
        off = static_cast<prtldx_t>(x - ic);
        if (off >= static_cast<prtldx_t>(1)) {
          ic  += 1;
          off  = static_cast<prtldx_t>(0);
        }
      };
      for (npart_t p = 0; p < K; ++p) {
        for (int d = 0; d < dim; ++d) {
          const double x_prev = static_cast<double>(T) * (1.0 + unit(rng));
          split(x_prev, hi_prev[d](p), hdx_prev[d](p));
          split(hi_prev[d](p) + static_cast<double>(hdx_prev[d](p)) + shift(rng),
                hi[d](p),
                hdx[d](p));
        }
        hux1(p) = static_cast<real_t>(four_vel(rng));
        hux2(p) = static_cast<real_t>(four_vel(rng));
        hux3(p) = static_cast<real_t>(four_vel(rng));
        hw(p)   = static_cast<real_t>(wgt(rng));
        htag(p) = ParticleTag::alive;
      }
      for (int d = 0; d < 3; ++d) {
        Kokkos::deep_copy(i[d], hi[d]);
        Kokkos::deep_copy(i_prev[d], hi_prev[d]);
        Kokkos::deep_copy(dx[d], hdx[d]);
        Kokkos::deep_copy(dx_prev[d], hdx_prev[d]);
      }
      Kokkos::deep_copy(ux1, hux1);
      Kokkos::deep_copy(ux2, hux2);
      Kokkos::deep_copy(ux3, hux3);
      Kokkos::deep_copy(weight, hw);
      Kokkos::deep_copy(tag, htag);
    }
    ParticleArrays prtls;
    prtls.i1 = i[0], prtls.i2 = i[1], prtls.i3 = i[2];
    prtls.i1_prev = i_prev[0], prtls.i2_prev = i_prev[1],
    prtls.i3_prev = i_prev[2];
    prtls.dx1 = dx[0], prtls.dx2 = dx[1], prtls.dx3 = dx[2];
    prtls.dx1_prev = dx_prev[0], prtls.dx2_prev = dx_prev[1],
    prtls.dx3_prev = dx_prev[2];
    prtls.ux1 = ux1, prtls.ux2 = ux2, prtls.ux3 = ux3;
    prtls.phi = phi, prtls.weight = weight, prtls.tag = tag;

    const real_t bound = kernel::CurrentsWriteBound(prtls, K, charge, dt, true);

    // reference: double-precision sum of the single-particle writes
    const int                          ng = nx + 2 * static_cast<int>(N_GHOSTS);
    typename ReferenceSink<D>::field_t J_ref;
    if constexpr (D == Dim::_2D) {
      J_ref = typename ReferenceSink<D>::field_t { "J_ref", ng, ng, 3 };
    } else {
      J_ref = typename ReferenceSink<D>::field_t { "J_ref", ng, ng, ng, 3 };
    }
    ReferenceSink<D> sink {
      J_ref,
      Kokkos::View<int*> {  "nexceed", 1 },
      Kokkos::View<double*> { "maxratio", 1 },
      bound
    };
    Kokkos::parallel_for(
      "ReferenceDeposit",
      K,
      ReferenceDeposit<D, O> { prtls, metric, charge, ONE / dt, sink });

    // tile layout with all particles in tile (1, 1[, 1])
    TileLayout<D> layout;
    ncells_t      ntiles = 1u;
    for (int d = 0; d < 3; ++d) {
      layout.ntiles_per_axis[d]  = (d < dim) ? 3u : 1u;
      ntiles                    *= layout.ntiles_per_axis[d];
    }
    layout.ntiles_total = ntiles;
    layout.tile_size    = T;
    const ncells_t hot  = (D == Dim::_2D) ? (1u * 3u + 1u)
                                          : ((1u * 3u + 1u) * 3u + 1u);
    layout.tile_offsets = array_t<npart_t*> { "tile_offsets", ntiles + 1u };
    {
      auto h = Kokkos::create_mirror_view(layout.tile_offsets);
      for (ncells_t t = 0; t <= ntiles; ++t) {
        h(t) = (t <= hot) ? static_cast<npart_t>(0) : K;
      }
      Kokkos::deep_copy(layout.tile_offsets, h);
    }

    // tiled deposits with the real_t and the fixed-point scratch
    const auto tiled = [&](auto fixed) {
      constexpr bool  FIXED = decltype(fixed)::value;
      ndfield_t<D, 3> J;
      if constexpr (D == Dim::_2D) {
        J = ndfield_t<D, 3> { "J",
                              static_cast<ncells_t>(ng),
                              static_cast<ncells_t>(ng) };
      } else {
        J = ndfield_t<D, 3> { "J",
                              static_cast<ncells_t>(ng),
                              static_cast<ncells_t>(ng),
                              static_cast<ncells_t>(ng) };
      }
      using kernel_t =
        kernel::DepositCurrentsTiled_kernel<SimEngine::SRPIC, metric_t, O, T, FIXED>;
      kernel_t kern { J, prtls, metric, charge, dt, layout, K, bound };
      Kokkos::parallel_for("TiledDeposit",
                           kernel::MakeTiledPolicy(kern, ntiles, 0),
                           kern);
      return J;
    };
    const auto J_real  = tiled(std::false_type {});
    const auto J_fixed = tiled(std::true_type {});
    Kokkos::fence();

    auto h_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {}, J_ref);
    auto h_real = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {}, J_real);
    auto h_fixed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                       J_fixed);
    auto h_nexc  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                      sink.nexceed);
    auto h_ratio = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                       sink.maxratio);

    // rounding of the fixed-point scratch: K writes per value at most
    const double kk          = static_cast<double>(K);
    const double round_fixed = kk * kk * kk * static_cast<double>(bound) *
                               std::ldexp(1.0, -60);
    const double half_ulp = 0.5 * std::numeric_limits<real_t>::epsilon();
    double       err_real = 0.0, err_fixed = 0.0, ref_max = 0.0;
    int          nfail = 0;
    const auto   check = [&](double ref, double vr, double vf) {
      ref_max   = std::fmax(ref_max, std::fabs(ref));
      err_real  = std::fmax(err_real, std::fabs(vr - ref));
      err_fixed = std::fmax(err_fixed, std::fabs(vf - ref));
      // the flushed value is the fixed-point sum rounded to real_t
      const double tol = round_fixed + half_ulp * (std::fabs(ref) + round_fixed);
      if (std::fabs(vf - ref) > tol) {
        ++nfail;
      }
    };
    if constexpr (D == Dim::_2D) {
      for (int a = 0; a < ng; ++a) {
        for (int b = 0; b < ng; ++b) {
          for (int c = 0; c < 3; ++c) {
            check(h_ref(a, b, c), h_real(a, b, c), h_fixed(a, b, c));
          }
        }
      }
    } else {
      for (int a = 0; a < ng; ++a) {
        for (int b = 0; b < ng; ++b) {
          for (int e = 0; e < ng; ++e) {
            for (int c = 0; c < 3; ++c) {
              check(h_ref(a, b, e, c), h_real(a, b, e, c), h_fixed(a, b, e, c));
            }
          }
        }
      }
    }
    std::cerr << "deposit_tiled_fixed D=" << dim << " O=" << O << " T=" << T
              << " K=" << K << "  max|write|/bound=" << h_ratio(0)
              << "  writes above bound=" << h_nexc(0) << "  max|J|=" << ref_max
              << "  max err real=" << err_real << "  max err fixed=" << err_fixed
              << "  fixed-point rounding bound=" << round_fixed << '\n';
    if (h_nexc(0) != 0) {
      throw std::logic_error("deposit_tiled_fixed: a write exceeds the bound");
    }
    if (nfail != 0) {
      throw std::logic_error(
        "deposit_tiled_fixed: fixed-point result outside its rounding bound");
    }
  }

} // namespace

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);
  try {
    run_case<Dim::_2D, 1u, 8u>();
    run_case<Dim::_2D, 2u, 8u>();
    run_case<Dim::_2D, 3u, 8u>();
    run_case<Dim::_2D, 2u, 16u>();
    run_case<Dim::_3D, 1u, 4u>();
    run_case<Dim::_3D, 2u, 4u>();
  } catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
