/**
 * @file defaults.h
 * @brief Default values for the simulation parameters
 * @namespaces:
 *   - ntt::defaults::
 * @note These values are used when the user does not provide them in the input file
 */

#ifndef GLOBAL_DEFAULTS_H
#define GLOBAL_DEFAULTS_H

#include "global.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ntt::defaults {
  inline constexpr std::string_view input_filename = "input";

  inline constexpr real_t correction = 1.0;
  inline constexpr real_t cfl        = 0.95;

  inline constexpr unsigned short current_filters = 0;

  inline constexpr std::size_t tiled_deposit_team_size = 0;

  inline constexpr std::string_view em_pusher      = "Boris";
  inline constexpr std::string_view ph_pusher      = "Photon";
  inline constexpr timestep_t       clear_interval = 100;

  namespace fieldsolver {
    inline constexpr real_t delta_x = 0.0;

    inline constexpr real_t delta_y = 0.0;
    inline constexpr real_t beta_xy = 0.0;
    inline constexpr real_t beta_yx = 0.0;

    inline constexpr real_t delta_z = 0.0;
    inline constexpr real_t beta_xz = 0.0;
    inline constexpr real_t beta_zx = 0.0;
    inline constexpr real_t beta_yz = 0.0;
    inline constexpr real_t beta_zy = 0.0;
  } // namespace fieldsolver

  namespace qsph {
    inline constexpr real_t r0 = 0.0;
    inline constexpr real_t h  = 0.0;
  } // namespace qsph

  namespace ks {
    inline constexpr real_t a = 0.0;
  } // namespace ks

  namespace gr {
    inline constexpr real_t         pusher_eps   = 1e-6;
    inline constexpr unsigned short pusher_niter = 10;
  } // namespace gr

  namespace bc {
    namespace match {
      inline constexpr real_t ds_frac = 0.01;
    } // namespace match

    namespace absorb {
      inline constexpr real_t ds_frac = 0.01;
    } // namespace absorb
  } // namespace bc

  namespace output {
    inline constexpr std::string_view format          = "BPFile";
    inline constexpr timestep_t       interval        = 100;
    inline constexpr unsigned short   smooth_order    = 0;
    inline constexpr std::string_view smooth_method   = "spline";
    inline constexpr npart_t          prtl_stride     = 100;
    inline constexpr real_t           spec_emin       = 1e-3;
    inline constexpr real_t           spec_emax       = 1e3;
    inline constexpr bool             spec_log        = true;
    inline constexpr std::size_t      spec_num_e_bins = 200;

    inline auto stats_quantities() -> std::vector<std::string> {
      return { "B^2", "E^2", "ExB", "Rho", "T00" };
    }
  } // namespace output

  namespace checkpoint {
    inline constexpr timestep_t       interval   = 1000;
    inline constexpr int              keep       = 2;
    inline constexpr std::string_view walltime   = "00:00:00";
    inline constexpr std::string_view write_path = "%s.ckpt";
  } // namespace checkpoint

  namespace diag {
    inline constexpr timestep_t       interval  = 1;
    inline constexpr std::string_view log_level = "VERBOSE";
  } // namespace diag

  namespace adios2 {
    // BP5 tuning for large-scale parallel filesystems. Values mirror ADIOS2's
    // own built-in defaults; aggregators_per_node == 0 leaves the default of
    // one aggregator per node in place.
    inline constexpr int         aggregators_per_node = 0;
    inline constexpr std::size_t max_shm_size         = 4294967296ull; // 4 GiB
    inline constexpr std::size_t buffer_chunk_size    = 16777216ull;   // 16 MiB
  } // namespace adios2

  namespace gca {
    inline constexpr real_t EovrB_max = 0.9;
  } // namespace gca

  namespace synchrotron {
    inline constexpr real_t energy_min = 1e-3;
    inline constexpr real_t gamma_rad  = 1.0;
    inline constexpr real_t gamma_qed  = 10.0;
  } // namespace synchrotron

  namespace compton {
    inline constexpr real_t energy_min = 1e-3;
    inline constexpr real_t gamma_rad  = 1.0;
    inline constexpr real_t gamma_qed  = 10.0;
  } // namespace compton

  namespace twobody {
    inline constexpr real_t thomson_optical_depth = 1.0;
  } // namespace twobody
} // namespace ntt::defaults

#endif // GLOBAL_DEFAULTS_H
