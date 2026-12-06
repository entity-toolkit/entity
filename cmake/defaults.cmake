# cmake-lint: disable=C0103

# ----------------------------- Defaults ---------------------------------- #
if(DEFINED ENV{Entity_ENABLE_DEBUG})
  set(default_debug
      $ENV{Entity_ENABLE_DEBUG}
      CACHE INTERNAL "Default flag for debug mode")
else()
  set(default_debug
      OFF
      CACHE INTERNAL "Default flag for debug mode")
endif()

set_property(CACHE default_debug PROPERTY TYPE BOOL)

set(default_engine
    "pic"
    CACHE INTERNAL "Default engine")
set(default_precision
    "single"
    CACHE INTERNAL "Default precision")
set(default_deposit
    "zigzag"
    CACHE INTERNAL "Default deposit")
set(default_shape_order
    1
    CACHE INTERNAL "Default shape function order")
set(default_pgen
    "."
    CACHE INTERNAL "Default problem generator")
set(default_sr_metric
    "minkowski"
    CACHE INTERNAL "Default SR metric")
set(default_gr_metric
    "kerr_schild"
    CACHE INTERNAL "Default GR metric")

if(DEFINED ENV{Entity_ENABLE_OUTPUT})
  set(default_output
      $ENV{Entity_ENABLE_OUTPUT}
      CACHE INTERNAL "Default flag for output")
else()
  set(default_output
      ON
      CACHE INTERNAL "Default flag for output")
endif()

set_property(CACHE default_output PROPERTY TYPE BOOL)

if(DEFINED ENV{Entity_ENABLE_GUI})
  set(default_gui
      $ENV{Entity_ENABLE_GUI}
      CACHE INTERNAL "Default flag for GUI")
else()
  set(default_gui
      OFF
      CACHE INTERNAL "Default flag for GUI")
endif()

set_property(CACHE default_gui PROPERTY TYPE BOOL)

if(DEFINED ENV{Entity_ENABLE_MPI})
  set(default_mpi
      $ENV{Entity_ENABLE_MPI}
      CACHE INTERNAL "Default flag for MPI")
else()
  set(default_mpi
      OFF
      CACHE INTERNAL "Default flag for MPI")
endif()

if(DEFINED ENV{Entity_MPI_DEVICE_COPY})
  set(default_mpi_device_copy
      $ENV{Entity_MPI_DEVICE_COPY}
      CACHE INTERNAL "Default flag for copying from device to host for MPI")
else()
  set(default_mpi_device_copy
      OFF
      CACHE INTERNAL "Default flag for copying from device to host for MPI")
endif()

set_property(CACHE default_mpi PROPERTY TYPE BOOL)

if(DEFINED ENV{Entity_ENABLE_GPU_AWARE_MPI})
  set(default_gpu_aware_mpi
      $ENV{Entity_ENABLE_GPU_AWARE_MPI}
      CACHE INTERNAL "Default flag for GPU-aware MPI")
else()
  set(default_gpu_aware_mpi
      ON
      CACHE INTERNAL "Default flag for GPU-aware MPI")
endif()

set_property(CACHE default_gpu_aware_mpi PROPERTY TYPE BOOL)

if(DEFINED ENV{Entity_ENABLE_TILED_DEPOSIT})
  set(default_tiled_deposit
      $ENV{Entity_ENABLE_TILED_DEPOSIT}
      CACHE INTERNAL "Default flag for tiled_deposit tile-blocked kernels")
elseif(DEFINED ENV{Entity_ENABLE_TEAM_POLICY})
  message(WARNING "`Entity_ENABLE_TEAM_POLICY` is deprecated, "
                  "use `Entity_ENABLE_TILED_DEPOSIT` instead")
  set(default_tiled_deposit
      $ENV{Entity_ENABLE_TEAM_POLICY}
      CACHE INTERNAL "Default flag for tiled_deposit tile-blocked kernels")
else()
  set(default_tiled_deposit
      OFF
      CACHE INTERNAL "Default flag for tiled_deposit tile-blocked kernels")
endif()
set_property(CACHE default_tiled_deposit PROPERTY TYPE BOOL)

if(DEFINED ENV{Entity_ENABLE_VENDOR_SORT})
  set(default_vendor_sort
      $ENV{Entity_ENABLE_VENDOR_SORT}
      CACHE INTERNAL
            "Default flag for vendor sort_by_key (oneDPL/Thrust/rocThrust)")
else()
  set(default_vendor_sort
      ON
      CACHE INTERNAL
            "Default flag for vendor sort_by_key (oneDPL/Thrust/rocThrust)")
endif()
set_property(CACHE default_vendor_sort PROPERTY TYPE BOOL)

set(default_tiled_deposit_tile_size
    8
    CACHE INTERNAL "Default tile edge length in cells for tiled_deposit")

set(default_tiled_deposit_tile_size_3d
    0
    CACHE INTERNAL
          "Default 3D tile edge length for tiled_deposit (0: the common one)")

set(default_tiled_deposit_drift
    1
    CACHE INTERNAL
          "Default tiled-deposit scratch halo drift (cells between sorts)")

set(default_tiled_deposit_fixed_point
    OFF
    CACHE INTERNAL
          "Default flag for the fixed-point tile scratch of the tiled current deposit")
set_property(CACHE default_tiled_deposit_fixed_point PROPERTY TYPE BOOL)
