# cmake-lint: disable=C0103,C0111,E1120,R0913,R0915

cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0110 NEW)

set(PROJECT_NAME entity)

execute_process(
  COMMAND git describe --tags --first-parent --match "v[0-9]*" --dirty
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE ENTITY_GIT_DESCRIBE
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)

if(ENTITY_GIT_DESCRIBE MATCHES "^v([0-9]+\\.[0-9]+\\.[0-9]+)")
  set(ENTITY_VERSION_NUM "${CMAKE_MATCH_1}")
else()
  # no git repo (or no reachable version tag): use a placeholder version
  message(WARNING "Could not determine Entity version from git tags")
  set(ENTITY_VERSION_NUM "0.0.0")
  set(ENTITY_GIT_DESCRIBE "v0.0.0-unknown")
endif()
string(REGEX REPLACE "^v" "" ENTITY_VERSION_FULL "${ENTITY_GIT_DESCRIBE}")

project(
  ${PROJECT_NAME}
  VERSION ${ENTITY_VERSION_NUM}
  LANGUAGES CXX C)
add_compile_options("-D ENTITY_VERSION=\"${ENTITY_VERSION_FULL}\"")
set(hash_cmd "git diff --quiet src/ && echo $(git rev-parse HEAD) ")
string(APPEND hash_cmd "|| echo $(git rev-parse HEAD)-mod")
execute_process(
  COMMAND bash -c ${hash_cmd}
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE GIT_HASH
  ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
message(STATUS "Git hash: ${GIT_HASH}")
add_compile_options("-D ENTITY_GIT_HASH=\"${GIT_HASH}\"")

set(CMAKE_CXX_EXTENSIONS OFF)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/styling.cmake)

# ----------------------------- Configurations ----------------------------- #
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/defaults.cmake)

# defaults
set(DEBUG
    ${default_debug}
    CACHE BOOL "Debug mode")

set(precision
    ${default_precision}
    CACHE STRING "Precision")

set(deposit
    ${default_deposit}
    CACHE STRING "Deposit")

set(shape_order
    ${default_shape_order}
    CACHE STRING "Shape function")

set(pgen
    ${default_pgen}
    CACHE STRING "Problem generator")

set(output
    ${default_output}
    CACHE BOOL "Enable output")
set(mpi
    ${default_mpi}
    CACHE BOOL "Use MPI")

set(gpu_aware_mpi
    ${default_gpu_aware_mpi}
    CACHE BOOL "Enable GPU-aware MPI")

set(tiled_deposit
    ${default_tiled_deposit}
    CACHE BOOL "Enable tile-blocked deposit/pusher kernels")
set(tiled_deposit_tile_size
    ${default_tiled_deposit_tile_size}
    CACHE STRING "tiled deposit tile edge length in cells")
set(tiled_deposit_tile_sizes
    "4;6;8;10;12;14;16;18;20;24"
    CACHE STRING "tiled deposit tile-size choices")
set(tiled_deposit_tile_size_3d
    ${default_tiled_deposit_tile_size_3d}
    CACHE STRING
          "tiled deposit tile edge length in cells in 3D (0: tiled_deposit_tile_size)")
set(tiled_deposit_drift
    ${default_tiled_deposit_drift}
    CACHE STRING "tiled deposit scratch halo drift in cells")
set(tiled_deposit_fixed_point
    ${default_tiled_deposit_fixed_point}
    CACHE BOOL "Accumulate the tile scratch of the tiled current deposit in fixed point (native integer atomics)")
set(vendor_sort
    ${default_vendor_sort}
    CACHE BOOL "Use the vendor sort_by_key")

# -------------------------- Compilation settings -------------------------- #
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(${DEBUG} STREQUAL "OFF")
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "CMake build type")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DNDEBUG -O3")
else()
  set(CMAKE_BUILD_TYPE
      Debug
      CACHE STRING "CMake build type")
  set(CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -DDEBUG -Wall -Wextra -Wno-unknown-pragmas")
endif()

# options
set(precisions
    "single" "double"
    CACHE STRING "Precisions")

set(deposits
    "zigzag" "esirkepov"
    CACHE STRING "Deposits")

if(${deposit} STREQUAL "zigzag")
  set(shape_order
      ${default_shape_order}
      CACHE STRING "Shape functions")
endif()

set(shape_orders
    "1;2;3;4;5;6;7;8;9;10;11"
    CACHE STRING "Shape orders")

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/config.cmake)

# ------------------------- Third-Party Tests ------------------------------ #
set(BUILD_TESTING
    OFF
    CACHE BOOL "Build tests")

# ------------------------ Third-party dependencies ------------------------ #
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies.cmake)

find_or_fetch_dependency(Kokkos FALSE QUIET)
set(DEPENDENCIES Kokkos::kokkos)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# -------------------------------- Main code ------------------------------- #
set_precision(${precision})
set_shape_order(${shape_order})
if("${Kokkos_DEVICES}" MATCHES "CUDA")
  add_compile_options("-D CUDA_ENABLED")
  set(DEVICE_ENABLED ON)
  add_compile_options("-D DEVICE_ENABLED")
elseif("${Kokkos_DEVICES}" MATCHES "HIP")
  add_compile_options("-D HIP_ENABLED")
  set(DEVICE_ENABLED ON)
  add_compile_options("-D DEVICE_ENABLED")
elseif("${Kokkos_DEVICES}" MATCHES "SYCL")
  add_compile_options("-D SYCL_ENABLED")
  set(DEVICE_ENABLED ON)
  add_compile_options("-D DEVICE_ENABLED")
else()
  set(DEVICE_ENABLED OFF)
endif()

if(("${Kokkos_DEVICES}" MATCHES "CUDA")
   OR ("${Kokkos_DEVICES}" MATCHES "HIP")
   OR ("${Kokkos_DEVICES}" MATCHES "SYCL"))
  set(DEVICE_ENABLED ON)
else()
  set(DEVICE_ENABLED OFF)
endif()

if(NOT ${DEVICE_ENABLED})
  set(vendor_sort OFF)
endif()

if(NOT ${DEVICE_ENABLED} OR NOT ${mpi})
  set(gpu_aware_mpi OFF)
endif()

# tiled deposit
if(${tiled_deposit})
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/tiled_deposit.cmake)
else()
  message(
    STATUS "tiled_deposit=OFF; using global deposit scheme with ScatterViews")
endif()

# vendor-specific sorting routines
if(${vendor_sort})
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor_sort.cmake)
else()
  message(STATUS "vendor_sort=OFF; forcing Kokkos::BinSort "
                 "fallback for spatial sort_by_key")
endif()

# MPI
if(${mpi})
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/mpi.cmake)
endif()

# Output
if(${output})
  find_or_fetch_dependency(adios2 FALSE QUIET)
  add_compile_options("-D OUTPUT_ENABLED")
  if(${mpi})
    set(DEPENDENCIES ${DEPENDENCIES} adios2::cxx_mpi)
  else()
    set(DEPENDENCIES ${DEPENDENCIES} adios2::cxx)
  endif()
endif()

link_libraries(${DEPENDENCIES})

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/)
add_subdirectory(${SRC_DIR}/global ${CMAKE_CURRENT_BINARY_DIR}/global)
add_subdirectory(${SRC_DIR}/metrics ${CMAKE_CURRENT_BINARY_DIR}/metrics)
add_subdirectory(${SRC_DIR}/kernels ${CMAKE_CURRENT_BINARY_DIR}/kernels)
add_subdirectory(${SRC_DIR}/archetypes ${CMAKE_CURRENT_BINARY_DIR}/archetypes)
add_subdirectory(${SRC_DIR}/framework ${CMAKE_CURRENT_BINARY_DIR}/framework)
add_subdirectory(${SRC_DIR}/output ${CMAKE_CURRENT_BINARY_DIR}/output)

# ------------------------------- Main source ------------------------------ #

if(NOT DEFINED pgens)
  set(single_pgen_mode ON)
  get_available_pgens(available_pgens)
  if(NOT ${pgen} STREQUAL ${default_pgen})
    set(pgen_suffix "")
    set_problem_generator(${pgen})
    add_subdirectory(${SRC_DIR}/engines ${CMAKE_CURRENT_BINARY_DIR}/engines)
    add_subdirectory(${SRC_DIR} ${CMAKE_CURRENT_BINARY_DIR}/src)
  endif()
  list(APPEND problem_generators ${available_pgens})
else()
  set(single_pgen_mode OFF)
  get_available_pgens(available_pgens)
  set(pgens_short "")
  foreach(pg ${pgens})
    string(REPLACE "./" "" pg_nodir ${pg})
    string(REPLACE "/" "_" pg_nodir ${pg_nodir})
    set(pgen_suffix "_${pg_nodir}")
    set_problem_generator(${pg})
    add_subdirectory(${SRC_DIR}/engines
                     ${CMAKE_CURRENT_BINARY_DIR}/${pg_nodir}/engines)
    add_subdirectory(${SRC_DIR} ${CMAKE_CURRENT_BINARY_DIR}/${pg_nodir}/src)
    list(APPEND pgens_short ${PGEN})
  endforeach()
  list(APPEND problem_generators ${available_pgens})
endif()

if(TESTS)
  # ---------------------------------- Tests --------------------------------- #
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests.cmake)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/report.cmake)
