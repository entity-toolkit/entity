/**
 * @file global.h
 * @brief Global constants, macros, aliases and enums
 * @implements
 *   - ntt::N_GHOSTS
 *   - macro COORD
 *   - macro HERE
 *   - enum Dimension, enum Dim
 *   - enum ntt::em
 *   - enum ntt::cur
 *   - enum ntt::ParticleTag    // dead, alive
 *   - type PrepareOutputFlags
 *   - enum PrepareOutput
 *   - enum CellLayer           // allLayer, activeLayer, minGhostLayer,
 *                                 minActiveLayer, maxActiveLayer, maxGhostLayer
 *   - enum Idx                // U, D, T, XYZ, Sph, PU, PD
 *   - enum Crd                // Cd, Ph, XYZ, Sph
 *   - enum in                 // x1, x2, x3
 *   - enum bc_in                // Px1, Mx1, Px2, Mx2, Px3, Mx3
 *   - type box_region_t
 *   - files::LogFile, files::ErrFile, files::InfoFile
 *   - type prtldx_t
 *   - type real_t
 *   - type tuple_t
 *   - type list_t
 *   - type coord_t
 *   - type vec_t
 *   - type duration_t
 *   - type simtime_t
 *   - type timestep_t
 *   - type ncells_t
 *   - type npart_t
 *   - type timestamp_t
 *   - type cellidx_t
 *   - type prtlidx_t
 *   - type idx_t
 *   - type spidx_t
 *   - type dim_t
 *   - type path_t
 *   - type cell_range_t
 *   - type prtl_slice_t
 *   - type boundaries_t
 *   - ntt::GlobalInitialize -> void
 *   - ntt::GlobalFinalize -> void
 *   - enum ntt::DiagFlags
 * @cpp:
 *   - global.cpp
 * @namespaces:
 *   - ntt::
 *   - files::
 * @macros:
 *   - MPI_ENABLED
 * @note
 * CellLayer enum:
 *
 * min/max layers have N_GHOSTS cells
 *
 * allLayer:                 .* *|* * * * * * * * *\* *.
 * activeLayer:              .   |* * * * * * * * *\   .
 * minGhostLayer:            .* *|                 \   .
 * minActiveLayer:           .   |* *              \   .
 * maxActiveLayer:           .   |              * *\   .
 * maxGhostLayer:            .   |                 \* *.
 *
 * @example
 * Usage of the CellLayer enum:
 *
 * 1. box_region_t<Dim2>{ CellLayer::minGhostLayer, CellLayer::maxGhostLayer }
 * results in a region [ [ i1min - N_GHOSTS, i1min ),
 *                       [ i2max, i2max + N_GHOSTS ) ]
 * i.e.,
 *    . . . . . . . . . .
 *    .* *              .
 *    .* *              .
 *    .   ^= = = = =^   .
 *    .   |         \   .
 *    .   |         \   .
 *    .   |         \   .
 *    .   ^- - - - -^   .
 *    .                 .
 *    .                 .
 *    . . . . . . . . . .
 *
 * 2. box_region_t<Dim3>{ CellLayer::activeLayer,
 *                     CellLayer::maxActiveLayer,
 *                     CellLayer::allLayer }
 * results in a region [ [ i1min, i1max ),
 *                       [ i2max - N_GHOSTS, i2max ),
 *                       [ i3min - N_GHOSTS, i3max + N_GHOSTS ) ]
 * i.e., in x1 & x2 slice
 *    . . . . . . . . . .
 *    .                 .
 *    .                 .
 *    .   ^= = = = =^   .
 *    .   |* * * * *\   .
 *    .   |* * * * *\   .
 *    .   |         \   .
 *    .   |         \   .
 *    .   ^- - - - -^   .
 *    .                 .
 *    .                 .
 *    . . . . . . . . . .
 */

#ifndef GLOBAL_GLOBAL_H
#define GLOBAL_GLOBAL_H

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <utility>
#include <vector>

#pragma nv_diag_suppress 20011
#pragma nv_diag_suppress 20013

#define HERE __FILE__, __func__, __LINE__

namespace files {
  enum : std::uint8_t {
    LogFile = 1,
    ErrFile,
    InfoFile
  };
} // namespace files

namespace ntt {

#if !defined(SHAPE_ORDER)
  #define SHAPE_ORDER 0
  inline constexpr std::uint32_t N_GHOSTS = 2;
#else  // SHAPE_ORDER
  inline constexpr std::uint32_t N_GHOSTS = static_cast<std::uint32_t>(
                                              (SHAPE_ORDER + 1) / 2) +
                                            1;
#endif // SHAPE_ORDER

// Coordinate shift to account for ghost cells
#define COORD(I)                                                               \
  (static_cast<real_t>(static_cast<int>((I)) - static_cast<int>(N_GHOSTS)))

  enum em : std::uint8_t {
    ex1 = 0u,
    ex2 = 1u,
    ex3 = 2u,
    dx1 = 0u,
    dx2 = 1u,
    dx3 = 2u,
    bx1 = 3u,
    bx2 = 4u,
    bx3 = 5u,
    hx1 = 3u,
    hx2 = 4u,
    hx3 = 5u
  };

  enum cur : std::uint8_t {
    jx1 = 0u,
    jx2 = 1u,
    jx3 = 2u
  };

  enum pldi : std::uint8_t {
    spcCtr = 0u,
    domIdx = 1u
  };

  enum ParticleTag : short { // NOLINT
    dead = 0,
    alive
  };

  void GlobalInitialize(int argc, char* argv[]);

  void GlobalFinalize();

} // namespace ntt

/* global scope enums & aliases --------------------------------------------- */

enum Dimension : std::uint8_t {
  _1D = 1u,
  _2D = 2u,
  _3D = 3u,
  _4D = 4u
};

enum class CellLayer : std::uint8_t {
  allLayer,
  activeLayer,
  minGhostLayer,
  minActiveLayer,
  maxActiveLayer,
  maxGhostLayer
};

enum class Idx : std::uint8_t {
  U,   // contravariant
  D,   // covariant
  T,   // tetrad
  XYZ, // Cartesian
  Sph, // spherical
  PU,  // physical contravariant
  PD,  // physical covariant
};

enum class Crd : std::uint8_t {
  Cd,  // code units
  Ph,  // physical units
  XYZ, // Cartesian
  Sph, // spherical
};

enum class in : std::uint8_t {
  x1 = 0u,
  x2 = 1u,
  x3 = 2u,
};

enum class bc_in : int8_t {
  Mx1 = -1,
  Px1 = 1,
  Mx2 = -2,
  Px2 = 2,
  Mx3 = -3,
  Px3 = 3,
};

template <Dimension D>
using box_region_t = CellLayer[D];

/* config flags ------------------------------------------------------------- */

namespace PrepareOutput {
  enum PrepareOutputFlags_ : std::uint8_t {
    None                        = 0u,
    InterpToCellCenterFromEdges = 1u << 0u,
    InterpToCellCenterFromFaces = 1u << 1u,
    ConvertToHat                = 1u << 2u,
    ConvertToPhysCntrv          = 1u << 3u,
    ConvertToPhysCov            = 1u << 4u,
  };
} // namespace PrepareOutput

using PrepareOutputFlags = std::uint8_t;

namespace Timer {
  enum TimerFlags_ : std::uint8_t {
    None              = 0u,
    PrintTotal        = 1u << 0u,
    PrintTitle        = 1u << 1u,
    AutoConvert       = 1u << 2u,
    PrintOutput       = 1u << 3u,
    PrintParticleSort = 1u << 4u,
    PrintCheckpoint   = 1u << 5u,
    PrintNormed       = 1u << 6u,
    PrintRender       = 1u << 7u,
    Default = 0u | PrintNormed | PrintTotal | PrintTitle | AutoConvert,
  };
} // namespace Timer

using TimerFlags = std::uint8_t;

namespace Diag {
  enum DiagFlags_ : std::uint8_t {
    None     = 0u,
    Progress = 1u << 0u,
    Timers   = 1u << 1u,
    Species  = 1u << 2u,
    Colorful = 1u << 3u,
    Default  = 0u | Progress | Timers | Species | Colorful,
  };

} // namespace Diag

using DiagFlags = std::uint8_t;

namespace Comm {
  enum CommTags_ : std::uint16_t {
    None = 0u,
    E    = 1u << 0u,
    B    = 1u << 1u,
    J    = 1u << 2u,
    D    = 1u << 3u,
    D0   = 1u << 4u,
    B0   = 1u << 5u,
    H    = 1u << 6u,
    Bckp = 1u << 7u,
    Buff = 1u << 8u,
  };
} // namespace Comm

using CommTags = std::uint16_t;

namespace WriteMode {
  enum WriteModeTags_ : std::uint8_t {
    None      = 0u,
    Fields    = 1u << 0u,
    Particles = 1u << 1u,
    Spectra   = 1u << 2u,
    Stats     = 1u << 3u,
  };
} // namespace WriteMode

using WriteModeTags = std::uint8_t;

namespace BC {
  enum BCTags_ : std::uint16_t {
    None = 0u,
    Ex1  = 1u << 0u,
    Ex2  = 1u << 1u,
    Ex3  = 1u << 2u,
    Bx1  = 1u << 3u,
    Bx2  = 1u << 4u,
    Bx3  = 1u << 5u,
    Dx1  = 1u << 0u,
    Dx2  = 1u << 1u,
    Dx3  = 1u << 2u,
    Hx1  = 1u << 3u,
    Hx2  = 1u << 4u,
    Hx3  = 1u << 5u,
    Jx1  = 1u << 6u,
    Jx2  = 1u << 7u,
    Jx3  = 1u << 8u,
    B    = 0u | Bx1 | Bx2 | Bx3,
    E    = 0u | Ex1 | Ex2 | Ex3,
    D    = 0u | Dx1 | Dx2 | Dx3,
    H    = 0u | Hx1 | Hx2 | Hx3,
    J    = 0u | Jx1 | Jx2 | Jx3,
  };
} // namespace BC

using BCTags = std::uint16_t;

namespace Inj {
  enum InjTags_ : std::uint8_t {
    None        = 0u,
    AssumeEmpty = 1u << 0u,
  };
} // namespace Inj

using InjTags = std::uint8_t;

/* aliases ------------------------------------------------------------------ */

using Dim = Dimension;

// Defining precision-based constants and types
using prtldx_t = float;
#if defined(SINGLE_PRECISION)
using real_t = float;
#else
using real_t = double;
#endif

namespace Range {
  constexpr std::pair<real_t, real_t> All = {
    -std::numeric_limits<real_t>::infinity(),
    std::numeric_limits<real_t>::infinity()
  };
  constexpr real_t Min = -std::numeric_limits<real_t>::infinity();
  constexpr real_t Max = std::numeric_limits<real_t>::infinity();
}; // namespace Range

// ND list alias
template <typename T, Dimension D>
using tuple_t = T[D];

// list alias of size N
template <typename T, unsigned short N>
using list_t = T[N];

// ND coordinate alias
template <Dimension D>
using coord_t = tuple_t<real_t, D>;

// ND vector alias
template <Dimension D>
using vec_t = tuple_t<real_t, D>;

// time/duration
using duration_t = double;
using simtime_t  = double;
using timestep_t = std::uint32_t;
using ncells_t   = std::uint32_t;
using npart_t    = std::uint32_t;

// walltime
using timestamp_t = std::chrono::time_point<std::chrono::system_clock>;

// index/number
using cellidx_t = const ncells_t;
using prtlidx_t = const npart_t;
using idx_t     = std::uint8_t;
using spidx_t   = std::uint8_t;
using dim_t     = std::uint8_t;

// utility
using path_t = std::filesystem::path;

using cell_range_t = std::pair<ncells_t, ncells_t>;
using prtl_slice_t = std::pair<npart_t, npart_t>;

template <typename T>
using boundaries_t = std::vector<std::pair<T, T>>;

#endif // GLOBAL_GLOBAL_H
