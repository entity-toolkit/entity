/**
 * @file framework/containers/particles.h
 * @brief Definition of the particle container class
 * @implements
 *   - ntt::ParticleArrays
 *   - ntt::Particles<> : ntt::ParticleSpecies, ntt::ParticleArrays
 * @cpp:
 *   - particles.cpp
 *   - particles_sort.cpp
 *   - comm/particles.cpp
 *   - io/particles.cpp
 *   - checkpoint/particles.cpp
 * @namespaces:
 *   - ntt::
 * @macros:
 *   - MPI_ENABLED
 */

#ifndef FRAMEWORK_CONTAINERS_PARTICLES_H
#define FRAMEWORK_CONTAINERS_PARTICLES_H

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"
#include "utils/formatting.h"

#include "framework/containers/species.h"
#include "framework/domain/grid.h"

#if defined(MPI_ENABLED)
  #include "arch/mpi_tags.h"
#endif

#include <Kokkos_Core.hpp>

#if defined(OUTPUT_ENABLED)
  #include <adios2.h>
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace ntt {

#if defined(MPI_ENABLED)
  /**
   * @brief Particle exchange plan of a domain, shared by its species: the
   *        communicated neighbor directions, in the order of
   *        dir::Directions<D>::all, and the cell-index shift of a particle
   *        leaving with each tag (indexed by tag, per axis).
   */
  struct PrtlCommPlan {
    struct Direction {
      short tag { 0 };        // tag of the particles leaving in this direction
      int   send_rank { -1 }; // rank of the neighbor in this direction
      int   recv_rank { -1 }; // rank of the neighbor in the opposite direction
      bool  local { false };  // periodic self-wrap: wrapped in place, not sent
    };

    std::vector<Direction>               dirs;
    Kokkos::Array<int, mpi::MaxPrtlTags> shift1 {}, shift2 {}, shift3 {};
  };
#endif

  struct ParticleArrays {
    spidx_t sp;

    ParticleArrays(spidx_t sp = 0u) : sp { sp } {}

    // Cell indices of the current particle
    array_t<int*>      i1, i2, i3;
    // Displacement of a particle within the cell
    array_t<prtldx_t*> dx1, dx2, dx3;
    // Three spatial components of the covariant 4-velocity (physical units)
    array_t<real_t*>   ux1, ux2, ux3;
    // Particle weights.
    array_t<real_t*>   weight;
    // Previous timestep coordinates
    array_t<int*>      i1_prev, i2_prev, i3_prev;
    array_t<prtldx_t*> dx1_prev, dx2_prev, dx3_prev;
    // Array to tag the particles
    array_t<short*>    tag;
    // Array to store real-valued payloads
    array_t<real_t**>  pld_r;
    // Array to store integer-valued payloads
    array_t<npart_t**> pld_i;
    // phi coordinate (for axisymmetry)
    array_t<real_t*>   phi;
  };

  /**
   * @brief Container class to carry particle information for a specific species
   * @tparam D The dimension of the simulation
   * @tparam S The simulation engine being used
   */
  template <Dimension D, Coord::type C>
  struct Particles : public ParticleSpecies,
                     public ParticleArrays {
  private:
    // Number of currently active (used) particles
    npart_t m_npart { 0 };
    npart_t m_counter { 0 };
    bool    m_is_sorted { false };

#if !defined(MPI_ENABLED)
    const uint8_t m_ntags { 2u };
#else // MPI_ENABLED
    const uint8_t m_ntags { (uint8_t)(2 + math::pow(3, (int)D) - 1) };
#endif

    // tiled_deposit: tile metadata produced by SortSpatially
    // and consumed by the tiled deposit / pusher kernels. Lazily
    // allocated on first sort. The sort backend itself (oneDPL on SYCL,
    // Thrust on CUDA, std::sort on Host, Kokkos::BinSort otherwise) is
    // selected at compile time based on the Kokkos device and the
    // vendor libraries detected by CMake.
    TileLayout<D> m_tile_layout {};

#if defined(TILED_DEPOSIT) &&                                                  \
  ((defined(SYCL_ENABLED) && defined(ONEDPL_ENABLED)) ||                       \
   (defined(CUDA_ENABLED) && defined(THRUST_ENABLED)) ||                       \
   (defined(HIP_ENABLED) && defined(ROCTHRUST_ENABLED)))
    // Persistent, grow-only scratch reused by every SortSpatially call so
    // the sort makes (almost) no per-call device allocations. npart grows
    // slowly and monotonically over a run, so these reallocate only a
    // handful of times (grow-only, with headroom) instead of the sort
    // churning ~6 transient device buffers every call. On the SYCL /
    // Level-Zero USM pooling allocator (Aurora) that per-sort churn
    // otherwise accumulates retained pool blocks until the device OOMs
    // mid-run on a sort buffer -- see the notes in SortSpatially and
    // apply_permutation_to_soa. `m_sort_keys` / `m_sort_perm` are reused
    // only on the SYCL/oneDPL path, whose sort is in place; the CUDA/HIP
    // double-buffer dispatch keeps using fresh transients (it may hand back
    // a different buffer). The per-type gather scratch is reused on every
    // vendor backend.
    array_t<ncells_t*>      m_sort_keys {};
    // the tile keys in the narrowest unsigned type holding the bin count
    // (SYCL/oneDPL: its radix sort makes one pass per 4 key bits)
    array_t<std::uint8_t*>  m_sort_keys8 {};
    array_t<std::uint16_t*> m_sort_keys16 {};
    prtl_perm_t             m_sort_perm {};
    // gather scratch of the permutation, one per permuted member: i1..i3,
    // dx1..dx3, (ux1, ux2, ux3, weight, phi), tag and the payloads
    array_t<int*>           m_sort_scratch_i[3] {};
    array_t<prtldx_t*>      m_sort_scratch_dx[3] {};
    array_t<real_t*>        m_sort_scratch_u[5] {};
    array_t<short*>         m_sort_scratch_tag {};
    array_t<real_t**>       m_sort_scratch_pld_r {};
    array_t<npart_t**>      m_sort_scratch_pld_i {};
#endif

#if defined(MPI_ENABLED)
    // persistent, grow-only buffers of the particle exchange (Communicate):
    // per-tag counts and cursors, the slots of the non-alive particles, and
    // the send and receive buffers per type
    array_t<npart_t*>  m_comm_counts {};
    array_t<npart_t*>  m_comm_cursor {};
    array_t<npart_t*>  m_comm_holes {};
    // per-tag tables read by the kernels over all particles: [local | shift1 |
    // shift2 | shift3] (mpi::MaxPrtlTags entries each, uploaded only when they
    // change) and the first hole slot of every tag (uploaded every exchange)
    array_t<int*>      m_comm_tables {};
    std::vector<int>   m_comm_tables_uploaded {};
    array_t<npart_t*>  m_comm_start {};
    array_t<int*>      m_comm_send_int {}, m_comm_recv_int {};
    array_t<real_t*>   m_comm_send_real {}, m_comm_recv_real {};
    array_t<prtldx_t*> m_comm_send_prtldx {}, m_comm_recv_prtldx {};
    array_t<real_t*>   m_comm_send_pld_r {}, m_comm_recv_pld_r {};
    array_t<npart_t*>  m_comm_send_pld_i {}, m_comm_recv_pld_i {};
#endif

  public:
    // for empty allocation
    Particles() {}

    /**
     * @brief Constructor for the particle container
     * @param index The index of the species (starts from 1)
     * @param label The label for the species
     * @param m The mass of the species
     * @param ch The charge of the species
     * @param maxnpart The maximum number of allocated particles for the species
     * @param clearing_interval The interval for clearing the particles
     * @param spatial_sorting_interval The interval for spatial sorting of the particles
     * @param particle_pusher_flags The pusher(s) assigned for the species
     * @param use_tracking Use particle tracking for the species
     * @param radiative_drag_flags The radiative drag mechanism(s) assigned for the species
     * @param emission_policy_flag The emission policy assigned for the species
     * @param npld_r The number of real-valued payloads for the species
     * @param npld_i The number of integer-valued payloads for the species
     */
    Particles(spidx_t             index,
              const std::string&  label,
              float               m,
              float               ch,
              npart_t             maxnpart,
              timestep_t          clearing_interval,
              timestep_t          spatial_sorting_interval,
              ParticlePusherFlags particle_pusher_flags,
              bool                use_tracking,
              RadiativeDragFlags  radiative_drag_flags,
              EmissionTypeFlag    emission_policy_flag,
              unsigned short      npld_r,
              unsigned short      npld_i);

    /**
     * @brief Constructor for the particle container
     * @overload
     * @param spec The particle species container
     */
    Particles(const ParticleSpecies& spec)
      : Particles(spec.index(),
                  spec.label(),
                  spec.mass(),
                  spec.charge(),
                  spec.maxnpart(),
                  spec.clearing_interval(),
                  spec.spatial_sorting_interval(),
                  spec.pusher(),
                  spec.use_tracking(),
                  spec.radiative_drag_flags(),
                  spec.emission_policy_flag(),
                  spec.npld_r(),
                  spec.npld_i()) {}

    Particles(const Particles&)            = delete;
    Particles& operator=(const Particles&) = delete;

    ~Particles() = default;

    /**
     * @brief Loop over all active particles
     * @returns A 1D Kokkos range policy of size of `npart`
     */
    auto rangeActiveParticles() const -> range_t<Dim::_1D> {
      return CreateParticleRangePolicy<Dim::_1D>({ 0u }, { npart() });
    }

    /**
     * @brief Loop over all particles
     * @returns A 1D Kokkos range policy of size of `npart`
     */
    auto rangeAllParticles() const -> range_t<Dim::_1D> {
      return CreateParticleRangePolicy<Dim::_1D>({ 0u }, { maxnpart() });
    }

    /* getters -------------------------------------------------------------- */
    /**
     * @brief Get the number of active particles
     */
    [[nodiscard]]
    auto npart() const -> npart_t {
      return m_npart;
    }

    /**
     * @brief Get the particle counter
     */
    [[nodiscard]]
    auto counter() const -> npart_t {
      return m_counter;
    }

    /**
     * @brief Check if particles are sorted by tag
     */
    [[nodiscard]]
    auto is_sorted() const -> bool {
      return m_is_sorted;
    }

    /**
     * @brief Get the number of distinct tags possible
     */
    [[nodiscard]]
    auto ntags() const -> uint8_t {
      return m_ntags;
    }

#if defined(TILED_DEPOSIT)
    // Build m_tile_layout.tile_offsets / npart_partitioned from the
    // already-sorted tile-index keys (of any unsigned key type), on the
    // device; only the alive count is copied to the host. A separate member
    // function (not a lambda local to SortSpatially) so the inner device
    // kernel is not an extended __device__ lambda nested inside another
    // lambda — which nvcc forbids.
    // NOTE: must be public — nvcc forbids an extended __host__ __device__
    // lambda inside a member function with private/protected access.
    template <typename K>
    void compute_tile_offsets(const array_t<K*>& tile_indices,
                              ncells_t           total_tiles,
                              npart_t            npart_local);
#endif

    [[nodiscard]]
    auto memory_footprint() const -> std::size_t {
      std::size_t footprint  = 0;
      footprint             += sizeof(int) * i1.extent(0);
      footprint             += sizeof(int) * i2.extent(0);
      footprint             += sizeof(int) * i3.extent(0);
      footprint             += sizeof(prtldx_t) * dx1.extent(0);
      footprint             += sizeof(prtldx_t) * dx2.extent(0);
      footprint             += sizeof(prtldx_t) * dx3.extent(0);
      footprint             += sizeof(real_t) * ux1.extent(0);
      footprint             += sizeof(real_t) * ux2.extent(0);
      footprint             += sizeof(real_t) * ux3.extent(0);
      footprint             += sizeof(real_t) * weight.extent(0);
      footprint             += sizeof(int) * i1_prev.extent(0);
      footprint             += sizeof(int) * i2_prev.extent(0);
      footprint             += sizeof(int) * i3_prev.extent(0);
      footprint             += sizeof(prtldx_t) * dx1_prev.extent(0);
      footprint             += sizeof(prtldx_t) * dx2_prev.extent(0);
      footprint             += sizeof(prtldx_t) * dx3_prev.extent(0);
      footprint             += sizeof(short) * tag.extent(0);
      footprint += sizeof(real_t) * pld_r.extent(0) * pld_r.extent(1);
      footprint += sizeof(npart_t) * pld_i.extent(0) * pld_i.extent(1);
      footprint += sizeof(real_t) * phi.extent(0);
      return footprint;
    }

    /* setters -------------------------------------------------------------- */
    /**
     * @brief Set the number of particles
     * @param npart The number of particles as a npart_t
     */
    void set_npart(npart_t n) {
      raise::ErrorIf(
        n > maxnpart(),
        fmt::format(
          "Trying to set npart to %d which is larger than maxnpart %d",
          n,
          maxnpart()),
        HERE);
      m_npart = n;
    }

    /**
     * @brief Set the particle counter
     * @param n The counter value as a npart_t
     */
    void set_counter(npart_t n) {
      m_counter = n;
    }

    void set_unsorted() {
      m_is_sorted = false;
    }

    /**
     * @brief Move dead particles to the end of arrays
     */
    void RemoveDead();

    /**
     * @brief Sort particles spatially by their cell indices
     * @param grid The grid object to get the cell information for sorting
     * @note In tiled_deposit mode (compile-time `tiled_deposit=ON`), also
     *       populates `m_tile_layout` with tile-offset and per-tile
     *       permutation metadata that the tiled deposit/pusher kernels
     *       consume.
     */
    void SortSpatially(const Grid<D>&);

#if defined(TILED_DEPOSIT) &&                                                  \
  ((defined(SYCL_ENABLED) && defined(ONEDPL_ENABLED)) ||                       \
   (defined(CUDA_ENABLED) && defined(THRUST_ENABLED)) ||                       \
   (defined(HIP_ENABLED) && defined(ROCTHRUST_ENABLED)))

  private:
    /**
     * @brief Apply a particle-index permutation (built by oneDPL/Thrust
     *        sort_by_key) to the SoA member arrays. One kernel gathers every
     *        member through `perm` into its persistent, grow-only `n`-sized
     *        scratch buffer, a second copies them all back in place, so the
     *        large persistent member arrays keep their storage/address. The
     *        *_prev arrays are intentionally not permuted (overwritten by
     *        the next push before any read). Only compiled when a vendor
     *        sort backend is enabled; the BinSort path applies the
     *        permutation in place via `sorter.sort(view)` instead.
     * @param perm Permutation: sorted position -> pre-sort slot index.
     * @param n Number of leading (alive) particles to gather. Pass
     *        `npart_partitioned` so only the alive set is moved into
     *        `[0, n)` (the dead were binned to the sentinel tile and sort
     *        to the tail); the caller then drops the dead tail via
     *        `set_npart(n)`.
     */
    void apply_permutation_to_soa(const prtl_perm_t& perm, npart_t n);

  public:
#endif

    /**
     * @brief Read-only access to the tile layout produced by the most
     *        recent SortSpatially call. Returns a default-constructed
     *        layout (`ntiles_total == 0`) when the species has not yet
     *        been sorted.
     */
    [[nodiscard]]
    auto tile_layout() const -> const TileLayout<D>& {
      return m_tile_layout;
    }

    /**
     * @brief Copy particle data from device to host.
     */
    void SyncHostDevice();

#if defined(MPI_ENABLED)
    /**
     * @brief Communicate particles across neighboring meshblocks
     * @param plan The communicated directions, their partner ranks and the
     *        cell-index shifts per tag
     * @note Particles leaving through a periodic self-wrap are wrapped in
     *       place. The others are exchanged with all directions in flight at
     *       once: one count message and one message per buffer type and
     *       direction, one fence before the data messages.
     */
    void Communicate(const PrtlCommPlan& plan);
#endif

#if defined(OUTPUT_ENABLED)
    void OutputDeclare(adios2::IO&) const;

    template <SimEngine::type S, MetricClass M>
    void OutputWrite(adios2::IO&,
                     adios2::Engine&,
                     npart_t,
                     std::size_t,
                     std::size_t,
                     const M&);

    void CheckpointDeclare(adios2::IO&) const;
    void CheckpointRead(adios2::IO&, adios2::Engine&, std::size_t, std::size_t);
    void CheckpointWrite(adios2::IO&, adios2::Engine&, std::size_t, std::size_t) const;
#endif
  };

} // namespace ntt

#endif // FRAMEWORK_CONTAINERS_PARTICLES_H
