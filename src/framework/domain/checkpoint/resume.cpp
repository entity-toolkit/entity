#include "enums.h"
#include "global.h"

#include "traits/metric.h"
#include "utils/error.h"
#include "utils/formatting.h"
#include "utils/log.h"
#include "utils/param_container.h"

#include "framework/domain/metadomain.h"
#include "framework/specialization_registry.h"
#include "output/utils/readers.h"

#if defined(MPI_ENABLED)
  #include "arch/mpi_aliases.h"

  #include <mpi.h>

  #include <cstddef>
#endif

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace ntt {

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::redecomposeFromCheckpoint(
    const std::vector<std::vector<ncells_t>>& dom_ncells,
    const std::vector<boundaries_t<real_t>>&  dom_extents) {

    // For each dimension: collect ncells per domain-grid position,
    // validate total is unchanged, then compute prefix-sum offsets.
    std::vector<std::vector<ncells_t>> offset_ncells_per_dom(
      g_ndomains,
      std::vector<ncells_t>(M::Dim, 0));

    for (auto d { 0u }; d < M::Dim; ++d) {
      std::vector<ncells_t> ncells_at_pos(g_ndomains_per_dim[d], 0);
      for (unsigned int idx { 0 }; idx < g_ndomains; ++idx) {
        ncells_at_pos[g_domain_offsets[idx][d]] = dom_ncells[idx][d];
      }

      ncells_t total { 0 };
      for (const auto& n : ncells_at_pos) {
        total += n;
      }
      raise::ErrorIf(total != g_mesh.n_active()[d],
                     fmt::format("total cells in dim %d changed between "
                                 "checkpoint (%lu) and current (%lu); "
                                 "changing total domain size is not supported",
                                 d + 1,
                                 total,
                                 g_mesh.n_active()[d]),
                     HERE);

      ncells_t              running { 0 };
      std::vector<ncells_t> offset_at_pos(g_ndomains_per_dim[d], 0);
      for (unsigned int nd { 0 }; nd < g_ndomains_per_dim[d]; ++nd) {
        offset_at_pos[nd]  = running;
        running           += ncells_at_pos[nd];
      }
      for (unsigned int idx { 0 }; idx < g_ndomains; ++idx) {
        offset_ncells_per_dom[idx][d] = offset_at_pos[g_domain_offsets[idx][d]];
      }
    }

    g_subdomains.clear();
    for (unsigned int idx { 0 }; idx < g_ndomains; ++idx) {
      const auto& l_offset_ndomains = g_domain_offsets[idx];
      const auto& l_ncells          = dom_ncells[idx];
      const auto& l_offset_ncells   = offset_ncells_per_dom[idx];
      const auto& l_extent          = dom_extents[idx];

#if defined(MPI_ENABLED)
      const auto local = ((int)idx == g_mpi_rank);
      if (not local) {
        g_subdomains.emplace_back(false,
                                  idx,
                                  l_offset_ndomains,
                                  l_offset_ncells,
                                  l_ncells,
                                  l_extent,
                                  g_metric_params,
                                  g_species_params);
      } else {
        g_subdomains.emplace_back(idx,
                                  l_offset_ndomains,
                                  l_offset_ncells,
                                  l_ncells,
                                  l_extent,
                                  g_metric_params,
                                  g_species_params);
      }
      g_subdomains.back().set_mpi_rank(idx);
#else
      g_subdomains.emplace_back(idx,
                                l_offset_ndomains,
                                l_offset_ncells,
                                l_ncells,
                                l_extent,
                                g_metric_params,
                                g_species_params);
#endif
    }

    redefineNeighbors();
    redefineBoundaries();
  }

  template <SimEngine::type S, MetricClass M>
  void Metadomain<S, M>::ContinueFromCheckpoint(adios2::ADIOS* ptr_adios,
                                                const prm::Parameters& params) {
    raise::ErrorIf(ptr_adios == nullptr, "adios == nullptr", HERE);
    const path_t checkpoint_root = params.template get<std::string>(
      "checkpoint.read_path");
    const auto fname = checkpoint_root /
                       fmt::format("step-%08lu.bp",
                                   params.template get<timestep_t>(
                                     "checkpoint.start_step"));

    logger::Checkpoint(fmt::format("Reading checkpoint from %s", fname.c_str()),
                       HERE);

    adios2::IO io = ptr_adios->DeclareIO("Entity::CheckpointRead");
    io.SetEngine("BPFile");
#if !defined(MPI_ENABLED)
    adios2::Engine reader = io.Open(fname, adios2::Mode::Read);
#else
    adios2::Engine reader = io.Open(fname, adios2::Mode::Read, MPI_COMM_WORLD);
#endif

    reader.BeginStep();

    // Phase 1: read the saved subdomain metadata (extent + ncells per domain).
    std::vector<std::vector<ncells_t>> saved_ncells(g_ndomains,
                                                    std::vector<ncells_t>(M::Dim));
    std::vector<boundaries_t<real_t>> saved_extents(g_ndomains);

#if defined(MPI_ENABLED)
    // Each rank reads only its own entry and all-gathers, instead of every rank
    // looping over all g_ndomains. The all-domains loop is an O(g_ndomains^2)
    // storm of tiny synchronous reads at large rank counts.
    {
      std::vector<ncells_t> loc_ncells(M::Dim);
      std::vector<real_t>   loc_xmin(M::Dim), loc_xmax(M::Dim);
      const auto            local_off = static_cast<std::size_t>(g_mpi_rank);
      for (auto d { 0u }; d < M::Dim; ++d) {
        out::ReadVariable<real_t>(io,
                                  reader,
                                  fmt::format("subdomain_x%d_min", d + 1),
                                  loc_xmin[d],
                                  local_off);
        out::ReadVariable<real_t>(io,
                                  reader,
                                  fmt::format("subdomain_x%d_max", d + 1),
                                  loc_xmax[d],
                                  local_off);
        out::ReadVariable<ncells_t>(io,
                                    reader,
                                    fmt::format("subdomain_nx%d", d + 1),
                                    loc_ncells[d],
                                    local_off);
      }

      std::vector<ncells_t> all_ncells(g_ndomains * M::Dim);
      std::vector<real_t>   all_xmin(g_ndomains * M::Dim);
      std::vector<real_t>   all_xmax(g_ndomains * M::Dim);
      MPI_Allgather(loc_ncells.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<ncells_t>(),
                    all_ncells.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<ncells_t>(),
                    MPI_COMM_WORLD);
      MPI_Allgather(loc_xmin.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<real_t>(),
                    all_xmin.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<real_t>(),
                    MPI_COMM_WORLD);
      MPI_Allgather(loc_xmax.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<real_t>(),
                    all_xmax.data(),
                    static_cast<int>(M::Dim),
                    mpi::get_type<real_t>(),
                    MPI_COMM_WORLD);

      for (unsigned int dom_idx { 0 }; dom_idx < g_ndomains; ++dom_idx) {
        for (auto d { 0u }; d < M::Dim; ++d) {
          saved_ncells[dom_idx][d] = all_ncells[dom_idx * M::Dim + d];
          saved_extents[dom_idx].emplace_back(all_xmin[dom_idx * M::Dim + d],
                                              all_xmax[dom_idx * M::Dim + d]);
        }
      }
    }
#else
    for (unsigned int dom_idx { 0 }; dom_idx < g_ndomains; ++dom_idx) {
      for (auto d { 0u }; d < M::Dim; ++d) {
        real_t x_min, x_max;
        out::ReadVariable<real_t>(io,
                                  reader,
                                  fmt::format("subdomain_x%d_min", d + 1),
                                  x_min,
                                  dom_idx);
        out::ReadVariable<real_t>(io,
                                  reader,
                                  fmt::format("subdomain_x%d_max", d + 1),
                                  x_max,
                                  dom_idx);
        saved_extents[dom_idx].emplace_back(x_min, x_max);

        ncells_t nx;
        out::ReadVariable<ncells_t>(io,
                                    reader,
                                    fmt::format("subdomain_nx%d", d + 1),
                                    nx,
                                    dom_idx);
        saved_ncells[dom_idx][d] = nx;
      }
    }
#endif

    // Reduce the gathered layout into the global extent and detect whether the
    // domain decomposition changed since the checkpoint was written.
    boundaries_t<real_t> global_extent;
    for (auto d { 0u }; d < M::Dim; ++d) {
      global_extent.emplace_back(std::numeric_limits<real_t>::max(),
                                 std::numeric_limits<real_t>::lowest());
    }

    bool needs_reconstruction = false;
    for (unsigned int dom_idx { 0 }; dom_idx < g_ndomains; ++dom_idx) {
      for (auto d { 0u }; d < M::Dim; ++d) {
        global_extent[d].first  = std::min(global_extent[d].first,
                                           saved_extents[dom_idx][d].first);
        global_extent[d].second = std::max(global_extent[d].second,
                                           saved_extents[dom_idx][d].second);
        if (saved_ncells[dom_idx][d] != subdomain_ptr(dom_idx)->mesh.n_active()[d]) {
          needs_reconstruction = true;
        }
      }
    }

    // Phase 2: update domain structure
    if (needs_reconstruction) {
      redecomposeFromCheckpoint(saved_ncells, saved_extents);
    } else {
      for (unsigned int dom_idx { 0 }; dom_idx < g_ndomains; ++dom_idx) {
        subdomain_ptr(dom_idx)->mesh.set_extent(saved_extents[dom_idx]);
      }
    }
    g_mesh.set_extent(global_extent);

    // Phase 3: read field and particle data using the (now-correct) domain layout
    for (const auto local_domain_idx : l_subdomain_indices()) {
      auto local_domain = subdomain_ptr(local_domain_idx);

      adios2::Box<adios2::Dims> range;
      for (auto d { 0u }; d < M::Dim; ++d) {
        range.first.push_back(local_domain->offset_ncells()[d] +
                              2 * N_GHOSTS * local_domain->offset_ndomains()[d]);
        range.second.push_back(local_domain->mesh.n_all()[d]);
      }
      local_domain->fields.CheckpointRead(io, reader, range);

      for (auto& species : local_domain->species) {
        species.CheckpointRead(io, reader, ndomains(), local_domain_idx);
      }
    }

    reader.EndStep();
    reader.Close();

    logger::Checkpoint(
      fmt::format("Checkpoint reading done from %s", fname.c_str()),
      HERE);
  }

  // NOLINTBEGIN(bugprone-macro-parentheses)
#define METADOMAIN_CHECKPOINTS(S, M, D)                                        \
  template void Metadomain<S, M<D>>::ContinueFromCheckpoint(                   \
    adios2::ADIOS*,                                                            \
    const prm::Parameters&);                                                   \
  template void Metadomain<S, M<D>>::redecomposeFromCheckpoint(                \
    const std::vector<std::vector<ncells_t>>&,                                 \
    const std::vector<boundaries_t<real_t>>&);

  NTT_FOREACH_SPECIALIZATION(METADOMAIN_CHECKPOINTS)
#undef METADOMAIN_CHECKPOINTS
  // NOLINTEND(bugprone-macro-parentheses)

} // namespace ntt
