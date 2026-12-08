/**
 * @file output/writer.h
 * @brief Writer class which takes care of data output
 * @implements
 *   - out::Writer
 * @cpp:
 *   - writer.cpp
 * @namespaces:
 *   - out::
 * @macros:
 *   - MPI_ENABLED
 *   - OUTPUT_ENABLED
 */

#ifndef OUTPUT_WRITER_H
#define OUTPUT_WRITER_H

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/param_container.h"
#include "utils/tools.h"

#include "output/fields.h"
#include "output/spectra.h"
#include "output/utils/tuning.h"

#include <adios2.h>
#include <adios2/cxx/KokkosView.h>

#if defined(MPI_ENABLED)
  #include <mpi.h>
#endif

#include <any>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace out {

  class Writer {
    adios2::ADIOS* p_adios { nullptr };

    adios2::IO     m_io;
    adios2::Engine m_writer;
    adios2::Mode   m_mode { adios2::Mode::Write };

    // global shape of the fields array to output
    std::vector<ncells_t> m_flds_g_shape;
    // local corner of the fields array to output
    std::vector<ncells_t> m_flds_l_corner;
    // local shape of the fields array to output
    std::vector<ncells_t> m_flds_l_shape;

    // downsampling factors for each dimension
    std::vector<unsigned int> m_dwn;
    // starting cell in each dimension (not including ghosts)
    std::vector<ncells_t>     m_flds_l_first;

    // same but downsampled
    adios2::Dims m_flds_g_shape_dwn;
    adios2::Dims m_flds_l_corner_dwn;
    adios2::Dims m_flds_l_shape_dwn;

    bool        m_flds_ghosts { false };
    std::string m_engine;
    path_t      m_root;

    std::map<std::string, tools::Tracker> m_trackers;

    std::vector<OutputField>   m_flds_writers;
    std::vector<OutputSpectra> m_spectra_writers;

    std::vector<spidx_t> m_species_indices;

    WriteModeTags m_active_mode { WriteMode::None };

    // Buffers handed to ADIOS2 via Mode::Deferred Put. These must remain
    // valid until EndStep() flushes them, so they are stored here and
    // released in endWriting() after EndStep returns.
    std::vector<std::any> m_keepalive;

  public:
    Writer() {}

    ~Writer() = default;

    Writer(Writer&&) = default;

    void init(adios2::ADIOS*,
              const std::string&,
              const std::string&,
              const out::Bp5Tuning& = {});

    void setMode(adios2::Mode);

    void addTracker(const std::string&, timestep_t, simtime_t);
    auto shouldWrite(const std::string&, timestep_t, simtime_t) -> bool;

    void writeAttrs(const prm::Parameters&);

    void defineMeshLayout(const std::vector<ncells_t>&,
                          const std::vector<ncells_t>&,
                          const std::vector<ncells_t>&,
                          const std::pair<unsigned int, unsigned int>&,
                          const std::vector<unsigned int>&,
                          bool,
                          Coord);

    /**
     * @brief Refresh the cached per-rank slab corner and shape.
     *
     * Must be called before any per-step write whenever the local domain has
     * been resized (e.g. by `Metadomain::Rebalance`); the cached values are
     * passed to `var.SetSelection()` inside `writeMesh` and `WriteField`.
     * The global shape is preserved (load balancing conserves total cells).
     */
    void setLocalLayout(const std::vector<ncells_t>& loc_corner,
                        const std::vector<ncells_t>& loc_shape);

    void defineFieldOutputs(const SimEngine&, const std::vector<std::string>&);
    void defineSpectraOutputs(const std::vector<spidx_t>&,
                              const std::vector<std::size_t>&);

    void writeMesh(unsigned short,
                   const array_t<real_t*>&,
                   const array_t<real_t*>&,
                   const std::vector<std::size_t>&);

    template <Dimension D, int N>
    void writeField(const std::vector<std::string>&,
                    const ndfield_t<D, N>&,
                    const std::vector<std::size_t>&);

    void writeParticleQuantity(const array_t<real_t*>&,
                               npart_t,
                               npart_t,
                               const std::string&);
    void writeSpectrum(const array_t<real_t*>&, const std::string&);

    template <std::uint8_t N>
    void writeSpectrumSpatial(const nddata_t<N, real_t>&,
                              const std::string&); // @TODO implement for N = 2, 3, 4

    void writeSpectrumBins(const array_t<real_t*>&, const std::string&);

    void beginWriting(WriteModeTags, timestep_t, simtime_t);
    void endWriting(WriteModeTags);

    void addSpeciesIndex(spidx_t idx) {
      m_species_indices.push_back(idx);
    }

    void clearSpeciesIndex() {
      m_species_indices.clear();
    }

    /* getters -------------------------------------------------------------- */
    [[nodiscard]]
    auto io() -> adios2::IO& {
      return m_io;
    }

    [[nodiscard]]
    auto writer() -> adios2::Engine& {
      return m_writer;
    }

    [[nodiscard]]
    auto speciesIndices() const -> const std::vector<spidx_t>& {
      return m_species_indices;
    }

    [[nodiscard]]
    auto root() const -> const path_t& {
      return m_root;
    }

    [[nodiscard]]
    auto fieldWriters() const -> const std::vector<OutputField>& {
      return m_flds_writers;
    }

    [[nodiscard]]
    auto spectraWriters() const -> const std::vector<OutputSpectra>& {
      return m_spectra_writers;
    }
  };

} // namespace out

#endif // OUTPUT_WRITER_H
