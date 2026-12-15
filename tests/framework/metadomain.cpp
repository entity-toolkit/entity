#include "framework/domain/metadomain.h"

#include "enums.h"
#include "global.h"

#include "arch/directions.h"
#include "utils/error.h"
#include "utils/formatting.h"

#include "metrics/minkowski.h"
#include "metrics/qspherical.h"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

/**
 * Compares the field and particle boundaries of every non-orthogonal direction
 * of all subdomains with `expected(offset_ndomains, direction)`, which returns
 * the pair of expected field and particle boundaries. Prints every mismatch and
 * returns their number.
 */
template <ntt::SimEngine::type S, class M, class F>
auto CheckCornerBoundaries(const ntt::Metadomain<S, M>& metadomain,
                           const std::string&           label,
                           F expected) -> std::size_t {
  using namespace ntt;
  std::size_t nmismatch = 0;
  for (unsigned int idx = 0; idx < metadomain.ndomains(); ++idx) {
    const auto& self = metadomain.subdomain(idx);
    for (const auto& direction : dir::Directions<M::Dim>::all) {
      if (direction.get_assoc_orth().size() == 1) {
        continue;
      }
      const auto [flds_bc, prtl_bc] = expected(self.offset_ndomains(), direction);
      if (self.mesh.flds_bc_in(direction) != flds_bc) {
        std::cerr
          << fmt::format("%s: domain %u, direction %s: field boundary %s, "
                         "expected %s",
                         label.c_str(),
                         idx,
                         direction.to_string().c_str(),
                         self.mesh.flds_bc_in(direction).to_string(),
                         FldsBC(flds_bc).to_string())
          << '\n';
        ++nmismatch;
      }
      if (self.mesh.prtl_bc_in(direction) != prtl_bc) {
        std::cerr
          << fmt::format("%s: domain %u, direction %s: particle boundary %s, "
                         "expected %s",
                         label.c_str(),
                         idx,
                         direction.to_string().c_str(),
                         self.mesh.prtl_bc_in(direction).to_string(),
                         PrtlBC(prtl_bc).to_string())
          << '\n';
        ++nmismatch;
      }
    }
  }
  return nmismatch;
}

auto main(int argc, char* argv[]) -> int {
  using namespace ntt;
  using namespace metric;
  GlobalInitialize(argc, argv);
  std::size_t corner_mismatches = 0;
  try {
    const std::vector<ncells_t> res { 64, 32 };
    const boundaries_t<real_t>  extent {
       { 1.0,         10.0 },
       { 0.0, constant::PI }
    };
    const boundaries_t<FldsBC> fldsbc {
      { FldsBC::ATMOSPHERE, FldsBC::MATCH },
      {       FldsBC::AXIS,  FldsBC::AXIS }
    };
    const boundaries_t<PrtlBC> prtlbc {
      { PrtlBC::ATMOSPHERE, PrtlBC::ABSORB },
      {       PrtlBC::AXIS,   PrtlBC::AXIS }
    };
    const std::map<std::string, real_t> params {
      { "r0",         -ONE },
      {  "h", (real_t)0.25 }
    };
    Metadomain<SimEngine::SRPIC, QSpherical<Dim::_2D>> metadomain {
      4u, { -1, -1 },
       res, extent, fldsbc, prtlbc, params, {}
    };
    ncells_t nx1 { 0 }, nx2 { 0 };
    raise::ErrorIf(metadomain.mesh().n_active() != res,
                   "Mesh::n_active() failed",
                   HERE);
    raise::ErrorIf(metadomain.mesh().extent() != extent,
                   "Mesh::extent() failed",
                   HERE);
    raise::ErrorIf(metadomain.mesh().flds_bc() != fldsbc,
                   "Mesh::flds_bc() failed",
                   HERE);
    raise::ErrorIf(metadomain.mesh().prtl_bc() != prtlbc,
                   "Mesh::prtl_bc() failed",
                   HERE);
    for (unsigned int idx = 0; idx < 4; ++idx) {
      auto& self  = metadomain.subdomain(idx);
      nx1        += self.mesh.n_active(in::x1);
      nx2        += self.mesh.n_active(in::x2);
      raise::ErrorIf(self.index() != idx, "Domain::index() failed", HERE);

      // check field allocations
      raise::ErrorIf(self.fields.em.extent(0) != self.mesh.n_all(in::x1),
                     "Domain::fields.em(0) failed",
                     HERE);
      raise::ErrorIf(self.fields.em.extent(1) != self.mesh.n_all(in::x2),
                     "Domain::fields.em(1) failed",
                     HERE);
      raise::ErrorIf(self.fields.em.extent(2) != 6,
                     "Domain::fields.em(2) failed",
                     HERE);

      // check current allocations
      raise::ErrorIf(self.fields.cur.extent(0) != self.mesh.n_all(in::x1),
                     "Domain::fields.cur(0) failed",
                     HERE);
      raise::ErrorIf(self.fields.cur.extent(1) != self.mesh.n_all(in::x2),
                     "Domain::fields.cur(1) failed",
                     HERE);
      raise::ErrorIf(self.fields.cur.extent(2) != 3,
                     "Domain::fields.cur(2) failed",
                     HERE);

      // check em0/aux/cur0 are unallocated for SRPIC
      raise::ErrorIf(self.fields.em0.extent(0) != 0,
                     "Domain::fields.em0(0) failed",
                     HERE);
      raise::ErrorIf(self.fields.em0.extent(1) != 0,
                     "Domain::fields.em0(1) failed",
                     HERE);
      raise::ErrorIf(self.fields.aux.extent(0) != 0,
                     "Domain::fields.aux(0) failed",
                     HERE);
      raise::ErrorIf(self.fields.aux.extent(1) != 0,
                     "Domain::fields.aux(1) failed",
                     HERE);
      raise::ErrorIf(self.fields.cur0.extent(0) != 0,
                     "Domain::fields.cur0(0) failed",
                     HERE);
      raise::ErrorIf(self.fields.cur0.extent(1) != 0,
                     "Domain::fields.cur0(1) failed",
                     HERE);

      // check boundaries and offsets
      if (idx % 2 == 0) {
        raise::ErrorIf(self.offset_ndomains()[0] != 0,
                       "Domain::offset_ndomains() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ -1, 0 }) != FldsBC::ATMOSPHERE,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ -1, 0 }) != PrtlBC::ATMOSPHERE,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ +1, 0 }) != FldsBC::SYNC,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ +1, 0 }) != PrtlBC::SYNC,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
      } else {
        raise::ErrorIf(self.offset_ndomains()[0] != 1,
                       "Domain::offset_ndomains() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ +1, 0 }) != FldsBC::MATCH,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ +1, 0 }) != PrtlBC::ABSORB,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ -1, 0 }) != FldsBC::SYNC,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ -1, 0 }) != PrtlBC::SYNC,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
      }
      if (idx < 2) {
        raise::ErrorIf(self.offset_ndomains()[1] != 0,
                       "Domain::offset_ndomains() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ 0, -1 }) != FldsBC::AXIS,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ 0, -1 }) != PrtlBC::AXIS,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ 0, +1 }) != FldsBC::SYNC,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ 0, +1 }) != PrtlBC::SYNC,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
      } else {
        raise::ErrorIf(self.offset_ndomains()[1] != 1,
                       "Domain::offset_ndomains() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ 0, +1 }) != FldsBC::AXIS,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ 0, +1 }) != PrtlBC::AXIS,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.flds_bc_in({ 0, -1 }) != FldsBC::SYNC,
                       "Mesh::flds_bc_in() failed",
                       HERE);
        raise::ErrorIf(self.mesh.prtl_bc_in({ 0, -1 }) != PrtlBC::SYNC,
                       "Mesh::prtl_bc_in() failed",
                       HERE);
      }
      for (auto& direction : dir::Directions<Dim::_2D>::all) {
        const auto& neighbor1 = metadomain.subdomain(
          self.neighbor_idx_in(direction));
        const auto& neighbor2 = metadomain.subdomain(
          neighbor1.neighbor_idx_in(direction));
        const auto& neighbor3 = metadomain.subdomain(
          neighbor1.neighbor_idx_in(-direction));
        raise::ErrorIf(neighbor2.index() != self.index(),
                       "Domain::neighbor_in() failed",
                       HERE);
        raise::ErrorIf(neighbor3.index() != self.index(),
                       "Domain::neighbor_in() failed",
                       HERE);
      }
    }
    raise::ErrorIf(nx1 != 2 * res[0], "Mesh::n_active() failed", HERE);
    raise::ErrorIf(nx2 != 2 * res[1], "Mesh::n_active() failed", HERE);

    // corners of the 2x2 layout: a corner takes the physical boundary of one
    // of its orthogonal directions (x1 before x2), then SYNC, then PERIODIC
    corner_mismatches += CheckCornerBoundaries(
      metadomain,
      "2D qspherical, 2x2",
      [](const std::vector<unsigned int>&  offset,
         const dir::direction_t<Dim::_2D>& direction) {
        if (direction[0] == -1 and offset[0] == 0) {
          return std::make_pair(FldsBC::ATMOSPHERE, PrtlBC::ATMOSPHERE);
        }
        if (direction[0] == 1 and offset[0] == 1) {
          return std::make_pair(FldsBC::MATCH, PrtlBC::ABSORB);
        }
        if ((direction[1] == -1 and offset[1] == 0) or
            (direction[1] == 1 and offset[1] == 1)) {
          return std::make_pair(FldsBC::AXIS, PrtlBC::AXIS);
        }
        return std::make_pair(FldsBC::SYNC, PrtlBC::SYNC);
      });
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }

  try {
    // 2D: x1 periodic and split in two, conducting walls in x2; no corner
    // exchanges across the walls
    const boundaries_t<FldsBC> fldsbc {
      {  FldsBC::PERIODIC,  FldsBC::PERIODIC },
      { FldsBC::CONDUCTOR, FldsBC::CONDUCTOR }
    };
    const boundaries_t<PrtlBC> prtlbc {
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      {  PrtlBC::REFLECT,  PrtlBC::REFLECT }
    };
    const std::vector<ncells_t> res { 32, 16 };
    const boundaries_t<real_t>  extent {
       { 0.0, 2.0 },
       { 0.0, 1.0 }
    };
    Metadomain<SimEngine::SRPIC, Minkowski<Dim::_2D>> metadomain {
      2u, { 2, 1 },
       res, extent, fldsbc, prtlbc, {},
       {}
    };
    corner_mismatches += CheckCornerBoundaries(
      metadomain,
      "2D minkowski, x1 periodic split, x2 walls",
      [](const std::vector<unsigned int>&, const dir::direction_t<Dim::_2D>&) {
        return std::make_pair(FldsBC::CONDUCTOR, PrtlBC::REFLECT);
      });
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }

  try {
    // 3D: x1 periodic and split in two, x2 periodic in one domain, conducting
    // walls in x3: the walls win over SYNC (x1), SYNC wins over PERIODIC (x2)
    const boundaries_t<FldsBC> fldsbc {
      {  FldsBC::PERIODIC,  FldsBC::PERIODIC },
      {  FldsBC::PERIODIC,  FldsBC::PERIODIC },
      { FldsBC::CONDUCTOR, FldsBC::CONDUCTOR }
    };
    const boundaries_t<PrtlBC> prtlbc {
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      {  PrtlBC::REFLECT,  PrtlBC::REFLECT }
    };
    const std::vector<ncells_t> res { 32, 16, 16 };
    const boundaries_t<real_t>  extent {
       { 0.0, 2.0 },
       { 0.0, 1.0 },
       { 0.0, 1.0 }
    };
    Metadomain<SimEngine::SRPIC, Minkowski<Dim::_3D>> metadomain {
      2u, { 2, 1, 1 },
       res, extent, fldsbc, prtlbc, {},
       {}
    };
    corner_mismatches += CheckCornerBoundaries(
      metadomain,
      "3D minkowski, x1 periodic split, x2 periodic, x3 walls",
      [](const std::vector<unsigned int>&,
         const dir::direction_t<Dim::_3D>& direction) {
        if (direction[2] != 0) {
          return std::make_pair(FldsBC::CONDUCTOR, PrtlBC::REFLECT);
        }
        return std::make_pair(FldsBC::SYNC, PrtlBC::SYNC);
      });
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }
  if (corner_mismatches > 0) {
    std::cerr << corner_mismatches << " corner boundary mismatches\n";
    GlobalFinalize();
    return 1;
  }
  GlobalFinalize();
  return 0;
}
