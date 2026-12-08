/**
 * @file archetypes/moving_window.h
 * @brief Moving window functions for implementing the moving window in the CustomPostStep
 * @implements
 *   - arch::MoveWindow<> -> void
 * @namespaces:
 *   - arch::
 */

#ifndef ARCHETYPES_MOVING_WINDOW_H
#define ARCHETYPES_MOVING_WINDOW_H

#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/error.h"

#if defined(MPI_ENABLED)
  #include "arch/mpi_tags.h"
#endif

#include "framework/domain/domain.h"
#include "framework/domain/metadomain.h"

#include <cstddef>
#include <vector>

namespace arch {

  template <Dimension D, in o>
  struct FieldShift_kernel {
    static_assert(static_cast<dim_t>(o) < static_cast<dim_t>(D),
                  "Invalid component index");

    ndfield_t<D, 6> Fld;
    ndfield_t<D, 6> backup_Fld;
    const BCTags    tags;
    const int       window_shift;

    FieldShift_kernel(ndfield_t<D, 6>&       Fld,
                      const ndfield_t<D, 6>& backup_Fld,
                      int                    window_shift,
                      BCTags                 tags)
      : Fld { Fld }
      , backup_Fld { backup_Fld }
      , window_shift { window_shift }
      , tags { tags } {}

    Inline void operator()(cellidx_t i1) const {
      if constexpr (D == Dim::_1D) {
        if (tags & BC::E) {
          Fld(i1, em::ex1) = backup_Fld(i1 + window_shift, em::ex1);
          Fld(i1, em::ex2) = backup_Fld(i1 + window_shift, em::ex2);
          Fld(i1, em::ex3) = backup_Fld(i1 + window_shift, em::ex3);
        }
        if (tags & BC::B) {
          Fld(i1, em::bx1) = backup_Fld(i1 + window_shift, em::bx1);
          Fld(i1, em::bx2) = backup_Fld(i1 + window_shift, em::bx2);
          Fld(i1, em::bx3) = backup_Fld(i1 + window_shift, em::bx3);
        }
      } else {
        raise::KernelError(
          HERE,
          "FieldShift_kernel: 1D implementation called for D != 1");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2) const {
      if constexpr (D == Dim::_2D) {
        if constexpr (o == in::x1) {
          if (tags & BC::E) {
            Fld(i1, i2, em::ex1) = backup_Fld(i1 + window_shift, i2, em::ex1);
            Fld(i1, i2, em::ex2) = backup_Fld(i1 + window_shift, i2, em::ex2);
            Fld(i1, i2, em::ex3) = backup_Fld(i1 + window_shift, i2, em::ex3);
          }
          if (tags & BC::B) {
            Fld(i1, i2, em::bx1) = backup_Fld(i1 + window_shift, i2, em::bx1);
            Fld(i1, i2, em::bx2) = backup_Fld(i1 + window_shift, i2, em::bx2);
            Fld(i1, i2, em::bx3) = backup_Fld(i1 + window_shift, i2, em::bx3);
          }
        } else if constexpr (o == in::x2) {
          if (tags & BC::E) {
            Fld(i1, i2, em::ex1) = backup_Fld(i1, i2 + window_shift, em::ex1);
            Fld(i1, i2, em::ex2) = backup_Fld(i1, i2 + window_shift, em::ex2);
            Fld(i1, i2, em::ex3) = backup_Fld(i1, i2 + window_shift, em::ex3);
          }
          if (tags & BC::B) {
            Fld(i1, i2, em::bx1) = backup_Fld(i1, i2 + window_shift, em::bx1);
            Fld(i1, i2, em::bx2) = backup_Fld(i1, i2 + window_shift, em::bx2);
            Fld(i1, i2, em::bx3) = backup_Fld(i1, i2 + window_shift, em::bx3);
          }
        }
      } else {
        raise::KernelError(
          HERE,
          "FieldShift_kernel: 2D implementation called for D != 2");
      }
    }

    Inline void operator()(cellidx_t i1, cellidx_t i2, cellidx_t i3) const {
      if constexpr (D == Dim::_3D) {
        if constexpr (o == in::x1) {
          if (tags & BC::E) {
            Fld(i1, i2, i3, em::ex1) = backup_Fld(i1 + window_shift, i2, i3, em::ex1);
            Fld(i1, i2, i3, em::ex2) = backup_Fld(i1 + window_shift, i2, i3, em::ex2);
            Fld(i1, i2, i3, em::ex3) = backup_Fld(i1 + window_shift, i2, i3, em::ex3);
          }
          if (tags & BC::B) {
            Fld(i1, i2, i3, em::bx1) = backup_Fld(i1 + window_shift, i2, i3, em::bx1);
            Fld(i1, i2, i3, em::bx2) = backup_Fld(i1 + window_shift, i2, i3, em::bx2);
            Fld(i1, i2, i3, em::bx3) = backup_Fld(i1 + window_shift, i2, i3, em::bx3);
          }
        } else if constexpr (o == in::x2) {
          if (tags & BC::E) {
            Fld(i1, i2, i3, em::ex1) = backup_Fld(i1, i2 + window_shift, i3, em::ex1);
            Fld(i1, i2, i3, em::ex2) = backup_Fld(i1, i2 + window_shift, i3, em::ex2);
            Fld(i1, i2, i3, em::ex3) = backup_Fld(i1, i2 + window_shift, i3, em::ex3);
          }
          if (tags & BC::B) {
            Fld(i1, i2, i3, em::bx1) = backup_Fld(i1, i2 + window_shift, i3, em::bx1);
            Fld(i1, i2, i3, em::bx2) = backup_Fld(i1, i2 + window_shift, i3, em::bx2);
            Fld(i1, i2, i3, em::bx3) = backup_Fld(i1, i2 + window_shift, i3, em::bx3);
          }
        } else {
          if (tags & BC::E) {
            Fld(i1, i2, i3, em::ex1) = backup_Fld(i1, i2, i3 + window_shift, em::ex1);
            Fld(i1, i2, i3, em::ex2) = backup_Fld(i1, i2, i3 + window_shift, em::ex2);
            Fld(i1, i2, i3, em::ex3) = backup_Fld(i1, i2, i3 + window_shift, em::ex3);
          }
          if (tags & BC::B) {
            Fld(i1, i2, i3, em::bx1) = backup_Fld(i1, i2, i3 + window_shift, em::bx1);
            Fld(i1, i2, i3, em::bx2) = backup_Fld(i1, i2, i3 + window_shift, em::bx2);
            Fld(i1, i2, i3, em::bx3) = backup_Fld(i1, i2, i3 + window_shift, em::bx3);
          }
        }
      } else {
        raise::KernelError(
          HERE,
          "FieldShift_kernel: 3D implementation called for D != 3");
      }
    }
  };

#if defined(MPI_ENABLED)
  /**
   * @brief Assigns MPI send tags from the particle cell indices.
   * @note Particles outside the active domain get the tag of the neighbor they belong to.
   */
  template <Dimension D>
  struct PrtlRetag_kernel {
    array_t<int*>   i1, i2, i3;
    array_t<short*> tag;
    const int       ni1, ni2, ni3;

    PrtlRetag_kernel(const array_t<int*>&   i1,
                     const array_t<int*>&   i2,
                     const array_t<int*>&   i3,
                     const array_t<short*>& tag,
                     int                    ni1,
                     int                    ni2,
                     int                    ni3)
      : i1 { i1 }
      , i2 { i2 }
      , i3 { i3 }
      , tag { tag }
      , ni1 { ni1 }
      , ni2 { ni2 }
      , ni3 { ni3 } {}

    Inline void operator()(prtlidx_t p) const {
      if constexpr (D == Dim::_1D) {
        tag(p) = mpi::SendTag(tag(p), i1(p) < 0, i1(p) >= ni1);
      } else if constexpr (D == Dim::_2D) {
        tag(p) = mpi::SendTag(tag(p), i1(p) < 0, i1(p) >= ni1, i2(p) < 0, i2(p) >= ni2);
      } else if constexpr (D == Dim::_3D) {
        tag(p) = mpi::SendTag(tag(p),
                              i1(p) < 0,
                              i1(p) >= ni1,
                              i2(p) < 0,
                              i2(p) >= ni2,
                              i3(p) < 0,
                              i3(p) >= ni3);
      }
    }
  };
#endif // MPI_ENABLED

  /**
   * @brief Updates particle position and fields in the moving window.

   */
  template <CartesianMetricClass M, in o>
  inline void MoveWindow(Domain<SimEngine::SRPIC, M>&     domain,
                         Metadomain<SimEngine::SRPIC, M>& metadomain,
                         int                              window_shift) {

    /*
      move particles in the window back by the window size
    */
    const auto  nspec = domain.species.size();
    const auto& mesh  = domain.mesh;
    if (o == in::x1) {
      // loop over particle species
      for (auto s { 0u }; s < nspec; ++s) {
        // get particle properties
        auto& species = domain.species[s];
        auto  i1      = species.i1;
        Kokkos::parallel_for(
          "MoveParticles",
          species.rangeActiveParticles(),
          Lambda(prtlidx_t p) {
            // shift particle position back by window update frequency
            i1(p) -= window_shift;
          });
      }
    } else if (o == in::x2) {
      if constexpr (M::Dim == Dim::_2D or M::Dim == Dim::_3D) {
        // loop over particle species
        for (auto s { 0u }; s < nspec; ++s) {
          // get particle properties
          auto& species = domain.species[s];
          auto  i2      = species.i2;
          Kokkos::parallel_for(
            "MoveParticles",
            species.rangeActiveParticles(),
            Lambda(prtlidx_t p) {
              // shift particle position back by window update frequency
              i2(p) -= window_shift;
            });
        }
      } else {
        raise::Error("Invalid dimension", HERE);
      }
    } else if (o == in::x3) {
      if constexpr (M::Dim == Dim::_3D) {
        // loop over particle species
        for (auto s { 0u }; s < nspec; ++s) {
          // get particle properties
          auto& species = domain.species[s];
          auto  i3      = species.i3;
          Kokkos::parallel_for(
            "MoveParticles",
            species.rangeActiveParticles(),
            Lambda(prtlidx_t p) {
              // shift particle position back by window update frequency
              i3(p) -= window_shift;
            });
        }
      } else {
        raise::Error("Invalid direction", HERE);
      }
    } else {
      raise::Error("Invalid direction", HERE);
    }

#if defined(MPI_ENABLED)
    // Retag particles for MPI communication after moving the window
    const int ni1 = static_cast<int>(domain.mesh.n_active(in::x1));
    const int ni2 = (M::Dim == Dim::_2D || M::Dim == Dim::_3D)
                      ? static_cast<int>(domain.mesh.n_active(in::x2))
                      : 0;
    const int ni3 = (M::Dim == Dim::_3D)
                      ? static_cast<int>(domain.mesh.n_active(in::x3))
                      : 0;
    for (auto s { 0u }; s < nspec; ++s) {
      auto& species = domain.species[s];
      Kokkos::parallel_for("RetagWindowParticles",
                           species.rangeActiveParticles(),
                           PrtlRetag_kernel<M::Dim>(species.i1,
                                                    species.i2,
                                                    species.i3,
                                                    species.tag,
                                                    ni1,
                                                    ni2,
                                                    ni3));
    }

#endif

    // shift fields in the window back by the window size
    std::vector<ncells_t> xi_min, xi_max;
    const std::vector<in> all_dirs { in::x1, in::x2, in::x3 };
    for (auto d { 0u }; d < M::Dim; ++d) {
      const auto dd = all_dirs[d];
      if (o == dd) {
        xi_min.push_back(0);
        xi_max.push_back(domain.mesh.n_all(dd) - window_shift);
      } else {
        xi_min.push_back(0);
        xi_max.push_back(domain.mesh.n_all(dd));
      }
    }
    raise::ErrorIf(xi_min.size() != xi_max.size() or
                     xi_min.size() != static_cast<std::size_t>(M::Dim),
                   "Invalid range size",
                   HERE);

    // loop range for shifting fields
    range_t<M::Dim> range;
    if constexpr (M::Dim == Dim::_1D) {
      range = CreateRangePolicy<M::Dim>({ xi_min[0] }, { xi_max[0] });
    } else if constexpr (M::Dim == Dim::_2D) {
      range = CreateRangePolicy<M::Dim>({ xi_min[0], xi_min[1] },
                                        { xi_max[0], xi_max[1] });
    } else if constexpr (M::Dim == Dim::_3D) {
      range = CreateRangePolicy<M::Dim>({ xi_min[0], xi_min[1], xi_min[2] },
                                        { xi_max[0], xi_max[1], xi_max[2] });
    } else {
      raise::Error("Invalid dimension", HERE);
    }

    // copy fields to backup before shifting
    Kokkos::deep_copy(domain.fields.bckp, domain.fields.em);

    if (o == in::x1) {
      Kokkos::parallel_for("ShiftFields",
                           range,
                           FieldShift_kernel<M::Dim, in::x1>(domain.fields.em,
                                                             domain.fields.bckp,
                                                             window_shift,
                                                             BC::B | BC::E));
    } else if (o == in::x2) {
      if constexpr (M::Dim == Dim::_2D or M::Dim == Dim::_3D) {
        Kokkos::parallel_for("ShiftFields",
                             range,
                             FieldShift_kernel<M::Dim, in::x2>(domain.fields.em,
                                                               domain.fields.bckp,
                                                               window_shift,
                                                               BC::B | BC::E));
      } else {
        raise::Error("Invalid dimension", HERE);
      }
    } else {
      if constexpr (M::Dim == Dim::_3D) {
        Kokkos::parallel_for("ShiftFields",
                             range,
                             FieldShift_kernel<M::Dim, in::x3>(domain.fields.em,
                                                               domain.fields.bckp,
                                                               window_shift,
                                                               BC::B | BC::E));
      } else {
        raise::Error("Invalid dimension", HERE);
      }
    }

    // synch ghost zones after moving the window
    metadomain.CommunicateFields(domain, Comm::E | Comm::B);
    // communicate particles after moving
    metadomain.CommunicateParticles(domain);

    metadomain.ShiftByCells(window_shift, o);
  }
} // namespace arch

#endif // ARCHETYPES_MOVING_WINDOW_H
