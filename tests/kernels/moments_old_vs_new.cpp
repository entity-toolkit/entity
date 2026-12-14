/**
 * TEMPORARY: compares the old moment kernel (kernel::ParticleMoments_kernel,
 * kernels/particle_moments.hpp) with the new deposition (DepositMoment +
 * kernel::moments functors) on the same particles, for every moment, several
 * metrics and smoothing settings. Delete together with the old kernel.
 *
 * Known, intended differences that are not compared:
 *   - SR V^0: old gives m|v| (never used for output), new gives N^0 = m;
 *   - Rho/Charge of massless species: old aborts, new deposits 0 / charge;
 *   - SR V of massless species: old cannot normalize (rho = 0), new divides by
 *     N^0, so the SR V comparisons only use massive species.
 */
#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "utils/numeric.h"

#include "metrics/kerr_schild.h"
#include "metrics/minkowski.h"
#include "metrics/qkerr_schild.h"
#include "metrics/qspherical.h"
#include "metrics/spherical.h"

#include "framework/containers/particles.h"
#include "framework/domain/mesh.h"
#include "framework/routines/moments.hpp"
#include "kernels/deposition/moments/functors.h"
#include "kernels/particle_moments.hpp"

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ntt;
using namespace metric;
namespace km = kernel::moments;

// enough components for all 10 independent T^{μν}
constexpr unsigned short NB = 10;

template <Dimension D>
using buff_t = ndfield_t<D, NB>;

template <MetricClass M>
using species_t = std::vector<Particles<M::Dim, M::CoordType>>;

constexpr real_t RTOL = static_cast<real_t>(1000) *
                        std::numeric_limits<real_t>::epsilon();

void errorIf(bool condition, const std::string& message) {
  if (condition) {
    throw std::runtime_error(message);
  }
}

/* particles ---------------------------------------------------------------- */

template <MetricClass M>
void fillRandomly(Particles<M::Dim, M::CoordType>& sp,
                  const Mesh<M>&                   mesh,
                  npart_t                          npart,
                  unsigned                         seed) {
  std::mt19937                           gen { seed };
  std::uniform_real_distribution<real_t> u01 { ZERO, ONE };
  std::uniform_real_distribution<real_t> uvel { -3.0, 3.0 };
  std::uniform_real_distribution<real_t> uweight { 0.5, 2.0 };
  const auto rand_cell = [&](in d) {
    return static_cast<int>(gen() % mesh.n_active(d));
  };
  const auto rand_dx = [&] {
    return std::min(static_cast<prtldx_t>(u01(gen)), static_cast<prtldx_t>(0.999));
  };

  auto i1 = Kokkos::create_mirror_view(sp.i1);
  auto i2 = Kokkos::create_mirror_view(sp.i2);
  auto i3 = Kokkos::create_mirror_view(sp.i3);
  auto dx1 = Kokkos::create_mirror_view(sp.dx1);
  auto dx2 = Kokkos::create_mirror_view(sp.dx2);
  auto dx3 = Kokkos::create_mirror_view(sp.dx3);
  auto ux1 = Kokkos::create_mirror_view(sp.ux1);
  auto ux2 = Kokkos::create_mirror_view(sp.ux2);
  auto ux3 = Kokkos::create_mirror_view(sp.ux3);
  auto phi = Kokkos::create_mirror_view(sp.phi);
  auto weight = Kokkos::create_mirror_view(sp.weight);
  auto tag    = Kokkos::create_mirror_view(sp.tag);

  for (npart_t p { 0 }; p < npart; ++p) {
    i1(p)  = rand_cell(in::x1);
    dx1(p) = rand_dx();
    if constexpr (M::Dim == Dim::_2D or M::Dim == Dim::_3D) {
      i2(p)  = rand_cell(in::x2);
      dx2(p) = rand_dx();
    }
    if constexpr (M::Dim == Dim::_3D) {
      i3(p)  = rand_cell(in::x3);
      dx3(p) = rand_dx();
    }
    if constexpr (M::Dim == Dim::_2D and M::PrtlDim == Dim::_3D) {
      phi(p) = u01(gen) * static_cast<real_t>(constant::TWO_PI);
    }
    ux1(p)    = uvel(gen);
    ux2(p)    = uvel(gen);
    ux3(p)    = uvel(gen);
    weight(p) = uweight(gen);
    // every 8th particle is dead and must not contribute
    tag(p) = (p % 8 == 7) ? ParticleTag::dead : ParticleTag::alive;
  }

  Kokkos::deep_copy(sp.i1, i1);
  Kokkos::deep_copy(sp.i2, i2);
  Kokkos::deep_copy(sp.i3, i3);
  Kokkos::deep_copy(sp.dx1, dx1);
  Kokkos::deep_copy(sp.dx2, dx2);
  Kokkos::deep_copy(sp.dx3, dx3);
  Kokkos::deep_copy(sp.ux1, ux1);
  Kokkos::deep_copy(sp.ux2, ux2);
  Kokkos::deep_copy(sp.ux3, ux3);
  Kokkos::deep_copy(sp.phi, phi);
  Kokkos::deep_copy(sp.weight, weight);
  Kokkos::deep_copy(sp.tag, tag);
  sp.set_npart(npart);
}

// species 1 & 2: massive, different masses and charges; species 3: massless
template <MetricClass M>
auto makeSpecies(const Mesh<M>& mesh) -> species_t<M> {
  constexpr npart_t npart = 4000;
  const std::vector<std::pair<float, float>> mass_charge {
    {  1.0f, -1.0f },
    { 25.0f,  2.0f },
    {  0.0f,  0.0f }
  };
  std::vector<ParticleSpecies> params;
  for (auto s { 0u }; s < mass_charge.size(); ++s) {
    params.emplace_back(static_cast<spidx_t>(s + 1),
                        "sp" + std::to_string(s + 1),
                        mass_charge[s].first,
                        mass_charge[s].second,
                        npart,
                        0,
                        0,
                        ParticlePusher::NONE,
                        false,
                        RadiativeDrag::NONE,
                        EmissionType::NONE,
                        0,
                        0);
  }
  // Particles is neither copyable nor movable: construct in place, as Domain does
  species_t<M> species { params.begin(), params.end() };
  for (auto s { 0u }; s < species.size(); ++s) {
    fillRandomly<M>(species[s], mesh, npart, 12345u + 77u * s);
  }
  return species;
}

template <MetricClass M>
auto makeBuffer(const Mesh<M>& mesh, const std::string& name) -> buff_t<M::Dim> {
  if constexpr (M::Dim == Dim::_1D) {
    return buff_t<M::Dim> { name, mesh.n_all(in::x1) };
  } else if constexpr (M::Dim == Dim::_2D) {
    return buff_t<M::Dim> { name, mesh.n_all(in::x1), mesh.n_all(in::x2) };
  } else {
    return buff_t<M::Dim> { name,
                            mesh.n_all(in::x1),
                            mesh.n_all(in::x2),
                            mesh.n_all(in::x3) };
  }
}

/* old kernel driver -------------------------------------------------------- */

template <SimEngine::type S, FldsID::type F, MetricClass M>
void depositOld(const Mesh<M>&                   mesh,
                const species_t<M>&              species,
                const std::vector<spidx_t>&      specs,
                buff_t<M::Dim>&                  buff,
                idx_t                            idx,
                const std::vector<std::uint8_t>& comps,
                const km::DepositOptions&        opts) {
  auto scatter = Kokkos::Experimental::create_scatter_view(buff);
  for (const auto sp : specs) {
    const auto& prtls = species[sp - 1];
    Kokkos::parallel_for(
      "OldMoment",
      prtls.rangeActiveParticles(),
      kernel::ParticleMoments_kernel<S, M, F, NB>(comps,
                                                  scatter,
                                                  idx,
                                                  prtls,
                                                  opts.use_weights,
                                                  mesh.metric,
                                                  mesh.flds_bc(),
                                                  mesh.n_active(in::x2),
                                                  opts.inv_n0,
                                                  opts.smoothing_order,
                                                  opts.smoothing_method));
  }
  Kokkos::Experimental::contribute(buff, scatter);
}

/* comparison --------------------------------------------------------------- */

// element-wise |old - new| <= RTOL * (max(|old|, |new|) + max over the buffer)
template <Dimension D>
void compare(const std::string&  what,
             const buff_t<D>&    old_buff,
             const buff_t<D>&    new_buff,
             const std::size_t   ncomp_used) {
  const auto h_old = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                         old_buff);
  const auto h_new = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                         new_buff);
  const auto n     = h_old.span();
  real_t     scale = ZERO;
  for (std::size_t k { 0 }; k < n; ++k) {
    scale = std::max({ scale, std::abs(h_old.data()[k]), std::abs(h_new.data()[k]) });
  }
  errorIf(not std::isfinite(scale), what + ": non-finite values");
  errorIf(scale == ZERO, what + ": both buffers are zero (nothing deposited?)");
  real_t worst = ZERO;
  for (std::size_t k { 0 }; k < n; ++k) {
    const auto a   = h_old.data()[k];
    const auto b   = h_new.data()[k];
    const auto err = std::abs(a - b) / (std::max(std::abs(a), std::abs(b)) + scale);
    worst          = std::max(worst, err);
  }
  errorIf(worst > RTOL,
          what + ": old and new differ, max relative error " +
            std::to_string(worst) + " > " + std::to_string(RTOL));
  std::cout << "  ok  " << what << " (" << ncomp_used
            << " comp, max rel err " << worst << ")\n";
}

/* one metric --------------------------------------------------------------- */

template <SimEngine::type S, MetricClass M>
void testMetric(const std::string&                   label,
                const std::vector<ncells_t>&         res,
                const boundaries_t<real_t>&          ext,
                const std::map<std::string, real_t>& params,
                const boundaries_t<FldsBC>&          flds_bc,
                const boundaries_t<PrtlBC>&          prtl_bc) {
  std::cout << label << "\n";
  const Mesh<M> mesh { res, ext, params, flds_bc, prtl_bc };
  const auto    species = makeSpecies<M>(mesh);

  const std::vector<spidx_t> massive { 1, 2 };
  const std::vector<spidx_t> all { 1, 2, 3 };

  const std::vector<std::pair<std::string, km::DepositOptions>> settings {
    { "spline0",
     { .inv_n0 = 0.37, .use_weights = true, .smoothing_order = 0, .smoothing_method = OutputSmoothingType::SPLINE } },
    { "spline1",
     { .inv_n0 = 1.0, .use_weights = false, .smoothing_order = 1, .smoothing_method = OutputSmoothingType::SPLINE } },
    { "spline3",
     { .inv_n0 = 2.0, .use_weights = true, .smoothing_order = 3, .smoothing_method = OutputSmoothingType::SPLINE } },
    { "const2",
     { .inv_n0 = 0.5, .use_weights = true, .smoothing_order = 2, .smoothing_method = OutputSmoothingType::CONST } }
  };

  // the 10 independent components of T^{μν}
  Kokkos::Array<Kokkos::pair<std::uint8_t, std::uint8_t>, NB> t_pairs {};
  {
    auto c = 0u;
    for (std::uint8_t mu = 0; mu < 4; ++mu) {
      for (std::uint8_t nu = mu; nu < 4; ++nu) {
        t_pairs[c++] = { mu, nu };
      }
    }
  }

  for (const auto& [sname, opts] : settings) {
    auto b_old = makeBuffer<M>(mesh, "old");
    auto b_new = makeBuffer<M>(mesh, "new");
    const auto reset = [&] {
      Kokkos::deep_copy(b_old, ZERO);
      Kokkos::deep_copy(b_new, ZERO);
    };
    const auto tag = [&](const std::string& m) {
      std::string t { label };
      t.append(" / ").append(sname).append(" / ").append(m);
      return t;
    };

    // scalars ---------------------------------------------------------------
    reset();
    depositOld<S, FldsID::Rho, M>(mesh, species, massive, b_old, 0, {}, opts);
    DepositMoment<km::Rho, M>(mesh, species, massive, b_new, { 0 }, opts);
    compare<M::Dim>(tag("Rho"), b_old, b_new, 1);

    reset();
    depositOld<S, FldsID::Charge, M>(mesh, species, massive, b_old, 0, {}, opts);
    DepositMoment<km::Charge, M>(mesh, species, massive, b_new, { 0 }, opts);
    compare<M::Dim>(tag("Charge"), b_old, b_new, 1);

    reset();
    depositOld<S, FldsID::N, M>(mesh, species, all, b_old, 0, {}, opts);
    DepositMoment<km::Number, M>(mesh, species, all, b_new, { 0 }, opts);
    compare<M::Dim>(tag("N"), b_old, b_new, 1);

    reset();
    depositOld<S, FldsID::Nppc, M>(mesh, species, all, b_old, 0, {}, opts);
    DepositMoment<km::Nppc, M>(mesh, species, all, b_new, { 0 }, opts);
    compare<M::Dim>(tag("Nppc"), b_old, b_new, 1);

    // stress-energy: old one component per launch, new all 10 in one -------
    reset();
    Kokkos::Array<idx_t, NB> t_idx {};
    for (auto c = 0u; c < NB; ++c) {
      t_idx[c] = c;
      depositOld<S, FldsID::T, M>(mesh,
                                  species,
                                  all,
                                  b_old,
                                  c,
                                  { t_pairs[c].first, t_pairs[c].second },
                                  opts);
    }
    DepositMoment<km::StressEnergy<S, M, NB>, M>(mesh,
                                                 species,
                                                 all,
                                                 b_new,
                                                 t_idx,
                                                 opts,
                                                 mesh.metric,
                                                 t_pairs);
    compare<M::Dim>(tag("T (all 10)"), b_old, b_new, NB);

    // bulk velocity ----------------------------------------------------------
    // SR: old V^1..3 + old Rho as the t-slot; GR: old V^0..3 (massless incl.)
    const auto& v_specs = (S == SimEngine::SRPIC) ? massive : all;
    const Kokkos::Array<idx_t, 4> v_idx { 0, 1, 2, 3 };
    const auto deposit_v = [&] {
      reset();
      if constexpr (S == SimEngine::SRPIC) {
        depositOld<S, FldsID::Rho, M>(mesh, species, v_specs, b_old, 0, {}, opts);
      } else {
        depositOld<S, FldsID::V, M>(mesh, species, v_specs, b_old, 0, { 0 }, opts);
      }
      for (std::uint8_t c = 1; c < 4; ++c) {
        depositOld<S, FldsID::V, M>(mesh, species, v_specs, b_old, c, { c }, opts);
      }
      DepositMoment<km::MassFlux<S, M>, M>(mesh,
                                           species,
                                           v_specs,
                                           b_new,
                                           v_idx,
                                           opts,
                                           mesh.metric);
    };

    deposit_v();
    compare<M::Dim>(tag("V raw (N^mu)"), b_old, b_new, 4);

    deposit_v();
    if constexpr (S == SimEngine::SRPIC) {
      Kokkos::parallel_for(
        "OldNormalizeVectorByRho",
        mesh.rangeActiveCells(),
        kernel::NormalizeVectorByRho_kernel<M::Dim, NB>(b_old, b_old, 0, 1, 2, 3));
    } else {
      Kokkos::parallel_for(
        "OldNormalize4VelocityByNorm",
        mesh.rangeActiveCells(),
        kernel::Normalize4VelocityByNorm_kernel<M::Dim, M, NB>(b_old,
                                                               b_old,
                                                               0,
                                                               1,
                                                               2,
                                                               3,
                                                               mesh.metric));
      Kokkos::parallel_for(
        "OldTransform4VelocitySpatialToPhysical",
        mesh.rangeActiveCells(),
        kernel::Transform4VelocitySpatialToPhysical_kernel<M::Dim, M, NB>(
          b_old,
          1,
          2,
          3,
          mesh.metric));
    }
    NormalizeBulkVelocity<S, M>(mesh, b_new, v_idx);
    compare<M::Dim>(tag("V normalized"), b_old, b_new, 4);
  }
}

auto main(int argc, char* argv[]) -> int {
  Kokkos::initialize(argc, argv);
  try {
    const boundaries_t<FldsBC> per1 {
      { FldsBC::PERIODIC, FldsBC::PERIODIC }
    };
    const boundaries_t<PrtlBC> pper1 {
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC }
    };
    const boundaries_t<FldsBC> per2 {
      { FldsBC::PERIODIC, FldsBC::PERIODIC },
      { FldsBC::PERIODIC, FldsBC::PERIODIC }
    };
    const boundaries_t<PrtlBC> pper2 {
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC }
    };
    const boundaries_t<FldsBC> per3 {
      { FldsBC::PERIODIC, FldsBC::PERIODIC },
      { FldsBC::PERIODIC, FldsBC::PERIODIC },
      { FldsBC::PERIODIC, FldsBC::PERIODIC }
    };
    const boundaries_t<PrtlBC> pper3 {
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC },
      { PrtlBC::PERIODIC, PrtlBC::PERIODIC }
    };
    // polar axes at both ends of x2: exercises the axis reflection
    const boundaries_t<FldsBC> axis2 {
      {  FldsBC::MATCH,  FldsBC::MATCH },
      {   FldsBC::AXIS,   FldsBC::AXIS }
    };
    const boundaries_t<PrtlBC> paxis2 {
      { PrtlBC::ABSORB, PrtlBC::ABSORB },
      {   PrtlBC::AXIS,   PrtlBC::AXIS }
    };
    const boundaries_t<real_t> sph_ext {
      { 1.0,        10.0 },
      { 0.0, constant::PI }
    };

    testMetric<SimEngine::SRPIC, Minkowski<Dim::_1D>>("SR Minkowski 1D",
                                                      { 24 },
                                                      { { -2.0, 3.0 } },
                                                      {},
                                                      per1,
                                                      pper1);
    testMetric<SimEngine::SRPIC, Minkowski<Dim::_2D>>(
      "SR Minkowski 2D",
      { 16, 12 },
      { { -1.0, 2.0 }, { 0.0, 2.25 } },
      {},
      per2,
      pper2);
    testMetric<SimEngine::SRPIC, Minkowski<Dim::_3D>>(
      "SR Minkowski 3D",
      { 8, 10, 6 },
      { { -1.0, 1.0 }, { 0.0, 2.5 }, { 0.5, 2.0 } },
      {},
      per3,
      pper3);
    testMetric<SimEngine::SRPIC, Spherical<Dim::_2D>>("SR Spherical 2D",
                                                      { 16, 12 },
                                                      sph_ext,
                                                      {},
                                                      axis2,
                                                      paxis2);
    testMetric<SimEngine::SRPIC, QSpherical<Dim::_2D>>(
      "SR QSpherical 2D",
      { 16, 12 },
      sph_ext,
      { { "r0", -ONE }, { "h", static_cast<real_t>(0.25) } },
      axis2,
      paxis2);
    testMetric<SimEngine::GRPIC, KerrSchild<Dim::_2D>>(
      "GR KerrSchild 2D",
      { 16, 12 },
      { { 0.8, 20.0 }, { 0.0, constant::PI } },
      { { "a", static_cast<real_t>(0.95) } },
      axis2,
      paxis2);
    testMetric<SimEngine::GRPIC, QKerrSchild<Dim::_2D>>(
      "GR QKerrSchild 2D",
      { 16, 12 },
      { { 0.8, 10.0 }, { 0.0, constant::PI } },
      { { "r0", -TWO }, { "h", ZERO }, { "a", static_cast<real_t>(0.8) } },
      axis2,
      paxis2);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    Kokkos::finalize();
    return 1;
  }
  Kokkos::finalize();
  return 0;
}
