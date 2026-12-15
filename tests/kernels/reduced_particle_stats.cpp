#include "enums.h"
#include "global.h"

#include "arch/kokkos_aliases.h"
#include "traits/metric.h"
#include "utils/numeric.h"

#include "metrics/minkowski.h"

#include "framework/containers/particles.h"
#include "kernels/deposition/moments/functors.h"
#include "kernels/deposition/moments/kernel.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ntt;
namespace km = kernel::moments;

int n_checks = 0;

void check(real_t actual, double expected, const std::string& label) {
  ++n_checks;
  const double tolerance = 64 * std::numeric_limits<real_t>::epsilon() *
                           std::max(1.0, std::abs(expected));
  if (!std::isfinite(actual) || std::abs(double(actual) - expected) > tolerance) {
    throw std::runtime_error(label + ": actual=" + std::to_string(actual) +
                             ", expected=" + std::to_string(expected));
  }
}

// sums the single-component moment `MF` over the first `npart` particles
template <MetricClass M, km::MomentFunctor MF>
auto reduce(const MF& functor, const M& metric, bool use_weights, npart_t npart)
  -> real_t {
  real_t sum = ZERO;
  Kokkos::parallel_reduce("ReduceMoment",
                          npart,
                          km::Reduce_kernel<M, MF>(functor, metric, use_weights),
                          sum);
  return sum;
}

template <Dimension D>
void testParticleStats(float mass, bool unit_weights, bool use_weights) {
  using M = metric::Minkowski<D>;
  // Non-unit cell volume catches accidental changes to the reduction measure.
  const M                        metric(std::vector<ncells_t>(D, 8),
                                        boundaries_t<real_t>(D, { ZERO, FOUR }),
                                        {});
  const float                    charge = mass == 0 ? 0 : -1;
  const npart_t                  npart  = 4;
  Particles<D, Coord::Cartesian> particles(1,
                                           "stats",
                                           mass,
                                           charge,
                                           npart,
                                           0,
                                           0,
                                           ParticlePusher::NONE,
                                           false,
                                           RadiativeDrag::NONE,
                                           EmissionType::NONE,
                                           0,
                                           0);
  const ParticleArrays&          arrays = particles;
  Kokkos::parallel_for(
    "InitializeStatsParticles",
    npart,
    Lambda(int p) {
      arrays.i1(p)  = 2;
      arrays.dx1(p) = HALF;
      if constexpr (D >= Dim::_2D) {
        arrays.i2(p)  = 2;
        arrays.dx2(p) = HALF;
      }
      if constexpr (D == Dim::_3D) {
        arrays.i3(p)  = 2;
        arrays.dx3(p) = HALF;
      }
      arrays.ux1(p)    = p == 0 ? THREE : p == 1 ? -ONE : ZERO;
      arrays.ux2(p)    = p == 1 ? TWO : p == 2 ? THREE : ZERO;
      arrays.ux3(p)    = p == 0   ? ZERO
                         : p == 1 ? -TWO
                         : p == 2 ? FOUR
                                  : real_t(100);
      arrays.weight(p) = unit_weights ? ONE
                         : p == 0     ? real_t(0.25)
                         : p == 1     ? TWO
                         : p == 2     ? ZERO
                                      : real_t(1000);
      arrays.tag(p)    = p == 3 ? ParticleTag::dead : ParticleTag::alive;
    });

  const double u[3][3] = {
    {  3, 0,  0 },
    { -1, 2, -2 },
    {  0, 3,  4 }
  };
  const double      weights[3] = { 0.25, 2, 0 };
  const double      dV         = std::pow(0.5, int(D));
  const std::string label      = "D=" + std::to_string(int(D)) +
                                 " mass=" + std::to_string(mass) +
                                 " unit=" + std::to_string(unit_weights) +
                                 " weighted=" + std::to_string(use_weights);
  // T^{ab} = m u^a u^b / u^0 (m -> 1 for photons) and N = sum of weights
  const double      m_eff      = mass == 0 ? 1 : mass;
  double            n_expected = 0;
  for (const auto wei : weights) {
    n_expected += use_weights && !unit_weights ? wei : 1;
  }
  for (auto a { 0 }; a < 4; ++a) {
    for (auto b { 0 }; b < 4; ++b) {
      double expected = 0;
      for (int p = 0; p < 3; ++p) {
        const double norm2 = u[p][0] * u[p][0] + u[p][1] * u[p][1] +
                             u[p][2] * u[p][2];
        const double u0 = mass == 0 ? std::sqrt(norm2) : std::sqrt(1 + norm2);
        const double u4[4]   = { u0, u[p][0], u[p][1], u[p][2] };
        const double weight  = use_weights && !unit_weights ? weights[p] : 1;
        expected            += weight * m_eff * u4[a] * u4[b] / u0;
      }
      const auto actual = reduce(
        km::StressEnergy<SimEngine::SRPIC, M, 1> {
          particles,
          metric,
          { { { static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(b) } } } },
        metric,
        use_weights,
        npart);
      check(actual,
            dV * expected,
            label + " T" + std::to_string(a) + std::to_string(b));
    }
  }
  check(reduce(km::Number { particles }, metric, use_weights, npart),
        dV * n_expected,
        label + " N");
  check(reduce(km::Rho { particles }, metric, use_weights, npart),
        dV * mass * n_expected,
        label + " Rho");
  check(reduce(km::Charge { particles }, metric, use_weights, npart),
        dV * charge * n_expected,
        label + " Charge");
  // the macroparticle count is neither weighted nor normalized by the volume
  check(reduce(km::Nppc { particles }, metric, use_weights, npart),
        3,
        label + " Npart");

  Kokkos::deep_copy(particles.tag, short(ParticleTag::dead));
  check(reduce(km::StressEnergy<SimEngine::SRPIC, M, 1> { particles,
                                                          metric,
                                                          { { { 0, 0 } } } },
               metric,
               use_weights,
               npart),
        0,
        label + " all dead");
}

int main(int argc, char* argv[]) {
  GlobalInitialize(argc, argv);

  int result = 0;
  try {
    for (float mass : { 0.0f, 1.0f, 3.0f }) {
      for (bool unit_weights : { false, true }) {
        for (bool use_weights : { false, true }) {
          testParticleStats<Dim::_1D>(mass, unit_weights, use_weights);
          testParticleStats<Dim::_2D>(mass, unit_weights, use_weights);
          testParticleStats<Dim::_3D>(mass, unit_weights, use_weights);
        }
      }
    }
    std::cout << "PASS: " << n_checks << " checks\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    result = 1;
  }
  GlobalFinalize();
  return result;
}
