#include "framework/parameters/parameters.h"

#include "defaults.h"
#include "enums.h"
#include "global.h"

#include "utils/comparators.h"
#include "utils/error.h"
#include "utils/numeric.h"

#include "framework/containers/species.h"

#include <toml11/toml.hpp>

#include <cstdio>
#include <iostream>
#include <string>

using namespace toml::literals::toml_literals;

const auto mink_1d = u8R"(
[simulation]
  name = "mink1d"
  engine = "srpic"
  runtime = 1.0

[grid]
  resolution = [256]
  extent = [[-1.0, 1.0]]

  [grid.metric]
    metric = "minkowski"

  [grid.boundaries]
    fields = [["MATCH", "MATCH"]]
    particles = [["ABSORB", "ABSORB"]]

    [grid.boundaries.match]
      ds = [[0.025, 0.1]]

[scales]
  larmor0 = 0.1
  skindepth0 = 0.01

[algorithms]
  current_filters = 4

  [algorithms.timestep]
    CFL = 0.45

  [algorithms.fieldsolver]
    delta_x = 1.0
    delta_y = 2.0
    delta_z = 3.0
    beta_xy = 4.0
    beta_yx = 5.0
    beta_xz = 6.0
    beta_zx = 7.0
    beta_yz = 8.0
    beta_zy = 9.0

[particles]
  ppc0 = 10.0
  clear_interval = 100
  spatial_sorting_interval = 10

  [[particles.species]]
    label = "e-"
    mass = 1.0
    charge = -1.0
    maxnpart = 1e2
    pusher = "boris"
    n_payloads_real = 3
    tracking = true
    spatial_sorting_interval = 100
    clear_interval = 50

  [[particles.species]]
    label = "p+"
    mass = 1.0
    charge = 200.0
    maxnpart = 1e2
    pusher = "vay"

[setup]
  myfloat = 1e-2
  myint   = 123
  mybool  = true
  myarr   = [1.0, 2.0, 3.0]
  mystr   = "hi"

[output]
  format = "hdf5"

  [output.fields]
    quantities = ["Rho", "J", "B"]
    downsampling = [4, 5]
    interval = 100

    [output.fields.smoothing]
      order = 2

  [output.particles]
    species = [1, 2]
    stride = 100
    interval_time = 0.01
)"_toml;

const auto sph_2d = u8R"(
[simulation]
  name = "sph2d"
  engine = "srpic"
  runtime = 100.0

[grid]
  resolution = [64, 64]
  extent = [[1.0, 20.0]]

  [grid.metric]
    metric = "spherical"

  [grid.boundaries]
    fields = [["ATMOSPHERE", "MATCH"]]
    particles = [["ATMOSPHERE", "ABSORB"]]

    [grid.boundaries.atmosphere]
      temperature = 0.1
      density = 1.0
      height = 0.1
      species = [1, 2]
      ds = 0.2

[scales]
  larmor0 = 0.01
  skindepth0 = 0.01

[radiation]
  [radiation.drag]
    [radiation.drag.synchrotron]
      gamma_rad = 50.0

    [radiation.drag.compton]
      gamma_rad = 20.0

  [radiation.emission]
    [radiation.emission.synchrotron]
      gamma_qed = 100.0
      photon_energy_min = 0.01
      photon_weight = 10.0
      photon_species = 3

[algorithms]
  current_filters = 8

  [algorithms.timestep]
    CFL = 0.9

  [algorithms.gca]
    e_ovr_b_max = 0.95
    larmor_max = 0.025

[particles]
  ppc0 = 25.0
  use_weights = true
  clear_interval = 50


  [[particles.species]]
    label = "e-"
    mass = 1.0
    charge = -1.0
    maxnpart = 1e2
    pusher = "boris,gca"
    n_payloads_real = 3
    radiative_drag = "synchrotron,compton"
    emission = "synchrotron"

  [[particles.species]]
    label = "e+"
    mass = 1.0
    charge = 1.0
    maxnpart = 1e2
    pusher = "boris,gca"
    radiative_drag = "synchrotron"
    n_payloads_int = 2
    spatial_sorting_interval = 123

  [[particles.species]]
    label = "ph"
    mass = 0.0
    charge = 0.0
    maxnpart = 1e2

[setup]

)"_toml;

const auto qks_2d = u8R"(
[simulation]
  name = "qks2d"
  engine = "grpic"
  runtime = 1000.0

[grid]
  resolution = [128, 64]
  extent = [[0.8, 100.0]]

  [grid.metric]
    metric = "qkerr_schild"
    qsph_h = 0.25
    ks_a = 0.99

  [grid.boundaries]
    fields = [["MATCH"]]
    particles = [["ABSORB"]]

[scales]
  larmor0 = 0.001
  skindepth0 = 0.1

[algorithms]
  current_filters = 8

  [algorithms.timestep]
    CFL = 0.5

  [algorithms.gr]
    pusher_eps = 1e-6
    pusher_niter = 5

[particles]
  ppc0 = 4.0
  clear_interval = 100

  [[particles.species]]
    label = "e-"
    mass = 1.0
    charge = -1.0
    maxnpart = 1e2

  [[particles.species]]
    label = "e+"
    mass = 1.0
    charge = 1.0
    maxnpart = 1e2

[setup]
)"_toml;

// minimal 1D HYBRID deck; `hybrid_table` is appended as its [hybrid] table
auto hybrid_1d(const std::string& hybrid_table) -> toml::value {
  return toml::parse_str(R"(
[simulation]
  name = "hybrid1d"
  engine = "hybrid"
  runtime = 1.0

[grid]
  resolution = [64]
  extent = [[0.0, 16.0]]

  [grid.metric]
    metric = "minkowski"

  [grid.boundaries]
    fields = [["PERIODIC"]]
    particles = [["PERIODIC"]]

[scales]
  larmor0 = 1.0
  skindepth0 = 1.0

[algorithms.timestep]
  CFL = 0.5

[particles]
  ppc0 = 16.0

  [[particles.species]]
    label = "ions"
    mass = 1.0
    charge = 1.0
    maxnpart = 1e2
)" + hybrid_table);
}

template <typename T>
void assert_equal(const T& a, const T& b, const std::string& msg) {
  bool eq = false;
  if constexpr (std::is_floating_point_v<T>) {
    eq = cmp::AlmostEqual(a, b);
    if (!eq) {
      printf("%.12e != %.12e\n", a, b);
    }
  } else if constexpr (std::is_class_v<T> &&
                       not std::is_same_v<std::string, std::decay_t<T>>) {
    static_assert(std::is_member_function_pointer_v<decltype(&T::to_string)>);
    eq = (a == b);
    if (!eq) {
      std::cout << T(a).to_string() << " != " << T(b).to_string() << '\n';
    }
  } else {
    eq = (a == b);
    if (!eq) {
      std::cout << a << " != " << b << '\n';
    }
  }
  raise::ErrorIf(!eq, msg, HERE);
}

auto main(int argc, char* argv[]) -> int {
  ntt::GlobalInitialize(argc, argv);
  try {
    using namespace ntt;

    {
      auto params_mink_1d = SimulationParams();
      params_mink_1d.setImmutableParams(mink_1d);
      params_mink_1d.setMutableParams(mink_1d);
      params_mink_1d.setSetupParams(mink_1d);
      params_mink_1d.checkPromises();

      assert_equal<Metric>(params_mink_1d.get<Metric>("grid.metric.metric"),
                           Metric::Minkowski,
                           "grid.metric.metric");
      assert_equal<SimEngine>(
        params_mink_1d.get<SimEngine>("simulation.engine"),
        SimEngine::SRPIC,
        "simulation.engine");

      assert_equal(params_mink_1d.get<real_t>("scales.dx0"),
                   (real_t)0.0078125,
                   "scales.dx0");
      assert_equal(params_mink_1d.get<real_t>("scales.V0"),
                   (real_t)0.0078125,
                   "scales.V0");
      boundaries_t<FldsBC> fbc = {
        { FldsBC::MATCH, FldsBC::MATCH }
      };
      assert_equal<FldsBC>(
        params_mink_1d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[0].first,
        fbc[0].first,
        "grid.boundaries.fields[0].first");
      assert_equal<FldsBC>(
        params_mink_1d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[0].second,
        fbc[0].second,
        "grid.boundaries.fields[0].second");
      assert_equal(
        params_mink_1d.get<boundaries_t<FldsBC>>("grid.boundaries.fields").size(),
        fbc.size(),
        "grid.boundaries.fields.size()");
      assert_equal(
        params_mink_1d.get<boundaries_t<real_t>>("grid.boundaries.match.ds")[0].first,
        (real_t)0.025,
        "grid.boundaries.match.ds[0].first");
      assert_equal(
        params_mink_1d.get<boundaries_t<real_t>>("grid.boundaries.match.ds")[0].second,
        (real_t)0.1,
        "grid.boundaries.match.ds[0].first");

      const auto species = params_mink_1d.get<std::vector<ParticleSpecies>>(
        "particles.species");
      assert_equal<std::string>(species[0].label(), "e-", "species[0].label");
      assert_equal(species[0].mass(), 1.0f, "species[0].mass");
      assert_equal(species[0].charge(), -1.0f, "species[0].charge");
      assert_equal<npart_t>(species[0].maxnpart(), 100, "species[0].maxnpart");
      assert_equal(species[0].clearing_interval(),
                   static_cast<timestep_t>(50u),
                   "species[0].clearing_interval");
      assert_equal(species[0].spatial_sorting_interval(),
                   static_cast<timestep_t>(100u),
                   "species[0].spatial_sorting_interval");
      assert_equal<ParticlePusherFlags>(species[0].pusher(),
                                        ParticlePusher::BORIS,
                                        "species[0].pusher");
      assert_equal<unsigned short>(species[0].npld_r(), 3, "species[0].npld_r");
#if defined(MPI_ENABLED)
      const auto npld_i = 2u;
#else
      const auto npld_i = 1u;
#endif
      assert_equal<unsigned short>(species[0].npld_i(), npld_i, "species[0].npld_i");
      assert_equal<bool>(species[0].use_tracking(), true, "species[0].tracking");

      assert_equal<std::string>(species[1].label(), "p+", "species[1].label");
      assert_equal(species[1].mass(), 1.0f, "species[1].mass");
      assert_equal(species[1].charge(), 200.0f, "species[1].charge");
      assert_equal<std::size_t>(species[1].maxnpart(), 100, "species[1].maxnpart");
      assert_equal(species[1].clearing_interval(),
                   static_cast<timestep_t>(100u),
                   "species[1].clearing_interval");
      assert_equal(species[1].spatial_sorting_interval(),
                   static_cast<timestep_t>(10u),
                   "species[1].spatial_sorting_interval");
      assert_equal<ParticlePusherFlags>(species[1].pusher(),
                                        ParticlePusher::VAY,
                                        "species[1].pusher");
      assert_equal<unsigned short>(species[1].npld_r(), 0, "species[1].npld_r");

      assert_equal<real_t>(params_mink_1d.get<real_t>("setup.myfloat"),
                           (real_t)(1e-2),
                           "setup.myfloat");
      assert_equal<int>(params_mink_1d.get<int>("setup.myint"), 123, "setup.myint");
      assert_equal<bool>(params_mink_1d.get<bool>("setup.mybool"),
                         true,
                         "setup.mybool");
      const auto myarr = params_mink_1d.get<std::vector<real_t>>("setup.myarr");
      assert_equal<real_t>(myarr[0], 1.0, "setup.myarr[0]");
      assert_equal<real_t>(myarr[1], 2.0, "setup.myarr[1]");
      assert_equal<real_t>(myarr[2], 3.0, "setup.myarr[2]");
      assert_equal<std::string>(params_mink_1d.get<std::string>("setup.mystr"),
                                "hi",
                                "setup.mystr");

      const auto output_stride = params_mink_1d.get<std::vector<unsigned int>>(
        "output.fields.downsampling");
      assert_equal<std::size_t>(output_stride.size(),
                                1,
                                "output.fields.downsampling.size()");
      assert_equal<unsigned int>(output_stride[0], 4, "output.fields.downsampling[0]");

      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.delta_x"),
        (real_t)(1.0),
        "algorithms.fieldsolver.delta_x");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.delta_y"),
        (real_t)(2.0),
        "algorithms.fieldsolver.delta_y");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.delta_z"),
        (real_t)(3.0),
        "algorithms.fieldsolver.delta_z");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_xy"),
        (real_t)(4.0),
        "algorithms.fieldsolver.beta_xy");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_yx"),
        (real_t)(5.0),
        "algorithms.fieldsolver.beta_yx");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_xz"),
        (real_t)(6.0),
        "algorithms.fieldsolver.beta_xz");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_zx"),
        (real_t)(7.0),
        "algorithms.fieldsolver.beta_zx");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_yz"),
        (real_t)(8.0),
        "algorithms.fieldsolver.beta_yz");
      assert_equal<real_t>(
        params_mink_1d.get<real_t>("algorithms.fieldsolver.beta_zy"),
        (real_t)(9.0),
        "algorithms.fieldsolver.beta_zy");
    }

    {
      auto params_sph_2d = SimulationParams();
      params_sph_2d.setImmutableParams(sph_2d);
      params_sph_2d.setMutableParams(sph_2d);
      params_sph_2d.setSetupParams(sph_2d);
      params_sph_2d.checkPromises();

      assert_equal<Metric>(params_sph_2d.get<Metric>("grid.metric.metric"),
                           Metric::Spherical,
                           "grid.metric.metric");

      assert_equal<SimEngine>(params_sph_2d.get<SimEngine>("simulation.engine"),
                              SimEngine::SRPIC,
                              "simulation.engine");

      boundaries_t<FldsBC> fbc = {
        { FldsBC::ATMOSPHERE, FldsBC::MATCH },
        {       FldsBC::AXIS,  FldsBC::AXIS }
      };

      assert_equal<real_t>(params_sph_2d.get<real_t>("scales.B0"),
                           (real_t)(100.0),
                           "scales.B0");
      assert_equal<real_t>(params_sph_2d.get<real_t>("scales.sigma0"),
                           (real_t)(1.0),
                           "scales.sigma0");
      assert_equal<real_t>(params_sph_2d.get<real_t>("scales.omegaB0"),
                           (real_t)(100.0),
                           "scales.omegaB0");

      assert_equal<FldsBC>(
        params_sph_2d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[0].first,
        fbc[0].first,
        "grid.boundaries.fields[0].first");
      assert_equal<FldsBC>(
        params_sph_2d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[0].second,
        fbc[0].second,
        "grid.boundaries.fields[0].second");

      assert_equal<FldsBC>(
        params_sph_2d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[1].first,
        fbc[1].first,
        "grid.boundaries.fields[0].first");
      assert_equal<FldsBC>(
        params_sph_2d.get<boundaries_t<FldsBC>>("grid.boundaries.fields")[1].second,
        fbc[1].second,
        "grid.boundaries.fields[0].second");
      assert_equal(
        params_sph_2d.get<boundaries_t<FldsBC>>("grid.boundaries.fields").size(),
        fbc.size(),
        "grid.boundaries.fields.size()");

      assert_equal<real_t>(
        params_sph_2d.get<boundaries_t<real_t>>("grid.boundaries.match.ds")[0].second,
        (real_t)(defaults::bc::match::ds_frac * 19.0),
        "grid.boundaries.match.ds");

      assert_equal(params_sph_2d.get<bool>("particles.use_weights"),
                   true,
                   "particles.use_weights");

      assert_equal(params_sph_2d.get<real_t>("algorithms.gca.e_ovr_b_max"),
                   (real_t)0.95,
                   "algorithms.gca.e_ovr_b_max");
      assert_equal(params_sph_2d.get<real_t>("algorithms.gca.larmor_max"),
                   (real_t)0.025,
                   "algorithms.gca.larmor_max");

      assert_equal(
        params_sph_2d.get<real_t>("radiation.drag.synchrotron.gamma_rad"),
        (real_t)50.0,
        "radiation.drag.synchrotron.gamma_rad");

      assert_equal(
        params_sph_2d.get<real_t>("radiation.drag.compton.gamma_rad"),
        (real_t)20.0,
        "radiation.drag.compton.gamma_rad");

      assert_equal(params_sph_2d.get<real_t>(
                     "radiation.emission.synchrotron.photon_energy_min"),
                   (real_t)0.01,
                   "radiation.emission.synchrotron.photon_energy_min");
      assert_equal(
        params_sph_2d.get<real_t>("radiation.emission.synchrotron.gamma_qed"),
        (real_t)100.0,
        "radiation.emission.synchrotron.gamma_qed");
      assert_equal(params_sph_2d.get<real_t>(
                     "radiation.emission.synchrotron.photon_weight"),
                   (real_t)10.0,
                   "radiation.emission.synchrotron.photon_weight");
      assert_equal<spidx_t>(params_sph_2d.get<spidx_t>(
                              "radiation.emission.synchrotron.photon_species"),
                            3,
                            "radiation.emission.synchrotron.photon_species");

      const auto species = params_sph_2d.get<std::vector<ParticleSpecies>>(
        "particles.species");
      assert_equal<std::string>(species[0].label(), "e-", "species[0].label");
      assert_equal(species[0].mass(), 1.0f, "species[0].mass");
      assert_equal(species[0].charge(), -1.0f, "species[0].charge");
      assert_equal<std::size_t>(species[0].maxnpart(), 100, "species[0].maxnpart");
      assert_equal(species[0].spatial_sorting_interval(),
                   static_cast<timestep_t>(0u),
                   "species[0].spatial_sorting_interval");

      assert_equal<ParticlePusherFlags>(species[0].pusher(),
                                        ParticlePusher::BORIS | ParticlePusher::GCA,
                                        "species[0].pusher");
      assert_equal<unsigned short>(species[0].npld_r(), 3, "species[0].npld_r");
      assert_equal<RadiativeDragFlags>(species[0].radiative_drag_flags(),
                                       RadiativeDrag::SYNCHROTRON |
                                         RadiativeDrag::COMPTON,
                                       "species[0].radiative_drag_flags");

      assert_equal<EmissionTypeFlag>(species[0].emission_policy_flag(),
                                     EmissionType::SYNCHROTRON,
                                     "species[0].emission_policy_flag");

      assert_equal<std::string>(species[1].label(), "e+", "species[1].label");
      assert_equal(species[1].mass(), 1.0f, "species[1].mass");
      assert_equal(species[1].charge(), 1.0f, "species[1].charge");
      assert_equal<std::size_t>(species[1].maxnpart(), 100, "species[1].maxnpart");
      assert_equal(species[1].spatial_sorting_interval(),
                   static_cast<timestep_t>(123u),
                   "species[1].spatial_sorting_interval");
      assert_equal<ParticlePusherFlags>(species[1].pusher(),
                                        ParticlePusher::BORIS | ParticlePusher::GCA,
                                        "species[1].pusher");
      assert_equal<unsigned short>(species[1].npld_r(), 0, "species[1].npld_r");
      assert_equal<RadiativeDragFlags>(species[1].radiative_drag_flags(),
                                       RadiativeDrag::SYNCHROTRON,
                                       "species[1].radiative_drag_flags");
      assert_equal<unsigned short>(species[1].npld_i(), 2, "species[1].npld_i");
      assert_equal<bool>(species[1].use_tracking(), false, "species[1].tracking");

      assert_equal<std::string>(species[2].label(), "ph", "species[2].label");
      assert_equal(species[2].mass(), 0.0f, "species[2].mass");
      assert_equal(species[2].charge(), 0.0f, "species[2].charge");
      assert_equal<std::size_t>(species[2].maxnpart(), 100, "species[2].maxnpart");
      assert_equal<ParticlePusherFlags>(species[2].pusher(),
                                        ParticlePusher::PHOTON,
                                        "species[2].pusher");
      assert_equal<unsigned short>(species[2].npld_r(), 0, "species[2].npld_r");
    }

    {
      auto params_qks_2d = SimulationParams();
      params_qks_2d.setImmutableParams(qks_2d);
      params_qks_2d.setMutableParams(qks_2d);
      params_qks_2d.setSetupParams(qks_2d);
      params_qks_2d.checkPromises();

      assert_equal<Metric>(params_qks_2d.get<Metric>("grid.metric.metric"),
                           Metric::QKerr_Schild,
                           "grid.metric.metric");

      assert_equal<SimEngine>(params_qks_2d.get<SimEngine>("simulation.engine"),
                              SimEngine::GRPIC,
                              "simulation.engine");

      assert_equal<Coord>(params_qks_2d.get<Coord>("grid.metric.coord"),
                          Coord::Qspherical,
                          "grid.metric.coord");

      assert_equal<real_t>(params_qks_2d.get<real_t>("grid.metric.qsph_r0"),
                           (real_t)(0.0),
                           "grid.metric.qsph_r0");
      assert_equal<real_t>(params_qks_2d.get<real_t>("grid.metric.qsph_h"),
                           (real_t)(0.25),
                           "grid.metric.qsph_h");

      assert_equal<real_t>(params_qks_2d.get<real_t>("grid.metric.ks_a"),
                           (real_t)(0.99),
                           "grid.metric.ks_a");
      assert_equal<real_t>(params_qks_2d.get<real_t>("grid.metric.ks_rh"),
                           (real_t)((1.0 + std::sqrt(1 - 0.99 * 0.99))),
                           "grid.metric.ks_rh");

      const auto expect = std::map<std::string, real_t> {
        { "r0",  0.0 },
        {  "h", 0.25 },
        {  "a", 0.99 }
      };
      auto read = params_qks_2d.get<std::map<std::string, real_t>>(
        "grid.metric.params");
      for (const auto& [key, val] : expect) {
        assert_equal<real_t>(read.at(key), val, "grid.metric.params");
      }

      assert_equal<real_t>(
        params_qks_2d.get<real_t>("algorithms.gr.pusher_eps"),
        (real_t)(1e-6),
        "algorithms.gr.pusher_eps");
      assert_equal<unsigned short>(
        params_qks_2d.get<unsigned short>("algorithms.gr.pusher_niter"),
        (unsigned short)(5),
        "algorithms.gr.pusher_niter");

      boundaries_t<PrtlBC> pbc = {
        { PrtlBC::HORIZON, PrtlBC::ABSORB },
        {    PrtlBC::AXIS,   PrtlBC::AXIS }
      };

      assert_equal<real_t>(params_qks_2d.get<real_t>("scales.B0"),
                           (real_t)(1000.0),
                           "scales.B0");
      assert_equal<real_t>(params_qks_2d.get<real_t>("scales.sigma0"),
                           (real_t)(10000.0),
                           "scales.sigma0");
      assert_equal<real_t>(params_qks_2d.get<real_t>("scales.omegaB0"),
                           (real_t)(1000.0),
                           "scales.omegaB0");

      assert_equal<PrtlBC>(
        params_qks_2d.get<boundaries_t<PrtlBC>>("grid.boundaries.particles")[0].first,
        pbc[0].first,
        "grid.boundaries.fields[0].first");
      assert_equal<PrtlBC>(
        params_qks_2d.get<boundaries_t<PrtlBC>>("grid.boundaries.particles")[0].second,
        pbc[0].second,
        "grid.boundaries.particles[0].second");

      assert_equal<PrtlBC>(
        params_qks_2d.get<boundaries_t<PrtlBC>>("grid.boundaries.particles")[1].first,
        pbc[1].first,
        "grid.boundaries.particles[0].first");
      assert_equal<PrtlBC>(
        params_qks_2d.get<boundaries_t<PrtlBC>>("grid.boundaries.particles")[1].second,
        pbc[1].second,
        "grid.boundaries.particles[0].second");
      assert_equal(
        params_qks_2d.get<boundaries_t<PrtlBC>>("grid.boundaries.particles").size(),
        pbc.size(),
        "grid.boundaries.particles.size()");

      assert_equal<real_t>(
        params_qks_2d.get<boundaries_t<real_t>>("grid.boundaries.match.ds")[0].second,
        (real_t)(defaults::bc::match::ds_frac * (100.0 - 0.8)),
        "grid.boundaries.match.ds");

      const auto species = params_qks_2d.get<std::vector<ParticleSpecies>>(
        "particles.species");
      assert_equal<std::string>(species[0].label(), "e-", "species[0].label");
      assert_equal(species[0].mass(), 1.0f, "species[0].mass");
      assert_equal(species[0].charge(), -1.0f, "species[0].charge");
      assert_equal<std::size_t>(species[0].maxnpart(), 100, "species[0].maxnpart");
      assert_equal<ParticlePusherFlags>(species[0].pusher(),
                                        ParticlePusher::BORIS,
                                        "species[0].pusher");
      assert_equal<unsigned short>(species[0].npld_r(), 0, "species[0].npld_r");

      assert_equal<std::string>(species[1].label(), "e+", "species[1].label");
      assert_equal(species[1].mass(), 1.0f, "species[1].mass");
      assert_equal(species[1].charge(), 1.0f, "species[1].charge");
      assert_equal<std::size_t>(species[1].maxnpart(), 100, "species[1].maxnpart");
      assert_equal<ParticlePusherFlags>(species[1].pusher(),
                                        ParticlePusher::BORIS,
                                        "species[1].pusher");
      assert_equal<unsigned short>(species[1].npld_r(), 0, "species[1].npld_r");
    }

    {
      // HYBRID: the speed of light hybrid.c (code velocity units) is required,
      // read from integer, float or `inf` literals; inv_c2 = 1/c^2 is exactly 0
      // for c = inf; the hybrid CFL clips v_max to c
      const auto hybrid_dt = [](real_t v_flow) {
        // CFL * dx0 / (v_flow + v_A + v_whistler), v_A = 1, dx0 = 0.25
        const auto dx0 = static_cast<real_t>(0.25);
        return static_cast<real_t>(0.5) * dx0 /
               (v_flow + ONE + static_cast<real_t>(constant::PI) / dx0);
      };
      const auto run = [](const toml::value& deck, SimulationParams& params) {
        params.setImmutableParams(deck);
        params.setMutableParams(deck);
        params.setSetupParams(deck);
        params.checkPromises();
      };

      const auto deck_int   = hybrid_1d("[hybrid]\n  c = 100\n  v_max = 4.0\n");
      auto       params_int = SimulationParams();
      run(deck_int, params_int);
      assert_equal<SimEngine>(params_int.get<SimEngine>("simulation.engine"),
                              SimEngine::HYBRID,
                              "simulation.engine");
      assert_equal(params_int.get<real_t>("hybrid.c"),
                   static_cast<real_t>(100.0),
                   "hybrid.c (integer literal)");
      assert_equal(params_int.get<real_t>("hybrid.inv_c2"),
                   static_cast<real_t>(1.0e-4),
                   "hybrid.inv_c2");
      assert_equal(params_int.get<real_t>("algorithms.timestep.dt"),
                   hybrid_dt(static_cast<real_t>(4.0)),
                   "hybrid dt (v_max < c)");

      const auto deck_clip = hybrid_1d("[hybrid]\n  c = 2.0\n  v_max = 4.0\n");
      auto       params_clip = SimulationParams();
      run(deck_clip, params_clip);
      assert_equal(params_clip.get<real_t>("hybrid.inv_c2"),
                   static_cast<real_t>(0.25),
                   "hybrid.inv_c2 (float literal)");
      assert_equal(params_clip.get<real_t>("algorithms.timestep.dt"),
                   hybrid_dt(TWO),
                   "hybrid dt (v_max clipped to c)");

      const auto deck_inf   = hybrid_1d("[hybrid]\n  c = inf\n  v_max = 4.0\n");
      auto       params_inf = SimulationParams();
      run(deck_inf, params_inf);
      raise::ErrorIf(params_inf.get<real_t>("hybrid.inv_c2") != ZERO,
                     "hybrid.inv_c2 must be exactly 0 for c = inf",
                     HERE);
      assert_equal(params_inf.get<real_t>("algorithms.timestep.dt"),
                   hybrid_dt(static_cast<real_t>(4.0)),
                   "hybrid dt (c = inf)");

#if !defined(MPI_ENABLED)
      // raise::Error aborts instead of throwing in MPI builds
      for (const auto& bad : { std::string { "[hybrid]\n  v_max = 4.0\n" },
                               std::string { "[hybrid]\n  c = 0.0\n" },
                               std::string { "[hybrid]\n  c = -3.0\n" },
                               std::string { "[hybrid]\n  c = \"fast\"\n" },
                               std::string { "" } }) {
        bool rejected = false;
        try {
          auto params_bad = SimulationParams();
          params_bad.setImmutableParams(hybrid_1d(bad));
        } catch (const std::exception& e) {
          rejected = std::string(e.what()).find("hybrid.c") != std::string::npos;
        }
        raise::ErrorIf(not rejected,
                       "a HYBRID deck without a positive hybrid.c was accepted",
                       HERE);
      }
#endif
    }

  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    ntt::GlobalFinalize();
    return 1;
  }

  ntt::GlobalFinalize();
  return 0;
}
