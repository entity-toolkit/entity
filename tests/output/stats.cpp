#include "output/stats.h"

#include "enums.h"
#include "global.h"

#include "utils/error.h"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

auto main(int argc, char* argv[]) -> int {
  using namespace stats;
  using namespace ntt;
  GlobalInitialize(argc, argv);
  try {
    {
      const auto e = OutputStats("E^2", false);
      raise::ErrorIf(not e.is_vector(), "E^2 should be a vector quantity", HERE);
      raise::ErrorIf(e.is_moment(), "E^2 should not be a moment", HERE);
      raise::ErrorIf(e.id() != StatsID::E2, "E^2 should have ID StatsID::E2", HERE);
      raise::ErrorIf(!e.species.empty(), "E^2 should have no species", HERE);
      raise::ErrorIf(e.comp.size() != 3, "E^2 should have 3 components", HERE);
      raise::ErrorIf(e.name() != "Ei^2", "E^2 should have name `Ei^2`", HERE);
    }

    {
      const auto e = OutputStats("ExB", false);
      raise::ErrorIf(not e.is_vector(), "ExB should be a vector quantity", HERE);
      raise::ErrorIf(e.is_moment(), "ExB should not be a moment", HERE);
      raise::ErrorIf(e.id() != StatsID::ExB, "ExB should have ID StatsID::ExB", HERE);
      raise::ErrorIf(!e.species.empty(), "ExB should have no species", HERE);
      raise::ErrorIf(e.comp.size() != 3, "ExB should have 3 components", HERE);
      raise::ErrorIf(e.name() != "ExBi", "ExB should have name `ExBi`", HERE);
    }

    {
      const auto e = OutputStats("J.E", false);
      raise::ErrorIf(e.is_vector(), "J.E should not be a vector quantity", HERE);
      raise::ErrorIf(e.is_moment(), "J.E should not be a moment", HERE);
      raise::ErrorIf(e.id() != StatsID::JdotE,
                     "J.E should have ID StatsID::JdotE",
                     HERE);
      raise::ErrorIf(!e.species.empty(), "J.E should have no species", HERE);
      raise::ErrorIf(!e.comp.empty(), "J.E should have no components", HERE);
      raise::ErrorIf(e.name() != "J.E", "J.E should have name `J.E`", HERE);
    }

    {
      const auto rho = OutputStats("Rho_1_3", false);
      raise::ErrorIf(not rho.is_moment(), "Rho should be a moment", HERE);
      raise::ErrorIf(rho.id() != StatsID::Rho,
                     "Rho should have ID StatsID::Rho",
                     HERE);
      raise::ErrorIf(rho.name() != "Rho_1_3", "Rho should have name `Rho_1_3`", HERE);
      raise::ErrorIf(!rho.comp.empty(), "Rho should have 0 components", HERE);
      raise::ErrorIf(not(rho.species == std::vector<spidx_t> { 1, 3 }),
                     "Rho should have species 1 and 3",
                     HERE);
    }

    {
      const auto t = OutputStats("Tti_2_3", false);
      raise::ErrorIf(not t.is_moment(), "T should be a moment", HERE);
      raise::ErrorIf(t.is_vector(), "T should not be a vector quantity", HERE);
      raise::ErrorIf(t.id() != StatsID::T, "T should have ID StatsID::T", HERE);
      raise::ErrorIf(t.name() != "Tti_2_3", "T should have name `Tti_2_3`", HERE);
      raise::ErrorIf(t.name(0) != "T01_2_3", "T should have name `T01_2_3`", HERE);
      raise::ErrorIf(t.name(1) != "T02_2_3", "T should have name `T02_2_3`", HERE);
      raise::ErrorIf(t.name(2) != "T03_2_3", "T should have name `T03_2_3`", HERE);
      raise::ErrorIf(t.comp.size() != 3, "T should have 3 component", HERE);
      raise::ErrorIf(t.comp[0].size() != 2,
                     "T.comp[0] should have 2 components",
                     HERE);
      raise::ErrorIf(t.comp[1].size() != 2,
                     "T.comp[1] should have 2 components",
                     HERE);
      raise::ErrorIf(t.comp[2].size() != 2,
                     "T.comp[2] should have 2 components",
                     HERE);
      raise::ErrorIf(t.comp[0] != std::vector<std::uint8_t> { 0, 1 },
                     "T.comp[0] should be {0, 1}",
                     HERE);
      raise::ErrorIf(t.comp[1] != std::vector<std::uint8_t> { 0, 2 },
                     "T.comp[1] should be {0, 2}",
                     HERE);
      raise::ErrorIf(t.comp[2] != std::vector<std::uint8_t> { 0, 3 },
                     "T.comp[2] should be {0, 3}",
                     HERE);
      raise::ErrorIf(t.species.size() != 2, "T should have 2 species", HERE);
      raise::ErrorIf(t.species[0] != 2, "T should have specie 2", HERE);
      raise::ErrorIf(t.species[1] != 3, "T should have specie 3", HERE);
    }

    {
      const auto t = OutputStats("Tij", false);
      raise::ErrorIf(t.comp.size() != 6, "T should have 6 component", HERE);
    }

    {
      const auto custom = OutputStats("C2x_12", true);
      raise::ErrorIf(custom.name() != "C2x_12",
                     "Custom should have name `C2x_12`",
                     HERE);
      raise::ErrorIf(not custom.is_custom(),
                     "Custom should be... well... a custom",
                     HERE);
      raise::ErrorIf(custom.is_moment(), "Custom should not be a moment", HERE);
      raise::ErrorIf(custom.is_vector(), "Custom should not be a vector", HERE);
    }

    {
      // the header has one column per value written by Metadomain::WriteStats
      const std::string fname { "test-stats-header.csv" };
      std::filesystem::remove(fname);
      Writer writer;
      writer.defineStatsFilename(fname);
      writer.defineStatsOutputs({ "N", "T00", "T0i_1", "E^2", "J.E" }, false);
      writer.defineStatsOutputs({ "C2x_12" }, true);
      writer.writeHeader();

      std::ifstream file { fname };
      std::string   header;
      std::getline(file, header);
      std::vector<std::string> columns;
      std::stringstream        header_stream { header };
      for (std::string column; std::getline(header_stream, column, ',');) {
        columns.push_back(column.substr(column.find_first_not_of(' ')));
      }
      const std::vector<std::string> expected { "step",  "time",  "N",
                                                "T00",   "T01_1", "T02_1",
                                                "T03_1", "E1^2",  "E2^2",
                                                "E3^2",  "J.E",   "C2x_12" };
      raise::ErrorIf(columns != expected, "Wrong stats header: " + header, HERE);
      std::filesystem::remove(fname);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    GlobalFinalize();
    return 1;
  }
  GlobalFinalize();
  return 0;
}
