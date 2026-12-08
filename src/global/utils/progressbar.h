/**
 * @file utils/progressbar.h
 * @brief Progress bar for logging the simulation progress
 * @implements
 *   - pbar::ProgressBar -> void
 * @cpp:
 *   - progressbar.cpp
 * @namespaces:
 *   - pbar::
 * @macros:
 *   - MPI_ENABLED
 * !TODO:
 *   - remove outlying values from the average (excl. output)
 */

#ifndef GLOBAL_UTILS_PROGRESSBAR_H
#define GLOBAL_UTILS_PROGRESSBAR_H

#include "global.h"

#include <chrono>
#include <cstddef>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pbar {
  namespace params {
    inline constexpr int       width { 70 };
    constexpr std::string_view fill { "■" };
    constexpr std::string_view empty { " " };
    constexpr std::string_view start { "[" };
    constexpr std::string_view end { "]" };
  } // namespace params

  class DurationHistory {
    std::size_t                                              capacity;
    std::vector<duration_t>                                  durations;
    const std::chrono::time_point<std::chrono::system_clock> start;
    std::chrono::time_point<std::chrono::system_clock>       prev_start;

  public:
    DurationHistory(std::size_t cap)
      : capacity { cap }
      , start { std::chrono::system_clock::now() }
      , prev_start { start } {}

    ~DurationHistory() = default;

    void tick() {
      const auto now = std::chrono::system_clock::now();
      if (durations.size() >= capacity) {
        durations.erase(durations.begin());
      }
      durations.push_back(static_cast<duration_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - prev_start).count()));
      prev_start = now;
    }

    auto average() const -> duration_t {
      if (not durations.empty()) {
        return std::accumulate(durations.begin(), durations.end(), 0.0) /
               static_cast<duration_t>(durations.size());
      } else {
        return 0.0;
      }
    }

    auto elapsed() const -> duration_t {
      return static_cast<duration_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::system_clock::now() - start)
          .count());
    }
  };

  auto normalize_duration_fmt(duration_t t, const std::string& u)
    -> std::pair<duration_t, std::string>;

  auto to_human_readable(duration_t t, const std::string& u) -> std::string;

  auto ProgressBar(const DurationHistory& history,
                   timestep_t             step,
                   timestep_t             max_steps,
                   DiagFlags&             flags) -> std::string;

} // namespace pbar

#endif // GLOBAL_UTILS_PROGRESSBAR_H
