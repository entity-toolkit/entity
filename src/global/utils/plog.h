/**
 * @file utils/plog.h
 * @brief Plog formatters for the Entity
 * @implements
 *   - plog::NttConsoleFormatter
 *   - plog::NttInfoFormatter
 *   - logger::initPlog -> void
 * @namespaces:
 *   - plog::
 *   - logger::
 */

#ifndef GLOBAL_UTILS_PLOG_H
#define GLOBAL_UTILS_PLOG_H

#include <plog/Appenders/ColorConsoleAppender.h>
#include <plog/Appenders/RollingFileAppender.h>
#include <plog/Formatters/TxtFormatter.h>
#include <plog/Init.h>
#include <plog/Log.h>
#include <plog/Record.h>
#include <plog/Severity.h>
#include <plog/Util.h>

#include <string>

namespace plog {

  class NttConsoleFormatter {
  public:
    static auto header() -> util::nstring;
    static auto format(const Record& record) -> util::nstring;
  };

  class NttStdoutFormatter {
  public:
    static auto header() -> util::nstring;
    static auto format(const Record& record) -> util::nstring;
  };

  class NttInfoFormatter {
  public:
    static auto header() -> util::nstring;
    static auto format(const Record& record) -> util::nstring;
  };

} // namespace plog

namespace logger {

  template <int log_tag, int info_tag, int err_tag>
  void initPlog(const std::string& fpath,
                const std::string& fname,
                const std::string& log_level);

} // namespace logger

#endif // GLOBAL_UTILS_PLOG_H
