#include "core/logger.h"
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/msvc_sink.h> // The sink that feeds the Visual Studio Output window

namespace core {

    std::shared_ptr<spdlog::logger> Logger::s_coreLogger;

    void Logger::init() {
        std::vector<spdlog::sink_ptr> sinks;

        // 1. Output to the regular console (with colors)
        sinks.emplace_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
        // 2. Output to a file
        sinks.emplace_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/engine.log", true));
        // 3. Output to the Visual Studio debugger console (replaces manual OutputDebugString)
        sinks.emplace_back(std::make_shared<spdlog::sinks::msvc_sink_mt>());

        // Configure the patterns (output format)
        sinks[0]->set_pattern("%^[%T] %n: %v%$");
        sinks[1]->set_pattern("[%T] [%l] %n: %v");
        sinks[2]->set_pattern("[Engine] [%l] %v"); // Write to VS Output with a prefix

        s_coreLogger = std::make_shared<spdlog::logger>("ENGINE", begin(sinks), end(sinks));
        spdlog::register_logger(s_coreLogger);
        
        s_coreLogger->set_level(spdlog::level::trace); // Log everything
        s_coreLogger->flush_on(spdlog::level::err);    // Automatically flush the buffer to file on errors
    }

    std::shared_ptr<spdlog::logger>& Logger::getCoreLogger() {
        return s_coreLogger;
    }

}