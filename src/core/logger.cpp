#include "core/logger.h"
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/msvc_sink.h> // Тот самый синк для Output окна Visual Studio

namespace core {

    std::shared_ptr<spdlog::logger> Logger::s_coreLogger;

    void Logger::init() {
        std::vector<spdlog::sink_ptr> sinks;

        // 1. Вывод в обычную консоль (с цветами)
        sinks.emplace_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
        // 2. Вывод в файл
        sinks.emplace_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/engine.log", true));
        // 3. Вывод в консоль отладчика Visual Studio (заменяет ручной OutputDebugString)
        sinks.emplace_back(std::make_shared<spdlog::sinks::msvc_sink_mt>());

        // Настраиваем паттерны (формат вывода)
        sinks[0]->set_pattern("%^[%T] %n: %v%$");
        sinks[1]->set_pattern("[%T] [%l] %n: %v");
        sinks[2]->set_pattern("[Engine] [%l] %v"); // В VS Output пишем с префиксом

        s_coreLogger = std::make_shared<spdlog::logger>("ENGINE", begin(sinks), end(sinks));
        spdlog::register_logger(s_coreLogger);
        
        s_coreLogger->set_level(spdlog::level::trace); // Логируем всё
        s_coreLogger->flush_on(spdlog::level::err);    // Автоматически сбрасываем буфер в файл при ошибках
    }

    std::shared_ptr<spdlog::logger>& Logger::getCoreLogger() {
        return s_coreLogger;
    }

}