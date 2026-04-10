#pragma once
#include <memory>
#include <spdlog/spdlog.h>

namespace core {

    class Logger {
    public:
        static void init();
        static std::shared_ptr<spdlog::logger>& getCoreLogger();

    private:
        static std::shared_ptr<spdlog::logger> s_coreLogger;
    };

}

// Макросы для удобного использования логгера в любом месте движка
#define LOG_TRACE(...)    ::core::Logger::getCoreLogger()->trace(__VA_ARGS__)
#define LOG_INFO(...)     ::core::Logger::getCoreLogger()->info(__VA_ARGS__)
#define LOG_WARN(...)     ::core::Logger::getCoreLogger()->warn(__VA_ARGS__)
#define LOG_ERROR(...)    ::core::Logger::getCoreLogger()->error(__VA_ARGS__)
#define LOG_CRITICAL(...) ::core::Logger::getCoreLogger()->critical(__VA_ARGS__)