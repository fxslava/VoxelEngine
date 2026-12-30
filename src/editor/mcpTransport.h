#pragma once

#include <functional>
#include <memory>
#include <string>
#include <nlohmann/json_fwd.hpp>

namespace editor {
    // All pipe I/O and JSON framing live on a worker. Only pump executes commands.
    class McpTransport {
    public:
        McpTransport();
        ~McpTransport();
        void start(const std::string& instance);
        void pump(const std::function<nlohmann::json(const nlohmann::json&)>& dispatch);

    private:
        struct Listener;
        std::unique_ptr<Listener> listener;
    };
}
