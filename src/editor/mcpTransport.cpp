#include "editor/mcpTransport.h"

#include <windows.h>
#include <sddl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>

namespace editor {
    namespace {
        using Json = nlohmann::json;
        using Clock = std::chrono::steady_clock;
        constexpr DWORD maxBytes = 1u << 20;
        constexpr DWORD chunkBytes = 16384;

        struct Handle {
            HANDLE value = INVALID_HANDLE_VALUE;
            ~Handle() {
                if (value != INVALID_HANDLE_VALUE) CloseHandle(value);
            }
        };

        // Do not rely on the default named pipe DACL, which can grant other users read access.
        HANDLE createPipe(const std::string& instance) {
            if (instance.size() > 48 || instance.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
                throw std::invalid_argument("Invalid ISOLITH_MCP_INSTANCE");
            const auto path = std::string(R"(\\.\pipe\isolith-mcp-)") + instance;
            Handle token;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token.value))
                throw std::runtime_error("MCP process identity unavailable");
            DWORD size = 0;
            GetTokenInformation(token.value, TokenUser, nullptr, 0, &size);
            std::vector<BYTE> data(size);
            LPSTR sid = nullptr;
            if (!GetTokenInformation(token.value, TokenUser, data.data(), size, &size)
                || !ConvertSidToStringSidA(reinterpret_cast<TOKEN_USER*>(data.data())->User.Sid, &sid))
                throw std::runtime_error("MCP user identity unavailable");
            const auto acl = std::string("D:P(A;;GRGW;;;") + sid + ")";
            LocalFree(sid);
            SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, FALSE};
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorA(
                    acl.c_str(), SDDL_REVISION_1, &security.lpSecurityDescriptor, nullptr))
                throw std::runtime_error("Could not restrict MCP pipe to current user");
            auto pipe = CreateNamedPipeA(path.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_TYPE_BYTE | PIPE_NOWAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1, 65536, 65536, 100, &security);
            LocalFree(security.lpSecurityDescriptor);
            if (pipe == INVALID_HANDLE_VALUE)
                throw std::runtime_error("Cannot create MCP pipe for " + instance + " (already in use?)");
            return pipe;
        }

        Json error(const std::string& reason) {
            return {{"ok", false}, {"error", reason}};
        }

        bool connected(HANDLE pipe) {
            DWORD available = 0;
            return PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr) != FALSE;
        }
    }

    struct McpTransport::Listener {
        struct Request {
            Json payload;
            std::optional<Json> result;
            Clock::time_point deadline;
        };

        Handle pipe;
        std::atomic<bool> closing{false};
        std::mutex gate;
        std::shared_ptr<Request> queued;
        uint64_t nextTicket = 1;
        std::thread worker;

        explicit Listener(const std::string& instance)
            : pipe{createPipe(instance)}, worker([this] { serve(); }) {}

        ~Listener() {
            closing = true;
            worker.join();
        }

        // PIPE_NOWAIT keeps shutdown bounded, including a stalled or disconnected client.
        bool pause() const {
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            return !closing;
        }

        bool transfer(char* cursor, DWORD remaining, bool send) {
            const auto deadline = Clock::now() + std::chrono::seconds(10);
            while (!closing && Clock::now() < deadline) {
                DWORD count = 0;
                const auto amount = std::min(remaining, chunkBytes);
                if (send) {
                    if (!WriteFile(pipe.value, cursor, amount, &count, nullptr)) return false;
                } else if (!ReadFile(pipe.value, cursor, amount, &count, nullptr)
                           && GetLastError() != ERROR_NO_DATA) {
                    return false;
                }
                if (!count) {
                    if (!connected(pipe.value) || !pause()) return false;
                    continue;
                }
                cursor += count;
                remaining -= count;
                if (!remaining) return true;
            }
            return false;
        }

        Json submit(Json payload) {
            if (!payload.is_object() || !payload.contains("tool") || !payload["tool"].is_string()
                || !payload.contains("args") || !payload["args"].is_object())
                return error("Expected {tool,args}");
            auto job = std::make_shared<Request>();
            const auto timeout = std::clamp(payload.value("timeout_ms", 120000), 1, 600000);
            job->deadline = Clock::now() + std::chrono::milliseconds(timeout);
            job->payload = std::move(payload);
            job->payload["ticket"] = nextTicket++;
            {
                std::lock_guard lock(gate);
                queued = job;
            }
            while (!closing && connected(pipe.value) && Clock::now() < job->deadline) {
                {
                    std::lock_guard lock(gate);
                    if (job->result) return std::move(*job->result);
                }
                pause();
            }
            std::lock_guard lock(gate);
            if (queued == job) queued.reset();
            return error("Disconnected or deadline expired. Check state before retrying.");
        }

        void session() {
            DWORD length = 0;
            if (!transfer(reinterpret_cast<char*>(&length), sizeof(length), false)
                || length == 0 || length > maxBytes) return;
            std::string request(length, '\0');
            if (!transfer(request.data(), length, false)) return;
            auto reply = submit(Json::parse(request, nullptr, false)).dump(
                -1, ' ', false, Json::error_handler_t::replace);
            if (reply.size() > maxBytes) reply = error("Reply exceeds 1 MiB. Narrow the request.").dump();
            length = static_cast<DWORD>(reply.size());
            if (!transfer(reinterpret_cast<char*>(&length), sizeof(length), true)
                || !transfer(reply.data(), length, true)) return;

            // DisconnectNamedPipe discards unread bytes. Allow the peer to drain first.
            const auto deadline = Clock::now() + std::chrono::seconds(10);
            while (!closing && connected(pipe.value) && Clock::now() < deadline) pause();
        }

        void serve() {
            while (!closing) {
                if (ConnectNamedPipe(pipe.value, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) {
                    try {
                        session();
                    } catch (const std::exception&) {
                        // A malformed frame terminates this connection only.
                    }
                    DisconnectNamedPipe(pipe.value);
                } else {
                    if (GetLastError() == ERROR_NO_DATA) DisconnectNamedPipe(pipe.value);
                    pause();
                }
            }
        }
    };

    McpTransport::McpTransport() = default;
    McpTransport::~McpTransport() = default;

    void McpTransport::start(const std::string& instance) {
        listener.reset();
        if (!instance.empty()) listener = std::make_unique<Listener>(instance);
    }

    void McpTransport::pump(const std::function<Json(const Json&)>& dispatch) {
        if (!listener) return;
        std::shared_ptr<Listener::Request> job;
        {
            std::lock_guard lock(listener->gate);
            job = listener->queued;
            if (!job || Clock::now() >= job->deadline || !connected(listener->pipe.value)) return;
        }
        Json result;
        try {
            result = dispatch(job->payload);
            // Only a side-effect-free poll can elect to retry on the next frame.
            if (result.is_object() && result.size() == 1 && result.value("deferred", false)) return;
        } catch (const std::exception& ex) {
            result = error(ex.what());
        } catch (...) {
            result = error("Unknown editor command error");
        }
        std::lock_guard lock(listener->gate);
        if (job == listener->queued) {
            listener->queued.reset();
            job->result = std::move(result);
        }
    }
}
