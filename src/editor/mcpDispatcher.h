#pragma once
#include <nlohmann/json.hpp>
#include <map>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace editor {
    class EditorApp;
    struct McpSpatialState;

    // Editor-thread boundary shared by pipe, scripts and in-process callers.
    class McpDispatcher {
        using Json = nlohmann::json;
    public:
        explicit McpDispatcher(EditorApp& owner) : app(owner) {}
        Json dispatch(const Json& request);
        void tick();

    private:
        Json author(const std::string& tool, const Json& args);
        Json spatial(const std::string& tool, const Json& args, uint64_t ticket);
        Json history(const Json& args);
        Json document(const Json& args);
        EditorApp& app;
        std::shared_ptr<McpSpatialState> spatialState;
        std::map<std::string,std::vector<uint64_t>> namedSelections;
        Json staged;
        uint64_t baseRevision = 0;
        std::string groupName, owner;
        std::chrono::steady_clock::time_point expires;
        uint64_t operation = 0;
        std::string pendingPath, fileError;
        bool replacing = false;
    };
}
