#pragma once
#include <string>
#include <unordered_map>
#include <variant>
#include <functional>
#include <nlohmann/json.hpp>

namespace core {

    struct EnumData {
        int value;
        std::vector<std::string> names;
    };

    using DebugValue = std::variant<bool, int, float, std::string, EnumData>;

    class DebugVariable;

    class DebugRegistry {
    public:
        static DebugRegistry& get() {
            static DebugRegistry instance;
            return instance;
        }

        void registerVar(DebugVariable* var);
        DebugVariable* find(const std::string& name);
        const std::unordered_map<std::string, DebugVariable*>& getAll() const { return m_variables; }
        void renderImGui();

        bool loadConfig(const std::string& filepath);
        bool saveConfig(const std::string& filepath);

    private:
        std::unordered_map<std::string, DebugVariable*> m_variables;
    };
}