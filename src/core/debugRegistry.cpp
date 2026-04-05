#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "imgui.h"
#include <fstream>

#include <nlohmann/json.hpp> 

using json = nlohmann::json;

namespace core {

    void DebugRegistry::registerVar(DebugVariable* var) {
        m_variables[var->getName()] = var;
    }

    DebugVariable* DebugRegistry::find(const std::string& name) {
        auto it = m_variables.find(name);
        if (it != m_variables.end()) {
            return it->second;
        }
        return nullptr;
    }

    void DebugRegistry::renderImGui() {
        for (auto& [name, var] : m_variables) {
            std::visit([&](auto&& arg) {
                using T = std::decay_t<decltype(arg)>;
                
                if constexpr (std::is_same_v<T, bool>) {
                    bool val = arg;
                    if (ImGui::Checkbox(name.c_str(), &val)) {
                        var->set(val);
                    }
                } 
                else if constexpr (std::is_same_v<T, float>) {
                    float val = arg;
                    if (ImGui::DragFloat(name.c_str(), &val, 0.01f)) {
                        var->set(val);
                    }
                }
                else if constexpr (std::is_same_v<T, int>) {
                    int val = arg;
                    if (ImGui::InputInt(name.c_str(), &val)) {
                        var->set(val);
                    }
                }
                else if constexpr (std::is_same_v<T, std::string>) {
                    ImGui::Text("%s: %s", name.c_str(), arg.c_str());
                }
                else if constexpr (std::is_same_v<T, EnumData>) {
                    EnumData data = arg;
                    
                    if (data.value < 0 || data.value >= data.names.size()) data.value = 0;
                    
                    const char* previewValue = data.names.empty() ? "None" : data.names[data.value].c_str();

                    if (ImGui::BeginCombo(name.c_str(), previewValue)) {
                        for (int i = 0; i < data.names.size(); i++) {
                            bool is_selected = (data.value == i);
                            if (ImGui::Selectable(data.names[i].c_str(), is_selected)) {
                                data.value = i;
                                var->set(data);
                            }
                            if (is_selected) {
                                ImGui::SetItemDefaultFocus();
                            }
                        }
                        ImGui::EndCombo();
                    }
                }
            }, var->getValue());
        }
    }

    bool DebugRegistry::saveConfig(const std::string& filepath) {
        nlohmann::json j;

        for (const auto& [name, var] : m_variables) { //
            std::visit([&](auto&& arg) {
                using T = std::decay_t<decltype(arg)>;
                
                if constexpr (std::is_same_v<T, EnumData>) { //
                    j[name] = arg.value; 
                } else {
                    j[name] = arg; 
                }
            }, var->getValue());
        }

        std::ofstream file(filepath);
        if (!file.is_open()) return false;

        file << std::setw(4) << j << std::endl; 
        return true;
    }

    bool DebugRegistry::loadConfig(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) return false;

        json j;
        try {
            file >> j;
        } catch (const json::parse_error& e) {
            return false;
        }

        for (const auto& [key, value] : j.items()) {
            DebugVariable* var = find(key); //
            if (!var) continue;

            std::visit([&](auto&& arg) {
                using T = std::decay_t<decltype(arg)>;

                try {
                    if constexpr (std::is_same_v<T, bool>) {
                        if (value.is_boolean()) var->set(value.get<bool>());
                    } 
                    else if constexpr (std::is_same_v<T, float>) {
                        if (value.is_number()) var->set(value.get<float>());
                    }
                    else if constexpr (std::is_same_v<T, int>) {
                        if (value.is_number_integer()) var->set(value.get<int>());
                    }
                    else if constexpr (std::is_same_v<T, std::string>) {
                        if (value.is_string()) var->set(value.get<std::string>());
                    }
                    else if constexpr (std::is_same_v<T, EnumData>) { //
                        if (value.is_number_integer()) {
                            EnumData data = arg;
                            data.value = value.get<int>();
                            var->set(data);
                        }
                    }
                } catch (...) {
                }
            }, var->getValue());
        }

        return true;
    }
}