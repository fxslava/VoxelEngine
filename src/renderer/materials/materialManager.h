#pragma once
#include "scene/components.h"
#include <string>
#include <unordered_map>
#include <iostream>

namespace core {

    struct MaterialTemplate {
        uint32_t bufferSize = 0;
        std::unordered_map<uint32_t, ShaderVariableInfo> properties;
    };

    class MaterialManager {
    private:
        std::unordered_map<std::string, MaterialTemplate> templates;

    public:
        void registerTemplate(const std::string& name, const std::unordered_map<uint32_t, ShaderVariableInfo>& props, uint32_t size) {
            templates[name] = { size, props };
            std::cout << "[MaterialManager] Registered template: " << name << " (" << size << " bytes)\n";
        }

        MaterialComponent createMaterial(const std::string& templateName) {
            MaterialComponent mat;
            auto it = templates.find(templateName);
            if (it != templates.end()) {
                mat.initialize(&it->second.properties, it->second.bufferSize);
            } else {
                std::cerr << "[MaterialManager] Warning: Template not found: " << templateName << "\n";
            }
            return mat;
        }
    };
}