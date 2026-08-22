#pragma once
#include <cstdint>
#include <string>

namespace core {
    struct ShaderVariableInfo {
        std::string name;
        uint32_t nameHash;
        uint32_t offset;
        uint32_t size;
    };

}
