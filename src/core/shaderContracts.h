#pragma once
#include <cstdint>
#include <string>

namespace core {

    // Layout of one scalar/vector member inside a material constant buffer, as
    // recovered by shader reflection.
    //
    // Lives in engine_core because it sits on the seam between two layers:
    // engine_rhi produces it (shaderReflector) and engine_renderer consumes it
    // (materialManager, MaterialComponent). It used to be declared in
    // scene/components.h, which forced engine_rhi to include a gameplay header.
    struct ShaderVariableInfo {
        std::string name;
        uint32_t nameHash;
        uint32_t offset;
        uint32_t size;
    };

} // namespace core
