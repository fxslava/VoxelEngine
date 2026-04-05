#pragma once

namespace scene {

    // Вешается на Entity. Владеет DX12 памятью и её проекцией в CUDA.
    struct LagrangianSimulationComponent {
        uint32_t graphId = 0xFFFFFFFF; // 0xFFFFFFFF означает "не инициализировано"
        bool isGraphBaked = false;
    };

}