#pragma once
#include <cstdint>
#include <imgui.h>

namespace editor::debug {
    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption);
}
