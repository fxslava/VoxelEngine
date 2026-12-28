#pragma once
#include "core/graphicsOptions.h"
#include <algorithm>

namespace dxcompute {
// Page counts govern staging and scratch, independently of dispatch shape.
// Keep at least one camera lane even while granting a full focus octet.
struct GeometryBudget {
    static constexpr unsigned Max = 64, Floor = 9;
    unsigned scratch = 32, frame = 32, camera = 24, refresh = 8, sculpt = 8;
    unsigned targetUs = 0, current = 32;

    static GeometryBudget options(unsigned admissions, unsigned updates) {
        GeometryBudget g;
        using core::graphicsOption;
        g.scratch = graphicsOption("ISOLITH_VG_SCRATCH", admissions + updates, Floor, Max);
        g.frame = graphicsOption("ISOLITH_VG_FRAME", g.scratch, Floor, g.scratch);
        g.camera = graphicsOption("ISOLITH_VG_CAMERA", admissions, 1, Max);
        g.refresh = graphicsOption("ISOLITH_VG_REFRESH", updates, 8, Max-1);
        g.sculpt = graphicsOption("ISOLITH_VG_SCULPT", g.refresh, 8, Max-1);
        g.targetUs = graphicsOption("ISOLITH_VG_TARGET_US", 0, 0, 500000);
        g.current = g.frame;
        return g;
    }

    // Slow additive recovery after a cut. Ignore idle ticks. Time includes
    // fixed costs (caps, survivor movement), so this is a soft target.
    void observe(double us, unsigned incoming, bool pressure) {
        if (!targetUs || !incoming) return;
        if (pressure || us > targetUs * 1.1)
            current = (std::max)(Floor, current - (std::max)(1u,current / 4));
        else if (us < targetUs * .85 && incoming >= current)
            current = (std::min)(frame,current+2);
    }
};
}
