#pragma once

namespace renderer {
    // Linear color controls, evaluated at draw time so moving a slider never
    // invalidates resident terrain samples or the generated blade shape.
    struct GrassSettings {
        float terrainTint = 1.f;
        float tintExponent = 4.f;
        float grassColor[3] = { .0455f, .1425f, .0265f };
        float brightness = 1.f;
        float grassInfluence = .6f;
        float materialRefinement = .35f;
        float transmission = .38f;
        bool gatherProbes = true;
    };
}
