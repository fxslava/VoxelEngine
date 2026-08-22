#pragma once
#include <cstdint>
#include <imgui.h>

/**
 * @file debugOverlays.h
 * @brief Diagnostic overlays drawn on top of the viewport image.
 *
 * Separate from ViewportPanel so the panel stays a host for the scene image and
 * its authoring controls: nothing here is part of the editing surface, and a
 * mode that is retired takes its overlay with it rather than leaving dead
 * branches in the panel.
 */
namespace editor::debug {

    /**
     * @brief The cascade thermogradient scale, for the Page LODs and Spike
     *        Holes views.
     *
     * A continuous hot-to-cold bar with a tick per cascade from LOD0 to
     * @p maxLod - 1. Colours come from core::kPageIdCascadeColour, which the
     * pixel shader carries matching literals for; PageIdVisualiserTest fails if
     * the two drift, because a key that disagrees with the picture is worse
     * than no key.
     *
     * @param maxLod cascades the live chain runs. The scale is drawn over
     *        exactly that many, so a build running fewer does not advertise
     *        cascades it will never paint.
     * @param caption one line under the bar naming what the colour encodes.
     *
     * Anchored to the bottom-left of the image rect: the frame-rate overlay owns
     * the top-left, and in these views the horizon -- where the coarsest
     * cascades and the interesting mistakes are -- is at the bottom.
     */
    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption);
}
