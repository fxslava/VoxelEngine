#pragma once
#include <imgui.h>

/**
 * @file debugOverlays.h
 * @brief Diagnostic overlays drawn on top of the viewport image.
 *
 * Separate from ViewportPanel so the panel stays a host for the scene image and
 * its authoring controls: nothing here is part of the editing surface, every
 * entry is tied to one debug view mode, and a mode that is retired takes its
 * overlay with it rather than leaving dead branches in the panel.
 *
 * The matching GPU side is equally isolated -- renderer::DebugViewPass is only
 * added to the graph by HybridPipeline, so the shipping render path carries no
 * diagnostic work.
 */
namespace editor::debug {

    /// The key for renderer::ViewportRenderMode::PageLod, one swatch per cascade
    /// plus the "no page" sentinel. Anchored to the bottom-left of the image
    /// rect: the frame-rate overlay owns the top-left, and in this view the
    /// horizon is where the coarsest cascades -- and the interesting mistakes --
    /// are.
    ///
    /// Colours come from core::kPageIdCascadeColour, which the pixel shader
    /// carries matching literals for; PageIdVisualiserTest fails if the two
    /// drift, because a legend that disagrees with the picture is worse than no
    /// legend.
    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize);
}
