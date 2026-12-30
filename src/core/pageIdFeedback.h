#pragma once

#include <cstdint>

namespace core {
    // All screen-space feedback is addressed in *actual* render pixels.
    // The dispatch may cover an incomplete tile and an incomplete group.
    // Bound the products below by the maximum D3D12 texture edge.
    struct FeedbackGrid {
        uint32_t width, height, side;
        constexpr bool valid() const {
            return width && height && width <= 16384u && height <= 16384u &&
                side && side <= 8 && !(side & (side-1));
        }
        constexpr uint32_t columns() const { return (width+side-1)/side; }
        constexpr uint32_t rows() const { return (height+side-1)/side; }
        constexpr uint32_t area() const { return columns()*rows(); }
        constexpr uint32_t groupsX() const { return (columns()+7)/8; }
        constexpr uint32_t groupsY() const { return (rows()+7)/8; }
        constexpr uint32_t packedPixels() const { return width | (height<<16); }
        constexpr uint32_t pageWords(bool trace) const {
            return area() + (trace ? columns()*height+4u : 0u);
        }
    };

    inline constexpr uint32_t kPageIdChunkBits = 28u;
    inline constexpr uint32_t kPageIdChunkMask = (1u << kPageIdChunkBits) - 1u;

    inline constexpr uint32_t kPageIdMaxCascades = 15u;

    inline constexpr uint32_t kPageIdMaxChunks = kPageIdChunkMask;

    inline constexpr uint32_t kPageIdNone = 0xFFFFFFFFu;

    // The G-buffer WorldPos alpha is the only thing that tells the feedback pass a pixel
    // is geometry rather than sky. Terrain stamps 2+ and mesh assets stamp 1.
    // Diagnostic section caps (1.25) never own terrain PageIDs. The target
    // MUST clear to kWorldPosNoGeometry -- clearing
    // to 1.0 makes the sky indistinguishable from a surface at the world origin, which is
    // one packed page request per sky tile and a solid-colour background in the Page LODs
    // view. Mirrored by the `worldPos.w <= 0.0f` test in shaders/pageid_feedback.hlsl.
    inline constexpr float kWorldPosNoGeometry = 0.0f;
    inline constexpr float kWorldPosGeometry   = 1.0f;

    inline constexpr uint32_t kPageIdHashSlots = 8192u;
    inline constexpr uint32_t kPageIdMaxUnique = 4096u;

    inline constexpr uint32_t kPageIdUniqueBufferUints = kPageIdMaxUnique + 1u;

    inline constexpr uint32_t packPageId(uint32_t macroIdx, uint32_t lod) {
        return (lod << kPageIdChunkBits) | (macroIdx & kPageIdChunkMask);
    }

    inline constexpr uint32_t pageIdChunk(uint32_t packed) {
        return packed & kPageIdChunkMask;
    }

    inline constexpr uint32_t pageIdLod(uint32_t packed) {
        return packed >> kPageIdChunkBits;
    }

    inline constexpr bool pageIdIsValid(uint32_t packed) {
        return pageIdLod(packed) < kPageIdMaxCascades;
    }

    static_assert(pageIdChunk(kPageIdNone) == kPageIdChunkMask,
                  "the no-page sentinel must decode to the invalid chunk");
    static_assert(!pageIdIsValid(kPageIdNone),
                  "the no-page sentinel must not read as a real request");
    static_assert(pageIdChunk(packPageId(327679u, 2u)) == 327679u
                  && pageIdLod(packPageId(327679u, 2u)) == 2u,
                  "the editor world's largest macro index must survive a round trip");
    static_assert(pageIdIsValid(packPageId(0u, kPageIdMaxCascades - 1u)),
                  "the deepest nameable cascade must not read as the sentinel");
    static_assert(pageIdLod(kPageIdNone) == kPageIdMaxCascades,
                  "the sentinel occupies the nibble immediately past the last real cascade");

    inline constexpr uint32_t kPageIdPaletteCascades = 11u;

    inline constexpr float kPageIdCascadeColour[kPageIdPaletteCascades][3] = {
        { 1.00f, 0.00f, 0.00f },
        { 0.68f, 0.27f, 0.00f },
        { 1.00f, 0.80f, 0.00f },
        { 0.54f, 0.68f, 0.00f },
        { 0.40f, 1.00f, 0.00f },
        { 0.00f, 0.68f, 0.00f },
        { 0.00f, 1.00f, 0.40f },
        { 0.00f, 0.68f, 0.54f },
        { 0.00f, 0.80f, 1.00f },
        { 0.00f, 0.27f, 0.68f },
        { 0.00f, 0.00f, 1.00f },
    };

    inline constexpr void pageIdCascadeColour(uint32_t lod, uint32_t maxLod, float outRgb[3]) {
        const uint32_t live = (maxLod < 2u) ? kPageIdPaletteCascades
                                            : (maxLod < kPageIdPaletteCascades ? maxLod
                                                                               : kPageIdPaletteCascades);
        const uint32_t span = live - 1u;
        const uint32_t last = kPageIdPaletteCascades - 1u;
        uint32_t index = (lod >= span) ? last : (lod * last) / span;
        if (index > last) index = last;

        outRgb[0] = kPageIdCascadeColour[index][0];
        outRgb[1] = kPageIdCascadeColour[index][1];
        outRgb[2] = kPageIdCascadeColour[index][2];
    }

    static_assert(kPageIdPaletteCascades < kPageIdMaxCascades,
                  "the palette must not name the nibble the no-page sentinel occupies");

}
