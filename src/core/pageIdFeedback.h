#pragma once
/**
 * @file pageIdFeedback.h
 * @brief The wire format of the screen-space visibility feedback: a macro-chunk
 *        index and the cascade the frame wanted it at, in one uint.
 *
 * ══ WHY A CASCADE AND NOT JUST A CHUNK ═════════════════════════════════════
 *
 * The readback used to answer one question -- "which chunks put a pixel on
 * screen" -- and the arena used it as a heat source. That is enough to rank
 * eviction candidates and it is not enough for anything else, because the thing
 * every other consumer wants to know is at WHAT DETAIL the frame wanted a
 * chunk:
 *
 *   * the bake scheduler decides which cascade to drain next, and today it
 *     infers that from a distance band on the CPU;
 *   * the coarse page tables (the uniform 32^3 migration) are indexed by
 *     cascade, so "chunk 4,102 is visible" does not name a page;
 *   * and the honest diagnostic -- "how much of what is on screen is being
 *     drawn coarse" -- cannot be asked at all.
 *
 * The GPU already had the distance in a register. Sending it back costs four
 * bits of a value that had twelve spare.
 *
 * ══ THE LAYOUT ═════════════════════════════════════════════════════════════
 *
 *   bits 0..27   macro-chunk index. 268,435,455 chunks; the editor's world has
 *                327,680 and the page pool holds 32,768. Nothing is close, and
 *                a grid that outgrew this would have outgrown the page table's
 *                own uint32 entries first.
 *   bits 28..31  the cascade, 0..14. Fifteen is the invalid one; see below.
 *
 * ⚠️ THE FOUR CASCADE BITS WERE ALWAYS FOUR AND ONLY EVER CARRIED THREE VALUES.
 * The deep cascades (SVO_MAX_LODS = 11) spend eight more of them and change no
 * bit of this layout -- which is why extending the chain did not invalidate a
 * single reader. What DID have to change is `pageIdIsValid()`, which tested
 * `lod < 3` against a nibble that now legitimately carries up to 10.
 *
 * ⚠️ 0xF IS THE INVALID CASCADE, WHICH IS WHAT KEEPS THE OLD SENTINEL WORKING.
 * `kNoPage == 0xFFFFFFFF` was "this tile saw sky or geometry outside the grid"
 * before any of this existed, and under the packing above it decodes to the
 * invalid chunk at the invalid cascade -- so every existing test of it stays
 * correct and no reader has to learn a second sentinel.
 *
 * ⚠️ MIRRORED IN src/shaders/pageid_feedback.hlsl, which is the producer. The
 * two cannot share a header (HLSL and C++), which is the same situation
 * svo_page_state.cuh is in and is handled the same way: matching literals on
 * both sides, so a value can only change by two deliberate edits.
 */

#include <cstdint>

namespace core {

    /// Bits of a packed feedback value given to the macro-chunk index.
    inline constexpr uint32_t kPageIdChunkBits = 28u;
    inline constexpr uint32_t kPageIdChunkMask = (1u << kPageIdChunkBits) - 1u;

    /// Cascades this packing can name. Fifteen values, because 0xF is the
    /// invalid nibble that makes `kPageIdNone` decode as "no chunk at no
    /// cascade" -- see the header.
    ///
    /// ⚠️ THIS FILE IS engine_core AND MUST NOT INCLUDE SVO_MAX_LODS, so the
    /// two are pinned together by a static_assert in
    /// compute/svo/svoManager.h -- which includes this header for exactly that
    /// reason and nothing else. A cascade chain deeper than this would alias
    /// LOD15 onto the sentinel, i.e. the far field would report "sky".
    inline constexpr uint32_t kPageIdMaxCascades = 15u;

    /// The largest macro index the packing can carry. A grid past this would
    /// silently alias chunks onto one another, so callers that build a world
    /// check it rather than assume it.
    inline constexpr uint32_t kPageIdMaxChunks = kPageIdChunkMask;

    /// No chunk: sky, or geometry outside the voxel grid. Predates the packing
    /// and survives it unchanged -- see the header note.
    inline constexpr uint32_t kPageIdNone = 0xFFFFFFFFu;

    /// Slots in the GPU dedup pass's probe table, and entries in the compact
    /// list it produces. Mirrored in pageid_feedback.hlsl.
    inline constexpr uint32_t kPageIdHashSlots = 8192u;
    inline constexpr uint32_t kPageIdMaxUnique = 4096u;

    /// Uints the compact list occupies: the count, then the ids.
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

    /// True when @p packed names a real chunk. The one sanctioned test, for the
    /// same reason svoPageIsResident() is: spelling it as `!= kPageIdNone`
    /// happens to work today and stops working the moment a second sentinel
    /// exists.
    ///
    /// ⚠️ IT USED TO READ `< 3u`, WHICH WAS THE CASCADE COUNT WEARING A
    /// PACKING'S CLOTHES. With eleven cascades that test rejects every entry
    /// from LOD3 outward as a sentinel -- so the deep field would report itself
    /// as sky and never be paged. The bound is the PACKING's, and the packing's
    /// only invalid value is the nibble the sentinel occupies.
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

    // ==========================================================================
    // THE DEBUG PALETTE -- ONE COLOUR PER CASCADE
    // ==========================================================================
    //
    // The viewport's "Page LODs" mode paints each 8x8 feedback tile with the
    // colour of the cascade that tile asked for. That is the only DIRECT
    // evidence anywhere about what the paging feedback is requesting: every
    // other signal is a counter, and a counter cannot tell "the loop is asking
    // for the right cascades" apart from "the loop is asking for the wrong ones
    // consistently".
    //
    // ⚠️ IT LIVES HERE FOR THE SAME REASON THE PACKING DOES. Three separate
    // places paint or explain these colours -- the pixel shader, the viewport's
    // legend, and whatever reads a screenshot afterwards -- and HLSL cannot
    // include a C++ header. So this is the ONE definition on the C++ side, the
    // shader carries the matching literals, and PageIdVisualiserTest parses the
    // .hlsl and fails if the two ever drift. A legend that disagrees with the
    // picture is strictly worse than no legend: it lets somebody read "the far
    // field is at LOD4" off a band that is really LOD5, and be confident.
    //
    // ── HOW THE COLOURS WERE CHOSEN, WHICH IS NOT "THEY LOOK NICE" ──────────
    //
    // The first three are the primaries in cascade order, because the near field
    // spends its time in LOD0..2 and those three have to be unmistakable at a
    // glance and in a screenshot on someone else's monitor.
    //
    // Past that, each entry is placed to differ from its NEIGHBOURS on two axes
    // at once -- hue and lightness -- rather than on one. A smooth ramp would be
    // prettier and would put LOD7 and LOD8 adjacent in both, which is precisely
    // where a cascade boundary in the wrong place would hide.
    //
    // Nothing here approaches black, which is reserved: black means "no page" --
    // sky, or geometry outside the voxel grid -- and is the one reading that
    // must never be ambiguous.

    /// Cascades the palette names. Pinned to SVO_MAX_LODS by a static_assert in
    /// compute/svo/svoManager.h, which is where the two can see each other --
    /// this file is engine_core and must not reach into the SVO.
    inline constexpr uint32_t kPageIdPaletteCascades = 11u;

    /// RGB in [0,1]. Indexed by cascade; see above.
    inline constexpr float kPageIdCascadeColour[kPageIdPaletteCascades][3] = {
        { 1.00f, 0.10f, 0.10f },   // LOD0  red
        { 0.10f, 1.00f, 0.10f },   // LOD1  green
        { 0.20f, 0.35f, 1.00f },   // LOD2  blue
        { 1.00f, 1.00f, 0.10f },   // LOD3  yellow
        { 1.00f, 0.10f, 1.00f },   // LOD4  magenta
        { 0.10f, 1.00f, 1.00f },   // LOD5  cyan
        { 1.00f, 0.55f, 0.05f },   // LOD6  orange
        { 0.55f, 0.20f, 0.90f },   // LOD7  violet
        { 0.60f, 1.00f, 0.30f },   // LOD8  lime
        { 1.00f, 0.60f, 0.70f },   // LOD9  pink
        { 1.00f, 1.00f, 1.00f },   // LOD10 white
    };

    static_assert(kPageIdPaletteCascades < kPageIdMaxCascades,
                  "the palette must not name the nibble the no-page sentinel occupies");

} // namespace core
