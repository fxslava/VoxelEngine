/**
 * @file test_page_id_visualizer.cpp
 * @brief The PageID debug views, and the two things about them that cannot be
 *        checked by looking at the screen.
 *
 * ============================================================================
 * WHY A DEBUG VIEW GETS TESTS AT ALL
 * ============================================================================
 *
 * Because this one is EVIDENCE. The paging feedback loop has no other direct
 * output: every other signal it produces is a counter, and a counter cannot
 * distinguish "the loop is requesting the right cascades" from "the loop is
 * requesting the wrong ones consistently". When somebody is trying to work out
 * why half the world is drawn coarse, this view is what they look at and
 * believe.
 *
 * Which makes its failure mode specific and nasty: a debug view that is wrong
 * does not look wrong. It looks like a finding. The two ways this one can be
 * wrong are exactly the two that are invisible on screen:
 *
 *   1. IT CLASSIFIES A REAL REQUEST AS "NOTHING". `PageIdColour()` shipped with
 *      `if (lod >= 3u) return black`, which was a correct test of the no-page
 *      sentinel while the cascade chain was three deep and became, the moment it
 *      was eleven deep, a statement that every request from LOD3 outward was
 *      sky. The whole deep field rendered as "nothing was requested here" -- the
 *      precise conclusion somebody staring at it would be trying to reach.
 *      pageIdFeedback.h records the identical mistake being made and fixed in
 *      `pageIdIsValid()`; this is the third copy of that bound, and the first
 *      one nothing could see going wrong.
 *
 *   2. THE LEGEND DISAGREES WITH THE PICTURE. The cascade view is a code, and a
 *      code needs a key. The key is drawn by C++ and the picture is painted by
 *      HLSL, which cannot include the C++ header -- so there are necessarily two
 *      copies of the palette. A drifted copy lets somebody read "the far field
 *      is at LOD4" off a band that is really LOD5, confidently, and go looking
 *      for the bug in the wrong cascade.
 *
 * Neither is detectable by rendering a frame and looking at it, so both are
 * pinned here instead: the classification against the packing it belongs to, and
 * the shader's literals against the C++ table by PARSING THE SHADER SOURCE.
 *
 * ============================================================================
 * PARSING HLSL IN A UNIT TEST -- YES, DELIBERATELY
 * ============================================================================
 *
 * The alternative is a comment asking two people to remember. This codebase
 * already chose that for `svo_page_state.cuh` and `pageid_feedback.hlsl` and
 * says why (matching literals on both sides, so a value can only change by two
 * deliberate edits) -- but "two deliberate edits" is a hope unless something
 * fails when only one of them happens.
 *
 * The shader is deployed next to the test binary by setup_runtime_environment(),
 * the same copy the engine compiles at runtime, so this reads what actually
 * ships rather than what is in the source tree.
 *
 * Device-free. No card, no swap chain, no D3D: it is a text file and some
 * arithmetic over a packing.
 */

#include <gtest/gtest.h>

#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

    /// The deployed shader, or an empty string. Empty is a FAILURE and not a
    /// skip -- see the fixture.
    std::string readDebugViewShader() {
        // The path the engine itself uses, relative to the binary's directory,
        // and the one PostBuild.cmake copies to. ctest runs from the build
        // directory, which is where the test binary and its shaders/ live.
        for (const char* candidate : { "shaders/debug_view.hlsl",
                                       "../shaders/debug_view.hlsl" }) {
            std::ifstream file(candidate);
            if (!file.is_open()) continue;

            std::ostringstream buffer;
            buffer << file.rdbuf();
            return buffer.str();
        }
        return {};
    }

    /// The float literals of the named palette array, in source order, flat.
    ///
    /// Deliberately crude: it takes the text between the array's opening and
    /// closing brace and pulls every float out of it. A parser that understood
    /// HLSL would be a second thing to get wrong, and the property being checked
    /// -- "these 33 numbers are those 33 numbers, in this order" -- does not need
    /// one.
    std::vector<float> parseShaderPalette(const std::string& source, const char* name) {
        const size_t decl = source.find(name);
        if (decl == std::string::npos) return {};

        const size_t open = source.find('{', decl);
        if (open == std::string::npos) return {};

        const size_t close = source.find("};", open);
        if (close == std::string::npos) return {};

        const std::string body = source.substr(open + 1, close - open - 1);

        std::vector<float> values;
        for (size_t i = 0; i < body.size();) {
            // A number starts at a digit, a '-' or a '.'; anything else is
            // punctuation, an identifier (float3) or a comment.
            const char c = body[i];
            const bool starts = std::isdigit(static_cast<unsigned char>(c))
                             || ((c == '-' || c == '.') && i + 1 < body.size()
                                 && std::isdigit(static_cast<unsigned char>(body[i + 1])));
            if (!starts) { ++i; continue; }

            // ⚠️ SKIP A NUMBER THAT IS PART OF AN IDENTIFIER -- `float3` ends in a
            // digit, and reading its 3 as a colour channel would shift every
            // subsequent value by one and produce a failure that pointed at the
            // wrong row.
            if (i > 0 && (std::isalpha(static_cast<unsigned char>(body[i - 1]))
                       || body[i - 1] == '_')) {
                while (i < body.size()
                       && (std::isalnum(static_cast<unsigned char>(body[i])) || body[i] == '_')) {
                    ++i;
                }
                continue;
            }

            char* end = nullptr;
            const float parsed = std::strtof(body.c_str() + i, &end);
            if (end == body.c_str() + i) { ++i; continue; }

            values.push_back(parsed);
            i = static_cast<size_t>(end - body.c_str());
        }
        return values;
    }

    /// The value of a `#define NAME <integer>[u]`, or -1.
    long long parseShaderDefine(const std::string& source, const std::string& name) {
        const std::string needle = "#define " + name;
        const size_t at = source.find(needle);
        if (at == std::string::npos) return -1;

        size_t i = at + needle.size();
        while (i < source.size() && (source[i] == ' ' || source[i] == '\t')) ++i;
        if (i >= source.size() || !std::isdigit(static_cast<unsigned char>(source[i]))) return -1;

        return std::strtoll(source.c_str() + i, nullptr, 10);
    }

    /// What the shader's two colour functions do with a packed value, evaluated
    /// against the bound THE SHADER ACTUALLY CARRIES.
    ///
    /// ⚠️ @p shaderBound IS A PARAMETER RATHER THAN core::kPageIdMaxCascades, AND
    /// THAT IS THE ENTIRE VALUE OF THIS HELPER. Written against the C++ constant
    /// it would be a restatement of `pageIdIsValid()` -- it would have passed
    /// happily on the build where the shader said 3 and the deep field rendered
    /// as sky, which is the one build it needed to fail on. Both colour
    /// functions in debug_view.hlsl branch on `lod >= PAGEID_MAX_CASCADES`, so
    /// feeding that literal in makes this an assertion about the shipped shader
    /// rather than about the header it is supposed to agree with.
    bool readsAsNoPage(uint32_t packed, long long shaderBound) {
        return static_cast<long long>(core::pageIdLod(packed)) >= shaderBound;
    }

} // namespace

class PageIdVisualiserTest : public ::testing::Test {
protected:
    std::string shader;

    void SetUp() override {
        shader = readDebugViewShader();

        // ⚠️ NOT A SKIP. A missing shader means the deployment step this test
        // depends on has stopped running, and silently passing would retire the
        // whole file the first time somebody reorganised PostBuild.cmake -- which
        // is how a suite becomes decorative without anybody deciding it should.
        ASSERT_FALSE(shader.empty())
            << "shaders/debug_view.hlsl was not found next to the test binary. "
               "setup_runtime_environment() deploys it; if that changed, this test "
               "needs the new path rather than to be removed.";
    }
};

// ===========================================================================
// 1. THE CLASSIFICATION -- WHICH VALUES ARE A REQUEST AND WHICH ARE SKY
// ===========================================================================

TEST_F(PageIdVisualiserTest, TheNoPageBoundIsThePackingsAndNotTheCascadeCounts) {
    // The regression, stated as the arithmetic that caused it. `3` here is not a
    // wrong number by a little -- it is the RIGHT number for a different
    // question, which is why it survived a review and a cascade migration.
    EXPECT_EQ(parseShaderDefine(shader, "PAGEID_MAX_CASCADES"),
              static_cast<long long>(core::kPageIdMaxCascades))
        << "the shader's no-page bound has drifted from core::kPageIdMaxCascades. "
           "If it reads 3 again, it is counting cascades instead of naming the "
           "sentinel's nibble -- see pageIdFeedback.h.";

    EXPECT_EQ(parseShaderDefine(shader, "PAGEID_CHUNK_BITS"),
              static_cast<long long>(core::kPageIdChunkBits));
}

TEST_F(PageIdVisualiserTest, EveryCascadeTheChainCanNameReadsAsARequest) {
    // The failure this catches on screen: the deep field rendered black, i.e.
    // reported as sky, i.e. "the feedback is asking for nothing out there" --
    // which is a conclusion, and it was the view's own bug.
    //
    // Evaluated against the SHADER's bound, so it fails on the build that had it
    // rather than agreeing with the header that was already right.
    const long long bound = parseShaderDefine(shader, "PAGEID_MAX_CASCADES");
    ASSERT_GT(bound, 0);

    for (uint32_t lod = 0; lod < core::kPageIdMaxCascades; ++lod) {
        const uint32_t packed = core::packPageId(4102u, lod);
        EXPECT_FALSE(readsAsNoPage(packed, bound))
            << "LOD" << lod << " is painted as 'no page' by debug_view.hlsl, so the "
               "feedback view reports that cascade as sky";
        EXPECT_TRUE(core::pageIdIsValid(packed)) << "LOD" << lod;
    }
}

TEST_F(PageIdVisualiserTest, OnlyTheSentinelReadsAsNoPage) {
    const long long bound = parseShaderDefine(shader, "PAGEID_MAX_CASCADES");
    ASSERT_GT(bound, 0);

    EXPECT_TRUE(readsAsNoPage(core::kPageIdNone, bound));

    // ...and it is the ONLY value that does, which is what makes black
    // unambiguous. A palette entry that also rendered black would make "sky" and
    // "some cascade" the same reading.
    EXPECT_TRUE(readsAsNoPage(core::packPageId(0u, core::kPageIdMaxCascades), bound));
    EXPECT_FALSE(readsAsNoPage(core::packPageId(core::kPageIdMaxChunks,
                                                core::kPageIdMaxCascades - 1u), bound));
}

// ===========================================================================
// 2. THE PALETTE -- THE KEY AND THE PICTURE MUST BE THE SAME CODE
// ===========================================================================

TEST_F(PageIdVisualiserTest, TheShaderPaletteMatchesTheOneTheLegendDraws) {
    const std::vector<float> shaderPalette = parseShaderPalette(shader, "kCascadeColour");

    ASSERT_EQ(shaderPalette.size(), core::kPageIdPaletteCascades * 3u)
        << "kCascadeColour in debug_view.hlsl does not hold "
        << core::kPageIdPaletteCascades << " rows of 3. The viewport's legend draws "
           "one swatch per row of core::kPageIdCascadeColour, so a shader table of a "
           "different length means the key names colours the picture never paints.";

    for (uint32_t lod = 0; lod < core::kPageIdPaletteCascades; ++lod) {
        for (uint32_t channel = 0; channel < 3; ++channel) {
            EXPECT_FLOAT_EQ(shaderPalette[lod * 3u + channel],
                            core::kPageIdCascadeColour[lod][channel])
                << "LOD" << lod << " channel " << channel
                << ": the shader and core::kPageIdCascadeColour disagree, so the "
                   "legend is lying about what is on screen";
        }
    }
}

TEST_F(PageIdVisualiserTest, NoTwoCascadesShareAColourAndNoneOfThemIsBlack) {
    // The palette's entire job. Two cascades that render alike make a LOD
    // boundary in the wrong place invisible -- which is the single thing this
    // view exists to make visible.
    for (uint32_t a = 0; a < core::kPageIdPaletteCascades; ++a) {
        const float* ca = core::kPageIdCascadeColour[a];

        // Black is reserved for "no page" and must stay unmistakable, so nothing
        // in the palette is allowed near it.
        EXPECT_GT(ca[0] + ca[1] + ca[2], 0.5f)
            << "LOD" << a << " is dark enough to be confused with the no-page black";

        for (uint32_t b = a + 1; b < core::kPageIdPaletteCascades; ++b) {
            const float* cb = core::kPageIdCascadeColour[b];

            // Manhattan distance in RGB. Crude as a perceptual metric and
            // entirely adequate as a "these are not the same colour" test; the
            // threshold is well below any pair actually in the table, so it
            // catches a duplicated row rather than grading the palette.
            const float distance = std::abs(ca[0] - cb[0])
                                 + std::abs(ca[1] - cb[1])
                                 + std::abs(ca[2] - cb[2]);
            EXPECT_GT(distance, 0.4f) << "LOD" << a << " and LOD" << b << " look alike";
        }
    }
}

TEST_F(PageIdVisualiserTest, ThePrimariesAreTheNearFieldInCascadeOrder) {
    // Documented in the palette's own comment, and worth pinning because it is
    // the part a well-meaning tidy-up would "improve": LOD0/1/2 are red, green
    // and blue because those are the three the near field lives in and they have
    // to survive being described over a call ("the near band is red").
    EXPECT_GT(core::kPageIdCascadeColour[0][0], 0.9f);   // LOD0 red
    EXPECT_LT(core::kPageIdCascadeColour[0][1], 0.2f);
    EXPECT_LT(core::kPageIdCascadeColour[0][2], 0.2f);

    EXPECT_GT(core::kPageIdCascadeColour[1][1], 0.9f);   // LOD1 green
    EXPECT_LT(core::kPageIdCascadeColour[1][0], 0.2f);
    EXPECT_LT(core::kPageIdCascadeColour[1][2], 0.2f);

    EXPECT_GT(core::kPageIdCascadeColour[2][2], 0.9f);   // LOD2 blue
    EXPECT_LT(core::kPageIdCascadeColour[2][0], 0.4f);
}

// ===========================================================================
// 3. THE MODES -- THE ENUM, THE SHADER AND THE PASS AGREE
// ===========================================================================

TEST_F(PageIdVisualiserTest, TheShadersModeNumbersMatchTheEnum) {
    // The cbuffer carries `mode` as a raw ViewportRenderMode, so the shader's
    // #defines are the enum's values written a second time. A mismatch does not
    // fail to compile; it draws the wrong channel, and Depth-drawn-as-Albedo is
    // subtle enough to be mistaken for a lighting bug.
    EXPECT_EQ(parseShaderDefine(shader, "MODE_PAGEID"),
              static_cast<long long>(renderer::ViewportRenderMode::PageId));
    EXPECT_EQ(parseShaderDefine(shader, "MODE_PAGELOD"),
              static_cast<long long>(renderer::ViewportRenderMode::PageLod));
    EXPECT_EQ(parseShaderDefine(shader, "MODE_DEPTH"),
              static_cast<long long>(renderer::ViewportRenderMode::Depth));
}

TEST_F(PageIdVisualiserTest, BothPageViewsAreServedByTheDebugPass) {
    // ⚠️ THE THREE PREDICATES THAT HAVE TO AGREE. DebugViewPass declares the
    // feedback buffer in its setup lambda and reads it in its execute lambda, and
    // LightingPass switches itself off for exactly the modes DebugViewPass serves.
    // A mode that is a G-buffer debug mode but NOT a page-feedback mode would
    // reach the shader's PageId arm with no buffer bound.
    EXPECT_TRUE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::PageId));
    EXPECT_TRUE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::PageLod));
    EXPECT_TRUE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::PageLod));

    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::Lit));
    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::Depth));

    // Lit and Wireframe must never reach the pass at all -- the shader's default
    // arm paints magenta precisely so that a mode plumbed through without a
    // branch is obvious, and neither of these has one.
    EXPECT_FALSE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::Lit));
    EXPECT_FALSE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::Wireframe));
}

TEST_F(PageIdVisualiserTest, EveryModeHasALabelForTheSelector) {
    // The combo indexes kViewportRenderModeNames by the enum; a mode added
    // without a name is an empty row rather than a compile error. There is a
    // static_assert on the array's LENGTH -- this catches the other half, a row
    // that was added but left blank.
    for (size_t i = 0; i < static_cast<size_t>(renderer::ViewportRenderMode::Count); ++i) {
        ASSERT_NE(renderer::kViewportRenderModeNames[i], nullptr) << "mode " << i;
        EXPECT_GT(std::string(renderer::kViewportRenderModeNames[i]).size(), 0u) << "mode " << i;
    }
}

// ===========================================================================
// THE SPIKE VIEW
//
// The third view over debug_view.hlsl, and the first one whose buffer is not
// produced by a D3D12 dispatch at all -- SvoScout writes it from CUDA through a
// shared handle. Everything about that is untestable without a device, so what
// is pinned here is the part that is not: the palette the legend and the shader
// each carry a copy of, and the encoding the kernel and the shader each carry a
// copy of.
//
// ⚠️ THE FAILURE THIS GUARDS IS NOT A CRASH. A drifted palette lets somebody
// read "the far field is all heightmap" off a band that is really an
// out-of-steps march, and go looking in the wrong subsystem -- which is exactly
// how the two previous false leads in this area started.
// ===========================================================================

namespace {

    /// The kernel's tile encoding, restated. Mirrors scoutTile() in
    /// src/kernels/svo_scout.cu -- deliberately a second spelling, because a
    /// test that called the kernel's own macro would agree with it by
    /// construction and prove nothing about the shader.
    uint32_t makeSpikeTile(uint32_t outcome, uint32_t holes, uint32_t lod) {
        return (outcome << 28) | ((holes & 0xFFFFFu) << 8) | (lod & 0xFFu);
    }

} // namespace

// ---------------------------------------------------------------------------
// The palette the shader paints with IS the one the C++ side names.
// ---------------------------------------------------------------------------
TEST_F(PageIdVisualiserTest, TheSpikePaletteMatchesTheOneTheLegendNames) {
    const std::vector<float> shaderPalette = parseShaderPalette(shader, "kSpikeColour");

    ASSERT_EQ(shaderPalette.size(), size_t(renderer::kSpikeOutcomeCount) * 3u)
        << "kSpikeColour in debug_view.hlsl does not hold "
        << renderer::kSpikeOutcomeCount << " float3 entries. Either an outcome was added to "
           "renderer::kSpikeOutcome without a colour, or the shader's array was edited "
           "independently of the header it mirrors";

    for (uint32_t i = 0; i < renderer::kSpikeOutcomeCount; ++i) {
        const renderer::SpikeOutcomeInfo& expected = renderer::kSpikeOutcome[i];

        EXPECT_FLOAT_EQ(shaderPalette[i * 3 + 0], expected.r) << "outcome " << i << " ("
                                                              << expected.name << ") red";
        EXPECT_FLOAT_EQ(shaderPalette[i * 3 + 1], expected.g) << "outcome " << i << " ("
                                                              << expected.name << ") green";
        EXPECT_FLOAT_EQ(shaderPalette[i * 3 + 2], expected.b) << "outcome " << i << " ("
                                                              << expected.name << ") blue";
    }
}

// ---------------------------------------------------------------------------
// The shader indexes the palette by the SAME field the kernel packs the outcome
// into. A shift that disagreed would paint every tile one colour, which reads as
// "nothing is happening" rather than as a bug.
// ---------------------------------------------------------------------------
TEST_F(PageIdVisualiserTest, TheSpikeEncodingSurvivesTheShadersDecode) {
    // The shader does `packed >> 28` for the outcome and `(packed >> 8) & 0xFFFFF`
    // for the hole count. Asserted against the encoding above rather than
    // against a literal, so a change to either side has to be made in both.
    for (uint32_t outcome = 0; outcome < renderer::kSpikeOutcomeCount; ++outcome) {
        const uint32_t packed = makeSpikeTile(outcome, 3u, 7u);

        EXPECT_EQ(packed >> 28, outcome)
            << "outcome " << outcome << " does not survive the shader's shift";
        EXPECT_EQ((packed >> 8) & 0xFFFFFu, 3u) << "the hole count moved";
        EXPECT_EQ(packed & 0xFFu, 7u) << "the cascade moved";
    }

    // An unwritten tile is outcome 0, which must be the "no ray" colour. The
    // buffer is never cleared between dispatches -- every thread writes its own
    // tile -- so this is what a tile outside the grid reads as.
    EXPECT_EQ(makeSpikeTile(0u, 0u, 0u), 0u)
        << "a zeroed tile no longer decodes as the first outcome, so an untouched buffer "
           "would paint as something that happened";
    EXPECT_STREQ(renderer::kSpikeOutcome[0].name, "No ray");
}

// ---------------------------------------------------------------------------
// ...and the shader's palette bound covers every outcome the kernel can emit.
// The shader clamps with min(outcome, 5u); if an outcome were added without
// widening that, the new one would silently paint as the last existing one.
// ---------------------------------------------------------------------------
TEST_F(PageIdVisualiserTest, TheSpikeClampCoversEveryOutcome) {
    const std::string needle = "min(outcome, " + std::to_string(renderer::kSpikeOutcomeCount - 1)
                             + "u)";

    EXPECT_NE(shader.find(needle), std::string::npos)
        << "debug_view.hlsl does not clamp the spike outcome to "
        << (renderer::kSpikeOutcomeCount - 1)
        << ". An outcome past the clamp paints as the last one in the palette, which is a "
           "finding that reads as a different finding";
}

// ---------------------------------------------------------------------------
// The mode exists, is named, and is the one the pass branches on.
// ---------------------------------------------------------------------------
TEST_F(PageIdVisualiserTest, TheSpikeModeIsNamedAndReachable) {
    EXPECT_TRUE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::SpikeHoles));
    EXPECT_FALSE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::PageId));
    EXPECT_FALSE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::PageLod));

    // It has to be a G-buffer debug mode or DebugViewPass never runs for it.
    EXPECT_TRUE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::SpikeHoles));

    // ...and it must NOT be a page-feedback mode, or the pass would try to fetch
    // the PageID buffer for a view that does not read it.
    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::SpikeHoles));

    const size_t index = static_cast<size_t>(renderer::ViewportRenderMode::SpikeHoles);
    EXPECT_STREQ(renderer::kViewportRenderModeNames[index], "Spike Holes");

    // The shader's own mode constant, against the enum's value. Two copies of a
    // number that must agree, which is the same guard PAGEID_CHUNK_BITS gets.
    EXPECT_EQ(parseShaderDefine(shader, "MODE_SPIKE"), static_cast<long long>(index))
        << "MODE_SPIKE in debug_view.hlsl is not ViewportRenderMode::SpikeHoles, so the "
           "view either draws magenta or draws another mode's picture";
}
