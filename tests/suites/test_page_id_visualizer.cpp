#include <gtest/gtest.h>

#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
    std::string readDebugViewShader() {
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

    std::vector<float> parseShaderPalette(const std::string& source, const char* name) {
        const size_t decl = source.find(std::string(name) + "[");
        if (decl == std::string::npos) return {};

        const size_t open = source.find('{', decl);
        if (open == std::string::npos) return {};

        const size_t close = source.find("};", open);
        if (close == std::string::npos) return {};

        const std::string body = source.substr(open + 1, close - open - 1);

        std::vector<float> values;
        for (size_t i = 0; i < body.size();) {
            const char c = body[i];
            const bool starts = std::isdigit(static_cast<unsigned char>(c))
                             || ((c == '-' || c == '.') && i + 1 < body.size()
                                 && std::isdigit(static_cast<unsigned char>(body[i + 1])));
            if (!starts) { ++i; continue; }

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

    long long parseShaderDefine(const std::string& source, const std::string& name) {
        const std::string needle = "#define " + name;
        const size_t at = source.find(needle);
        if (at == std::string::npos) return -1;

        size_t i = at + needle.size();
        while (i < source.size() && (source[i] == ' ' || source[i] == '\t')) ++i;
        if (i >= source.size() || !std::isdigit(static_cast<unsigned char>(source[i]))) return -1;

        return std::strtoll(source.c_str() + i, nullptr, 10);
    }

    bool readsAsNoPage(uint32_t packed, long long shaderBound) {
        return static_cast<long long>(core::pageIdLod(packed)) >= shaderBound;
    }

}

class PageIdVisualiserTest : public ::testing::Test {
protected:
    std::string shader;

    void SetUp() override {
        shader = readDebugViewShader();

        ASSERT_FALSE(shader.empty())
            << "shaders/debug_view.hlsl was not found next to the test binary. "
               "setup_runtime_environment() deploys it; if that changed, this test "
               "needs the new path rather than to be removed.";
    }
};

TEST_F(PageIdVisualiserTest, TheNoPageBoundIsThePackingsAndNotTheCascadeCounts) {
    EXPECT_EQ(parseShaderDefine(shader, "PAGEID_MAX_CASCADES"),
              static_cast<long long>(core::kPageIdMaxCascades))
        << "the shader's no-page bound has drifted from core::kPageIdMaxCascades. "
           "If it reads 3 again, it is counting cascades instead of naming the "
           "sentinel's nibble -- see pageIdFeedback.h.";

    EXPECT_EQ(parseShaderDefine(shader, "PAGEID_CHUNK_BITS"),
              static_cast<long long>(core::kPageIdChunkBits));
}

TEST_F(PageIdVisualiserTest, EveryCascadeTheChainCanNameReadsAsARequest) {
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

    EXPECT_TRUE(readsAsNoPage(core::packPageId(0u, core::kPageIdMaxCascades), bound));
    EXPECT_FALSE(readsAsNoPage(core::packPageId(core::kPageIdMaxChunks,
                                                core::kPageIdMaxCascades - 1u), bound));
}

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
    for (uint32_t a = 0; a < core::kPageIdPaletteCascades; ++a) {
        const float* ca = core::kPageIdCascadeColour[a];

        EXPECT_GT(ca[0] + ca[1] + ca[2], 0.5f)
            << "LOD" << a << " is dark enough to be confused with the no-page black";

        for (uint32_t b = a + 1; b < core::kPageIdPaletteCascades; ++b) {
            const float* cb = core::kPageIdCascadeColour[b];

            const float distance = std::abs(ca[0] - cb[0])
                                 + std::abs(ca[1] - cb[1])
                                 + std::abs(ca[2] - cb[2]);
            EXPECT_GT(distance, 0.4f) << "LOD" << a << " and LOD" << b << " look alike";
        }
    }
}

namespace {
    float rgbHue(const float* rgb) {
        const float r = rgb[0], g = rgb[1], b = rgb[2];
        const float hi = std::max({ r, g, b });
        const float lo = std::min({ r, g, b });
        const float d  = hi - lo;
        if (d <= 0.0f) return 0.0f;

        float h = 0.0f;
        if (hi == r)      h = 60.0f * std::fmod((g - b) / d, 6.0f);
        else if (hi == g) h = 60.0f * (((b - r) / d) + 2.0f);
        else              h = 60.0f * (((r - g) / d) + 4.0f);
        return h < 0.0f ? h + 360.0f : h;
    }

}

TEST_F(PageIdVisualiserTest, TheRampRunsHotToColdInCascadeOrder) {
    EXPECT_GT(core::kPageIdCascadeColour[0][0], 0.9f);
    EXPECT_LT(core::kPageIdCascadeColour[0][2], 0.1f);

    const uint32_t last = core::kPageIdPaletteCascades - 1u;
    EXPECT_GT(core::kPageIdCascadeColour[last][2], 0.9f);
    EXPECT_LT(core::kPageIdCascadeColour[last][0], 0.1f);

    for (uint32_t lod = 1; lod < core::kPageIdPaletteCascades; ++lod) {
        EXPECT_GT(rgbHue(core::kPageIdCascadeColour[lod]),
                  rgbHue(core::kPageIdCascadeColour[lod - 1]))
            << "LOD" << lod << " is not further along the ramp than LOD" << (lod - 1);
    }
}

TEST_F(PageIdVisualiserTest, TheRampStretchesOverTheLiveChain) {
    float hot[3] = {}, cold[3] = {};
    core::pageIdCascadeColour(0u, 4u, hot);
    core::pageIdCascadeColour(3u, 4u, cold);

    EXPECT_GT(hot[0],  0.9f);
    EXPECT_GT(cold[2], 0.9f);

    float past[3] = {};
    core::pageIdCascadeColour(9u, 4u, past);
    EXPECT_FLOAT_EQ(past[0], cold[0]);
    EXPECT_FLOAT_EQ(past[2], cold[2]);

    for (uint32_t lod = 0; lod < core::kPageIdPaletteCascades; ++lod) {
        float rgb[3] = {};
        core::pageIdCascadeColour(lod, core::kPageIdPaletteCascades, rgb);
        for (uint32_t c = 0; c < 3; ++c) {
            EXPECT_FLOAT_EQ(rgb[c], core::kPageIdCascadeColour[lod][c]) << "LOD" << lod;
        }
    }
}

TEST_F(PageIdVisualiserTest, TheShadersModeNumbersMatchTheEnum) {
    EXPECT_EQ(parseShaderDefine(shader, "MODE_PAGEID"),
              static_cast<long long>(renderer::ViewportRenderMode::PageId));
    EXPECT_EQ(parseShaderDefine(shader, "MODE_PAGELOD"),
              static_cast<long long>(renderer::ViewportRenderMode::PageLod));
    EXPECT_EQ(parseShaderDefine(shader, "MODE_DEPTH"),
              static_cast<long long>(renderer::ViewportRenderMode::Depth));
}

TEST_F(PageIdVisualiserTest, BothPageViewsAreServedByTheDebugPass) {
    EXPECT_TRUE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::PageId));
    EXPECT_TRUE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::PageLod));
    EXPECT_TRUE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::PageLod));

    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::Lit));
    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::Depth));

    EXPECT_FALSE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::Lit));
    EXPECT_FALSE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::Wireframe));
}

TEST_F(PageIdVisualiserTest, EveryModeHasALabelForTheSelector) {
    for (size_t i = 0; i < static_cast<size_t>(renderer::ViewportRenderMode::Count); ++i) {
        ASSERT_NE(renderer::kViewportRenderModeNames[i], nullptr) << "mode " << i;
        EXPECT_GT(std::string(renderer::kViewportRenderModeNames[i]).size(), 0u) << "mode " << i;
    }
}

namespace {
    uint32_t makeSpikeTile(uint32_t outcome, uint32_t holes, uint32_t lod) {
        return (outcome << 28) | ((holes & 0xFFFFFu) << 8) | (lod & 0xFFu);
    }

}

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

TEST_F(PageIdVisualiserTest, TheSpikeEncodingSurvivesTheShadersDecode) {
    for (uint32_t outcome = 0; outcome < renderer::kSpikeOutcomeCount; ++outcome) {
        const uint32_t packed = makeSpikeTile(outcome, 3u, 7u);

        EXPECT_EQ(packed >> 28, outcome)
            << "outcome " << outcome << " does not survive the shader's shift";
        EXPECT_EQ((packed >> 8) & 0xFFFFFu, 3u) << "the hole count moved";
        EXPECT_EQ(packed & 0xFFu, 7u) << "the cascade moved";
    }

    EXPECT_EQ(makeSpikeTile(0u, 0u, 0u), 0u)
        << "a zeroed tile no longer decodes as the first outcome, so an untouched buffer "
           "would paint as something that happened";
    EXPECT_STREQ(renderer::kSpikeOutcome[0].name, "Sky");
}

TEST_F(PageIdVisualiserTest, TheSpikeClampCoversEveryOutcome) {
    const std::string needle = "min(outcome, " + std::to_string(renderer::kSpikeOutcomeCount - 1)
                             + "u)";

    EXPECT_NE(shader.find(needle), std::string::npos)
        << "debug_view.hlsl does not clamp the spike outcome to "
        << (renderer::kSpikeOutcomeCount - 1)
        << ". An outcome past the clamp paints as the last one in the palette, which is a "
           "finding that reads as a different finding";
}

TEST_F(PageIdVisualiserTest, TheSpikeModeIsNamedAndReachable) {
    EXPECT_TRUE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::SpikeHoles));
    EXPECT_FALSE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::PageId));
    EXPECT_FALSE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::PageLod));

    EXPECT_TRUE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::SpikeHoles));

    EXPECT_FALSE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::SpikeHoles));

    const size_t index = static_cast<size_t>(renderer::ViewportRenderMode::SpikeHoles);
    EXPECT_STREQ(renderer::kViewportRenderModeNames[index], "Spike Holes");

    EXPECT_EQ(parseShaderDefine(shader, "MODE_SPIKE"), static_cast<long long>(index))
        << "MODE_SPIKE in debug_view.hlsl is not ViewportRenderMode::SpikeHoles, so the "
           "view either draws magenta or draws another mode's picture";
}

TEST_F(PageIdVisualiserTest, TheSilhouetteModeReadsBothBuffers) {
    EXPECT_TRUE(renderer::isPageFeedbackMode(renderer::ViewportRenderMode::Silhouette))
        << "without this DebugViewPass never declares the PageID buffer, and the "
           "shader's right-hand operand reads an unbound descriptor";
    EXPECT_TRUE(renderer::isScoutFeedbackMode(renderer::ViewportRenderMode::Silhouette))
        << "without this the scout's tile buffer is never imported, and the "
           "shader's left-hand operand reads an unbound descriptor";

    EXPECT_TRUE(renderer::isGBufferDebugMode(renderer::ViewportRenderMode::Silhouette));

    const size_t index = static_cast<size_t>(renderer::ViewportRenderMode::Silhouette);
    EXPECT_STREQ(renderer::kViewportRenderModeNames[index], "Silhouette");

    EXPECT_EQ(parseShaderDefine(shader, "MODE_SILHOUETTE"), static_cast<long long>(index))
        << "MODE_SILHOUETTE in debug_view.hlsl is not ViewportRenderMode::Silhouette, so "
           "the view either draws magenta or draws another mode's picture";
}

TEST_F(PageIdVisualiserTest, TheSkyOutcomeIsStrictBlack) {
    EXPECT_STREQ(renderer::kSpikeOutcome[0].name, "Sky");
    EXPECT_FLOAT_EQ(renderer::kSpikeOutcome[0].r, 0.0f);
    EXPECT_FLOAT_EQ(renderer::kSpikeOutcome[0].g, 0.0f);
    EXPECT_FLOAT_EQ(renderer::kSpikeOutcome[0].b, 0.0f);

    for (uint32_t i = 1; i < renderer::kSpikeOutcomeCount; ++i) {
        const renderer::SpikeOutcomeInfo& o = renderer::kSpikeOutcome[i];
        EXPECT_GT(o.r + o.g + o.b, 0.2f)
            << "outcome " << i << " (" << o.name << ") is dark enough to read as sky";
    }
}
