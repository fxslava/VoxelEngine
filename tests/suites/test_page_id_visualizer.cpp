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
    std::string readShaderBeside(const char* relative, const char* fallback) {
        for (const char* candidate : { relative, fallback }) {
            std::ifstream file(candidate);
            if (!file.is_open()) continue;

            std::ostringstream buffer;
            buffer << file.rdbuf();
            return buffer.str();
        }
        return {};
    }

    std::string readDebugViewShader() {
        return readShaderBeside("shaders/debug_view.hlsl", "../shaders/debug_view.hlsl");
    }

    std::string readShellShader() {
        return readShaderBeside("shaders/voxel_shell.hlsl", "../shaders/voxel_shell.hlsl");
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

// The voxel surface's own copy of the ramp. It is a THIRD transcription of the same eleven
// colours -- header, debug_view.hlsl, voxel_shell.hlsl -- because HLSL cannot include the
// header and the two shaders do not include each other. Until this was pinned, the
// viewport's cascade tint ran its own gradient, so the same LOD was one colour in the
// picture and a different one in the legend beside it.
TEST(VoxelShellCascadeRamp, TheSurfaceTintIsTheSameRampAsTheLegend) {
    const std::string shell = readShellShader();

    ASSERT_FALSE(shell.empty())
        << "shaders/voxel_shell.hlsl was not found next to the test binary. "
           "setup_runtime_environment() deploys it; if that changed, this test needs the "
           "new path rather than to be removed.";

    const std::vector<float> palette = parseShaderPalette(shell, "kShellCascadeColour");

    ASSERT_EQ(palette.size(), core::kPageIdPaletteCascades * 3u)
        << "kShellCascadeColour in voxel_shell.hlsl does not hold "
        << core::kPageIdPaletteCascades << " rows of 3. Watch for a digit in a trailing "
           "comment on one of the rows -- the parser pulls every float out of the array "
           "body and cannot tell one from a colour.";

    for (uint32_t lod = 0; lod < core::kPageIdPaletteCascades; ++lod) {
        for (uint32_t channel = 0; channel < 3; ++channel) {
            EXPECT_FLOAT_EQ(palette[lod * 3u + channel],
                            core::kPageIdCascadeColour[lod][channel])
                << "LOD" << lod << " channel " << channel
                << ": the viewport tints this cascade a different colour from the one the "
                   "legend, the Page LODs view and the treemaps use for it";
        }
    }
}
