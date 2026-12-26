#include "editor/sculptPalette.h"
#include <gtest/gtest.h>
#include <fstream>
#include <set>
#include <windows.h>

namespace editor {
namespace {
namespace fs=std::filesystem;
using Alignment=compute::svo::BrushAlignment;

// Hand-specified one-row PNG samples. The 16-bit middle sample exercises
// byte order and low-bit preservation across import and profile restore.
constexpr unsigned char gray8[]={
    0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0x00,0x00,0x00,0x0d,0x49,0x48,0x44,0x52,
    0x00,0x00,0x00,0x03,0x00,0x00,0x00,0x01,0x08,0x00,0x00,0x00,0x00,0x3e,0x8b,0x4b,
    0x68,0x00,0x00,0x00,0x0c,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0x60,0xa8,0xff,0x0f,
    0x00,0x02,0x01,0x01,0x7f,0xb5,0xe6,0xb7,0xcd,0x00,0x00,0x00,0x00,0x49,0x45,0x4e,
    0x44,0xae,0x42,0x60,0x82,
};
constexpr unsigned char gray16[]={
    0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0x00,0x00,0x00,0x0d,0x49,0x48,0x44,0x52,
    0x00,0x00,0x00,0x03,0x00,0x00,0x00,0x01,0x10,0x00,0x00,0x00,0x00,0x6e,0x1b,0x97,
    0x2b,0x00,0x00,0x00,0x0f,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0x60,0x60,0x10,0xea,
    0xfc,0xff,0x1f,0x00,0x04,0xe7,0x02,0x9a,0xb2,0x57,0x15,0xcc,0x00,0x00,0x00,0x00,
    0x49,0x45,0x4e,0x44,0xae,0x42,0x60,0x82,
};
constexpr unsigned char color[]={
    0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0x00,0x00,0x00,0x0d,0x49,0x48,0x44,0x52,
    0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,0x08,0x02,0x00,0x00,0x00,0x90,0x77,0x53,
    0xde,0x00,0x00,0x00,0x0c,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0x60,0x64,0x62,0x06,
    0x00,0x00,0x0e,0x00,0x07,0xd7,0x6f,0xe4,0x78,0x00,0x00,0x00,0x00,0x49,0x45,0x4e,
    0x44,0xae,0x42,0x60,0x82,
};

class BrushAlphas : public testing::Test {
protected:
    fs::path directory{"alpha-test-"+std::to_string(GetCurrentProcessId())};
    fs::path profile=directory/"user"/"presets.json";
    bool created=false;
    void SetUp() override {
        created=fs::create_directory(directory);
        ASSERT_TRUE(created);
    }
    void TearDown() override { if(created) fs::remove_all(directory); }
    template<size_t N> fs::path png(const unsigned char (&bytes)[N]) {
        auto path=directory/"fixture.png";
        std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(bytes),N);
        return path;
    }
    void selectClay(SculptPalette& palette) {
        EditorShortcuts keys;
        EditorContext context;
        context.sculpt=context.viewport=context.hovered=true;
        palette.setMode(true);
        ASSERT_TRUE(keys.invoke(EditorAction::SelectBrush9,context));
        palette.handleCommands(keys);
        ASSERT_EQ(palette.brush.tool,compute::svo::TerrainTool::ClayBuild);
    }
};

TEST_F(BrushAlphas, BuiltinsAreDistinctAndReusable) {
    EXPECT_FALSE(builtinAlpha(0));
    std::set<std::vector<uint16_t>> images;
    for(int i=1;i<builtinAlphaCount;++i) {
        auto alpha=builtinAlpha(i);
        ASSERT_TRUE(alpha);
        EXPECT_EQ(alpha,builtinAlpha(i));
        EXPECT_EQ(alpha->pixels.size(),alpha->width*alpha->height);
        EXPECT_TRUE(images.insert(alpha->pixels).second);
        auto limits=std::minmax_element(alpha->pixels.begin(),alpha->pixels.end());
        EXPECT_GT(*limits.second-*limits.first,30000);
    }
}

TEST_F(BrushAlphas, LinearGrayscaleAndInvalidFormats) {
    auto eight=readAlphaPng(png(gray8));
    EXPECT_EQ(eight->pixels,(std::vector<uint16_t>{0,127*257,65535}));
    auto sixteen=readAlphaPng(png(gray16));
    EXPECT_EQ(sixteen->pixels,(std::vector<uint16_t>{0,0x1289,65535}));
    EXPECT_THROW(readAlphaPng(png(color)),std::exception);
    SculptPalette palette(profile);
    EXPECT_FALSE(palette.importAlpha(png(color)));
    EXPECT_FALSE(palette.brush.projection.alpha);
    EXPECT_FALSE(fs::exists(profile));
}

TEST_F(BrushAlphas, CustomMaskSurvivesReloadAndCanBeRemovedWhileInUse) {
    SculptPalette first(profile);
    selectClay(first);
    auto& d=first.brush;
    EXPECT_EQ(d.hardness,0);
    EXPECT_EQ(d.falloff,3);
    EXPECT_FALSE(d.projection.oriented());
    auto source=png(gray16);
    ASSERT_TRUE(first.importAlpha(source)) << first.profileMessage();
    ASSERT_TRUE(fs::remove(source)); // no dependency on original artwork
    d.projection.alignment=Alignment::Live;
    d.projection.ellipsoid=d.projection.inverted=true;
    d.projection.depth=.4f;
    d.projection.rotation=-35;
    d.projection.intensity=.6f;
    d.projection.scale=1.5f;
    first.spacing=.125f;
    ASSERT_TRUE(first.savePreset());
    SculptPalette second(profile);
    selectClay(second);
    auto submitted=second.brush;
    EXPECT_EQ(second.spacing,.125f);
    const auto& p=submitted.projection;
    ASSERT_TRUE(p.alpha);
    EXPECT_EQ(p.alignment,Alignment::Live);
    EXPECT_TRUE(p.ellipsoid && p.inverted);
    EXPECT_FLOAT_EQ(p.depth,.4f);
    EXPECT_FLOAT_EQ(p.rotation,-35);
    EXPECT_FLOAT_EQ(p.intensity,.6f);
    EXPECT_FLOAT_EQ(p.scale,1.5f);
    ASSERT_TRUE(second.removeAlpha());
    EXPECT_FALSE(second.brush.projection.alpha);
    EXPECT_EQ(p.alpha->pixels.at(1),0x1289);
    SculptPalette third(profile);
    selectClay(third);
    EXPECT_FALSE(third.brush.projection.alpha);
    EXPECT_FALSE(third.brush.projection.inverted);
    EXPECT_EQ(third.brush.projection.intensity,1);
}

TEST_F(BrushAlphas, SameToolHasSeparateHeightAndVoxelPresets) {
    auto selectSmooth=[](SculptPalette& palette,bool voxel) {
        EditorShortcuts keys;
        EditorContext context;
        context.sculpt=context.viewport=context.hovered=true;
        palette.setMode(voxel);
        ASSERT_TRUE(keys.invoke(EditorAction::SelectBrush3,context));
        palette.handleCommands(keys);
    };
    SculptPalette first(profile);
    for(bool voxel : {false,true}) {
        selectSmooth(first,voxel);
        first.brush.projection.alpha=builtinAlpha(voxel ? 9 : 8);
        ASSERT_TRUE(first.savePreset());
    }
    SculptPalette second(profile);
    for(bool voxel : {false,true}) {
        selectSmooth(second,voxel);
        EXPECT_EQ(second.brush.projection.alpha,builtinAlpha(voxel ? 9 : 8));
        EXPECT_FALSE(second.removeAlpha());
    }
}
}
}
