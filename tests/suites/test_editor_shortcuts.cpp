#include "editor/input/editorShortcuts.h"
#include "editor/sculptPalette.h"
#include "editor/brushController.h"
#include "editor/workspace.h"
#include "editor/paintTools.h"
#include "editor/sculptPath.h"
#include "editor/placement.h"
#include "editor/input/cameraPreference.h"
#include "editor/input/graphicsPreference.h"
#include "material/contract.h"
#include "editor/input/cinematicPresets.h"
#include "scene/lightingJson.h"
#include <gtest/gtest.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <imgui_internal.h>
#include <set>
#include <windows.h>

namespace editor {
namespace {
using A = EditorAction;
using S = ShortcutScope;
using K = ImGuiKeyChord;
constexpr int ctrl = ImGuiMod_Ctrl, shift = ImGuiMod_Shift;

class Shortcuts : public testing::Test {
protected:
    EditorShortcuts keys;
    EditorContext c;
    SculptPalette palette{std::filesystem::path{}};
    const std::filesystem::path file = std::filesystem::path("keymap-test-" + std::to_string(GetCurrentProcessId()) + ".json");

    void SetUp() override { c.sculpt = c.viewport = c.hovered = true; }
    void TearDown() override { std::filesystem::remove(file); }
    size_t index(A a) const {
        for (size_t i = 0; i < keys.table().size(); ++i)
            if (keys.table()[i].action == a) return i;
        throw std::logic_error("Missing built-in command");
    }
    void press(K key, float wheel = 0) {
        InputFrame f;
        f.modifiers = key & ImGuiMod_Mask_;
        f.pressed.push_back(key);
        f.down.push_back(ImGuiKey(key & ~ImGuiMod_Mask_));
        f.wheel = wheel;
        keys.dispatch(f, c);
    }
    void change(K key, float wheel = 0) {
        press(key, wheel);
        palette.handleCommands(keys);
    }
};

TEST_F(Shortcuts, ManipulatorClaimsAHitBeforeEitherBrushAndOwnsItsRelease) {
    using M=BrushManager;
    using O=M::Owner;
    EXPECT_EQ(M::pointer(true,false,true,true),O::Manipulator);
    EXPECT_EQ(M::pointer(false,true,true,true),O::Brush);
    EXPECT_EQ(M::pointer(false,false,true,false),O::Camera);
    EXPECT_EQ(M::pointer(false,false,false,true),O::UI);
    c.captured=true;
    press(ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.strokeDown());
    EXPECT_FALSE(keys.consume(A::Stroke));
    keys.dispatch({},c);
    c.captured=false;
    M manager;
    manager.select(M::Family::Sculpt);
    manager.select(M::Family::Scalar);
    M::Target target{M::Family::Scalar,7,true};
    press(ImGuiKey_MouseLeft);
    EXPECT_EQ(manager.route(keys,target).event,M::Event::Begin);
    keys.dispatch({},c);
    EXPECT_EQ(manager.route(keys,target).event,M::Event::Complete);
    manager.disable(true);
    EXPECT_TRUE(manager.painting());
    EXPECT_FALSE(manager.canSwitch());
    manager.finish();
    manager.disable(true);
    EXPECT_EQ(manager.family(),M::Family::Sculpt);
}

TEST_F(Shortcuts, BrushAdjustmentsKeepWorldPositionAcrossDelayedSamples) {
    BrushManager manager;
    manager.select(BrushManager::Family::Sculpt);
    manager.preview.visible=true;
    manager.preview.ray=compute::svo::TerrainRay::Hit;
    manager.preview.hit.point={3.f,4.f,5.f};
    press(ImGuiKey_F);
    float radius=2.f;
    manager.adjust(keys,{&radius,.1f,20.f,"Radius"," m"},{9,12});
    compute::svo::TerrainHit late{};
    late.point={7.f,8.f,9.f};
    manager.adjustment.move(96);
    EXPECT_FLOAT_EQ(radius,4);
    EXPECT_FLOAT_EQ(manager.handleCenter(late).point.x,3);
    manager.adjustment.finish(false);
    EXPECT_FLOAT_EQ(radius,2);
    EXPECT_FLOAT_EQ(manager.handleCenter(late).point.x,7);
}

TEST_F(Shortcuts, ProjectedStrokeSubdivisionRefusesClippedAndMissingSegments) {
    using namespace compute::svo;
    sculpt::Ray a{},b{};
    a.direction=b.direction={0,0,1};
    b.origin={4,0,0};
    TerrainHit start{},end{};
    end.point=b.origin;
    const char* gap=nullptr;
    auto trace=[](const sculpt::Ray& r,TerrainHit& h){ h.point=r.origin; return true; };
    int count=0;
    auto emit=[&](const sculpt::Ray&,const TerrainHit&){++count;return true;};
    EXPECT_TRUE(sculpt::resample(a,start,b,end,1,gap,trace,emit));
    EXPECT_EQ(count,4);
    auto miss=[](const sculpt::Ray&,TerrainHit&){return false;};
    EXPECT_FALSE(sculpt::resample(a,start,b,end,1,gap,miss,emit));
    b.inspection.box.enabled=b.inspection.box.inverted=true;
    b.inspection.box.bounds={{1,-1,-1},{2,1,1}};
    EXPECT_FALSE(sculpt::resample(a,start,b,end,1,gap,trace,emit));
    EXPECT_STREQ(gap,"clipped");
    EXPECT_EQ(count,4);
}

TEST_F(Shortcuts, PaintToolsOwnVisualizationOnlyWhileWriting) {
    using namespace core::fields;
    using Mode=renderer::ViewportRenderMode;
    PaintVisualization visual;
    Overlay view;
    view.selected=7;
    view.opacity=.3f;
    view.display=Display::Alpha;
    Desc d;
    d.id=12;
    Workspace w;
    w.chooseField(d.id);
    auto mode=visual.apply(Mode::Normals,view,false,PaintTool::Mask,d,0);
    EXPECT_EQ(mode,Mode::Normals);
    EXPECT_EQ(view.selected,7);
    EXPECT_EQ(view.display,Display::Alpha);
    mode=visual.apply(mode,view,true,PaintTool::Mask,d,0);
    EXPECT_EQ(mode,Mode::Lit);
    EXPECT_EQ(view.selected,12);
    EXPECT_EQ(view.display,Display::Gray);
    EXPECT_EQ(view.visualization(),Visualization::Selected);
    EXPECT_FALSE(view.section);
    view.section=true;
    view.box.enabled=true;
    d.id=17;
    d.role=Role::Weights;
    mode=visual.apply(mode,view,true,PaintTool::Mask,d,2);
    EXPECT_EQ(view.selected,17);
    EXPECT_EQ(view.display,Display::Blue);
    for(auto tool:{PaintTool::Terrain,PaintTool::Colorize,PaintTool::Density,PaintTool::VegetationColor}) {
        mode=visual.apply(mode,view,true,tool,d,2);
        EXPECT_EQ(mode,Mode::Lit);
        EXPECT_EQ(view.visualization(),Visualization::Lit);
    }
    mode=visual.apply(mode,view,false,PaintTool::Colorize,d,2);
    EXPECT_EQ(mode,Mode::Normals);
    EXPECT_EQ(view.selected,7);
    EXPECT_EQ(view.display,Display::Alpha);
    EXPECT_FLOAT_EQ(view.opacity,.3f);
    EXPECT_TRUE(view.section && view.box.enabled);
}
TEST_F(Shortcuts, PaintTargetsRespectAssignmentChannelsVisibilityAndRendererCapacity) {
    using namespace core::fields;
    namespace pm=isolith::materials;
    struct Data {
        Desc mask, color;
        Desc get(Id id) const { return id==1 ? mask : id==2 ? color : Desc{}; }
    } db;
    db.mask.id=1;
    db.color.id=2;
    db.color.role=Role::Color;
    pm::Stack stack;
    for(unsigned i=1;i<=9;++i) stack.layers.push_back({i,"Geology",10,1});
    auto editable=[&](PaintTool tool,const pm::Assignment& row){return editablePaintLayer(tool,row,db,stack);};
    EXPECT_TRUE(editable(PaintTool::Terrain,stack.layers[7]));
    EXPECT_FALSE(editable(PaintTool::Terrain,stack.layers.back()));
    stack.layers.front().enabled=false;
    EXPECT_TRUE(editable(PaintTool::Terrain,stack.layers.back()));
    auto& layer=stack.layers[1];
    layer.locked=true;
    EXPECT_FALSE(editable(PaintTool::Terrain,layer));
    layer.locked=false;
    layer.channel=1;
    EXPECT_FALSE(editable(PaintTool::Terrain,layer));
    pm::Assignment row{11,"Surface"};
    EXPECT_FALSE(editable(PaintTool::Colorize,row));
    row.field=2;
    row.mask=1;
    EXPECT_TRUE(editable(PaintTool::Colorize,row));
    db.mask.visible=false;
    EXPECT_FALSE(editable(PaintTool::Colorize,row));
    row.mask=0;
    EXPECT_TRUE(editable(PaintTool::Colorize,row));
    db.color.locked=true;
    EXPECT_FALSE(editable(PaintTool::Colorize,row));
    pm::Assignment plant{12,"Plant",0,1,0,1,true,false,"dist://test"};
    plant.vegetationColor=2;
    db.mask.visible=true;
    EXPECT_TRUE(editable(PaintTool::Density,plant));
    EXPECT_FALSE(editable(PaintTool::VegetationColor,plant));
    db.color.locked=false;
    EXPECT_TRUE(editable(PaintTool::VegetationColor,plant));
    plant.channel=1;
    EXPECT_FALSE(editable(PaintTool::Density,plant));
    EXPECT_FALSE(editable(PaintTool::VegetationColor,plant));
    plant.field=0;
    EXPECT_TRUE(editable(PaintTool::VegetationColor,plant));
    EXPECT_FALSE(editable(PaintTool::Density,plant));
}
TEST_F(Shortcuts, PrimarySelectionLinksWithoutReassigningSharedMasks) {
    struct Row { uint64_t id,field,mask; unsigned channel; bool locked=false; uint64_t vegetationColor=0; };
    struct Stack { std::vector<Row> layers,distributions,colors; };
    Stack stack{{{10,7,0,2}},{{11,8,0,0}},{{12,9,13,1}}};
    Workspace w;
    w.chooseField(7);
    w.selection.linkField(stack);
    EXPECT_EQ(w.selection.layer,10);
    EXPECT_EQ(w.selection.channel,2);
    stack.distributions.front().vegetationColor=92;
    w.chooseField(92);
    w.selection.linkField(stack);
    EXPECT_EQ(w.selection.layer,11);
    EXPECT_EQ(w.selection.channel,0);
    w.chooseField(7);
    stack.distributions.push_back({14,7,0,3});
    w.selection.linkField(stack);
    EXPECT_TRUE(w.selection.ambiguous());
    EXPECT_TRUE(w.selection.locked);
    EXPECT_EQ(w.selection.layer,0);
    w.chooseLayer(14,7,3,false);
    EXPECT_EQ(w.selection.layer,14);
    EXPECT_EQ(w.selection.field,7);
    w.chooseField(13);
    w.selection.linkField(stack);
    EXPECT_EQ(w.selection.layer,12);
    EXPECT_EQ(w.selection.channel,1);
    w.chooseSculpt(16);
    EXPECT_EQ(w.selection.field,0);
    EXPECT_EQ(w.selection.layer,0);
    EXPECT_EQ(w.selection.sculpt,16);
    w.inspect(DetailsKind::Object);
    EXPECT_EQ(w.selection.sculpt,0);
    EXPECT_EQ(stack.layers[0].field,7);
}

TEST_F(Shortcuts, IndependentBrushAndObjectModesRetainTheCapturedTarget) {
    BrushController manager;
    using F=BrushController::Family;
    using M=BrushController::Mode;
    using E=BrushController::Event;
    manager.select(F::Sculpt);
    manager.selectTransform(120);
    manager.select(F::Color);
    EXPECT_EQ(manager.mode(),M::Transform);
    EXPECT_TRUE(manager.sculptEnabled());
    EXPECT_TRUE(manager.paintEnabled());
    manager.selectObject();
    EXPECT_EQ(manager.family(),F::Color);
    press(ImGuiKey_MouseLeft);
    EXPECT_EQ(manager.route(keys,{F::Color,17,true}).event,E::Begin);
    manager.disable(true);
    manager.select(F::Sculpt);
    EXPECT_TRUE(manager.painting());
    EXPECT_EQ(manager.route(keys,{F::Color,19,true}).event,E::Cancel);
    manager.disable(true);
    EXPECT_EQ(manager.family(),F::Sculpt);
    manager.disable(false);
    EXPECT_FALSE(manager.armed());
    manager.selectPlacer();
    manager.enterSpline();
    EXPECT_EQ(manager.mode(),M::Selection);
    keys.dispatch(InputFrame{},c); // release the cancelled press
    manager.select(F::Distribution);
    manager.select(F::Sculpt);
    manager.disable(false);
    press(ImGuiKey_MouseLeft);
    EXPECT_EQ(manager.route(keys,{F::Distribution,19,true}).event,E::Begin);
    EXPECT_EQ(manager.route(keys,{F::Distribution,20,true}).event,E::Cancel);
    manager.select(F::Scalar);
    manager.enterSpline();
    EXPECT_FALSE(manager.armed());
}

TEST_F(Shortcuts, PaintAndSplineHaveSeparateCommands) {
    press(ImGuiKey_K);
    EXPECT_TRUE(keys.consume(A::SplineEdit));
    press(ImGuiKey_P);
    EXPECT_TRUE(keys.consume(A::ActivatePaint));
    c.paintAvailable=false;
    press(ImGuiKey_P);
    EXPECT_FALSE(keys.consume(A::ActivatePaint));
    press(ImGuiKey_B);
    EXPECT_TRUE(keys.consume(A::Activate));
    c.navigating=true;
    press(ImGuiKey_W);
    EXPECT_FALSE(keys.consume(A::GizmoTranslate));
}

TEST_F(Shortcuts, MotionShutterKeepsExposureAndPreservesOtherGraphicsOptions) {
    auto m=loadMotion(file);
    EXPECT_FALSE(m.enabled);
    EXPECT_EQ(m.exposureRatio(1.f/60),0.f);
    m.enabled=true;
    EXPECT_NEAR(m.exposureRatio(1.f/60),.5f,.0001f);
    EXPECT_NEAR(m.exposureRatio(1.f/144)*60,m.exposureRatio(1.f/60)*144,.0001f);
    EXPECT_EQ(m.exposureRatio(0),0.f);
    EXPECT_EQ(m.exposureRatio(.5f),0.f);
    m.angle=315;
    m.samples=24;
    m.radius=36;
    m.fps=30;
    ASSERT_TRUE(saveVsync(file,true));
    ASSERT_TRUE(saveMotion(file,m));
    EXPECT_EQ(loadVsync(file),true);
    ASSERT_TRUE(saveVsync(file,false));
    auto restored=loadMotion(file);
    EXPECT_TRUE(restored.enabled);
    EXPECT_EQ(restored.angle,315);
    EXPECT_EQ(restored.samples,24);
    EXPECT_EQ(restored.radius,36);
    EXPECT_EQ(restored.fps,30);
    m.angle=361;
    EXPECT_FALSE(saveMotion(file,m));
    EXPECT_EQ(loadMotion(file).angle,315);
    std::ofstream(file) << R"({"motionBlur":{"enabled":true,"samples":256}})";
    EXPECT_FALSE(loadMotion(file).enabled);
}

TEST_F(Shortcuts, GraphicsVSyncPreferenceSurvivesToggleAndPreservesOtherFields) {
    EXPECT_FALSE(loadVsync(file).has_value());
    std::ofstream(file) << R"({"other":42})";
    ASSERT_TRUE(saveVsync(file,true));
    EXPECT_EQ(loadVsync(file),true);
    ASSERT_TRUE(saveVsync(file,false));
    EXPECT_EQ(loadVsync(file),false);
    std::ifstream saved(file);
    EXPECT_EQ(nlohmann::json::parse(saved).at("other"),42);
    saved.close();
    std::ofstream(file) << R"({"vsync":true,"vsync":false})";
    EXPECT_FALSE(loadVsync(file).has_value());
    EXPECT_FALSE(saveVsync(file,true));
}

TEST_F(Shortcuts, ViewportLightingStartupOverrideCanBeReplacedAndPreservesVsync) {
    wave6::Settings material;
    material.enabled = material.geology = true;
    material.evaluation = false;
    material.source = 17;
    material.generator = 2;
    material.aoQuality = 2;
    material.normals = false;
    std::ofstream(file) << R"({"other":42,"vsync":true})";

    LightingPreference pref;
    pref.initialize(material, file, true, std::nullopt);
    EXPECT_FALSE(material.editorEvaluation.has_value());
    EXPECT_FALSE(material.isolated());
    pref.select(material, true);
    ASSERT_FALSE(pref.saveFailed());
    EXPECT_TRUE(material.isolated());
    EXPECT_EQ(loadVsync(file), true);
    ASSERT_TRUE(saveVsync(file, false));

    // An explicit Full launch overrides the persisted Simplified choice once.
    pref.initialize(material, file, true, false);
    EXPECT_TRUE(pref.fromEnvironment());
    EXPECT_FALSE(material.isolated());
    pref.initialize(material, file, true, std::nullopt);
    EXPECT_TRUE(material.isolated());
    pref.initialize(material, file, true, true);
    pref.select(material, false);
    EXPECT_FALSE(pref.fromEnvironment());
    EXPECT_FALSE(material.isolated());
    pref.initialize(material, file, true, std::nullopt);
    EXPECT_EQ(material.editorEvaluation, false);
    EXPECT_FALSE(material.evaluation);
    EXPECT_EQ(material.source, 17u);
    EXPECT_EQ(material.generator, 2);
    EXPECT_EQ(material.aoQuality, 2);
    EXPECT_FALSE(material.normals);
    EXPECT_EQ(loadVsync(file), false);
    EXPECT_EQ(nlohmann::json::parse(std::ifstream(file)).at("other"), 42);
}

TEST_F(Shortcuts, ViewportLightingSeparatesMaterialDiagnosticsAndScriptedRuns) {
    wave6::Settings material;
    material.enabled = material.geology = true;
    LightingPreference pref;
    pref.initialize(material, file, true, std::nullopt);
    pref.select(material, false);
    ASSERT_FALSE(pref.saveFailed());
    material.view = 6;
    EXPECT_TRUE(material.isolated());
    EXPECT_FALSE(material.simplifiedLighting());
    material.view = 0;
    EXPECT_FALSE(material.isolated());

    pref.initialize(material, file, false, std::nullopt);
    EXPECT_TRUE(material.isolated()); // Recipe default, independent of user profile.
    pref.initialize(material, file, false, false);
    EXPECT_FALSE(material.isolated());
    pref.select(material, true);
    EXPECT_TRUE(material.isolated());
    material.enabled = false;
    EXPECT_FALSE(material.isolated());
    material.enabled = true;
    material.geology = false;
    EXPECT_FALSE(material.isolated());
    pref.initialize(material, file, true, std::nullopt);
    EXPECT_EQ(material.editorEvaluation, false); // Script did not overwrite the user preference.
}

TEST_F(Shortcuts, ViewportLightingKeepsAmbiguousProfileIntactOnSaveFailure) {
    constexpr auto broken = R"({"simplifiedLighting":false,"simplifiedLighting":true})";
    std::ofstream(file) << broken;
    wave6::Settings material;
    LightingPreference pref;
    pref.initialize(material, file, true, std::nullopt);
    EXPECT_FALSE(material.editorEvaluation.has_value());
    pref.select(material, false);
    EXPECT_TRUE(pref.saveFailed());
    EXPECT_FALSE(material.simplifiedLighting());
    std::string contents;
    std::ifstream saved(file);
    std::getline(saved, contents);
    EXPECT_EQ(contents, broken);
}

TEST_F(Shortcuts, CameraLightRemapsAndRespectsCapture) {
    EXPECT_STREQ(keys.labelFor(A::ToggleCameraLight), "L");
    press(ImGuiKey_L);
    EXPECT_TRUE(keys.consume(A::ToggleCameraLight));
    c.captured = true;
    press(ImGuiKey_L);
    EXPECT_FALSE(keys.consume(A::ToggleCameraLight));
    c.captured = false;
    c.viewport = false;
    press(ImGuiKey_L);
    EXPECT_FALSE(keys.consume(A::ToggleCameraLight));
    c.viewport = true;
    ASSERT_TRUE(keys.assign(index(A::ToggleCameraLight), ImGuiKey_F8, 0));
    press(ImGuiKey_L);
    EXPECT_FALSE(keys.consume(A::ToggleCameraLight));
    press(ImGuiKey_F8);
    EXPECT_TRUE(keys.consume(A::ToggleCameraLight));
    press(ImGuiKey_F6);
    EXPECT_TRUE(keys.consume(A::ToggleTerrainContact));
}

TEST_F(Shortcuts, CameraLightHasASeparateBoundedProfile) {
    EXPECT_EQ(loadCameraLight(file).mode, 0);
    CameraLightSettings light;
    light.mode = 2;
    light.radius = 18;
    light.innerAngle = 44;
    light.outerAngle = 33;
    ASSERT_TRUE(saveCameraLight(file, light));
    auto loaded = loadCameraLight(file);
    EXPECT_EQ(loaded.mode, 2);
    EXPECT_EQ(loaded.radius, 18);
    EXPECT_EQ(loaded.innerAngle, 32);
    { std::ofstream corrupt(file); corrupt << R"({"mode":"yes"})"; }
    EXPECT_EQ(loadCameraLight(file).mode, 0);
    EXPECT_FALSE(saveCameraLight({}, light));
}

TEST(CinematicControls, PresetsKeepRendererBudgetsAndRoundTripIndependently) {
    auto s = core::readLighting({{"azimuth", 37}});
    EXPECT_FALSE(s.cine.atmosphere || s.cine.ao || s.cine.bloom || s.cine.autoExposure);
    CameraLightSettings light;
    for (int q = 0; q <= 3; ++q) {
        lighting::applyQuality(s, q);
        const auto budget = s.cine;
        for (int look = 1; look <= 9; ++look) {
            lighting::applyLook(s, light, look);
            EXPECT_EQ(s.cine.quality, q);
            EXPECT_EQ(s.cine.aoHalf, q != 3);
            EXPECT_EQ(s.cine.volumeSteps, budget.volumeSteps);
            EXPECT_EQ(s.cine.bloomLevels, budget.bloomLevels);
            EXPECT_EQ(s.cine.autoExposure, look == 8);
            EXPECT_EQ(light.mode, look == 8 ? 3 : 0);
            s.cine.diagnostic = 7;
            auto document = core::writeLighting(s);
            EXPECT_FALSE(document.contains("cameraMode"));
            EXPECT_FALSE(document.at("cine").contains("diagnostic"));
            auto loaded = core::readLighting(document);
            EXPECT_EQ(loaded.cine.diagnostic, 0);
            EXPECT_EQ(core::writeLighting(loaded), document);
        }
    }
}

TEST(CinematicControls, LightingPreviewKeepsAuthorAndFeatureState) {
    CameraLightSettings camera;
    LightingSettings authored;
    lighting::applyLook(authored, camera, 9);
    lighting::applyQuality(authored, 3);
    authored.updateBudget = 8;
    authored.probeMemoryMB = 2;
    authored.cascades = 1;
    const auto saved = core::writeLighting(authored);

    auto frame = authored;
    lighting::LightingPreview low{true};
    low.apply(frame);
    EXPECT_TRUE(frame.shadows && frame.gi && frame.cine.ao && frame.cine.bloom && frame.cine.volumetric);
    EXPECT_EQ(frame.updateBudget, 8);
    EXPECT_EQ(frame.probeMemoryMB, 2);
    EXPECT_EQ(frame.cascades, 1);
    EXPECT_EQ(frame.resolution, 512);
    EXPECT_EQ(frame.captureGrid, 128u);
    EXPECT_EQ(frame.bloomDivisor, 2u);
    EXPECT_TRUE(frame.cine.aoHalf);
    EXPECT_EQ(frame.cine.volumeSteps, 6);
    EXPECT_EQ(frame.cine.mistDensity, authored.cine.mistDensity);
    EXPECT_EQ(core::writeLighting(authored), saved);

    frame = authored;
    lighting::LightingPreview{}.apply(frame);
    EXPECT_EQ(core::writeLighting(frame), saved);
    EXPECT_EQ(frame.captureGrid, 256u);
    EXPECT_EQ(frame.bloomDivisor, 1u);
    lighting::LightingPreview custom{false, 128, 5, 2};
    custom.apply(frame);
    EXPECT_EQ(frame.captureGrid, 128u);
    EXPECT_EQ(frame.probeMemoryMB, 5);
    EXPECT_EQ(frame.bloomDivisor, 2u);
    EXPECT_EQ(frame.resolution, authored.resolution);
}

TEST(CinematicControls, ScriptStagesAndUntrustedSceneValues) {
    LightingSettings s;
    CameraLightSettings light;
    lighting::applyLook(s, light, 4);
    for (int i = 0; i <= 7; ++i) {
        lighting::applyStage(s.cine, light, i);
        EXPECT_EQ(s.cine.ao, i >= 1);
        EXPECT_EQ(s.cine.atmosphere, i >= 2);
        EXPECT_EQ(s.cine.mist && s.cine.heightFog, i >= 3);
        EXPECT_EQ(s.cine.volumetric, i >= 4);
        EXPECT_EQ(s.cine.bloom, i >= 5);
        EXPECT_EQ(s.cine.autoExposure, i == 6);
    }
    auto invalid = core::readLighting({
        {"elevation", -4}, {"cameraMode", 3},
        {"cine", {{"quality", 1e30}, {"volumeSteps", -1}, {"fogNear", 1e20},
                  {"fogDistance", 0}, {"lowPercentile", 1}, {"highPercentile", 0},
                  {"minEV", 5}, {"maxEV", -3}, {"atmosphere", "false"}, {"fogColor", {0, 1}}}}
    }, s);
    EXPECT_EQ(invalid.elevation, -4);
    EXPECT_EQ(invalid.cine.quality, 3);
    EXPECT_EQ(invalid.cine.volumeSteps, 4);
    EXPECT_LT(invalid.cine.fogNear, invalid.cine.fogDistance);
    EXPECT_LT(invalid.cine.lowPercentile, invalid.cine.highPercentile);
    EXPECT_LE(invalid.cine.minEV, invalid.cine.maxEV);
    EXPECT_TRUE(invalid.cine.atmosphere);
    EXPECT_EQ(invalid.cine.fogColor, s.cine.fogColor);
}

TEST_F(Shortcuts, TerrainContactProfileAndRemapping) {
    EXPECT_TRUE(loadCameraCollision(file));
    ASSERT_TRUE(saveCameraCollision(file, false));
    EXPECT_FALSE(loadCameraCollision(file));
    ASSERT_TRUE(saveCameraCollision(file, true));
    EXPECT_TRUE(loadCameraCollision(file));
    { std::ofstream corrupt(file); corrupt << R"({"collision":"false"})"; }
    EXPECT_TRUE(loadCameraCollision(file));
    EXPECT_FALSE(saveCameraCollision({}, false));
    ASSERT_TRUE(keys.assign(index(A::ToggleTerrainContact), ImGuiKey_F8, 0));
    EXPECT_STREQ(keys.labelFor(A::ToggleTerrainContact), "F8");
    press(ImGuiKey_F6);
    EXPECT_FALSE(keys.consume(A::ToggleTerrainContact));
    press(ImGuiKey_F8);
    EXPECT_TRUE(keys.consume(A::ToggleTerrainContact));
}

TEST_F(Shortcuts, TerrainContactRespectsBusyAndCapturedInput) {
    c.busy = true;
    press(ImGuiKey_F6);
    EXPECT_FALSE(keys.consume(A::ToggleTerrainContact));
    c.busy = false;
    c.captured = true;
    press(ImGuiKey_F6);
    EXPECT_FALSE(keys.consume(A::ToggleTerrainContact));
    c.captured = false;
    press(ImGuiKey_F6);
    EXPECT_TRUE(keys.consume(A::ToggleTerrainContact));
}

TEST_F(Shortcuts, ClayBuildUsesSculptOnlyOverrides) {
    change(ImGuiKey_9);
    EXPECT_TRUE(palette.voxel);
    EXPECT_EQ(palette.brush.tool, compute::svo::TerrainTool::ClayBuild);
    EXPECT_FALSE(palette.brush.projection.oriented());
    EXPECT_FLOAT_EQ(palette.brush.falloff, 3.f);
    EXPECT_FLOAT_EQ(palette.brush.hardness, 0.f);
    c.navigating = true;
    press(ImGuiMod_Alt | ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.strokeDown());
    c.navigating = false;
    for (auto mod : {ImGuiMod_Alt, ImGuiMod_Ctrl}) {
        press(mod | ImGuiKey_MouseLeft);
        EXPECT_TRUE(keys.active(A::Invert));
        keys.dispatch({}, c);
        EXPECT_FALSE(keys.strokeDown());
    }
}

TEST_F(Shortcuts, ModelSelectionYieldsToNavigationSculptAndPicker) {
    c.sculpt=false;
    press(ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::SelectObject));
    press(ctrl|ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::ToggleObject));
    press(shift|ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::CycleObject));
    c.navigating=true;
    press(ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.consume(A::SelectObject));
    c.navigating=false;
    c.picking=true;
    c.tool="Picker";
    press(ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::Pick));
    EXPECT_FALSE(keys.consume(A::SelectObject));
    c.picking=false;
    c.tool.clear();
    c.sculpt=true;
    press(shift|ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.active(A::TemporarySmooth));
    EXPECT_FALSE(keys.consume(A::CycleObject));
}

TEST_F(Shortcuts, SplineGesturesShadowModelAndDeleteOnlyInPointMode) {
    c.sculpt = false;
    c.tool = "Spline";
    c.viewport = false;
    press(ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::SplinePoint));
    EXPECT_FALSE(keys.consume(A::SelectObject));
    c.viewport = true;
    press(shift | ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::SplineInsert));
    EXPECT_FALSE(keys.consume(A::CycleObject));
    press(ctrl | ImGuiKey_MouseLeft);
    EXPECT_TRUE(keys.consume(A::SplineTogglePoint));
    press(ImGuiKey_Delete);
    EXPECT_TRUE(keys.consume(A::SplineDelete));
    EXPECT_FALSE(keys.consume(A::DeleteSelection));
    c.navigating = true;
    press(ImGuiKey_S);
    EXPECT_FALSE(keys.consume(A::SplineSurface));
    c.navigating = false;
    c.tool.clear();
    press(ImGuiKey_Delete);
    EXPECT_TRUE(keys.consume(A::DeleteSelection));
}

TEST(Placement, TransportAndBottomContactAcrossWalls) {
    using namespace placement;
    Frame frame;
    std::vector<Point> mesh;
    for(float x:{1.f,4.f}) for(float y:{-2.f,5.f}) for(float z:{3.f,9.f})
        mesh.push_back({x,y,z});
    Settings settings;
    settings.degrees={27,49,12};
    auto fitted=fit(mesh,settings,3.f);
    EXPECT_EQ(fitted.scale.x,fitted.scale.y);
    EXPECT_EQ(fitted.scale.x,fitted.scale.z);
    for(auto normal:std::vector<Point>{{0,1,0},{1,1,2},{0,0,1},{0,0,-1},{0,-1,0},{1,0,0}}) {
        frame.follow({14,-35,7},normal);
        const auto matrix=fitted.place(frame,1.8f).getMatrix();
        auto n=XMLoadFloat3(&frame.normal);
        EXPECT_NEAR(XMVectorGetX(XMVector3Dot(XMLoadFloat3(&frame.tangent),n)),0,1e-5);
        EXPECT_NEAR(frame.tangentDistance(point(XMLoadFloat3(&frame.origin)+n*10)),0,1e-5);
        float minimum=FLT_MAX,reach=0;
        for(auto& vertex:mesh) {
            auto world=XMVector3TransformCoord(XMLoadFloat3(&vertex),matrix);
            auto d=world-XMLoadFloat3(&frame.origin);
            minimum=std::min(minimum,XMVectorGetX(XMVector3Dot(d,n)));
            reach=std::max(reach,frame.tangentDistance(point(world)));
        }
        EXPECT_NEAR(minimum,0,1e-4);
        EXPECT_NEAR(reach,3,1e-4);
    }
}

TEST(Placement, PivotOffsetAndAngle) {
    using namespace placement;
    Settings settings;
    settings.anchor=2;
    settings.pivot={1,1,1};
    settings.offset={0,.25f,0};
    settings.scale={1,2,.75f};
    const std::vector<Point> mesh{{-1,-1,-1},{1,2,3}};
    const auto fitMesh=fit(mesh,settings,2);
    Frame frame;
    frame.follow({2,3,4},{-1,0,0});
    for(float angle:{0.f,1.f,3.f}) {
        auto t=fitMesh.place(frame,angle);
        const auto pivot=point(XMVector3TransformCoord(XMLoadFloat3(&mesh.back()),t.getMatrix()));
        EXPECT_NEAR(pivot.x,1.75f,1e-4);
        EXPECT_NEAR(pivot.y,3,1e-4);
        EXPECT_NEAR(pivot.z,4,1e-4);
    }
}

TEST_F(Shortcuts, CompleteRegistryAndUnambiguousDefaults) {
    std::set<std::string> ids;
    std::set<A> actions;
    for (auto& cmd : keys.table()) {
        EXPECT_TRUE(ids.insert(cmd.id).second);
        EXPECT_TRUE(actions.insert(cmd.action).second);
        EXPECT_TRUE(cmd.available && cmd.execute);
        EXPECT_FALSE(cmd.name.empty());
        EXPECT_FALSE(cmd.category.empty());
        for (auto chord : cmd.bindings) {
            EXPECT_TRUE(keys.conflicts(index(cmd.action), chord).empty()) << cmd.id;
            EXPECT_EQ(keys.parseLabel(keys.label(chord)), chord);
        }
    }
    EXPECT_EQ(actions.size(), size_t(A::Count) - 1);
    for (int k = ImGuiKey_Tab; k <= ImGuiKey_MouseWheelY; ++k)
        if (keys.validChord(k)) EXPECT_EQ(keys.parseLabel(keys.label(ctrl | shift | k)), ctrl | shift | k);
}

TEST_F(Shortcuts, GlobalModeChordsRespectCaptureAndCamera) {
    for(bool brush:{false,true}) for(bool viewport:{false,true}) {
        for(auto pair:std::vector<std::pair<ImGuiKey,A>>{{ImGuiKey_W,A::GizmoTranslate},
            {ImGuiKey_E,A::GizmoRotate},{ImGuiKey_R,A::GizmoScale},{ImGuiKey_S,A::SelectMode},
            {ImGuiKey_B,A::Activate},{ImGuiKey_P,A::ActivatePaint}}) {
            c={}; c.sculpt=brush; c.viewport=viewport;
            press(pair.first);
            EXPECT_TRUE(keys.consume(pair.second));
            for(auto* capture:{&c.navigating,&c.busy,&c.captured,&c.focusLost}) {
                *capture=true;
                press(pair.first);
                EXPECT_FALSE(keys.consume(pair.second));
                *capture=false;
            }
        }
    }
    c={};
    ASSERT_TRUE(keys.assign(index(A::TemporarySelection),ImGuiKey_T));
    press(ImGuiKey_T);
    EXPECT_TRUE(keys.active(A::TemporarySelection));
    keys.dispatch({},c);
    EXPECT_FALSE(keys.active(A::TemporarySelection));
    press(ImGuiKey_Escape);
    EXPECT_TRUE(keys.consume(A::SelectMode));
    EXPECT_FALSE(keys.consume(A::ClearSelection));
}

TEST_F(Shortcuts, ViewportFocusCaptureAndContextPriority) {
    c.viewport = false;
    press(ImGuiKey_B);
    EXPECT_TRUE(keys.consume(A::Activate));
    c.outliner = true;
    press(ImGuiKey_F);
    EXPECT_TRUE(keys.consume(A::FocusSelection));
    EXPECT_FALSE(keys.consume(A::FocusSelection));
    c.viewport = true;
    c.outliner = false;
    c.navigating = true;
    press(ImGuiKey_F);
    EXPECT_EQ(keys.modal(), A::None);
    c.navigating = false;
    c.captured = true;
    press(ctrl | ImGuiKey_Z);
    EXPECT_FALSE(keys.consume(A::Undo));
    c.captured = false;
    c.busy = true;
    press(ImGuiKey_F);
    EXPECT_FALSE(keys.consume(A::FocusSelection));
    EXPECT_EQ(keys.modal(), A::None);
    c.busy = false;
    press(ImGuiKey_F);
    EXPECT_FALSE(keys.consume(A::FocusSelection));
    EXPECT_EQ(keys.modal(), A::AdjustRadius);
    press(ctrl | ImGuiKey_Z);
    EXPECT_FALSE(keys.consume(A::Undo));
    press(ImGuiKey_Escape);
    EXPECT_TRUE(keys.consume(A::CancelModal));
    EXPECT_FALSE(keys.consume(A::ClearSelection));
    EXPECT_FALSE(keys.consume(A::Cancel));
}

TEST_F(Shortcuts, ToolPriorityReleaseAndContinuousLifecycle) {
    int calls = 0;
    Command tool{"Test.Release", "Release", "Testing", S::Tool, Interaction::Release,
                 {ImGuiKey_F}, {}, [](const EditorContext& ctx){ return !ctx.busy; },
                 [&](float){ ++calls; }, "Sculpt.Raise"};
    ASSERT_TRUE(keys.registerCommand(tool));
    EXPECT_FALSE(keys.registerCommand(tool));
    c.tool = "Sculpt.Raise";
    press(ImGuiKey_F);
    EXPECT_EQ(keys.modal(), A::None);
    EXPECT_EQ(calls, 0);
    keys.dispatch({}, c);
    EXPECT_EQ(calls, 1);
    press(ImGuiKey_F);
    c.focusLost = true;
    keys.dispatch({}, c);
    EXPECT_EQ(calls, 1);
    c.focusLost = false;
    tool.id = "Test.Continuous";
    tool.interaction = Interaction::Continuous;
    tool.tool = c.tool = "Sculpt.Add";
    ASSERT_TRUE(keys.registerCommand(tool));
    press(ImGuiKey_F);
    InputFrame held;
    held.down = {ImGuiKey_F};
    keys.dispatch(held, c);
    EXPECT_EQ(calls, 3);
    c.captured = true;
    keys.dispatch(held, c);
    c.captured = false;
    keys.dispatch(held, c);
    EXPECT_EQ(calls, 3);
}

TEST_F(Shortcuts, ModalFineControlAndRollback) {
    auto& dab = palette.brush;
    BrushAdjustment edit;
    press(ImGuiKey_F);
    edit.begin(keys.modal(), dab, false);
    InputFrame move;
    move.movement = 96;
    keys.dispatch(move, c);
    edit.move(keys.modalDelta());
    EXPECT_FLOAT_EQ(dab.radius, 10.f);
    move.modifiers = shift;
    keys.dispatch(move, c);
    EXPECT_FLOAT_EQ(keys.modalDelta(), 9.6f);
    edit.move(keys.modalDelta());
    c.focusLost = true;
    keys.dispatch(move, c);
    ASSERT_TRUE(keys.consume(A::CancelModal));
    edit.finish(false);
    EXPECT_FLOAT_EQ(dab.radius, 5.f);
    c.focusLost = false;
    press(ctrl | ImGuiKey_F);
    edit.begin(keys.modal(), dab, true);
    edit.move(200);
    EXPECT_FLOAT_EQ(dab.hardness, 1.f);
    press(ctrl | ImGuiKey_MouseRight);
    EXPECT_TRUE(keys.blocksNavigation());
    ASSERT_TRUE(keys.consume(A::CancelModal));
    edit.finish(false);
    EXPECT_FLOAT_EQ(dab.hardness, .25f);
    press(shift | ImGuiKey_F);
    edit.begin(keys.modal(), dab, false);
    edit.move(96);
    press(shift | ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.strokeDown());
    ASSERT_TRUE(keys.consume(A::ConfirmModal));
    edit.finish(true);
    EXPECT_FLOAT_EQ(dab.strength, 2.f);
    press(ImGuiKey_F);
    press(ImGuiKey_Enter);
    EXPECT_TRUE(keys.consume(A::ConfirmModal));
}

TEST_F(Shortcuts, BrushSlotsModesWheelAndRepeat) {
    EXPECT_TRUE(palette.normalLocked());
    change(ImGuiKey_N);
    EXPECT_FALSE(palette.normalLocked());
    change(shift | ImGuiKey_N);
    EXPECT_STREQ(palette.normalModeName(), "Hit normal");
    change(ImGuiKey_Comma);
    EXPECT_EQ(palette.toolId(), "Sculpt.Stamp");
    change(ImGuiKey_Period);
    EXPECT_EQ(palette.toolId(), "Sculpt.Raise");
    change(ImGuiKey_5);
    EXPECT_EQ(palette.toolId(), "Sculpt.Level");
    change(ImGuiKey_Tab);
    change(ImGuiKey_5);
    EXPECT_EQ(palette.toolId(), "Sculpt.Inflate");
    change(ctrl | ImGuiKey_MouseWheelY, 2);
    EXPECT_TRUE(keys.wheelConsumed());
    EXPECT_GT(palette.brush.radius, 5);
    change(shift | ImGuiKey_MouseWheelY, -1);
    EXPECT_LT(palette.brush.strength, 1);
    change(ImGuiKey_MouseWheelY, 2);
    EXPECT_FALSE(keys.wheelConsumed());
    InputFrame repeat;
    repeat.repeated = {ImGuiKey_RightBracket, ImGuiKey_Tab};
    keys.dispatch(repeat, c);
    EXPECT_TRUE(keys.consume(A::IncreaseRadius));
    EXPECT_FALSE(keys.consume(A::ToggleRepresentation));
    change(ImGuiKey_Tab);
    EXPECT_EQ(palette.toolId(), "Sculpt.Level");
    EXPECT_FLOAT_EQ(palette.brush.radius, 5);
}

TEST_F(Shortcuts, LiveRadiusStepKeepsPhysicalStrokeOwner) {
    press(ImGuiKey_MouseLeft);
    ASSERT_TRUE(keys.consume(A::Stroke));
    InputFrame drag;
    drag.down={ImGuiKey_MouseLeft};
    drag.pressed={ImGuiKey_RightBracket, ImGuiKey_3, ImGuiKey_F};
    c.busy=true;
    const auto radius=palette.brush.radius;
    const auto tool=palette.brush.tool;
    keys.dispatch(drag,c);
    palette.handleCommands(keys);
    EXPECT_GT(palette.brush.radius,radius);
    EXPECT_EQ(palette.brush.tool,tool);
    EXPECT_TRUE(keys.strokeDown());
    EXPECT_FALSE(keys.modalActive());
}

TEST_F(Shortcuts, StrokeOwnershipAndFocusLoss) {
    press(ctrl | ImGuiKey_MouseLeft);
    ASSERT_TRUE(keys.consume(A::Invert));
    EXPECT_TRUE(keys.active(A::Invert));
    InputFrame held;
    held.down = {ImGuiKey_MouseLeft};
    held.modifiers = shift;
    c.busy = true;
    keys.dispatch(held, c);
    EXPECT_TRUE(keys.active(A::TemporarySmooth));
    EXPECT_FALSE(keys.active(A::Invert));
    EXPECT_FALSE(keys.consume(A::TemporarySmooth));
    c.viewport = false;
    keys.dispatch(held, c);
    ASSERT_TRUE(keys.consume(A::Cancel));
    EXPECT_FALSE(keys.strokeDown());
    c.viewport = true;
    c.busy = false;
    keys.dispatch(held, c);
    EXPECT_FALSE(keys.active(A::TemporarySmooth));
    EXPECT_FALSE(keys.strokeDown());
    ASSERT_TRUE(keys.assign(index(A::Invert), ImGuiKey_MouseX1, 0));
    press(ctrl | ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.strokeDown());
    press(ImGuiKey_MouseX1);
    EXPECT_TRUE(keys.active(A::Invert));
    press(ImGuiKey_Escape);
    EXPECT_TRUE(keys.consume(A::Cancel));
    EXPECT_FALSE(keys.strokeDown());
}

TEST_F(Shortcuts, RemapAndReassignWithoutBreakingModalExit) {
    auto radius = index(A::AdjustRadius);
    EXPECT_FALSE(keys.assign(radius, ImGuiKey_MouseRight));
    EXPECT_FALSE(keys.assign(radius, ImGuiKey_N));
    ASSERT_TRUE(keys.assign(radius, ImGuiKey_N, 0, true));
    EXPECT_STREQ(keys.labelFor(A::ToggleNormalLock), "");
    EXPECT_STREQ(keys.labelFor(A::AdjustRadius), "N");
    press(ImGuiKey_N);
    EXPECT_EQ(keys.modal(), A::AdjustRadius);
    keys.clear();
    auto confirm = index(A::ConfirmModal);
    ASSERT_TRUE(keys.assign(confirm, ImGuiKey_Escape, -1, true));
    EXPECT_FALSE(keys.assign(confirm, ImGuiKey_MouseRight, -1, true));
    EXPECT_TRUE(keys.assign(index(A::Redo), ctrl | ImGuiKey_R));
    for (K chord : {ctrl | ImGuiKey_Y, ctrl | shift | ImGuiKey_Z, ctrl | ImGuiKey_R}) {
        press(chord);
        EXPECT_TRUE(keys.consume(A::Redo));
    }
}

TEST_F(Shortcuts, VersionedMigrationAndTransactionalImport) {
    std::ofstream(file) << R"({"version":1,"bindings":{"Sculpt.AdjustRadius":["N","Alt+R"],"Editor.Redo":[]}})";
    ASSERT_TRUE(keys.loadProfile(file)) << keys.profileMessage();
    EXPECT_STREQ(keys.labelFor(A::ToggleNormalLock), "");
    EXPECT_STREQ(keys.labelFor(A::Redo), "");
    EXPECT_STREQ(keys.labelFor(A::CycleNormalMode), "Shift+N");
    ASSERT_TRUE(keys.saveProfile(file));
    EditorShortcuts second;
    ASSERT_TRUE(second.loadProfile(file)) << second.profileMessage();
    EXPECT_STREQ(second.labelFor(A::AdjustRadius), "N / Alt+R");
    EXPECT_STREQ(second.labelFor(A::Redo), "");
    for (auto bad : {R"({"version":2,"bindings":{}})", R"({"version":1,"bindings":{"Modal.Cancel":[]}})",
                     R"({"version":1,"bindings":{"Editor.Redo":["Ctrl+Z"],"Editor.Undo":["Ctrl+Z"]}})",
                     R"({"version":1,"bindings":{"Editor.Undo":["bad"]}})",
                     R"({"version":1,"bindings":{"Editor.Undo":[],"Editor.Undo":[]}})", "{"}) {
        std::ofstream(file) << bad;
        EXPECT_FALSE(second.loadProfile(file));
        EXPECT_STREQ(second.labelFor(A::AdjustRadius), "N / Alt+R");
    }
}

TEST_F(Shortcuts, SharedBackendContract) {
    EditorShortcuts native;
    EditorShortcuts cuda;
    for (auto chord : std::vector<K>{ImGuiKey_B, ImGuiKey_Tab, ImGuiKey_8, ImGuiKey_N,
                                     ctrl | ImGuiKey_Z, ctrl | shift | ImGuiKey_Z, ImGuiKey_F, ImGuiKey_Escape}) {
        InputFrame input;
        input.pressed = {chord};
        c.canPlay = false;
        native.dispatch(input, c);
        c.canPlay = true;
        cuda.dispatch(input, c);
        for (const auto& cmd : keys.table()) {
            EXPECT_EQ(native.isTriggered(cmd.action), cuda.isTriggered(cmd.action)) << cmd.id;
            EXPECT_STREQ(native.labelFor(cmd.action), cuda.labelFor(cmd.action));
        }
    }
    c.canPlay = false;
    EXPECT_FALSE(native.invoke(A::TogglePlay, c));
}
TEST_F(Shortcuts, NewToolCanOwnAndCancelItsOwnModal) {
    float distance = 0;
    bool cancelled = false;
    Command tool{"Test.Drag", "Drag", "Testing", S::Tool, Interaction::Modal, {ImGuiKey_D}, {},
                 [](const EditorContext&){ return true; }, [](float){}, "Paint"};
    tool.move = [&](float dx) { distance += dx; };
    tool.finish = [&](bool commit) { cancelled = !commit; };
    ASSERT_TRUE(keys.registerCommand(tool));
    c.sculpt = false;
    c.tool = "Paint";
    press(ImGuiKey_D);
    EXPECT_TRUE(keys.modalActive());
    InputFrame move;
    move.movement = 12;
    keys.dispatch(move, c);
    EXPECT_EQ(distance, 12.f);
    c.tool = "Transform";
    keys.dispatch(move, c);
    EXPECT_TRUE(cancelled);
    EXPECT_EQ(distance, 12.f);
}

TEST_F(Shortcuts, RealSettingsCapturePersistsAndSuppressesEditorCommands) {
    struct UI {
        UI() { ImGui::CreateContext(); }
        ~UI() { ImGui::DestroyContext(); }
    } ui;
    auto& io = ImGui::GetIO();
    io.DisplaySize = {1200, 900};
    io.IniFilename = nullptr;
    io.Fonts->Build();
    bool open = true;
    auto frame = [&] {
        ImGui::NewFrame();
        c.captured = keys.drawSettings(open, file);
        keys.poll(c);
        ImGui::Render();
    };
    auto click = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        frame();
        frame();
    };
    frame();
    frame();
    ASSERT_EQ(GImGui->Tables.GetAliveCount(), 1);
    auto* table = GImGui->Tables.GetByIndex(0);
    // Click the first binding in the actual table, then capture B, which
    // normally activates Sculpt. Capture must own the key exclusively.
    click(table->Columns[2].WorkMinX + 9, table->OuterRect.Min.y + 38);
    auto* dialog = ImGui::FindWindowByName("Edit shortcut");
    ASSERT_TRUE(dialog && dialog->WasActive);
    io.AddKeyEvent(ImGuiKey_B, true);
    frame();
    EXPECT_FALSE(keys.consume(A::Activate));
    EXPECT_TRUE(c.captured);
    io.AddKeyEvent(ImGuiKey_B, false);
    frame();
    frame();
    click(dialog->Pos.x + 19, dialog->Pos.y + dialog->Size.y - 17);
    EXPECT_STREQ(keys.labelFor(A::NewScene), "B");
    EditorShortcuts reopened;
    ASSERT_TRUE(reopened.loadProfile(file)) << reopened.profileMessage();
    EXPECT_STREQ(reopened.labelFor(A::NewScene), "B");
    c.captured = c.viewport = c.hovered = false;
    press(ImGuiKey_B);
    EXPECT_TRUE(keys.consume(A::NewScene));
}
TEST_F(Shortcuts, FocusAcquiringClickAndReleaseBetweenFrames) {
    struct UI {
        UI() { ImGui::CreateContext(); }
        ~UI() { ImGui::DestroyContext(); }
    } ui;
    auto& io=ImGui::GetIO();
    io.DisplaySize={900,600};
    io.IniFilename=nullptr;
    io.Fonts->Build();
    auto frame=[&](bool focusPanel=false) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0,0});
        ImGui::SetNextWindowSize({540,440});
        ImGui::Begin("Viewport",nullptr,ImGuiWindowFlags_NoMove);
        ImGui::Dummy({490,355});
        c.hovered=ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);
        c.viewport=ImGui::IsWindowFocused();
        ImGui::End();
        ImGui::SetNextWindowPos({580,0});
        ImGui::SetNextWindowSize({280,440});
        if(focusPanel) ImGui::SetNextWindowFocus();
        ImGui::Begin("Sculpt");
        ImGui::Button("Adjust",{140,120});
        ImGui::End();
        keys.poll(c);
        ImGui::Render();
    };
    io.AddMousePosEvent(210,160);
    frame(true);
    frame();
    ASSERT_FALSE(c.viewport);
    ASSERT_TRUE(c.hovered);
    io.AddMouseButtonEvent(0,true);
    io.AddMouseButtonEvent(0,false);
    frame();
    EXPECT_TRUE(keys.consume(A::Stroke));
    EXPECT_TRUE(keys.strokeDown());
    frame();
    EXPECT_FALSE(keys.consume(A::Stroke));
    EXPECT_FALSE(keys.strokeDown());
    EXPECT_FALSE(keys.consume(A::Cancel));
    io.AddMousePosEvent(620,60);
    frame();
    io.AddMouseButtonEvent(0,true);
    frame();
    EXPECT_FALSE(keys.strokeDown());
    io.AddMousePosEvent(210,160);
    frame();
    EXPECT_FALSE(keys.strokeDown());
}

TEST_F(Shortcuts, HeldNavigationAndHoverLossDoNotCancelOrClaimAFreshPress) {
    press(ImGuiKey_MouseLeft);
    ASSERT_TRUE(keys.consume(A::Stroke));
    InputFrame held;
    held.down={ImGuiKey_MouseLeft};
    c.navigating=true;
    keys.dispatch(held,c);
    EXPECT_TRUE(keys.strokeDown());
    EXPECT_FALSE(keys.consume(A::Cancel));
    c.navigating=false;
    c.hovered=false;
    keys.dispatch(held,c);
    EXPECT_TRUE(keys.strokeDown());
    EXPECT_FALSE(keys.consume(A::Cancel));
    c.hovered=true;
    keys.dispatch(held,c);
    EXPECT_FALSE(keys.consume(A::Stroke));
    c.hovered=false;
    keys.dispatch({},c);
    EXPECT_FALSE(keys.consume(A::Cancel));
    EXPECT_FALSE(keys.strokeDown());
    press(ImGuiKey_MouseLeft);
    EXPECT_FALSE(keys.strokeDown());
}

TEST_F(Shortcuts, TemporarySmoothWinsOverHeldInversionAndEscStillCancels) {
    for(auto mod : {ImGuiMod_Ctrl, ImGuiMod_Alt}) {
        keys.clear();
        press(mod | ImGuiKey_MouseLeft);
        ASSERT_TRUE(keys.consume(A::Invert));
        InputFrame held;
        held.down={ImGuiKey_MouseLeft};
        held.modifiers=mod | shift;
        keys.dispatch(held,c);
        EXPECT_TRUE(keys.active(A::TemporarySmooth));
        EXPECT_FALSE(keys.active(A::Invert));
        held.pressed={held.modifiers | ImGuiKey_Escape};
        keys.dispatch(held,c);
        EXPECT_TRUE(keys.consume(A::Cancel));
        EXPECT_FALSE(keys.strokeDown());
    }
}

TEST_F(Shortcuts, ImGuiImageDragSurvivesWindowCaptureAndLosesFocusCleanly) {
    struct UI {
        UI() { ImGui::CreateContext(); }
        ~UI() { ImGui::DestroyContext(); }
    } ui;
    auto& io = ImGui::GetIO();
    io.DisplaySize = {800, 600};
    io.IniFilename = nullptr;
    io.Fonts->Build();
    auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({540, 440});
        ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoMove);
        ImGui::Dummy({490, 355});
        c.hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);
        c.viewport = ImGui::IsWindowFocused();
        ImGui::End();
        keys.poll(c);
        ImGui::Render();
    };
    io.AddMousePosEvent(210, 160);
    frame();
    frame();
    io.AddMouseButtonEvent(0, true);
    frame();
    ASSERT_TRUE(keys.consume(A::Stroke));
    c.busy = true;
    for (int i = 0; i < 10; ++i) {
        frame();
        EXPECT_TRUE(keys.strokeDown());
        EXPECT_FALSE(keys.consume(A::Cancel));
    }
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    frame();
    EXPECT_TRUE(keys.active(A::Invert));
    io.AddFocusEvent(false);
    frame();
    EXPECT_TRUE(keys.consume(A::Cancel));
    EXPECT_FALSE(keys.strokeDown());
    io.AddFocusEvent(true);
    frame();
    EXPECT_FALSE(keys.active(A::Invert));
    EXPECT_FALSE(io.KeyCtrl);
    EXPECT_FALSE(keys.strokeDown());
}
}
}
