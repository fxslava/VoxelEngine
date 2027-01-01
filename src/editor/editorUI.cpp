#include "editor/panels/collectionLayout.h"
#include "editor/editorUI.h"
#ifdef ISOLITH_GRAPH_RUNTIME
#include "editor/graphPanel.h"
#endif
#include "editor/panels/grassControls.h"
#include "editor/input/sectionReplay.h"
#include "editor/terrainPanel.h"
#include "core/fields.h"
#include "core/graphicsOptions.h"
#include "editor/input/graphicsPreference.h"
#include "rhi/device/graphicsDevice.h"

#include "core/debugRegistry.h"
#include "editor/materialRecipe.h"
#include "core/debugVariable.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/panels/lightingPanel.h"
#include "editor/fileDialog.h"

#include "compute/svo/svoWorldConfig.h"

#include <ImGuizmo.h>
#include <imgui_internal.h>

#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#ifdef VOXEL_DX12_ONLY
#include "editor/proceduralPanel.inl"
#endif

namespace {
    bool sameVoxelSettings(const core::GlobalVoxelSettings& a,
                           const core::GlobalVoxelSettings& b) {
        return a.worldMin.x == b.worldMin.x && a.worldMin.y == b.worldMin.y && a.worldMin.z == b.worldMin.z
            && a.worldMax.x == b.worldMax.x && a.worldMax.y == b.worldMax.y && a.worldMax.z == b.worldMax.z
            && a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
            && a.heightmapUri        == b.heightmapUri
            && a.heightmapWidth      == b.heightmapWidth
            && a.heightmapHeight     == b.heightmapHeight
            && a.terrainHeightMetres == b.terrainHeightMetres;
    }

    ImVec4 rgba(int r, int g, int b, float a = 1.0f) {
        return ImVec4(static_cast<float>(r) / 255.0f,
                      static_cast<float>(g) / 255.0f,
                      static_cast<float>(b) / 255.0f,
                      a);
    }

    const ImVec4 kShadow    = rgba(10, 11, 13);
    const ImVec4 kSurface0  = rgba(23, 24, 28);
    const ImVec4 kSurface1  = rgba(30, 32, 37);
    const ImVec4 kSurface2  = rgba(41, 44, 51);
    const ImVec4 kSurface3  = rgba(55, 60, 69);
    const ImVec4 kBorder    = rgba(9, 10, 12);
    const ImVec4 kText      = rgba(214, 217, 221);
    const ImVec4 kTextDim   = rgba(112, 118, 127);
    const ImVec4 kAccent    = rgba(61, 127, 193);
    const ImVec4 kAccentDim = rgba(45, 84, 125);

    ImVec4 withAlpha(const ImVec4& c, float a) { return ImVec4(c.x, c.y, c.z, a); }

    void installEditorFont() {
        ImGuiIO& io = ImGui::GetIO();

        char windowsDir[MAX_PATH] = {};
        if (GetWindowsDirectoryA(windowsDir, MAX_PATH) != 0) {
            const std::string fontPath = std::string(windowsDir) + "\\Fonts\\segoeui.ttf";

            const DWORD attributes = GetFileAttributesA(fontPath.c_str());
            const bool exists = attributes != INVALID_FILE_ATTRIBUTES
                             && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;

            if (exists && io.Fonts->AddFontFromFileTTF(fontPath.c_str(), 16.0f) != nullptr) {
                return;
            }
        }

        LOG_WARN("[Editor] Segoe UI not available; falling back to the built-in ImGui font.");
        io.Fonts->AddFontDefault();
    }
}

namespace editor {
    std::array<bool*,20> EditorUI::workspaceFlags() {
        auto& w=viewportPanel.workspace;
        return {&w.showLayers,&w.showFields,&w.showSculpt,&w.showPaint,&w.showInspection,&w.captions,
                &showDetails,&showOutliner,&showConsole,&showStatistics,&showViewportSettings,&showWorldSettings,
                &showLighting,&showCameraPanel,&showGeometryCache,&showDensityCache,&showMaterials,&showProfiler,
                &showContentBrowser,&showPickerPanel};
    }

    void EditorUI::initialize(core::EngineContext* ctx,
                              EditorScene* editorScene,
                              EditorUndo* undoHistory,
                              core::AssetManager* assetManager,
                              core::MaterialLibrary* materialLibrary,
                              ThumbnailCache* thumbnailCache,
                              EditorCamera* viewportCamera,
                              const std::string& contentRoot, bool useUserKeymap,
                              bool useGraphicsProfile) {
        context = ctx;
        scene   = editorScene;
        undo    = undoHistory;

        persistMotion=useGraphicsProfile;
        auto& shutter=core::motion;
        shutter=persistMotion ? loadMotion(graphicsProfile()) : core::MotionSettings{};
        shutter.enabled=core::graphicsOption("ISOLITH_MOTION_BLUR",shutter.enabled,0,1)!=0;
        shutter.angle=int(core::graphicsOption("ISOLITH_SHUTTER_ANGLE",shutter.angle,0,360));
        shutter.radius=int(core::graphicsOption("ISOLITH_MOTION_RADIUS",shutter.radius,1,64));
        shutter.samples=int(core::graphicsOption("ISOLITH_MOTION_SAMPLES",shutter.samples,4,32));
        shutter.fps=int(core::graphicsOption("ISOLITH_SHUTTER_FPS",shutter.fps,24,120));

        const auto evaluation = core::graphicsOption("ISOLITH_GEO_EVAL", 2, 0, 1);
        lighting::modePreference.initialize(wave6::settings, graphicsProfile(), useGraphicsProfile,
            evaluation == 2 ? std::optional<bool>{} : std::optional<bool>{evaluation != 0});
        LOG_INFO("[Lighting] viewport mode source={}", lighting::modePreference.fromEnvironment()
                 ? "ISOLITH_GEO_EVAL" : wave6::settings.editorEvaluation.has_value() ? "graphics.json" : "material recipe");

#ifdef VOXEL_DX12_ONLY
        // Extend the existing ini. ImGui retains docking IDs for closed windows.
        // Missing keys leave the previous user layout and defaults intact.
        ImGuiSettingsHandler h{};
        h.TypeName="Isolith";
        h.TypeHash=ImHashStr(h.TypeName);
        h.UserData=this;
        h.ReadOpenFn=[](ImGuiContext*,ImGuiSettingsHandler* handler,const char* name)->void* {
            return std::strcmp(name,"Workspace")==0 ? handler->UserData : nullptr;
        };
        h.ReadLineFn=[](ImGuiContext*,ImGuiSettingsHandler*,void* entry,const char* line) {
            auto& ui=*static_cast<EditorUI*>(entry);
            ui.procedural.read(line);
            if(std::strncmp(line,"Placer=",7)==0) ui.viewportPanel.placerOpen=line[7]=='1';
            auto flags=ui.workspaceFlags();
            if(std::strncmp(line,"Panels=",7)==0 && std::strlen(line+7)==flags.size()) {
                for(size_t i=0;i<flags.size();++i)
                    if(line[i+7]=='0' || line[i+7]=='1') *flags[i]=line[i+7]=='1';
            }
            if(!ui.terrain) return;
            try {
                if(std::strncmp(line,"Sculpt=",7)==0) ui.terrain->restoreWorkspace(false,line+7);
                if(std::strncmp(line,"Paint=",6)==0) ui.terrain->restoreWorkspace(true,line+6);
            } catch(const std::exception& e) { LOG_WARN("[Workspace] Ignoring invalid settings: {}",e.what()); }
        };
        h.WriteAllFn=[](ImGuiContext*,ImGuiSettingsHandler* handler,ImGuiTextBuffer* buffer) {
            auto& ui=*static_cast<EditorUI*>(handler->UserData);
            buffer->append("[Isolith][Workspace]\nPanels=");
            for(auto* flag:ui.workspaceFlags()) buffer->append(*flag ? "1" : "0");
            ui.procedural.write(buffer);
            buffer->append(ui.viewportPanel.placerOpen ? "\nPlacer=1" : "\nPlacer=0");
            if(ui.terrain) {
                buffer->append("\nSculpt=");
                buffer->append(ui.terrain->workspaceState(false).c_str());
                buffer->append("\nPaint=");
                buffer->append(ui.terrain->workspaceState(true).c_str());
            }
            buffer->append("\n\n");
        };
        ImGui::AddSettingsHandler(&h);
#endif
        installEditorFont();
        applyTheme();

        if (kProceduralEditor) {
            grid.enabled = false;
            showGeometryCache = showStatistics = false;
            showContentBrowser = core::graphicsOption("ISOLITH_GEO_DIRECT",0,0,1) ||
                core::graphicsOption("ISOLITH_MATERIAL_EDITOR",0,0,1) ||
                core::graphicsOption("ISOLITH_MATERIAL_DEMO",0,0,1) ||
                core::graphicsOption("ISOLITH_MATERIAL_STRESS",0,0,2000);
            showConsole = false;
            showWorldSettings = false;
            showViewportSettings = false;
            showCameraPanel = false;
        }
        assetBrowser.initialize(assetManager, materialLibrary, thumbnailCache, contentRoot);
        // Scripted gesture tests always use the published defaults. They
        // must never execute a user's remapped file commands or save a profile.
        if (useUserKeymap) {
            keymapPath = EditorShortcuts::userProfilePath();
            std::error_code ec;
            if ((std::filesystem::exists(keymapPath, ec) || ec) && !keyboard.loadProfile(keymapPath))
                LOG_WARN("[Editor] {}", keyboard.profileMessage());
        }
        sceneHierarchy.initialize(keyboard, editorScene, undoHistory, assetManager, materialLibrary, ctx,
                                  thumbnailCache, viewportCamera);
        viewportPanel.initialize(keyboard, editorScene, undoHistory);
        sceneHierarchy.splines.initialize(editorScene, undoHistory, viewportCamera, sceneHierarchy.modelQuery, keyboard);
        viewportPanel.setSplineEditor(&sceneHierarchy.splines);
        cameraPanel.initialize(viewportCamera);
    }

    void EditorUI::applyTheme() {
        ImGuiStyle& style = ImGui::GetStyle();

        style.WindowPadding     = ImVec2(8.0f, 8.0f);
        style.FramePadding      = ImVec2(8.0f, 4.0f);
        style.CellPadding       = ImVec2(6.0f, 4.0f);
        style.ItemSpacing       = ImVec2(8.0f, 5.0f);
        style.ItemInnerSpacing  = ImVec2(6.0f, 4.0f);
        style.IndentSpacing     = 20.0f;
        style.ScrollbarSize     = 12.0f;
        style.GrabMinSize       = 10.0f;

        style.WindowBorderSize  = 1.0f;
        style.ChildBorderSize   = 1.0f;
        style.PopupBorderSize   = 1.0f;
        style.FrameBorderSize   = 1.0f;
        style.TabBorderSize     = 0.0f;
        style.TabBarBorderSize  = 1.0f;
        style.TabBarOverlineSize = 2.0f;
        style.DockingSeparatorSize = 2.0f;

        style.WindowRounding    = 0.0f;
        style.ChildRounding     = 0.0f;
        style.FrameRounding     = 2.0f;
        style.PopupRounding     = 2.0f;
        style.ScrollbarRounding = 2.0f;
        style.GrabRounding      = 2.0f;
        style.TabRounding       = 2.0f;

        style.WindowTitleAlign  = ImVec2(0.0f, 0.5f);
        style.ButtonTextAlign   = ImVec2(0.5f, 0.5f);
        style.SelectableTextAlign = ImVec2(0.0f, 0.5f);
        style.WindowMenuButtonPosition = ImGuiDir_None;
        style.SeparatorTextBorderSize  = 1.0f;

        style.AntiAliasedLines     = true;
        style.AntiAliasedLinesUseTex = true;
        style.AntiAliasedFill      = true;

        ImVec4* colors = style.Colors;

        colors[ImGuiCol_Text]                 = kText;
        colors[ImGuiCol_TextDisabled]         = kTextDim;
        colors[ImGuiCol_TextSelectedBg]       = withAlpha(kAccent, 0.45f);
        colors[ImGuiCol_TextLink]             = kAccent;

        colors[ImGuiCol_WindowBg]             = kSurface0;
        colors[ImGuiCol_ChildBg]              = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_PopupBg]              = rgba(26, 28, 33, 0.98f);
        colors[ImGuiCol_Border]               = kBorder;
        colors[ImGuiCol_BorderShadow]         = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

        colors[ImGuiCol_FrameBg]              = kSurface1;
        colors[ImGuiCol_FrameBgHovered]       = kSurface2;
        colors[ImGuiCol_FrameBgActive]        = kSurface3;

        colors[ImGuiCol_TitleBg]              = kShadow;
        colors[ImGuiCol_TitleBgActive]        = kShadow;
        colors[ImGuiCol_TitleBgCollapsed]     = kShadow;
        colors[ImGuiCol_MenuBarBg]            = kShadow;

        colors[ImGuiCol_ScrollbarBg]          = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_ScrollbarGrab]        = kSurface2;
        colors[ImGuiCol_ScrollbarGrabHovered] = kSurface3;
        colors[ImGuiCol_ScrollbarGrabActive]  = kAccentDim;

        colors[ImGuiCol_CheckMark]            = kAccent;
        colors[ImGuiCol_SliderGrab]           = kAccentDim;
        colors[ImGuiCol_SliderGrabActive]     = kAccent;

        colors[ImGuiCol_Button]               = kSurface1;
        colors[ImGuiCol_ButtonHovered]        = kSurface2;
        colors[ImGuiCol_ButtonActive]         = kSurface3;

        colors[ImGuiCol_Header]               = withAlpha(kAccent, 0.35f);
        colors[ImGuiCol_HeaderHovered]        = withAlpha(kAccent, 0.50f);
        colors[ImGuiCol_HeaderActive]         = withAlpha(kAccent, 0.70f);

        colors[ImGuiCol_Separator]            = kBorder;
        colors[ImGuiCol_SeparatorHovered]     = kAccentDim;
        colors[ImGuiCol_SeparatorActive]      = kAccent;

        colors[ImGuiCol_ResizeGrip]           = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_ResizeGripHovered]    = withAlpha(kAccent, 0.5f);
        colors[ImGuiCol_ResizeGripActive]     = kAccent;

        colors[ImGuiCol_Tab]                  = kShadow;
        colors[ImGuiCol_TabHovered]           = kSurface2;
        colors[ImGuiCol_TabSelected]          = kSurface0;
        colors[ImGuiCol_TabSelectedOverline]  = kAccent;
        colors[ImGuiCol_TabDimmed]            = kShadow;
        colors[ImGuiCol_TabDimmedSelected]    = kSurface1;
        colors[ImGuiCol_TabDimmedSelectedOverline] = withAlpha(kAccent, 0.35f);

        colors[ImGuiCol_DockingPreview]       = withAlpha(kAccent, 0.60f);
        colors[ImGuiCol_DockingEmptyBg]       = kShadow;

        colors[ImGuiCol_PlotLines]            = kTextDim;
        colors[ImGuiCol_PlotLinesHovered]     = kAccent;
        colors[ImGuiCol_PlotHistogram]        = kAccentDim;
        colors[ImGuiCol_PlotHistogramHovered] = kAccent;

        colors[ImGuiCol_TableHeaderBg]        = kSurface1;
        colors[ImGuiCol_TableBorderStrong]    = kBorder;
        colors[ImGuiCol_TableBorderLight]     = rgba(36, 38, 44);
        colors[ImGuiCol_TableRowBg]           = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_TableRowBgAlt]        = ImVec4(1.0f, 1.0f, 1.0f, 0.02f);

        colors[ImGuiCol_DragDropTarget]       = kAccent;
        colors[ImGuiCol_NavCursor]            = kAccent;
        colors[ImGuiCol_NavWindowingHighlight] = withAlpha(kText, 0.70f);
        colors[ImGuiCol_NavWindowingDimBg]    = ImVec4(0.0f, 0.0f, 0.0f, 0.45f);
        colors[ImGuiCol_ModalWindowDimBg]     = ImVec4(0.0f, 0.0f, 0.0f, 0.55f);
    }

    void EditorUI::render(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection, EditorContext input) {
        if (scene && scene->pollFileTask() && undo) undo->clear();
#ifdef ENGINE_EDITOR

        ImGuizmo::BeginFrame();
#endif

        auto& w=viewportPanel.workspace;
        // A private layout replay exercises the actual dock builder, child
        // windows and tab switches without writing normal editor preferences.
        const int sample=collection::replay();
        if(sample==38 || sample==68 || sample==94 || sample==126 || sample==278) layoutResetRequested=true;
        drawDockHost();
        // Docking restores the previous keyboard-focused tab on rebuild.
        // Focus only the scripted tab at each switch, like a real click.
        if(sample) {
            auto visit=[&](const char* name,int first,int last) {
                if(sample<first || sample>last) return;
                if(sample==first) ImGui::SetWindowFocus(name);
                bool selectTab=true;
                Workspace::reveal(name,selectTab);
            };
            visit("Voxel Fields",8,37);
            visit("Voxel Fields",42,67);
            visit("Voxel Fields",72,93);
            visit("Terrain Layers",98,125);
            visit("Sculpt Layers",128,157);
            visit("World Outliner",158,187);
            visit(AssetBrowser::title,188,217);
            visit("Voxel Fields",282,305);
        }
        Workspace::reveal("Sculpt Brushes",w.revealSculpt);
        Workspace::reveal("Paint Brushes",w.revealPaint);
        Workspace::reveal("Placer",viewportPanel.revealPlacer);
        Workspace::reveal("Inspection",w.revealInspection);
        Workspace::reveal("Voxel Fields",w.revealFields);
        Workspace::reveal("Sculpt Layers",w.revealLayers);
        if(w.revealDetails) {
            showDetails=true;
            Workspace::reveal("Details",w.revealDetails);
        }
        if(w.focusViewport) {
            ImGui::SetWindowFocus("Viewport");
            w.focusViewport=false;
        }

#ifdef ENGINE_EDITOR
        viewportPanel.setManipulationEnabled(currentMode == EditorMode::Edit);
#else
        viewportPanel.setManipulationEnabled(false);
#endif

        viewportPanel.setDebugMaxLod(liveCascades());

        if (viewportPanel.isPickMode() && !gridHiddenForPicker) {
            gridHiddenForPicker     = true;
            gridEnabledBeforePicker = grid.enabled;
            grid.enabled            = false;
        } else if (!viewportPanel.isPickMode() && gridHiddenForPicker) {
            gridHiddenForPicker = false;
            grid.enabled        = gridEnabledBeforePicker;
        }

        viewportPanel.setTraceStatus(context && context->queryGeometryTrace
                                         ? context->queryGeometryTrace()
                                         : core::GeometryTraceStatus{});

        if (scene) sceneHierarchy.modelQuery.poll(*scene,currentMode == EditorMode::Edit);
#ifdef VOXEL_DX12_ONLY
        if(scene && camera && currentMode==EditorMode::Edit)
            viewportPanel.boxGizmo.focusTerrain(*scene,sceneHierarchy.modelQuery,*camera);
#endif
        viewportPanel.draw(sceneTexture, view, projection);

        routeTraceRequests();

        drawVoxelizeConfirm();

        const auto before=scene ? scene->selection() : entt::null;
        if (showOutliner) sceneHierarchy.drawOutliner(&showOutliner);
        if(std::exchange(sceneHierarchy.clearedOutliner,false)) viewportPanel.clearPrimary();
        else if(scene && scene->selection()!=before) {
            if(scene->hasSelection()) viewportPanel.inspectWorld();
            else viewportPanel.clearPrimary();
        }
        w.frameDetails=w.details;
#ifdef VOXEL_DX12_ONLY
        if(scene) procedural.draw(*scene,terrain,viewportPanel,assetBrowser,grass,currentMode==EditorMode::Edit && !input.busy);
        if(scene && camera) procedural.updateBand(*scene,*camera,sceneHierarchy.modelQuery.capture);
#endif
        if(showDetails && w.frameDetails==DetailsKind::Object) sceneHierarchy.drawInspector(&showDetails);
        if (sceneHierarchy.splines.active()) {
            if(terrain) terrain->controller().enterSpline();
            viewportPanel.setPickMode(false);
        }
        if (showContentBrowser)   assetBrowser.draw(&showContentBrowser);
        if (showConsole)          drawConsole();
        if (showStatistics)       drawStatistics();
        if (showViewportSettings) drawViewportSettings();
        if (showWorldSettings)    drawWorldSettings();
        if (showLighting && scene) lighting::drawPanel(*scene, showLighting);
        if (showStreamingMetrics) drawStreamingMetrics();
        if (showGeometryCache)    drawGeometryCache();
        if (showCacheTreemap)     drawCacheTreemapWindow();
        if (showDensityCache)     drawDensityCache();
        if (showMaterials)        drawMaterials();
#ifdef ISOLITH_GRAPH_RUNTIME
        sg::drawGraphPanel();
        if (sg::takeGraphAssetChange()) assetBrowser.rescan();
#endif
        if (showBitstreamCache)   drawBitstreamCache();
        if (showCameraPanel)      cameraPanel.draw(&showCameraPanel);
        if (showPickerPanel)      pickerPanel.draw(&showPickerPanel, keyboard);
        toroidalPanel.render();
        toroidal2d.render();
        if (showProfiler)         profilerPanel.draw(&showProfiler);
        if (showDemoWindow)       ImGui::ShowDemoWindow(&showDemoWindow);

        input.captured = showEditorSettings && keyboard.drawSettings(showEditorSettings, keymapPath, [this] {
            if (!context || !context->device) return;
            auto& device = *context->device;
            bool enabled = device.getSettings().vsync;
            ImGui::SeparatorText("Viewport lighting");
            lighting::drawMode();
            ImGui::SeparatorText("Graphics");
            if (ImGui::Checkbox("VSync", &enabled)) {
                device.setVsync(enabled);
                if (!keymapPath.empty()) {
                    graphicsSaveFailed = !saveVsync(graphicsProfile(), enabled);
                    if (graphicsSaveFailed) LOG_WARN("[Editor] Unable to save graphics.json");
                }
            }
            ImGui::SetItemTooltip("Synchronize presentation with the display refresh. Turning this off may cause tearing.");
            ImGui::SameLine();
            ImGui::TextDisabled("%s", enabled ? "Synchronized" : device.tearingActive()
                ? "Uncapped, tearing allowed" : "Interval zero, tearing unavailable");
            if (const auto* overrideValue = std::getenv("ISOLITH_VSYNC"); overrideValue && *overrideValue)
                ImGui::TextDisabled("ISOLITH_VSYNC=%s overrides the saved preference at startup.", overrideValue);
            if (graphicsSaveFailed)
                ImGui::TextColored(ImVec4(1,.65f,.32f,1), "VSync changed for this session. Could not save graphics.json.");
            auto& shutter=core::motion;
            bool saveShutter=ImGui::Checkbox("Motion blur",&shutter.enabled);
            ImGui::SetItemTooltip("Full lighting only. Excludes guides, brush controls and UI.");
            if(shutter.enabled) {
                auto control=[&](const char* label,int& value,int lo,int hi,const char* format){
                    ImGui::SliderInt(label,&value,lo,hi,format,ImGuiSliderFlags_AlwaysClamp);
                    saveShutter |= ImGui::IsItemDeactivatedAfterEdit();
                };
                control("Shutter angle",shutter.angle,0,360,"%d deg");
                control("Exposure reference",shutter.fps,24,120,"%d fps");
                control("Blur radius limit",shutter.radius,1,64,"%d px");
                control("Motion samples",shutter.samples,4,32,"%d");
                ImGui::TextDisabled("%.2f ms exposure at any rendering rate",1000.0*shutter.angle/(360*shutter.fps));
            }
            if(saveShutter && persistMotion) motionSaveFailed=!saveMotion(graphicsProfile(),shutter);
            if(motionSaveFailed)
                ImGui::TextColored(ImVec4(1,.65f,.32f,1), "Motion blur changed for this session. Could not save graphics.json.");
#ifdef VOXEL_DX12_ONLY
            ImGui::SeparatorText("Grass material");
            drawGrassControls(grass);
#endif
        });
        routeShortcuts(input);
    }

    void EditorUI::routeTraceRequests() {
        TraceUiRequest request;
        if (!viewportPanel.consumeTraceRequest(request)) return;
        if (!context) return;

        using Kind = TraceUiRequest::Kind;
        switch (request.kind) {
        case Kind::StartRecording:
            if (context->cmdBeginGeometryTrace) context->cmdBeginGeometryTrace(request.path);
            break;
        case Kind::StopRecording:
            if (context->cmdEndGeometryTrace) context->cmdEndGeometryTrace();
            break;
        case Kind::SetRecordOnStartup:
            if (context->cmdSetRecordTraceOnStartup) {
                context->cmdSetRecordTraceOnStartup(request.flag);
            }
            break;
        case Kind::LoadReplay:
            if (context->cmdLoadTraceReplay) context->cmdLoadTraceReplay(request.path);
            break;
        case Kind::CloseReplay:
            if (context->cmdCloseTraceReplay) context->cmdCloseTraceReplay();
            break;
        case Kind::SetReplayPlaying:
            if (context->cmdSetTraceReplayPlaying) {
                context->cmdSetTraceReplayPlaying(request.flag);
            }
            break;
        case Kind::SeekReplay:
            if (context->cmdSeekTraceReplay) context->cmdSeekTraceReplay(request.frame);
            break;
        case Kind::SetReplaySpeed:
            if (context->cmdSetTraceReplaySpeed) context->cmdSetTraceReplaySpeed(request.speed);
            break;
        case Kind::None:
            break;
        }
    }

    void EditorUI::routeShortcuts(EditorContext input) {
        const auto& view = viewportPanel.state();
        input.viewport = view.focused && view.isVisible();
        input.hovered = view.hovered;
        input.outliner = showOutliner && sceneHierarchy.isOutlinerFocused();
        input.editing = currentMode == EditorMode::Edit;
        input.sculpt = viewportPanel.isSculptMode();
        if (viewportPanel.isFieldMode()) {
            input.brushReady = terrain && terrain->brushReady();
            input.tool = "Paint";
        }
        input.sculptAvailable = viewportPanel.canSculpt();
        input.paintAvailable = kProceduralEditor && input.sculptAvailable;
        input.picking = viewportPanel.isPickMode();
        if (!input.sculpt)
            input.tool = input.picking ? "Picker" : sceneHierarchy.splines.active() ? "Spline" : "";
        if(viewportPanel.editMode()==ViewportPanel::Mode::Placer) input.tool="Placer";
        input.hasSelection = viewportPanel.workspace.details==DetailsKind::Object && scene && scene->hasSelection();
        input.canUndo = undo && undo->canUndo();
        input.canRedo = undo && undo->canRedo();
#ifdef VOXEL_DX12_ONLY
        if(procedural.ownsHistory()) {
            input.canUndo=procedural.canHistory(false);
            input.canRedo=procedural.canHistory(true);
        }
#endif
#ifdef ISOLITH_GRAPH_RUNTIME
        // Local graph history and selection own edit shortcuts while focused.
        input.captured |= sg::graphPanelFocused();
#endif
        input.canPlay = !kProceduralEditor;
        input.captured |= viewportPanel.manipulating() || sceneHierarchy.splines.dragging() ||
            (view.gizmoActive && (ImGui::IsMouseDown(0) || ImGui::IsMouseReleased(0))) || (scene && scene->fileBusy());
        static const bool trace = std::getenv("ISOLITH_TRACE_INPUT") != nullptr;
        static unsigned traceBudget = 16384;
        const auto previous = keyboard.pressId();
        const bool held = keyboard.strokeDown();
        const auto timestamp = std::chrono::steady_clock::now();
        const auto sampled = keyboard.poll(input);
        if (trace && traceBudget && (previous != keyboard.pressId() || held)) {
            --traceBudget;
            const auto& io = ImGui::GetIO();
            const auto* owner = GImGui->ActiveIdWindow;
            const bool down = keyboard.strokeDown();
            const bool cancelled = keyboard.isTriggered(EditorAction::Cancel);
            const char* action = nullptr;
            for (const auto& cmd : keyboard.table())
                if (keyboard.isTriggered(cmd.action)) { action=cmd.id.c_str(); break; }
            const char* reason = sampled.focusLost ? "focus" : sampled.captured ? "capture" :
                keyboard.modalActive() ? "modal" : !sampled.editing ? "mode" :
                sampled.navigating ? "navigation" : !sampled.hovered ? "outside" :
                cancelled ? "cancel" : down ? "owned" : held ? "released" :
                action ? "command" : !sampled.sculpt ? "tool" : !sampled.brushReady ? "target" :
                sampled.busy ? "busy" : "unbound";
            if (previous != keyboard.pressId())
                LOG_INFO("[SculptPress] press={} frame={} time_us={} focus={} hovered={} owner={} active={} "
                         "captured={} modifiers={} lmb={} reason={}",keyboard.pressId(),sampled.frame,
                         std::chrono::duration_cast<std::chrono::microseconds>(timestamp.time_since_epoch()).count(),
                         sampled.viewport,sampled.hovered,owner ? owner->ID : 0,GImGui->ActiveId,
                         sampled.captured,io.KeyMods,io.MouseDown[0],reason);
            LOG_INFO("[SculptRoute] frame={} held={} down={} invert={} smooth={} reason={} action={}",
                     sampled.frame,held,down,keyboard.active(EditorAction::Invert),
                     keyboard.active(EditorAction::TemporarySmooth),reason,action ? action : "none");
        }
        if (menuHistory != EditorAction::None) {
            keyboard.invoke(menuHistory, input);
            menuHistory = EditorAction::None;
        }
#ifdef VOXEL_DX12_ONLY
        if(procedural.ownsHistory() && scene) {
            if(keyboard.consume(EditorAction::Undo)) procedural.history(false,*scene);
            if(keyboard.consume(EditorAction::Redo)) procedural.history(true,*scene);
        }
#endif
        if (keyboard.consume(EditorAction::Settings)) {
            showEditorSettings = true;
            ImGui::SetWindowFocus("Editor Settings");
        }
        const bool enteringSpline=keyboard.isTriggered(EditorAction::SplineEdit);
        sceneHierarchy.splines.route();
        if(sceneHierarchy.splines.active()) {
            if(enteringSpline) viewportPanel.inspectWorld();
            else if(viewportPanel.workspace.details!=DetailsKind::Object) sceneHierarchy.splines.finish();
            if(terrain) terrain->controller().enterSpline();
        }
        const bool toggle = keyboard.consume(EditorAction::ToggleObject);
        const bool cycle = keyboard.consume(EditorAction::CycleObject);
        if (keyboard.consume(EditorAction::SelectObject) || toggle || cycle) {
            const auto point=ImGui::GetIO().MousePos, origin=viewportPanel.imageOrigin();
            const auto size=viewportPanel.imageExtent();
            const float x=std::floor(point.x-origin.x)+.5f,y=std::floor(point.y-origin.y)+.5f;
            viewportPanel.inspectWorld();
            sceneHierarchy.selectAt(2*x/size.x-1,1-2*y/size.y,toggle,cycle);
        }
        if (keyboard.consume(EditorAction::Pick)) viewportPanel.pickAtPointer();
        using Mode=ViewportPanel::Mode;
        viewportPanel.temporarySelection(keyboard.active(EditorAction::TemporarySelection));
        // Active captures receive cancellation before this idle transition.
        if (keyboard.consume(EditorAction::SelectMode) ||
            (!held && !input.busy && !keyboard.modalActive() && keyboard.consume(EditorAction::Cancel)))
            viewportPanel.switchMode(Mode::Selection);
#ifdef VOXEL_DX12_ONLY
        if (keyboard.consume(EditorAction::Placer)) viewportPanel.switchMode(Mode::Placer);
#endif
        if (keyboard.consume(EditorAction::Activate)) viewportPanel.setSculptMode(!viewportPanel.sculptEnabled());
#ifdef VOXEL_DX12_ONLY
        if (keyboard.consume(EditorAction::ActivatePaint)) viewportPanel.setFieldMode(!viewportPanel.isFieldMode());
#endif
        if (keyboard.consume(EditorAction::Rename)) sceneHierarchy.renameSelection();

        if (keyboard.consume(EditorAction::NewScene))    newScene();
        if (keyboard.consume(EditorAction::OpenScene))   openScene();
        if (keyboard.consume(EditorAction::SaveScene))   saveScene( false);
        if (keyboard.consume(EditorAction::SaveSceneAs)) saveScene( true);

#ifdef ENGINE_EDITOR
        if (keyboard.consume(EditorAction::TogglePlay)) {
            if (kProceduralEditor) LOG_WARN("[Editor] Play mode requires the CUDA simulation.");
            else modeToggleRequested = true;
        }

        if (keyboard.consume(EditorAction::GizmoTranslate)) viewportPanel.switchMode(Mode::Transform,kGizmoTranslate);
        if (keyboard.consume(EditorAction::GizmoRotate))    viewportPanel.switchMode(Mode::Transform,kGizmoRotate);
        if (keyboard.consume(EditorAction::GizmoScale))     viewportPanel.switchMode(Mode::Transform,kGizmoScale);

        if (keyboard.consume(EditorAction::ToggleGizmoSpace)) {
            viewportPanel.setLocalSpace(!viewportPanel.isLocalSpace());
        }
        if (keyboard.consume(EditorAction::ToggleSnap)) {
            viewportPanel.setSnapEnabled(!viewportPanel.snapEnabled());
        }
#endif
    }

    void EditorUI::drawDockHost() {
        const ImGuiViewport* mainViewport = ImGui::GetMainViewport();

        ImGui::SetNextWindowPos(mainViewport->WorkPos);
        ImGui::SetNextWindowSize(mainViewport->WorkSize);
        ImGui::SetNextWindowViewport(mainViewport->ID);

        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

        const ImGuiWindowFlags hostFlags =
            ImGuiWindowFlags_MenuBar            | ImGuiWindowFlags_NoDocking |
            ImGuiWindowFlags_NoTitleBar         | ImGuiWindowFlags_NoCollapse |
            ImGuiWindowFlags_NoResize           | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
            ImGuiWindowFlags_NoScrollbar        | ImGuiWindowFlags_NoScrollWithMouse;

        ImGui::Begin("##EditorDockHost", nullptr, hostFlags);
        ImGui::PopStyleVar(3);

        drawMenuBar();
#ifdef VOXEL_DX12_ONLY
        if (std::exchange(viewportPanel.exportBox,false)) geometryPanel.inspectBox();
        if (std::exchange(sceneHierarchy.exportMesh,false)) geometryPanel.exportSelection(*scene);
        geometryPanel.draw(*scene, assetBrowser, showContentBrowser);
#endif
        drawToolbar();

        const ImGuiID dockspaceId = ImGui::GetID("EditorDockSpace");

        const float statusBarHeight = ImGui::GetFrameHeight();
        const float reserved = statusBarHeight + ImGui::GetStyle().ItemSpacing.y;

        if (layoutResetRequested || ImGui::DockBuilderGetNode(dockspaceId) == nullptr) {
            layoutResetRequested = false;
            buildDefaultLayout(dockspaceId,
                               ImVec2(mainViewport->WorkSize.x,
                                      mainViewport->WorkSize.y - reserved));
        }

#ifdef VOXEL_DX12_ONLY
        // Upgrade pre-workspace layouts in place. Never overwrite a saved
        // floating window, or replace a user's split tree to add new tabs.
        if (kProceduralEditor && !ImGui::FindWindowByName("Viewport")) {
            auto appendTab=[](const char* name, const char* first, const char* fallback) {
                if (ImGui::FindWindowSettingsByID(ImHashStr(name))) return;
                for (auto anchor : {first,fallback}) {
                    auto* saved=ImGui::FindWindowSettingsByID(ImHashStr(anchor));
                    if (saved && saved->DockId && ImGui::DockBuilderGetNode(saved->DockId)) {
                        ImGui::DockBuilderDockWindow(name,saved->DockId);
                        return;
                    }
                }
            };
            appendTab("Sculpt Layers","World Outliner","Details");
            appendTab("Voxel Fields","World Outliner","Details");
            appendTab("Terrain Layers","Voxel Fields","World Outliner");
            appendTab(AssetBrowser::title,"Content Browser","Console");
            appendTab("Sculpt Brushes","Sculpt","Console");
            appendTab("Paint Brushes","Sculpt Brushes","Console");
            appendTab("Placer","Sculpt Brushes","Console");
            appendTab("Inspection","Sculpt Brushes","Console");
            appendTab("Procedural Materials","Sculpt Brushes","Console");
        }
#endif
        ImGui::DockSpace(dockspaceId, ImVec2(0.0f, -reserved), ImGuiDockNodeFlags_None);

        drawStatusBar();

        ImGui::End();
    }

    void EditorUI::buildDefaultLayout(ImGuiID dockspaceId, const ImVec2& size) {
        ImGui::DockBuilderRemoveNode(dockspaceId);
        ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspaceId, size);

        ImGuiID centre = dockspaceId;
        ImGuiID rightTop = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Right,
                                                       kProceduralEditor ? std::clamp(370.f/size.x,.22f,.295f) : 0.22f, nullptr, &centre);
        const int sample=collection::replay();
        const float fraction=sample==38 ? .80f : sample==94 ? .68f :
                             sample==68 || sample==278 ? .18f : .55f;
        const ImGuiID rightBottom = ImGui::DockBuilderSplitNode(rightTop, ImGuiDir_Down, fraction, nullptr, &rightTop);
        const ImGuiID bottom = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Down,
                                                           kProceduralEditor ? 0.24f : 0.28f, nullptr, &centre);

        if(kProceduralEditor) {
            const ImGuiID left=ImGui::DockBuilderSplitNode(centre,ImGuiDir_Left,
                std::clamp(340.f/(size.x*.72f),.22f,.36f),nullptr,&centre);
            ImGui::DockBuilderDockWindow("Sculpt Brushes",left);
            ImGui::DockBuilderDockWindow("Paint Brushes",left);
            ImGui::DockBuilderDockWindow("Placer",left);
            ImGui::DockBuilderDockWindow("Inspection",left);
            ImGui::DockBuilderDockWindow("Procedural Materials",left);
            ImGui::DockBuilderDockWindow("Sculpt Layers",rightTop);
            ImGui::DockBuilderDockWindow("Voxel Fields",rightTop);
            ImGui::DockBuilderDockWindow("Terrain Layers",rightTop);
        }
        ImGui::DockBuilderDockWindow("Viewport", centre);
        ImGui::DockBuilderDockWindow("World Outliner", rightTop);
        ImGui::DockBuilderDockWindow("Viewport Settings", rightTop);
        ImGui::DockBuilderDockWindow("World Settings", rightTop);
        ImGui::DockBuilderDockWindow("Camera Properties", rightTop);
        ImGui::DockBuilderDockWindow("Picker", bottom);
        ImGui::DockBuilderDockWindow("Details", rightBottom);
        ImGui::DockBuilderDockWindow("Lighting", rightBottom);
        ImGui::DockBuilderDockWindow("Statistics", rightBottom);
        // Preserve the viewport toolbar on a fresh layout. A floating cache
        // window would cover both the spline and collision controls on CUDA.
        ImGui::DockBuilderDockWindow("Geometry Cache", bottom);
        ImGui::DockBuilderDockWindow(AssetBrowser::title, bottom);
        ImGui::DockBuilderDockWindow("Console", bottom);
        ImGui::DockBuilderDockWindow("Performance Profiler", bottom);

        ImGui::DockBuilderFinish(dockspaceId);
    }

    void EditorUI::drawMenuBar() {
        if (!ImGui::BeginMenuBar()) return;

        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New Scene", keyboard.labelFor(EditorAction::NewScene))) newScene();
            if (ImGui::MenuItem("Open Scene...", keyboard.labelFor(EditorAction::OpenScene))) openScene();
            if (ImGui::MenuItem("Save Scene", keyboard.labelFor(EditorAction::SaveScene))) saveScene( false);
            if (ImGui::MenuItem("Save Scene As...", keyboard.labelFor(EditorAction::SaveSceneAs))) saveScene( true);
            ImGui::Separator();
#ifdef VOXEL_DX12_ONLY
            geometryPanel.menu(*scene, assetBrowser);
            ImGui::Separator();
#endif
            if (ImGui::MenuItem("Exit", "Alt+F4")) exitRequested = true;
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            const bool editable = (currentMode == EditorMode::Edit);
            const bool editingTerrain = viewportPanel.brushHistory();
            const auto item = [&](EditorAction action, const char* label, const char* detail, bool available) {
                std::string text = label;
#ifdef VOXEL_DX12_ONLY
                if(procedural.ownsHistory()) {
                    text+=" material edit";
                    if(ImGui::MenuItem(text.c_str(),keyboard.labelFor(action),false,
                       editable && procedural.canHistory(action==EditorAction::Redo))) menuHistory=action;
                    return;
                }
#endif
                if (editingTerrain && viewportPanel.isFieldMode()) text += " field stroke";
                else if (editingTerrain) text += " terrain edit";
                else if (detail) text += std::string(" ") + detail;
                if (ImGui::MenuItem(text.c_str(), keyboard.labelFor(action), false, editable && (editingTerrain || available)))
                    menuHistory = action;
            };
            item(EditorAction::Undo, "Undo", undo ? undo->undoName() : nullptr, undo && undo->canUndo());
            item(EditorAction::Redo, "Redo", undo ? undo->redoName() : nullptr, undo && undo->canRedo());
            ImGui::Separator();
            if (ImGui::MenuItem("Editor Settings...", keyboard.labelFor(EditorAction::Settings), showEditorSettings)) {
                showEditorSettings = true;
                ImGui::SetWindowFocus("Editor Settings");
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Window")) {
            ImGui::MenuItem("World Outliner",    nullptr, &showOutliner);
#ifdef VOXEL_DX12_ONLY
            auto& w=viewportPanel.workspace;
            ImGui::MenuItem("Sculpt Layers", nullptr, &w.showLayers);
            ImGui::MenuItem("Voxel Fields", nullptr, &w.showFields);
            ImGui::MenuItem("Sculpt Brushes", nullptr, &w.showSculpt);
            if(ImGui::MenuItem("Placer",nullptr,&viewportPanel.placerOpen)) viewportPanel.revealPlacer=viewportPanel.placerOpen;
            ImGui::MenuItem("Paint Brushes", nullptr, &w.showPaint);
            ImGui::MenuItem("Inspection", nullptr, &w.showInspection);
            procedural.menu();
            ImGui::MenuItem("Toolbar labels", nullptr, &w.captions);
#endif
            ImGui::MenuItem("Details",           nullptr, &showDetails);
            ImGui::MenuItem(AssetBrowser::title, nullptr, &showContentBrowser);
            ImGui::MenuItem("Console",           nullptr, &showConsole);
            ImGui::MenuItem("Statistics",        nullptr, &showStatistics);
            ImGui::MenuItem("Viewport Settings", nullptr, &showViewportSettings);
            ImGui::MenuItem("World Settings", nullptr, &showWorldSettings);
            ImGui::MenuItem("Lighting", nullptr, &showLighting);
            ImGui::MenuItem("Camera Properties", nullptr, &showCameraPanel);
            ImGui::MenuItem("Geometry Cache", nullptr, &showGeometryCache);
            ImGui::MenuItem("Density Cache", nullptr, &showDensityCache);
            ImGui::MenuItem("Virtual Materials", nullptr, &showMaterials);
#ifdef ISOLITH_GRAPH_RUNTIME
            if (ImGui::MenuItem("Material Graph")) sg::openGraphPanel();
#endif
            if (!kProceduralEditor) {
                ImGui::MenuItem("Picker", nullptr, &showPickerPanel);
                ImGui::MenuItem("Streaming Metrics", nullptr, &showStreamingMetrics);
                ImGui::MenuItem("Geometry Cache Treemap", nullptr, &showCacheTreemap);
                ImGui::MenuItem("Bitstream Cache (L2)", nullptr, &showBitstreamCache);
                ImGui::MenuItem("Toroidal Bitstream Cache", nullptr, toroidalPanel.openFlag());
                ImGui::MenuItem("Toroidal 2D Inspector", nullptr, toroidal2d.openFlag());
            }
            ImGui::Separator();
            ImGui::MenuItem("Performance Profiler", nullptr, &showProfiler);
            ImGui::Separator();
            ImGui::MenuItem("ImGui Demo", nullptr, &showDemoWindow);
            ImGui::Separator();
            if (ImGui::MenuItem("Reset Layout")) {
                layoutResetRequested=true;
                showOutliner=showDetails=true;
                if(kProceduralEditor) {
                    viewportPanel.workspace={};
                    showContentBrowser=true;
#ifdef VOXEL_DX12_ONLY
                    procedural.showLayers=true;
#endif
                    showGeometryCache=showStatistics=showProfiler=showMaterials=showLighting=showConsole=false;
                    showViewportSettings=showCameraPanel=showWorldSettings=false;
                }
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Lighting")) {
            lighting::drawMode(true);
            ImGui::Separator();
            if (ImGui::MenuItem("Lighting panel...")) {
                showLighting = true;
                ImGui::SetWindowFocus("Lighting");
            }
            if (ImGui::MenuItem("Virtual Materials...")) {
                showMaterials = true;
                ImGui::SetWindowFocus("Virtual Materials");
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Help")) {
            if (kProceduralEditor) {
                ImGui::TextUnformatted("DX12 Compute  /  Procedural editing");
                ImGui::Separator();
                ImGui::TextUnformatted("Right drag to look. Hold right and use WASD, Q/E to fly.");
                ImGui::Text("Select visible object    %s", keyboard.labelFor(EditorAction::SelectObject));
                ImGui::Text("Toggle selection    %s", keyboard.labelFor(EditorAction::ToggleObject));
                ImGui::Text("Cycle overlapping shapes    %s", keyboard.labelFor(EditorAction::CycleObject));
                ImGui::Text("Frame selection    %s", keyboard.labelFor(EditorAction::FocusSelection));
                ImGui::TextUnformatted("Use + Add for a new layer or click an empty operator slot.");
                ImGui::TextUnformatted("Change the layer blend in Details to add or subtract a shape.");
                ImGui::Separator();
                ImGui::TextDisabled("Right-click a root procedural layer to voxelize it.");
                ImGui::Text("Sculpt    %s     Paint    %s     Spline points    %s",
                    keyboard.labelFor(EditorAction::Activate),keyboard.labelFor(EditorAction::ActivatePaint),
                    keyboard.labelFor(EditorAction::SplineEdit));
                ImGui::TextDisabled("Both brushes can stay on. The last activated brush receives strokes.");
                ImGui::TextDisabled("Drag a manipulator to transform. Click a selected row to clear it.");
            } else {
                ImGui::MenuItem("Documentation", nullptr, false, false);
            }
            ImGui::Separator();
            ImGui::TextDisabled("Dear ImGui %s", IMGUI_VERSION);
            ImGui::EndMenu();
        }

        ImGui::EndMenuBar();
    }

    void EditorUI::drawToolbar() {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 4.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kShadow);

        const float height = 44.f;
        const bool visible = ImGui::BeginChild("##Toolbar", ImVec2(0.0f, height),
                                               ImGuiChildFlags_None,
                                               ImGuiWindowFlags_HorizontalScrollbar);
        ImGui::PopStyleVar();

        if (visible) {
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{8,8});
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{4,4});
            if (ImGui::Button("New")) newScene();
            ImGui::SetItemTooltip("New scene    %s", keyboard.labelFor(EditorAction::NewScene));
            ImGui::SameLine();
            if (ImGui::Button("Open")) openScene();
            ImGui::SetItemTooltip("Open scene    %s", keyboard.labelFor(EditorAction::OpenScene));
            ImGui::SameLine();
            if (ImGui::Button("Save")) saveScene( false);
            ImGui::SetItemTooltip("Save scene    %s", keyboard.labelFor(EditorAction::SaveScene));

            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

#ifdef VOXEL_DX12_ONLY
            const bool available=terrain && camera && currentMode==EditorMode::Edit &&
                !terrain->busy() && !(scene && scene->fileBusy()) && !keyboard.modalActive() &&
                !viewportPanel.manipulating() && !sceneHierarchy.splines.dragging() && !keyboard.strokeDown() &&
                !ImGui::IsMouseDown(1) && !ImGui::IsMouseDown(2) &&
                !viewportPanel.sectionGizmo.dragging() && !viewportPanel.boxGizmo.dragging();
            ImGui::BeginDisabled(!available);
            using Mode=ViewportPanel::Mode;
            auto tool=[&](const char* title,Mode mode,int operation,EditorAction key,SectionReplay::Widget id) {
                const bool on=viewportPanel.editMode()==mode && !viewportPanel.isPickMode() &&
                    !sceneHierarchy.splines.active() && (!operation || viewportPanel.operation()==operation);
                if(on) {
                    ImGui::PushStyleColor(ImGuiCol_Button,rgba(88,213,205));
                    ImGui::PushStyleColor(ImGuiCol_Text,rgba(10,25,29));
                }
                bool pressed=false;
                if(mode==Mode::Placer) pressed=ImGui::Button(title);
                else {
                    ImGui::PushID(title);
                    pressed=ImGui::Button("##mode",{34,32});
                    auto* draw=ImGui::GetWindowDrawList();
                    const auto o=ImGui::GetItemRectMin();
                    const auto ink=ImGui::GetColorU32(ImGuiCol_Text);
                    auto p=[o](float x,float y){return ImVec2{o.x+x,o.y+y};};
                    auto line=[&](int a,int b,int x,int y){draw->AddLine(p(a,b),p(x,y),ink,1.8f);};
                    if(!operation) {
                        draw->AddTriangleFilled(p(8,5),p(12,25),p(25,17),ink);
                        line(16,18,22,27);
                    } else if(operation==kGizmoTranslate) {
                        line(6,16,28,16); line(17,5,17,27);
                        for(int sign:{-1,1}) {
                            line(6,16,10,16+sign*4); line(28,16,24,16+sign*4);
                            line(17,5,17+sign*4,9); line(17,27,17+sign*4,23);
                        }
                    } else if(operation==kGizmoRotate) {
                        draw->PathArcTo(p(17,16),9,.4f,5.75f,24);
                        draw->PathStroke(ink,0,2);
                        draw->AddTriangleFilled(p(27,14),p(20,12),p(26,6),ink);
                    } else {
                        draw->AddRect(p(7,16),p(17,26),ink,0,0,1.8f);
                        line(15,18,26,7); line(18,7,26,7); line(26,7,26,15);
                    }
                    ImGui::PopID();
                }
                if(pressed) viewportPanel.switchMode(mode,operation);
                if(on) ImGui::PopStyleColor(2);
                sectionReplay().widget(id);
                ImGui::SetItemTooltip("%s    %s",title,keyboard.labelFor(key));
            };
            tool("Selection",Mode::Selection,0,EditorAction::SelectMode,SectionReplay::Selection);
            ImGui::SameLine();
            tool("Move",Mode::Transform,kGizmoTranslate,EditorAction::GizmoTranslate,SectionReplay::Move);
            ImGui::SameLine();
            tool("Rotate",Mode::Transform,kGizmoRotate,EditorAction::GizmoRotate,SectionReplay::Rotate);
            ImGui::SameLine();
            tool("Scale",Mode::Transform,kGizmoScale,EditorAction::GizmoScale,SectionReplay::Scale);
            ImGui::SameLine();
            const bool parameters=viewportPanel.editMode()==Mode::Parameters;
            if(parameters) ImGui::PushStyleColor(ImGuiCol_Button,rgba(24,124,134));
            if(ImGui::Button("##Parameters",{34,32}))
                viewportPanel.switchMode(parameters ? Mode::Selection : Mode::Parameters);
            if(parameters) ImGui::PopStyleColor();
            {
                const auto o=ImGui::GetItemRectMin();
                auto* draw=ImGui::GetWindowDrawList();
                const auto ink=ImGui::GetColorU32(ImGuiCol_Text);
                draw->AddRect({o.x+8,o.y+8},{o.x+26,o.y+24},ink,0,0,1.5f);
                for(float y:{8.f,24.f}) for(float x:{8.f,26.f})
                    draw->AddRectFilled({o.x+x-2.5f,o.y+y-2.5f},{o.x+x+2.5f,o.y+y+2.5f},ink);
                draw->AddCircleFilled({o.x+17,o.y+16},2.7f,IM_COL32(255,196,80,255));
            }
            ImGui::SetItemTooltip("Edit shape parameters\nSelect an unlocked primitive, then drag a handle.\n"
                "Shift resizes both sides. Ctrl keeps box and mesh proportions. Escape cancels.\n"
                "Select a spline for point, tangent and profile handles.");
            ImGui::SameLine();
            const bool sculpt=viewportPanel.sculptEnabled();
            if(sculpt) ImGui::PushStyleColor(ImGuiCol_Button,rgba(166,76,15));
            if(ImGui::Button("Sculpt",{0,32})) viewportPanel.setSculptMode(!sculpt);
            if(sculpt) ImGui::PopStyleColor();
            ImGui::SetItemTooltip("Toggle sculpt    %s\nThe last activated brush receives strokes.",
                                  keyboard.labelFor(EditorAction::Activate));
            sectionReplay().widget(SectionReplay::Brushes);
            ImGui::SameLine();
            tool("Placer",Mode::Placer,0,EditorAction::Placer,SectionReplay::Placer);
            bool wasBrushing=viewportPanel.isSculptMode();
            if(terrain && camera) terrain->toolbar(*camera,viewportPanel,keyboard);
            if(!wasBrushing && viewportPanel.isSculptMode()) sceneHierarchy.splines.finish();
            ImGui::EndDisabled();
#endif
            ImGui::PopStyleVar(2);
            if (scene && scene->fileBusy()) {
                ImGui::SameLine();
                ImGui::TextDisabled("Working on scene file...");
            } else if (scene && !scene->diagnostic().empty()) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Dismiss")) scene->dismissDiagnostic();
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.69f, 0.32f, 1.0f), "%s", scene->diagnostic().c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", scene->diagnostic().c_str());
            }
#if defined(ENGINE_EDITOR) && !defined(VOXEL_DX12_ONLY)
            const bool playing = (currentMode == EditorMode::Play);
            const char* label = playing ? "Stop" : "Play";

            const float buttonWidth = 90.0f;
            const float centred = (ImGui::GetWindowWidth() - buttonWidth) * 0.5f;
            if (centred > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(centred);

            ImGui::PushStyleColor(ImGuiCol_Button,
                                  playing ? ImVec4(0.62f, 0.24f, 0.22f, 1.0f)
                                          : ImVec4(0.20f, 0.46f, 0.26f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                  playing ? ImVec4(0.74f, 0.30f, 0.27f, 1.0f)
                                          : ImVec4(0.25f, 0.56f, 0.32f, 1.0f));

            if (ImGui::Button(label, ImVec2(buttonWidth, 0.0f))) {
                modeToggleRequested = true;
            }
            ImGui::PopStyleColor(2);

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s    %s", playing
                    ? "Stop the simulation and restore the scene as authored"
                    : "Run physics from the current scene state", keyboard.labelFor(EditorAction::TogglePlay));
            }

            if (playing) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.90f, 0.62f, 0.25f, 1.0f), "SIMULATING");
            }
#elif !defined(VOXEL_DX12_ONLY)
            ImGui::TextColored(ImVec4(0.90f, 0.62f, 0.25f, 1.0f), "RUNTIME");
#endif
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    bool EditorUI::consumeModeToggleRequest() {
        if (!modeToggleRequested) return false;

        modeToggleRequested = false;
        return true;
    }

    static bool drawGeology(wave6::Settings& s) {
        constexpr auto clamp=ImGuiSliderFlags_AlwaysClamp;
        auto slider=[&](const char* label,float& v,float limit,float lo=0.f) {
            return ImGui::SliderFloat(label,&v,lo,limit,"%.3f",clamp);
        };
#ifdef VOXEL_DX12_ONLY
        // Explicit material assignments control the ridge selection in bound mode.
        const bool bound=s.preset==0 && !isolith::materials::current().layers.empty();
        ImGui::BeginDisabled(bound);
#endif
        bool bake=ImGui::Checkbox("Reddish Granite on ridges", &s.granite);
#ifdef VOXEL_DX12_ONLY
        ImGui::EndDisabled();
        if(bound) ImGui::TextDisabled("Edit assignments in Terrain Layers");
        else
#endif
        ImGui::TextDisabled("Ridge preset    %s",s.granite?"Reddish Granite":"Sandstone");
        bake |= ImGui::Combo("Distribution",&s.preset,
            "Bound fields\0Rock 07\0Ridge preset\0Talus\0Sand\0Rounded gravel\0");
        bake |= slider("Global tiling",s.tiling,8,1);
        ImGui::TextDisabled("One study unit = %.2f m",128.f/s.tiling);
        const auto* startup=std::getenv("ISOLITH_GEO_GENERATOR");
        const char* generators[]={startup && !std::strcmp(startup,"P7a") ?
            "P7a (startup)" : "P14b (startup)","P14b","P7a"};
        bake |= ImGui::Combo("Generator",&s.generator,generators,3);
        bake |= ImGui::SliderInt("Octave limit",&s.octaves,1,20,"%d",clamp);
        bake |= ImGui::Combo("Finest material LOD",&s.refinement,
            "0   /   16 per geometry voxel\0-1   /   32\0-2   /   64\0-3   /   128\0-4   /   256\0-5   /   512\0");
        bake |= ImGui::InputInt("Site seed",&s.seed);
        constexpr const char* labels[]={"Relief","Warp","Bedding","Infill"};
        for(int i=0;i<4;i++) bake |= slider(labels[i],s.params[i],i==1?1.5f:2.f);
        if(ImGui::TreeNode("Field influence")) {
            const char* fields[]={"Ridge","Talus","Sand","Gravel"};
            for(int i=0;i<4;i++) bake |= slider(fields[i],s.support[i],2);
            ImGui::TreePop();
        }
        if(bake) ++s.source;
        bool changed=bake;
        changed |= ImGui::Checkbox("Screen-space material LOD",&s.automaticLod);
        if(s.automaticLod) {
            changed |= slider("Texels per pixel",s.texelsPerPixel,4,.125f);
            changed |= slider("Material LOD bias",s.lodBias,4,-4);
        }
#ifdef VOXEL_DX12_ONLY
        static const unsigned budgetUs = core::graphicsOption("ISOLITH_GEO_GPU",1,0,1)
            ? core::graphicsOption("ISOLITH_GEO_BUDGET_US",600,0,5000) : 0u;
        if (budgetUs) {
            ImGui::Text("GPU generation target    %u us per frame",budgetUs);
            ImGui::TextDisabled("The controller adjusts the page count automatically.");
        } else
#endif
        {
            changed |= ImGui::SliderInt("Pages per frame",&s.geoBatch,1,65535,"%d",clamp|ImGuiSliderFlags_Logarithmic);
            if(!s.geoBatch) ImGui::TextColored(ImVec4(1,.7f,.2f,1),"Unrestricted diagnostic mode");
        }
        changed |= ImGui::Checkbox("Material normals",&s.normals);
        changed |= slider("Bump strength",s.bump,5);
        if(ImGui::TreeNode("Bump by material")) {
            const char* names[]={"Rock 07",s.granite?"Granite":"Sandstone","Talus","Sand","Gravel"};
            for(int i=0;i<5;i++) changed |= slider(names[i],s.intensity[i],4);
            ImGui::TreePop();
        }
        changed |= slider("Baked AO",s.aoStrength,3);
        changed |= slider("AO radius (m, max 4 steps)",s.aoRadius,16,.01f);
        changed |= ImGui::Combo("AO quality",&s.aoQuality,"Off\0Axial\0Diagonal\0");
        changed |= slider("Preview direct AO",s.aoDirect,1);
#ifdef VOXEL_DX12_ONLY
        if(ImGui::TreeNode("Distant vegetation")) {
            ImGui::BeginDisabled(!s.vegetation);
            changed |= slider("Coverage strength",s.vegetationStrength,8);
            changed |= slider("Footprint variation",s.vegetationVariation,1);
            changed |= ImGui::SliderInt("First material LOD",&s.vegetationLod,0,12,"%d",clamp);
            ImGui::SetItemTooltip("Physical level zero is the finest page in this scene. Contribution fades up over one level.");
            changed |= slider("Transition start (m)",s.vegetationNear,s.vegetationFar-.01f);
            changed |= slider("Transition end (m)",s.vegetationFar,2000,s.vegetationNear+.01f);
            changed |= slider("Boost start LOD",s.vegetationBoostStart,s.vegetationBoostEnd-.1f);
            changed |= slider("Boost end LOD",s.vegetationBoostEnd,12,s.vegetationBoostStart+.1f);
            changed |= slider("Coarse coverage multiplier",s.vegetationBoost,8,1);
            ImGui::SetItemTooltip("Smoothly increase optical coverage between these physical material levels, including Vista and parent fallback.");
            changed |= slider("Grazing angle gain",s.vegetationGrazing,4);
            ImGui::SetItemTooltip("Increase coverage toward silhouettes according to the geometric normal. Zero disables compensation.");
            changed |= ImGui::Combo("Vista Vegetation",&s.vistaMode,"Wave 15.2\0Projected clusters\0Statistical Vista\0");
            ImGui::SetItemTooltip("Use Automatic by material LOD for the full grain hierarchy. Coverage diagnostics retain the original calibration.");
            if(s.vistaMode && ImGui::TreeNode("Ground and canopy")) {
                changed |= slider("Ground occlusion",s.contactAmount,1.0f,0.0f);
                changed |= slider("Contact radius (m)",s.contactRadius,1.0f,0.01f);
                changed |= slider("Contact falloff",s.contactFalloff,5.0f,0.25f);
                changed |= slider("Density response",s.contactDensity,4.0f,0.0f);
                changed |= slider("Cluster influence",s.contactCluster,1.0f,0.0f);
                changed |= slider("Minimum indirect visibility",s.contactFloor,1.0f,0.0f);
                changed |= slider("Canopy occlusion",s.canopyAO,1.0f,0.0f);
                changed |= slider("Roughness variation",s.canopyRough,1.0f,0.0f);
                ImGui::TreePop();
            }
            const int previousStyle=s.vegetationStyle;
            if(ImGui::Combo("Meadow surface",&s.vegetationStyle,
                 "A  Footprints only\0B  Cluster tile\0C  Cluster and grain\0D  Filter rock normals\0E  Full canopy\0"
                "Statistical granules\0Mean and coarse variation\0Automatic by material LOD\0Baked projection\0Reduced projection\0")) {
                if(previousStyle!=s.vegetationStyle) ++s.source;
                changed=true;
            }
            ImGui::SetItemTooltip("Use the launch tile for clusters. Automatic thresholds refer to refinement 5. Material pages blend at both crossovers.");
            changed |= slider("Vegetation influence on exposed soil",s.soilInfluence,1);
            ImGui::SetItemTooltip("Artistic diffuse bleed on uncovered soil only. Zero keeps the physical lighting path unchanged.");
            ImGui::BeginDisabled(s.vegetationStyle==0);
            if(s.vegetationStyle==7) {
                // Only the integer layout boundary changes stored page data.
                // Continuous adjustments inside a band affect shading alone.
                const auto previousFar=std::ceil(s.vegetationFarLod);
                const auto previousExtreme=std::ceil(s.vegetationExtremeLod);
                changed |= slider("Procedural from LOD",s.vegetationFarLod,std::min(11.f,s.vegetationExtremeLod-.5f));
                changed |= slider("Mean variation from LOD",s.vegetationExtremeLod,12,std::max(1.f,s.vegetationFarLod+.5f));
                if(previousFar!=std::ceil(s.vegetationFarLod) || previousExtreme!=std::ceil(s.vegetationExtremeLod))
                    ++s.source;
            }
            changed |= slider("Hue variation",s.hueVariation,1);
            changed |= slider("Cluster variation",s.clusterVariation,1);
            changed |= slider("Albedo variation",s.albedoVariation,1);
            changed |= slider("Vegetation normal strength",s.vegetationMicro,1);
            ImGui::BeginDisabled(s.vegetationStyle<2);
            changed |= slider("Granule size (texels)",s.granuleSize,4,2);
            changed |= slider("Granule intensity",s.granuleIntensity,1);
            ImGui::EndDisabled();
            ImGui::BeginDisabled(s.vegetationStyle<3);
            changed |= slider("Geological detail suppression",s.geologySuppression,1);
            ImGui::EndDisabled();
            ImGui::EndDisabled();
            changed |= slider("Leaf normals",s.vegetationNormal,1);
            changed |= slider("Leaf roughness mix",s.vegetationRough,1);
            ImGui::Combo("Coverage view",&s.vegetationView,
                "Lit\0Coverage\0Underlying geology\0Composited albedo\0Transition\0Eligible surfaces\0Material LOD\0Density\0Footprint alpha\0");
            ImGui::EndDisabled();
            ImGui::TextWrapped("Rebake older Distribution Assets in the inspector. Grass uses analytic coverage. Disable geometric vegetation for a material-only inspection.");
            ImGui::TreePop();
        }
#endif
        ImGui::SeparatorText("Viewport lighting");
        lighting::drawMode();
        if(s.simplifiedLighting()) {
            if(!s.automaticLod) changed |= ImGui::SliderInt("Preview LOD density",&s.density,100,480,"%d",clamp);
            changed |= slider("Light azimuth",s.azimuth,180,-180);
            changed |= slider("Light elevation",s.elevation,90,-90);
            changed |= slider("Ambient",s.ambient,2);
            changed |= slider("Specular",s.specular,1);
        }
        const char* views[]={"Shaded","Albedo","Raw height","Geometric normals","Detail normals",
            "Combined normals","Baked AO","Weights","Cell ID","Palette ID","Residency","Fallback","Clay","Material LOD","Pitch audit RGB",
            "Requested LOD","Resolved LOD","Texels per pixel","Indirection chunks","Parent coverage",
            "Effective mixture","Dominant material","Implicit bedrock","Ridge weight",
            "Talus weight","Sand weight","Gravel weight","Palette code"};
        constexpr int ids[]={0,1,4,16,17,14,6,18,19,20,21,13,22,15,23,24,25,26,27,28,29,30,31,32,33,34,35,36};
        static_assert(IM_ARRAYSIZE(ids)==IM_ARRAYSIZE(views));
        int selected=0;
        for(int i=0;i<IM_ARRAYSIZE(ids);i++) if(s.view==ids[i]) selected=i;
        if(ImGui::Combo("View",&selected,views,IM_ARRAYSIZE(views))) {
            s.view=ids[selected];
            changed=true;
        }
        return changed;
    }

    void EditorUI::drawMaterials() {
        ImGui::SetNextWindowSize({365.f, 484.f}, ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Virtual Materials", &showMaterials)) {
            ImGui::End();
            return;
        }
        auto& s = wave6::settings;
        bool changed = ImGui::Checkbox("Enable materials", &s.enabled);
        ImGui::SameLine();
        ImGui::Checkbox("Decode misses", &s.decode);
        if (!s.decode)
            ImGui::TextDisabled("Frozen cache. Existing bricks remain visible.");
        ImGui::SeparatorText("Geology");
        if(ImGui::Checkbox("Procedural geology", &s.geology)) {
            ++s.source;
            s.view=0;
            changed=true;
        }
        if(s.geology) {
#ifdef VOXEL_DX12_ONLY
            auto stage=[&](const char* label,bool& saved,std::optional<bool>& overrideValue,const char* help) {
                bool value=overrideValue.value_or(saved);
                if(ImGui::Checkbox(label,&value)) {
                    overrideValue.reset();
                    saved=value;
                    ++s.source;
                    changed=true;
                }
                ImGui::SetItemTooltip("%s%s",help,overrideValue?" Startup override active.":"");
            };
            stage("Geological base",s.geologicalBase,s.baseOverride,
                  "Show procedural rock. Disable to inspect coatings and vegetation over neutral gray.");
            stage("Surface Materials",s.surfaceMaterials,s.surfaceOverride,
                  "Bake enabled surface layers. Disable to inspect the substrate without editing masks.");
            changed |= ImGui::Checkbox("Vegetation in terrain materials",&s.vegetation);
            ImGui::SetItemTooltip("Vista material contribution. Near vegetation geometry is independent.");
#endif
            changed |= drawGeology(s);
        }
        else {
        ImGui::SeparatorText("Source");
        ImGui::TextWrapped("%s", s.field.empty() ? "Procedural crystal" : s.field.c_str());
        if (ImGui::Button("Open field...")) {
            const auto path = openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,
                "Open latent field", "Wave 6 field\0*.w6f\0");
            if (!path.empty()) {
                try {
                    material::validateField(path);
                    material::unresolved = false;
                    s.field = std::filesystem::absolute(path).string();
                    ++s.source;
                    changed = true;
                } catch (const std::exception& e) { material::message = e.what(); }
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Use crystal")) {
            s.field.clear();
            material::unresolved = false;
            ++s.source;
            changed = true;
        }
        int level = s.lod-5;
        if (ImGui::Combo("Latent spacing", &level, "LOD5   32 steps\0LOD6   64 steps\0LOD7   128 steps\0")) {
            s.lod = level+5;
            changed = true;
        }
        int layout = s.components==256 ? 1 : 0;
        if (ImGui::Combo("FP16 channels", &layout, "32\0" "256\0")) {
            s.components = layout ? 256 : 32;
            changed = true;
        }
        changed |= ImGui::InputInt("Seed", &s.seed);
        changed |= ImGui::SliderFloat("Latent gain", &s.gain, 0.f, 3.f, "%.2f",
                                      ImGuiSliderFlags_AlwaysClamp);
        ImGui::SeparatorText("Diagnostics");
        changed |= ImGui::Combo("View", &s.view, "Shaded\0Base color\0Roughness\0Microgradient\0"
            "Microheight\0Metallic\0Ambient occlusion\0Coat\0Coat roughness\0Emission\0Transmission\0"
            "Latent color\0Active bricks\0Misses\0Normals\0Material LOD\0");
        }
        if (s.enabled) {
            ImGui::Text("Requested %u    Hits %u", s.requested, s.hits);
            ImGui::Text("Active %u    New %u    Pending %u", s.active, s.generated, s.pending);
            ImGui::TextDisabled("Active payload %.2f MiB", float(s.active)/1024.f);
        }
        if (changed) {
            if (scene) scene->markDirty();
            material::authored = true;
            if (!material::unresolved) material::message = "Unsaved recipe";
        }
        ImGui::Separator();
        ImGui::BeginDisabled(!scene || scene->fileBusy() || scene->currentPath().empty());
        if (ImGui::Button("Save recipe")) material::save(scene->currentPath());
        ImGui::EndDisabled();
        if (scene && scene->currentPath().empty()) ImGui::TextDisabled("Save the scene first.");
        else if (!material::message.empty()) ImGui::TextWrapped("%s", material::message.c_str());
        ImGui::End();
    }

    void EditorUI::newScene() {
        if (!scene) return;
        if (scene->fileBusy()) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before starting a new scene.");
            return;
        }

        scene->clear();
        if (!scene->diagnostic().empty()) return;

        if (undo) undo->clear();

        LOG_INFO("[Editor] New scene.");
    }

    void EditorUI::openScene() {
        if (!scene) return;
        if (scene->fileBusy()) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before opening a scene.");
            return;
        }

        const std::string path = openFileDialog(
            ImGui::GetMainViewport()->PlatformHandleRaw,
            "Open Scene",
            "Scene files\0*.scene\0JSON\0*.json\0All files\0*.*\0");

        if (path.empty()) return;

        scene->beginOpen(path);
    }

    void EditorUI::saveScene(bool forceDialog) {
        if (!scene) return;
        if (scene->fileBusy()) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before saving â€” Play mode moves objects, "
                     "and saving now would overwrite the authored scene with the simulation's output.");
            return;
        }

        std::string path = scene->currentPath();
        if (forceDialog || path.empty()) {
            path = saveFileDialog(
                ImGui::GetMainViewport()->PlatformHandleRaw,
                "Save Scene",
                "Scene files\0*.scene\0JSON\0*.json\0All files\0*.*\0",
                "scene",
                path.empty() ? std::string("Untitled.scene") : path);
        }

        if (path.empty()) return;
        scene->beginSave(path);
    }

    void EditorUI::drawStatusBar() {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kShadow);

        const bool visible = ImGui::BeginChild("##StatusBar",
                                               ImVec2(0.0f, ImGui::GetFrameHeight()),
                                               ImGuiChildFlags_None,
                                               ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            const ViewportState& view = viewportPanel.state();

#ifdef VOXEL_DX12_ONLY
            if(currentMode==EditorMode::Play) ImGui::TextColored(rgba(89,225,207),"Driving");
            else if(terrain && viewportPanel.isSculptMode()) {
                if(viewportPanel.isFieldMode()) {
                    auto d=core::fields::library().get(viewportPanel.brushOwner().paint.target);
                    ImGui::TextColored(rgba(89,225,207),"Paint    %s",!d.id ? "Create or select a voxel field" :
                        d.locked ? "Unlock the field in Voxel Fields" : !d.visible ? "Show the field in Voxel Fields" : d.name.c_str());
                } else ImGui::TextColored(rgba(255,156,80),"Sculpt    %s",terrain->targetLabel().c_str());
            } else
#endif
            ImGui::TextDisabled("%s",currentMode == EditorMode::Play ? "Simulating" :
                viewportPanel.editMode()==ViewportPanel::Mode::Parameters ? "Parameters" :
                viewportPanel.editMode()==ViewportPanel::Mode::Placer ? "Placer" :
                viewportPanel.editMode()==ViewportPanel::Mode::Transform ?
                (viewportPanel.operation()==kGizmoTranslate?"Move":viewportPanel.operation()==kGizmoRotate?"Rotate":"Scale") : "Selection");
            ImGui::SameLine();
            using A=EditorAction;
#ifdef VOXEL_DX12_ONLY
            if(currentMode==EditorMode::Play)
                ImGui::TextDisabled("W/S pedals   A/D steer   Space brake   R recover   C camera   F8 eject   F9 pause   Shift+F5 stop");
            else
#endif
            if(ImGui::IsMouseDown(1) && !keyboard.strokeDown() && !keyboard.modalActive())
                ImGui::TextDisabled("Camera    WASD + QE");
            else if(keyboard.modalActive())
                ImGui::TextDisabled("%s confirm   %s cancel",keyboard.labelFor(A::ConfirmModal),keyboard.labelFor(A::CancelModal));
            else if(viewportPanel.isSculptMode())
                ImGui::TextDisabled("%s radius   %s strength   %s hardness   %s cancel",
                    keyboard.labelFor(A::AdjustRadius),keyboard.labelFor(A::AdjustStrength),
                    keyboard.labelFor(A::AdjustHardness),keyboard.labelFor(A::Cancel));
            else ImGui::TextDisabled("%s select   %s move   %s rotate   %s scale   %s sculpt   %s paint",
                keyboard.labelFor(A::SelectMode),keyboard.labelFor(A::GizmoTranslate),keyboard.labelFor(A::GizmoRotate),
                keyboard.labelFor(A::GizmoScale),keyboard.labelFor(A::Activate),keyboard.labelFor(A::ActivatePaint));

            ImGui::SameLine();
            ImGui::TextDisabled("|");

            ImGui::SameLine();
            if (scene) {
                const std::string& path = scene->currentPath();
                ImGui::TextDisabled("%s%s",
                                    path.empty() ? "Untitled" : path.c_str(),
                                    scene->isDirty() ? " *" : "");
            }

            ImGui::SameLine();
            ImGui::TextDisabled("|");

            ImGui::SameLine();
            if (view.isVisible()) {
                ImGui::TextDisabled("Viewport %ux%u (%.2f:1)",
                                    view.width, view.height,
                                    static_cast<double>(view.aspectRatio()));
            } else {
                ImGui::TextDisabled("Viewport hidden");
            }

            const ImGuiIO& io = ImGui::GetIO();
            char frameInfo[64] = {};
            std::snprintf(frameInfo, sizeof(frameInfo), "%.1f FPS  %.2f ms",
                          static_cast<double>(io.Framerate),
                          io.Framerate > 0.0f ? 1000.0 / static_cast<double>(io.Framerate) : 0.0);

            const float rightAligned = ImGui::GetWindowWidth() - ImGui::CalcTextSize(frameInfo).x - 10.0f;
            ImGui::SameLine();
            if (rightAligned > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(rightAligned);
            ImGui::TextDisabled("%s", frameInfo);
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    void EditorUI::drawConsole() {
        if (ImGui::Begin("Console", &showConsole)) {
            ImGui::TextDisabled("No log sink attached.");
            ImGui::Spacing();
            ImGui::TextWrapped("Engine output currently goes to the spdlog sinks "
                               "configured by core::Logger.");
        }
        ImGui::End();
    }

    void EditorUI::drawVoxelSettings() {
        ImGui::SeparatorText("Voxels");
        ImGui::TextDisabled("Render mode has moved to World Settings.");
    }

    void EditorUI::drawWorldSettings() {
        if (!ImGui::Begin("World Settings", &showWorldSettings)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryVoxelSettings) {
            ImGui::TextDisabled("No voxel world available.");
            ImGui::End();
            return;
        }

        const core::GlobalVoxelSettings live = context->queryVoxelSettings();

        if (kProceduralEditor) {
            ImGui::SeparatorText("Marching Cubes");
            ImGui::Text("Chunks   %u x %u x %u", live.gridX, live.gridY, live.gridZ);
            ImGui::Text("World min   (%.1f, %.1f, %.1f)", live.worldMin.x, live.worldMin.y, live.worldMin.z);
            ImGui::Text("World max   (%.1f, %.1f, %.1f)", live.worldMax.x, live.worldMax.y, live.worldMax.z);
            const float chunkSize = (live.worldMax.x - live.worldMin.x) / live.gridX;
            ImGui::Text("Chunk span   %.3f m", chunkSize);
            ImGui::Text("LOD0 voxel edge   %.4f m", chunkSize / compute::svo::SVO_PAGE_DIM);
            ImGui::Text("Cascades   %u", liveCascades());
            ImGui::TextWrapped("The DX12 editor reads the grid from the scene. The X span sets voxel size on all axes.");
            if (context->queryStreamingStats) {
                const auto status = context->queryStreamingStats();
                ImGui::SeparatorText("Streaming");
                ImGui::Text("Resident pages   %u / %u", status.pagesInUse, status.maxPages);
                ImGui::Text("Requested   %u    Pending   %u", status.desiredChunks, status.pendingLoads);
            }
            ImGui::End();
            return;
        }

        if (!worldDraftSeeded || !sameVoxelSettings(worldDraftBase, live)) {
            worldDraft       = live;
            worldDraftBase   = live;
            worldDraftSeeded = true;
        }

        ImGui::SeparatorText("Representation");

        ImGui::TextDisabled("Marching Cubes surface, LOD-banded and VRAM-budgeted.");

        ImGui::Spacing();
        ImGui::SeparatorText("Grid");

        int chunks[3] = { static_cast<int>(worldDraft.gridX),
                          static_cast<int>(worldDraft.gridY),
                          static_cast<int>(worldDraft.gridZ) };
        if (ImGui::DragInt3("Chunks (X/Y/Z)", chunks, 1.0f,
                            static_cast<int>(core::kVoxelGridMin),
                            static_cast<int>(core::kVoxelGridMax))) {
            worldDraft.gridX = static_cast<uint32_t>(std::clamp(chunks[0], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
            worldDraft.gridY = static_cast<uint32_t>(std::clamp(chunks[1], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
            worldDraft.gridZ = static_cast<uint32_t>(std::clamp(chunks[2], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
        }

        ImGui::DragFloat3("World min (m)", &worldDraft.worldMin.x, 1.0f, -100000.0f, 100000.0f, "%.1f");
        ImGui::DragFloat3("World max (m)", &worldDraft.worldMax.x, 1.0f, -100000.0f, 100000.0f, "%.1f");

        ImGui::Spacing();
        ImGui::SeparatorText("Resolution");

        const uint32_t pageDim = compute::svo::SVO_PAGE_DIM;
        const float spanX = worldDraft.worldMax.x - worldDraft.worldMin.x;
        const float spanY = worldDraft.worldMax.y - worldDraft.worldMin.y;
        const float spanZ = worldDraft.worldMax.z - worldDraft.worldMin.z;

        const uint32_t voxelsX = worldDraft.gridX * pageDim;
        const uint32_t voxelsY = worldDraft.gridY * pageDim;
        const uint32_t voxelsZ = worldDraft.gridZ * pageDim;

        ImGui::Text("LOD0 voxels: %u x %u x %u", voxelsX, voxelsY, voxelsZ);
        ImGui::Text("Voxel size:  %.3f x %.3f x %.3f m",
                    voxelsX ? spanX / voxelsX : 0.0f,
                    voxelsY ? spanY / voxelsY : 0.0f,
                    voxelsZ ? spanZ / voxelsZ : 0.0f);
        ImGui::TextDisabled("Page %u^3, %u LOD cascades - fixed by the compute kernels.",
                            pageDim, compute::svo::SVO_MAX_LODS);

        ImGui::Spacing();
        ImGui::SeparatorText("Streaming");

        core::GlobalVoxelSettings streaming = live;
        bool streamingEdited = false;

        streamingEdited |= ImGui::Checkbox("Radial prefetch", &streaming.streamingEnabled);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "The PUSH half of streaming: a sphere around the camera, queued at low\n"
                "priority so a camera that spins finds its geometry already read.\n\n"
                "Turning it off does NOT turn streaming off. Anything the renderer\n"
                "actually asks for is pulled on demand at high priority regardless of\n"
                "this switch and regardless of the radius -- which is the fix for a world\n"
                "bigger than the radius having no way to reach its own far field.");
        }

        ImGui::BeginDisabled(!streaming.streamingEnabled);
        streamingEdited |= ImGui::SliderFloat("Radius", &streaming.streamingRadius,
                                              core::kStreamingRadiusMin, core::kStreamingRadiusMax,
                                              "%.0f m");
        streamingEdited |= ImGui::SliderFloat("Evict margin", &streaming.streamingEvictMargin,
                                              core::kStreamingEvictMarginMin, core::kStreamingEvictMarginMax,
                                              "%.0f m");
        ImGui::EndDisabled();

        if (streamingEdited && context->cmdApplyVoxelSettings) {
            context->cmdApplyVoxelSettings(streaming);

            worldDraft.streamingEnabled     = streaming.streamingEnabled;
            worldDraft.streamingRadius      = streaming.streamingRadius;
            worldDraft.streamingEvictMargin = streaming.streamingEvictMargin;
        }

        if (context->queryStreamingStats) {
            const core::VoxelStreamingStatus status = context->queryStreamingStats();

            ImGui::Spacing();
            ImGui::Text("Resident chunks: %u  (want %u)", status.residentChunks, status.desiredChunks);
            ImGui::Text("Pages in use:    %u / %u", status.pagesInUse, status.maxPages);

            ImGui::Text("Queued: %u in, %u out", status.pendingLoads, status.pendingEvicts);

            if (status.pagesInUse >= status.maxPages && status.maxPages > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "Page pool full - reduce the radius.");
            }
        }

        ImGui::Spacing();
        ImGui::SeparatorText("Mesh cache");

        int budgetMB = static_cast<int>(worldDraft.meshCacheBudgetMB);
        if (ImGui::SliderInt("VRAM limit", &budgetMB,
                             static_cast<int>(core::kMeshCacheBudgetMinMB),
                             static_cast<int>(core::kMeshCacheBudgetMaxMB),
                             "%d MB",
                             ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            worldDraft.meshCacheBudgetMB = static_cast<uint32_t>(budgetMB);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Total memory for both mesh buffers. Coarser coverage takes priority under pressure.");
        }

        ImGui::SliderFloat("LOD0 distance", &worldDraft.lod0MaxDistance,
                           core::kLodRingDistanceMin, core::kLodRingDistanceMax, "%.0f m",
                           ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Past this, a chunk stops keeping its finest geometry.\n"
                              "Unconditional -- it happens whether or not there is room,\n"
                              "because nothing on screen can resolve it at that range.");
        }

        ImGui::SliderFloat("LOD1 distance", &worldDraft.lod1MaxDistance,
                           core::kLodRingDistanceMin, core::kLodRingDistanceMax, "%.0f m",
                           ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Past this, a chunk keeps LOD2 only.");
        }

        worldDraft.lod1MaxDistance = std::max(worldDraft.lod1MaxDistance,
                                              worldDraft.lod0MaxDistance);

        ImGui::Spacing();
        ImGui::SeparatorText("Base terrain");

        char uriBuffer[512];
        const size_t uriLength = std::min(worldDraft.heightmapUri.size(), sizeof(uriBuffer) - 1);
        std::memcpy(uriBuffer, worldDraft.heightmapUri.c_str(), uriLength);
        uriBuffer[uriLength] = '\0';

        if (ImGui::InputTextWithHint("Heightmap", "(empty - pristine, all-air world)",
                                     uriBuffer, sizeof(uriBuffer))) {
            worldDraft.heightmapUri = uriBuffer;
        }

        ImGui::BeginDisabled(worldDraft.heightmapUri.empty());
        {
            int size[2] = { static_cast<int>(worldDraft.heightmapWidth),
                            static_cast<int>(worldDraft.heightmapHeight) };
            if (ImGui::DragInt2("Heightmap size", size, 1.0f, 1, 16384)) {
                worldDraft.heightmapWidth  = static_cast<uint32_t>(std::max(1, size[0]));
                worldDraft.heightmapHeight = static_cast<uint32_t>(std::max(1, size[1]));
            }
            ImGui::DragFloat("Terrain height", &worldDraft.terrainHeightMetres,
                             1.0f, 1.0f, 10000.0f, "%.0f m");
            ImGui::TextDisabled("Metres of world height the heightmap's full range maps onto,\n"
                                "measured up from World min Y. The space above is build headroom.");
        }
        ImGui::EndDisabled();

        ImGui::Spacing();
        ImGui::Separator();

        const bool dirtyDraft = !sameVoxelSettings(worldDraft, live);

        ImGui::BeginDisabled(!dirtyDraft || !context->cmdApplyVoxelSettings);
        if (ImGui::Button("Apply", ImVec2(120.0f, 0.0f))) {
            context->cmdApplyVoxelSettings(worldDraft);
            worldDraftSeeded = false;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(!dirtyDraft);
        if (ImGui::Button("Revert", ImVec2(120.0f, 0.0f))) {
            worldDraftSeeded = false;
        }
        ImGui::EndDisabled();

        if (dirtyDraft) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.25f, 1.0f),
                               "Unapplied changes. Applying rebuilds the world.");
        }

        ImGui::Spacing();
        ImGui::SeparatorText("Danger zone");

        ImGui::BeginDisabled(!context->cmdClearVoxelWorld);

        ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.55f, 0.18f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.70f, 0.22f, 0.22f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive,  ImVec4(0.45f, 0.14f, 0.14f, 1.0f));

        if (ImGui::Button("Clear Voxel World", ImVec2(-1.0f, 0.0f))) {
            context->cmdClearVoxelWorld();
            LOG_INFO("[Editor] Voxel world cleared from the World Settings panel.");
        }

        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();

        ImGui::TextDisabled("Zeroes the density pools, the page table, every extracted\n"
                            "mesh pool and every indirect draw count -- then re-dispatches\n"
                            "the scene's voxel modifiers into the empty result.\n"
                            "No entity is deleted; the outliner is untouched.");

        ImGui::End();
    }

    void EditorUI::drawViewportSettings() {
        if (ImGui::Begin("Viewport Settings", &showViewportSettings)) {
            if (!kProceduralEditor) drawVoxelSettings();

            ImGui::SeparatorText("Grid");
            ImGui::Checkbox("Show grid", &grid.enabled);

            ImGui::BeginDisabled(!grid.enabled);

            constexpr ImGuiColorEditFlags colorFlags =
                ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf;

            ImGui::ColorEdit4("Minor lines", &grid.minorColor.x, colorFlags);
            ImGui::ColorEdit4("Major lines", &grid.majorColor.x, colorFlags);
            ImGui::ColorEdit4("X axis", &grid.axisXColor.x, colorFlags);
            ImGui::ColorEdit4("Z axis", &grid.axisZColor.x, colorFlags);

            ImGui::Spacing();
            ImGui::SeparatorText("Layout");

            ImGui::DragFloat("Cell size", &grid.cellSize, 0.01f, 0.01f, 1000.0f, "%.2f m");
            ImGui::DragFloat("Major every", &grid.majorEvery, 0.1f, 1.0f, 100.0f, "%.0f cells");
            ImGui::DragFloat("Plane height", &grid.height, 0.01f, -1000.0f, 1000.0f, "%.2f m");

            ImGui::Spacing();
            ImGui::SeparatorText("Lines");

            ImGui::DragFloat("Thickness", &grid.lineThickness, 0.01f, 0.1f, 8.0f, "%.2f px");
            ImGui::DragFloat("Axis thickness", &grid.axisThickness, 0.01f, 0.1f, 12.0f, "%.2f px");
            ImGui::SliderFloat("Opacity", &grid.opacity, 0.0f, 1.0f, "%.2f");

            ImGui::Spacing();
            ImGui::SeparatorText("Distance fade");

            ImGui::DragFloat("Fade start", &grid.fadeStart, 0.5f, 0.0f, 10000.0f, "%.1f m");
            ImGui::DragFloat("Fade end", &grid.fadeEnd, 0.5f, 0.0f, 20000.0f, "%.1f m");
            if (grid.fadeEnd < grid.fadeStart + 1.0f) {
                grid.fadeEnd = grid.fadeStart + 1.0f;
            }

            ImGui::EndDisabled();

            ImGui::Spacing();
            if (ImGui::Button("Reset to defaults", ImVec2(-1.0f, 0.0f))) {
                grid = renderer::GridSettings{};
            }
        }
        ImGui::End();
    }

    void EditorUI::drawGeometryCache() {
        ImGui::SetNextWindowSize(ImVec2(470, 800), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Geometry Cache", &showGeometryCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryGeometryCacheMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("No geometry metrics available.");
            ImGui::End();
            return;
        }

        const core::GeometryCacheMetrics m = context->queryGeometryCacheMetrics();
        if (kProceduralEditor) {
            if (!m.available) {
                ImGui::TextDisabled("Waiting for the first geometry frame.");
            } else if (ImGui::BeginTable("##geometry", 3, ImGuiTableFlags_BordersInnerV
                                                        | ImGuiTableFlags_ScrollX, ImVec2(0, 0),
                                        (std::max)(885.0f, ImGui::GetContentRegionAvail().x))) {
                ImGui::TableSetupColumn("Residency", ImGuiTableColumnFlags_WidthFixed, 205.0f);
                ImGui::TableSetupColumn("Selection", ImGuiTableColumnFlags_WidthFixed, 275.0f);
                ImGui::TableSetupColumn("Display", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::SeparatorText("Streaming");
                ImGui::Text("Requested   %u", m.requestedChunks);
                ImGui::Text("Resident    %u", m.cachedChunks);
                ImGui::Text("Admitted    %u", m.matchedBatch);
                if (ImGui::SmallButton("Density Cache")) showDensityCache = true;
                ImGui::TableNextColumn();
                ImGui::SeparatorText("Selected units by LOD");
                int shown = 0;
                for (uint32_t lod = 0; lod < core::GeometryCacheMetrics::kCascades; ++lod) {
                    if (!m.meshCommands[lod]) continue;
                    if (shown++ % 3 != 0) ImGui::SameLine();
                    float rgb[3] = {};
                    core::pageIdCascadeColour(lod, core::GeometryCacheMetrics::kCascades, rgb);
                    ImGui::TextColored(ImVec4(rgb[0], rgb[1], rgb[2], 1), "L%u", lod);
                    ImGui::SameLine(0, 4);
                    ImGui::Text("%u", m.meshCommands[lod]);
                }
                if (!shown) ImGui::TextDisabled("No units selected");
                ImGui::Text("Vertices   %llu / %u", (unsigned long long)m.liveVertices, m.poolVertices);
                const float fill = m.poolVertices ? static_cast<float>(m.liveVertices) / m.poolVertices : 0.0f;
                ImGui::ProgressBar(fill, ImVec2(-1, ImGui::GetTextLineHeight()));
                ImGui::TableNextColumn();
                drawLodIsolationControls();
                ImGui::EndTable();
            }
            ImGui::End();
            return;
        }
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "The geometry cache is off.");
            ImGui::TextWrapped("It could not share its pools with CUDA at start-up, so the "
                               "per-frame extraction is drawing. See the console for the reason. "
                               "This cannot be turned on without a restart.");
            ImGui::End();
            return;
        }

        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

        ImGui::SeparatorText("Representation");

        if (m.drawingCachedMesh) {
            ImGui::TextDisabled("Drawing: cached mesh blocks (per-frame re-mesh skipped)");
        } else {
            ImGui::TextDisabled("Drawing: cached blocks");
        }

        drawCacheBudget(m);

        ImGui::SeparatorText("This frame");
        ImGui::Text("Chunks cached:  %u", m.cachedChunks);

        bool anyCascadeDrawn = false;
        for (uint32_t lod = 0; lod < core::GeometryCacheMetrics::kCascades; ++lod) {
            if (m.meshCommands[lod] == 0) continue;
            anyCascadeDrawn = true;
            ImGui::Text("LOD%u:  %6u mesh draws %8u verts",
                        lod, m.meshCommands[lod], m.drawnVertices[lod]);
        }
        if (!anyCascadeDrawn) ImGui::TextDisabled("No cascade drew anything this frame.");

        ImGui::SeparatorText("Mesh pool");
        if (m.poolVertices == 0) {
            ImGui::TextDisabled("Not allocated -- the render mode is Cubes.");
        } else {
            ImGui::Text("Vertices: %llu / %u  (%.1f MiB)",
                        static_cast<unsigned long long>(m.reservedVertices), m.poolVertices, mib(m.vertexBytes));
            const float meshFill = static_cast<float>(m.reservedVertices) / static_cast<float>(m.poolVertices);
            ImGui::ProgressBar(meshFill, ImVec2(-1.0f, 0.0f));
            ImGui::Text("Blocks live: %u", m.liveBlocks);

            if (m.liveVertices > 0) {
                const double overhead = static_cast<double>(m.reservedVertices) / static_cast<double>(m.liveVertices);
                ImGui::Text("Size-class overhead: %.2fx", overhead);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Reserved / asked-for. The 1.25x class table measured 1.09x;\n"
                                      "much above that means the table is wrong for this scene.");
                }
            }
        }

        ImGui::SeparatorText("Virtual geometry");

        ImGui::Text("Needed: %u    add: %u    evict: %u    batch: %u (%s)",
                    m.neededChunks, m.additionQueue, m.evictionQueue, m.matchedBatch,
                    m.matchBound);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("One batch per frame. ADD is visible-and-not-resident, EVICT is\n"
                              "resident-and-not-needed, and the two never overlap -- a chunk\n"
                              "that is resident and still needed is in neither.\n\n"
                              "BATCH is the 1:1 zip of the two, and what bounded it:\n"
                              "Additions means the frame asked for everything it wanted,\n"
                              "Supply means it ran out of slots and victims,\n"
                              "Budget means the per-frame cap held it back.");
        }

        ImGui::Text("Requested: %u chunks", m.requestedChunks);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Chunks an edit or a density fault asked for by name, on top of\n"
                              "what the camera can see. They leave this set when every live\n"
                              "cascade of them is resident, or when they bake to nothing.");
        }

        ImGui::Text("Baked: %llu    evicted: %llu",
                    static_cast<unsigned long long>(m.chunksBaked),
                    static_cast<unsigned long long>(m.chunksEvicted));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Evicted counts pages the zip took to fund an addition. It rising\n"
                              "with Baked is the cache working at its ceiling, not a fault --\n"
                              "fine detail is what pays for coarse coverage.");
        }

        if (m.allocFailures > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Allocation failures: %llu",
                               static_cast<unsigned long long>(m.allocFailures));
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A mesh asked for a block the pool could not serve.\n"
                                  "Chunks are missing geometry until something is evicted.");
            }
        }
        if (m.failedRequests > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Allocator refusals: %u (cumulative)", m.failedRequests);
        }

        ImGui::SeparatorText("Maps");
        if (ImGui::Button("Geometry Cache Treemap")) showCacheTreemap = true;
        ImGui::SameLine();
        if (ImGui::Button("Density Cache"))          showDensityCache = true;

        drawLodIsolationControls();

        drawFallbackDebugControls();

        ImGui::End();
    }

    void EditorUI::drawLodIsolationControls() {
        if (!context || !context->queryVoxelDrawLodMask || !context->cmdSetVoxelDrawLodMask) {
            return;
        }

        constexpr uint32_t kCascades = compute::svo::SVO_MAX_LODS;
        constexpr uint32_t kAll      = (1u << kCascades) - 1u;

        const uint32_t mask = context->queryVoxelDrawLodMask() & kAll;

        ImGui::SeparatorText(mask == kAll ? "LOD isolation" : "LOD isolation -- ACTIVE");

        if (mask != kAll) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "The viewport is not showing every cascade.");
        }

        // The colouring mode lives here rather than beside the fallback counters: those
        // are gated on the fallback metrics being available, and "colour the world by the
        // cascade drawn" is the first thing anyone reaches for when a seam looks wrong.
        if (kProceduralEditor && context->queryVoxelMeshDebugMode && context->cmdSetVoxelMeshDebugMode) {
            const auto cascade = static_cast<uint32_t>(renderer::VoxelMeshDebugMode::Cascade);
            bool tint = context->queryVoxelMeshDebugMode() == cascade;
            if (ImGui::Checkbox("Colour by cascade", &tint)) {
                context->cmdSetVoxelMeshDebugMode(tint ? cascade : static_cast<uint32_t>(renderer::VoxelMeshDebugMode::Off));
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Tint each surface by its actual LOD.");
        } else if (context->queryVoxelMeshDebugMode && context->cmdSetVoxelMeshDebugMode) {
            int mode = static_cast<int>(context->queryVoxelMeshDebugMode());
            ImGui::SetNextItemWidth(140.0f);
            if (ImGui::Combo("Colour by", &mode,
                             renderer::kVoxelMeshDebugModeNames,
                             IM_ARRAYSIZE(renderer::kVoxelMeshDebugModeNames))) {
                context->cmdSetVoxelMeshDebugMode(static_cast<uint32_t>(mode));
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Tints the voxel surface in the viewport -- it does NOT replace the\n"
                    "picture, because the question is which parts of what you are looking\n"
                    "at are not the detail you asked for.\n\n"
                    "  Cache class   green  drawn at the cascade the bands asked for\n"
                    "                blue   a baked layer's region, drawn exactly\n"
                    "                yellow->red  a FALLBACK, redder the coarser it is\n"
                    "  Cascade       the shared LOD ramp below -- hot fine, cold coarse --\n"
                    "                by the cascade actually drawn, ignoring why\n\n"
                    "Costs two extra ExecuteIndirects per cascade while on, and nothing\n"
                    "at all while off: the draw lists are already grouped by these classes.");
            }
        }

        // Min/max first: isolating a BAND is what an overlap question usually is, and the
        // two ends of it are the two cascades whose seam is in dispute.
        int lo = static_cast<int>(kCascades), hi = -1;
        for (uint32_t lod = 0; lod < kCascades; ++lod) {
            if ((mask & (1u << lod)) == 0) continue;
            lo = std::min(lo, static_cast<int>(lod));
            hi = std::max(hi, static_cast<int>(lod));
        }
        if (hi < 0) { lo = 0; hi = 0; }

        int range[2] = { lo, hi };
        if (!kProceduralEditor) ImGui::SetNextItemWidth(220.0f);
        if (!kProceduralEditor && ImGui::DragInt2("Band (min/max)", range, 0.1f, 0, static_cast<int>(kCascades) - 1,
                            "L%d", ImGuiSliderFlags_AlwaysClamp)) {
            if (range[1] < range[0]) std::swap(range[0], range[1]);

            uint32_t band = 0;
            for (int lod = range[0]; lod <= range[1]; ++lod) band |= (1u << lod);
            context->cmdSetVoxelDrawLodMask(band);
        }
        if (!kProceduralEditor && ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "Draw only cascades in this band.\n\n"
                "Nothing upstream changes: every cascade is still requested, still\n"
                "resident and still meshed, so what is left on screen is that cascade's\n"
                "REAL coverage -- its extent, its seams, and where it overlaps the one\n"
                "below. A filter that also stopped the requests would show you a\n"
                "different world instead of a slice of this one.");
        }

        // ...and the per-cascade toggles for everything a band cannot say, in the same
        // colours the legend, the Page LODs view and the treemaps use.
        const uint32_t cascades = liveCascades();

        for (uint32_t lod = 0; lod < kCascades; ++lod) {
            if (lod != 0) ImGui::SameLine(0.0f, 3.0f);

            const bool on = (mask & (1u << lod)) != 0;

            float rgb[3] = { 0.5f, 0.5f, 0.5f };
            core::pageIdCascadeColour(lod, cascades, rgb);

            const ImVec4 tint = on ? ImVec4(rgb[0], rgb[1], rgb[2], 1.0f)
                                   : ImVec4(rgb[0] * 0.22f, rgb[1] * 0.22f, rgb[2] * 0.22f, 1.0f);

            ImGui::PushID(static_cast<int>(lod));
            ImGui::PushStyleColor(ImGuiCol_Button, tint);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                  ImVec4(rgb[0], rgb[1], rgb[2], on ? 0.85f : 0.55f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f));
            ImGui::PushStyleColor(ImGuiCol_Text,
                                  on ? ImVec4(0.05f, 0.05f, 0.05f, 1.0f)
                                     : ImVec4(0.75f, 0.75f, 0.75f, 1.0f));

            char label[8];
            snprintf(label, sizeof(label), "%u", lod);

            if (ImGui::Button(label, ImVec2(24.0f, 0.0f))) {
                // Ctrl-click solos. Isolating one cascade is the common case and doing it
                // by unticking ten boxes is ten chances to leave one on.
                context->cmdSetVoxelDrawLodMask(ImGui::GetIO().KeyCtrl ? (1u << lod)
                                                                       : (mask ^ (1u << lod)));
            }

            ImGui::PopStyleColor(4);
            ImGui::PopID();

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("LOD%u -- %s\nClick to toggle, Ctrl+click to solo.",
                                  lod, on ? "drawn" : "hidden");
            }
        }

        if (ImGui::SmallButton("All")) context->cmdSetVoxelDrawLodMask(kAll);
        ImGui::SameLine();
        if (ImGui::SmallButton("None")) context->cmdSetVoxelDrawLodMask(0u);
        ImGui::SameLine();
        ImGui::TextDisabled("mask 0x%03X", mask);
    }

    void EditorUI::drawFallbackDebugControls() {
        if (!context || !context->queryVoxelFallback) return;

        const core::EngineContext::VoxelFallbackMetrics m = context->queryVoxelFallback();
        if (!m.available) return;

        ImGui::SeparatorText("Fallback (rule 4)");

        ImGui::Text("%u exact | %u coarser | %u plugged", m.exactUnits, m.coarserUnits, m.plugUnits);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("`coarser` is a chunk drawn at a cascade its distance did not ask\n"
                              "for, because no finer block exists.\n\n"
                              "`plugged` is rule 4: the chunk's OWN density was missing, so the\n"
                              "mesher read its resident coarse parent instead and produced a\n"
                              "blockier surface confined to this chunk's own cells. It should\n"
                              "rise during a bake storm and fall back to zero as things settle.");
        }

        if (m.holeUnits > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "%u HOLE(S) -- a chunk in a band drew nothing", m.holeUnits);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A chunk in a band that selected no block at any cascade it is\n"
                                  "allowed to draw from. Rule 4 should make this unreachable:\n"
                                  "the mesher plugs a missing chunk from its resident parent, and\n"
                                  "rule 3 promises that parent exists.");
            }
        } else {
            ImGui::TextDisabled("0 holes");
        }

    }

    void EditorUI::drawCacheBudget(const core::GeometryCacheMetrics& metrics) {
        if (!context || !context->queryVoxelMemoryBudget || !context->cmdApplyVoxelMemoryBudget) return;

        const core::VoxelMemoryBudget live = context->queryVoxelMemoryBudget();
        const bool pending = context->queryVoxelMemoryRebuildPending
                           ? context->queryVoxelMemoryRebuildPending() : false;

        if (!cacheBudgetSeeded || cacheBudgetBase != live) {
            cacheBudgetDraft = live;
            cacheBudgetBase  = live;
            cacheBudgetSeeded = true;
        }

        ImGui::SeparatorText("Pool budget");

        const bool meshLive = metrics.poolVertices > 0;

        ImGui::BeginDisabled(pending);

        ImGui::TextDisabled("Mesh pair  %u MiB  (World settings)", live.meshPoolMB*2);

        int cubesMB = static_cast<int>(cacheBudgetDraft.cubesPoolMB);
        ImGui::BeginDisabled(meshLive);
        if (ImGui::SliderInt("Cubes (MB)", &cubesMB,
                             static_cast<int>(core::kVoxelPoolMinMB),
                             static_cast<int>(core::kVoxelPoolMaxMB),
                             "%d MB", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            cacheBudgetDraft.cubesPoolMB = static_cast<uint32_t>(cubesMB);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("VRAM for cached Cubes instances.\n\n"
                              "8 bytes each -- seven and a half times cheaper than a vertex --\n"
                              "so this buys far more chunks per MB than the mesh pool does.%s",
                              meshLive ? "\n\nInactive: the render mode is Mesh." : "");
        }

        int smoothMB = static_cast<int>(cacheBudgetDraft.smoothPoolMB);
        if (ImGui::SliderInt("Smooth pool (MB)", &smoothMB,
                             static_cast<int>(core::kVoxelPoolMinMB),
                             static_cast<int>(core::kVoxelPoolMaxMB),
                             "%d MB", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            cacheBudgetDraft.smoothPoolMB = static_cast<uint32_t>(smoothMB);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("THE PER-FRAME MARCHING CUBES POOL -- not the cache.\n\n"
                              "This is what a SmoothMesh scene is drawn from, and it is the\n"
                              "number a large sphere runs out of: past it the VRAM governor\n"
                              "coarsens distant chunks and then culls them, so the object\n"
                              "looks partly meshed rather than looking like an error.\n\n"
                              "64 bytes per vertex (60 for the vertex, 4 for its index).\n"
                              "Resizing this does NOT drop the cache.");
        }

        int bakes = static_cast<int>(cacheBudgetDraft.maxInFlightBakes);
        if (ImGui::SliderInt("Bakes in flight", &bakes,
                             static_cast<int>(core::kBakeInFlightMin),
                             static_cast<int>(core::kBakeInFlightMax),
                             "%d jobs", ImGuiSliderFlags_AlwaysClamp)) {
            cacheBudgetDraft.maxInFlightBakes = static_cast<uint32_t>(bakes);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("HOW FAST A BACKLOG CLEARS. A job carries up to 32 chunk-LOD\n"
                              "pairs and takes at least two ticks, so this times 32 is what\n"
                              "is resident in the pipeline.\n\n"
                              "2 was the old hardcoded value: about 32 pairs a frame, which\n"
                              "is ~25 seconds against the backlog a streamed world produces.\n\n"
                              "The ceiling that matters is the density arena, not this: %u\n"
                              "jobs of 32 chunks can pin %u slots, and past the arena's\n"
                              "capacity bakes are DEFERRED rather than faster.\n\n"
                              "Applying does NOT drop the cache. It costs one drain.",
                              cacheBudgetDraft.maxInFlightBakes,
                              cacheBudgetDraft.maxInFlightBakes * 32u * 11u);
        }

        const bool dirty = cacheBudgetDraft != live;

        ImGui::BeginDisabled(!dirty);
        if (ImGui::Button("Apply and save")) {
            context->cmdApplyVoxelMemoryBudget(cacheBudgetDraft);
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(!dirty);
        if (ImGui::Button("Revert")) cacheBudgetDraft = live;
        ImGui::EndDisabled();

        ImGui::EndDisabled();

        const bool poolsDirty = cacheBudgetDraft.meshPoolMB   != live.meshPoolMB
                             || cacheBudgetDraft.cubesPoolMB  != live.cubesPoolMB
                             || cacheBudgetDraft.smoothPoolMB != live.smoothPoolMB;

        if (pending) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "Rebuilding on the next frame...");
        } else if (poolsDirty) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Applying REALLOCATES the pool: every cached chunk is dropped and "
                               "re-baked over the following frames.");
        } else if (dirty) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Applying drains the bake stream once. The cache is kept.");
        } else {
            ImGui::TextDisabled("Saved to %s. Applies immediately -- no restart.",
                                core::EngineConfig::defaultPath());
        }

        drawPageFeedbackHistogram();
    }

    void EditorUI::drawPageFeedbackHistogram() {
        if (!context || !context->queryPageFeedbackMetrics) return;

        const core::PageFeedbackMetrics feedback = context->queryPageFeedbackMetrics();
        if (!feedback.available) return;

        ImGui::Separator();
        if (!ImGui::CollapsingHeader("PageID feedback", ImGuiTreeNodeFlags_DefaultOpen)) return;

        bool vistaOnly = !feedback.feedbackDrivesCache;
        if (ImGui::Checkbox("Vista-only mode (Disable PageID Feedback)", &vistaOnly)
            && context->cmdSetPageIdFeedback) {
            context->cmdSetPageIdFeedback(!vistaOnly);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Isolates the vista. Phase 1 ignores the feedback buffer entirely\n"
                              "and the cubic clipmaps become the ONLY thing filling the addition\n"
                              "queue, so a spatial hole can no longer be masked by a screen-space\n"
                              "request for the same chunk.\n"
                              "\n"
                              "This is how you see -- rather than take on faith -- that the\n"
                              "clipmaps surround the camera whatever it is looking at, that\n"
                              "their boundaries telescope without a gap, and that empty space\n"
                              "is never asked for.\n"
                              "\n"
                              "The buffer is still filled and still drawn by the Page IDs view;\n"
                              "what stops is the cache listening to it.");
        }

        ImGui::TextDisabled("this frame: %u chunk(s) from feedback, %u from the vista, "
                            "%u from plugs",
                            feedback.chunksFromFeedback, feedback.chunksFromVista,
                            feedback.chunksFromPlugs);

        ImGui::Separator();

        ImGui::TextDisabled("Draw commands come from the render list: a top-down walk over "
                            "the vista's own units.");

        {
            int mode = static_cast<int>(feedback.renderListMode);
            const bool changed =
                ImGui::RadioButton("Max detail (plug the gaps)", &mode, 0) ||
                (ImGui::SameLine(), ImGui::RadioButton("Seamless (hold the group)", &mode, 1));

            if (changed && context->cmdSetVistaRenderMode) {
                context->cmdSetVistaRenderMode(static_cast<uint32_t>(mode));
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Max detail: split wherever the screen wants finer geometry.\n"
                                  "  A sub-node the cache does not hold is COMMANDED as a plug\n"
                                  "  meshed at its own extent from the nearest coarse data --\n"
                                  "  not covered by drawing the parent, which would overlap the\n"
                                  "  siblings that did arrive. It is a hole until it lands.\n"
                                  "\n"
                                  "Seamless: split only where the whole subtree is resident.\n"
                                  "  A group with one missing sibling draws as a group, so\n"
                                  "  there is never a hole and never an overlap -- the detail\n"
                                  "  simply arrives a frame or two later.");
            }

            ImGui::TextDisabled("%u root(s) -> %u drawn | %u held coarse | %u plug(s) | %u hole(s)",
                                feedback.renderRoots, feedback.renderEmitted,
                                feedback.renderHeldCoarse, feedback.renderPlugs,
                                feedback.renderHoles);
        }

        ImGui::Separator();

        ImGui::Text("%u unique (chunk, LOD) requests last frame", feedback.totalRequests);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("DISTINCT CHUNKS, not screen tiles. A compute pass folds the\n"
                              "per-tile buffer into a unique list before the readback, so this\n"
                              "is a few thousand rather than the ~32,000 tiles of a 1080p frame.\n\n"
                              "Zero while the camera is looking at geometry means the readback\n"
                              "is not arriving.");
        }

        const uint32_t cascades = std::min(
            feedback.liveCascades ? feedback.liveCascades : core::PageFeedbackMetrics::kCascades,
            core::PageFeedbackMetrics::kCascades);

        uint32_t peak = 1;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            peak = std::max(peak, feedback.requestsByLod[lod]);
        }

        for (uint32_t lod = 0; lod < cascades; ++lod) {
            const uint32_t count = feedback.requestsByLod[lod];
            const float fraction = feedback.totalRequests
                                 ? static_cast<float>(count) / static_cast<float>(feedback.totalRequests)
                                 : 0.0f;

            char overlay[64];
            snprintf(overlay, sizeof(overlay), "LOD%u  %u  (%.0f%%)", lod, count, fraction * 100.0f);

            float rgb[3] = {};
            core::pageIdCascadeColour(lod, cascades, rgb);

            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f));
            ImGui::ProgressBar(static_cast<float>(count) / static_cast<float>(peak),
                               ImVec2(-FLT_MIN, 0.0f), overlay);
            ImGui::PopStyleColor();
        }

        const uint64_t looked = feedback.visibleHits + feedback.visibleMisses;
        const double   hitPct = looked ? 100.0 * static_cast<double>(feedback.visibleHits)
                                             / static_cast<double>(looked) : 0.0;
        ImGui::TextDisabled("arena hits %.1f%% (%llu of %llu, cumulative)",
                            hitPct,
                            static_cast<unsigned long long>(feedback.visibleHits),
                            static_cast<unsigned long long>(looked));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Of every request ever reported, the share that named a chunk the\n"
                              "arena was actually holding. A LOW figure is not a fault: a chunk\n"
                              "can be on screen at LOD2 with no density resident at all. ZERO\n"
                              "with a non-zero request count is -- it means the ids do not match\n"
                              "the world, which is what a stale readback after a scene load\n"
                              "looks like.");
        }

        ImGui::TextDisabled("Viewport view mode \"Page IDs\" draws the buffer itself.");
    }

    namespace {
        ImU32 hsvColour(float h, float s, float v, float a) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
            return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        }

        uint32_t hashMix(uint32_t x) {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return x;
        }

        void formatBytes(uint64_t bytes, char* out, size_t cap) {
            if (bytes >= 1024ull * 1024ull) {
                snprintf(out, cap, "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
            } else if (bytes >= 1024ull) {
                snprintf(out, cap, "%.1f KiB", static_cast<double>(bytes) / 1024.0);
            } else {
                snprintf(out, cap, "%llu B", static_cast<unsigned long long>(bytes));
            }
        }

        const char* stateName(core::GeometryCacheState s) {
            switch (s) {
                case core::GeometryCacheState::Empty:    return "Empty";
                case core::GeometryCacheState::Baking:   return "Baking";
                case core::GeometryCacheState::Resident: return "Resident";
                case core::GeometryCacheState::Stale:    return "Stale";
            }
            return "?";
        }

    }

    void EditorUI::drawCacheTreemapWindow() {
        ImGui::SetNextWindowSize(ImVec2(760.0f, 560.0f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Geometry Cache Treemap", &showCacheTreemap)) {
            drawCacheTreemap();
        }
        ImGui::End();
    }

    void EditorUI::drawCacheTreemap() {
        CacheTreemap& tm = cacheTreemap;

        static const char* kColourNames[] = { "LOD", "State", "Chunk" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(CacheTreemap::Colour::Count),
                      "colour mode names out of step with the enum");

        int colourIdx = static_cast<int>(tm.colour);
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("##treemapColour", &colourIdx, kColourNames, IM_ARRAYSIZE(kColourNames))) {
            tm.colour = static_cast<CacheTreemap::Colour>(colourIdx);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("What a cell's hue means.\n\n"
                              "NOT the procedural layer: nothing records which layer a cached\n"
                              "block came from, and most chunks are a composite of the whole\n"
                              "stack. These are things the cache knows about itself.\n\n"
                              "LOD uses the same cascade ramp as the Density Cache grid\n"
                              "and the viewport Page LODs view.");
        }

        ImGui::SameLine();
        ImGui::Checkbox("Group by chunk", &tm.groupByChunk);
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &tm.frozen);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stops re-reading the cache. A live map re-tiles on every\n"
                              "publish, which moves the cell under the cursor away from it --\n"
                              "so studying one block during a bake needs the map to hold still.");
        }

        ImGui::Checkbox("Mesh", &tm.showMesh);

        if (!tm.frozen) {
            if (context && context->queryGeometryCacheBlocks) context->queryGeometryCacheBlocks(tm.blocks);
            else                                             tm.blocks.clear();
        }

        tm.order.clear();
        tm.order.reserve(tm.blocks.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(tm.blocks.size()); ++i) {
            const core::GeometryCacheBlock& b = tm.blocks[i];
            if (b.bytes == 0) continue;
            if (!tm.showMesh) continue;
            tm.order.push_back(i);
        }

        std::sort(tm.order.begin(), tm.order.end(), [&](uint32_t a, uint32_t b) {
            const core::GeometryCacheBlock& ba = tm.blocks[a];
            const core::GeometryCacheBlock& bb = tm.blocks[b];
            if (ba.macroIdx != bb.macroIdx) return ba.macroIdx < bb.macroIdx;
            if (ba.bytes    != bb.bytes)    return ba.bytes > bb.bytes;

            return ba.lod < bb.lod;
        });

        tm.groups.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(tm.order.size()); ) {
            const core::GeometryCacheBlock& head = tm.blocks[tm.order[i]];
            CacheTreemap::Group g;
            g.macroIdx = head.macroIdx;
            g.cx = head.cx; g.cy = head.cy; g.cz = head.cz;
            g.first = i;
            while (i < tm.order.size() && tm.blocks[tm.order[i]].macroIdx == g.macroIdx) {
                g.bytes     += tm.blocks[tm.order[i]].bytes;
                g.usedBytes += tm.blocks[tm.order[i]].usedBytes;
                ++i;
            }
            g.count = i - g.first;
            tm.groups.push_back(g);
        }

        std::sort(tm.groups.begin(), tm.groups.end(),
                  [](const CacheTreemap::Group& a, const CacheTreemap::Group& b) {
                      if (a.bytes != b.bytes) return a.bytes > b.bytes;
                      return a.macroIdx < b.macroIdx;
                  });

        uint64_t totalBytes = 0, totalUsed = 0;
        for (const CacheTreemap::Group& g : tm.groups) { totalBytes += g.bytes; totalUsed += g.usedBytes; }

        char totalText[32], usedText[32];
        formatBytes(totalBytes, totalText, sizeof(totalText));
        formatBytes(totalUsed,  usedText,  sizeof(usedText));
        ImGui::Text("%llu blocks over %llu chunks -- %s reserved, %s used",
                    static_cast<unsigned long long>(tm.order.size()),
                    static_cast<unsigned long long>(tm.groups.size()),
                    totalText, usedText);

        {
            const auto swatch = [](float h, float s, float v, const char* label) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
                ImGui::ColorButton(label, ImVec4(r, g, b, 1.0f),
                                   ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                   | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                   ImVec2(10.0f, 10.0f));
                ImGui::SameLine(0.0f, 4.0f);
                ImGui::TextUnformatted(label);
                ImGui::SameLine(0.0f, 12.0f);
            };

            switch (tm.colour) {
                case CacheTreemap::Colour::Lod: {
                    const uint32_t cascades = liveCascades();
                    for (uint32_t lod = 0; lod < cascades; ++lod) {
                        float rgb[3] = {};
                        core::pageIdCascadeColour(lod, cascades, rgb);

                        char id[16];
                        snprintf(id, sizeof(id), "%u", lod);
                        ImGui::ColorButton(id, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                           | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                           ImVec2(10.0f, 10.0f));
                        ImGui::SameLine(0.0f, 3.0f);
                        ImGui::TextUnformatted(id);
                        ImGui::SameLine(0.0f, 9.0f);
                    }
                    break;
                }
                case CacheTreemap::Colour::State:
                    swatch(0.33f, 0.62f, 0.78f, "Resident");
                    swatch(0.11f, 0.62f, 0.78f, "Stale");
                    swatch(0.58f, 0.62f, 0.78f, "Baking");
                    break;
                case CacheTreemap::Colour::Chunk:
                case CacheTreemap::Colour::Count:
                    break;
            }
            ImGui::TextDisabled(tm.colour == CacheTreemap::Colour::Chunk
                                    ? "one hue per chunk"
                                    : "dim = size-class waste");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Every cell's AREA is its reserved VRAM. The solid part\n"
                                  "filling it from the bottom is what the bake asked for, so\n"
                                  "the dim remainder is what the size class rounded up.");
            }
        }

        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 size = ImGui::GetContentRegionAvail();
        size.x = std::max(size.x, 64.0f);
        size.y = std::max(size.y, 140.0f);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        const TreemapRect bounds{origin.x, origin.y, origin.x + size.x, origin.y + size.y};

        draw->AddRectFilled(ImVec2(bounds.x0, bounds.y0), ImVec2(bounds.x1, bounds.y1),
                            ImGui::GetColorU32(kSurface0));

        ImGui::InvisibleButton("##treemapCanvas", size);
        const bool canvasHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (tm.groups.empty()) {
            draw->AddText(ImVec2(bounds.x0 + 8.0f, bounds.y0 + 8.0f),
                          ImGui::GetColorU32(kTextDim),
                          tm.blocks.empty() ? "Nothing cached." : "Nothing matches the filters.");
            return;
        }

        tm.cells.clear();

        const auto layoutBlocks = [&](uint32_t first, uint32_t count, const TreemapRect& cell,
                                      uint32_t groupIdx) {
            tm.weights.clear();
            tm.weights.reserve(count);
            for (uint32_t k = 0; k < count; ++k) {
                tm.weights.push_back(static_cast<double>(tm.blocks[tm.order[first + k]].bytes));
            }
            squarifiedTreemap(tm.weights, cell, tm.rects);
            for (uint32_t k = 0; k < count; ++k) {
                CacheTreemap::Cell c;
                c.rect  = tm.rects[k];
                c.block = tm.order[first + k];
                c.group = groupIdx;
                tm.cells.push_back(c);
            }
        };

        if (tm.groupByChunk) {
            tm.weights.clear();
            tm.weights.reserve(tm.groups.size());
            for (const CacheTreemap::Group& g : tm.groups) tm.weights.push_back(static_cast<double>(g.bytes));
            squarifiedTreemap(tm.weights, bounds, tm.groupRects);

            for (uint32_t gi = 0; gi < static_cast<uint32_t>(tm.groups.size()); ++gi) {
                const TreemapRect& gr = tm.groupRects[gi];
                const CacheTreemap::Group& g = tm.groups[gi];

                const bool subdivide = g.count > 1 && gr.width() >= 10.0f && gr.height() >= 10.0f;
                if (subdivide) {
                    const TreemapRect inner{gr.x0 + 1.0f, gr.y0 + 1.0f,
                                            std::max(gr.x0 + 1.0f, gr.x1 - 1.0f),
                                            std::max(gr.y0 + 1.0f, gr.y1 - 1.0f)};
                    layoutBlocks(g.first, g.count, inner, gi);
                } else {
                    CacheTreemap::Cell c;
                    c.rect  = gr;
                    c.block = g.count == 1 ? tm.order[g.first] : CacheTreemap::kAggregate;
                    c.group = gi;
                    tm.cells.push_back(c);
                }
            }
        } else {
            std::sort(tm.order.begin(), tm.order.end(), [&](uint32_t a, uint32_t b) {
                const core::GeometryCacheBlock& ba = tm.blocks[a];
                const core::GeometryCacheBlock& bb = tm.blocks[b];
                if (ba.bytes != bb.bytes) return ba.bytes > bb.bytes;
                return ba.macroIdx < bb.macroIdx;
            });
            layoutBlocks(0, static_cast<uint32_t>(tm.order.size()), bounds, 0);
        }

        const auto chunkOf = [&](const CacheTreemap::Cell& c) -> uint32_t {
            return c.block == CacheTreemap::kAggregate ? tm.groups[c.group].macroIdx
                                                       : tm.blocks[c.block].macroIdx;
        };

        const uint32_t treemapCascades = liveCascades();

        const auto colourOf = [&](const CacheTreemap::Cell& c) -> ImU32 {
            const uint32_t h = hashMix(chunkOf(c));
            const float jitter = 0.92f + 0.16f * (static_cast<float>(h & 0xFFu) / 255.0f);

            if (c.block == CacheTreemap::kAggregate) {
                return hsvColour(0.0f, 0.0f, 0.42f * jitter, 1.0f);
            }
            const core::GeometryCacheBlock& b = tm.blocks[c.block];

            float hue = 0.0f, sat = 0.62f, val = 0.78f;
            switch (tm.colour) {
                case CacheTreemap::Colour::Lod: {
                    float rgb[3] = {};
                    core::pageIdCascadeColour(b.lod, treemapCascades, rgb);
                    ImGui::ColorConvertRGBtoHSV(rgb[0], rgb[1], rgb[2], hue, sat, val);
                    break;
                }
                case CacheTreemap::Colour::State:
                    switch (b.state) {
                        case core::GeometryCacheState::Resident: hue = 0.33f; break;
                        case core::GeometryCacheState::Stale:    hue = 0.11f; break;
                        case core::GeometryCacheState::Baking:   hue = 0.58f; break;
                        case core::GeometryCacheState::Empty:    sat = 0.0f;  break;
                    }
                    break;
                case CacheTreemap::Colour::Chunk:
                    hue = static_cast<float>(h & 0xFFFFu) / 65535.0f;
                    sat = 0.55f;
                    break;
                case CacheTreemap::Colour::Count:
                    break;
            }
            return hsvColour(hue, sat, val * jitter, 1.0f);
        };

        const ImU32 edge = ImGui::GetColorU32(withAlpha(kShadow, 0.85f));
        uint32_t hovered = UINT32_MAX;
        uint32_t tooSmall = 0;

        // VIEWPORT -> MEMORY. The cursor names a unit; a cached block names a chunk and a
        // cascade. They meet at the unit's ANCHOR chunk, which is the address the block is
        // filed under -- so this is an equality, not a search.
        const auto isCursorBlock = [&](const CacheTreemap::Cell& c) {
            if (!cursorLink.active) return false;
            if (c.block == CacheTreemap::kAggregate) {
                const CacheTreemap::Group& g = tm.groups[c.group];
                return static_cast<int32_t>(g.cx) == cursorLink.anchorCx
                    && static_cast<int32_t>(g.cy) == cursorLink.anchorCy
                    && static_cast<int32_t>(g.cz) == cursorLink.anchorCz;
            }
            const core::GeometryCacheBlock& b = tm.blocks[c.block];
            return b.lod == cursorLink.lod
                && static_cast<int32_t>(b.cx) == cursorLink.anchorCx
                && static_cast<int32_t>(b.cy) == cursorLink.anchorCy
                && static_cast<int32_t>(b.cz) == cursorLink.anchorCz;
        };

        // The same volume at another cascade: dimmer, because "the cursor's unit is not
        // cached but its parent is" is the single most useful thing this map can say.
        const auto isCursorChunk = [&](const CacheTreemap::Cell& c) {
            if (!cursorLink.active) return false;
            const uint32_t macro = c.block == CacheTreemap::kAggregate
                                 ? tm.groups[c.group].macroIdx
                                 : tm.blocks[c.block].macroIdx;
            return macro == cursorLink.anchorMacro;
        };

        uint32_t cursorCell = UINT32_MAX;

        for (uint32_t ci = 0; ci < static_cast<uint32_t>(tm.cells.size()); ++ci) {
            const CacheTreemap::Cell& c = tm.cells[ci];
            if (c.rect.width() < 1.0f || c.rect.height() < 1.0f) { ++tooSmall; continue; }

            const ImVec2 p0(c.rect.x0, c.rect.y0);
            const ImVec2 p1(c.rect.x1, c.rect.y1);
            const ImU32 fill = colourOf(c);

            const ImU32 dim = (fill & 0x00FFFFFFu) | 0x66000000u;
            draw->AddRectFilled(p0, p1, dim);

            if (c.block != CacheTreemap::kAggregate) {
                const core::GeometryCacheBlock& b = tm.blocks[c.block];
                const double frac = b.bytes ? static_cast<double>(b.usedBytes) / static_cast<double>(b.bytes)
                                            : 1.0;
                const float split = p1.y - (p1.y - p0.y) * static_cast<float>(frac);
                draw->AddRectFilled(ImVec2(p0.x, split), p1, fill);
            } else {
                draw->AddRectFilled(p0, p1, fill);
            }

            if (c.rect.width() >= 3.0f && c.rect.height() >= 3.0f) {
                draw->AddRect(p0, p1, edge);
            }
            if (canvasHovered && c.rect.contains(mouse.x, mouse.y)) hovered = ci;

            if (isCursorChunk(c)) {
                const bool exact = isCursorBlock(c);
                if (exact) cursorCell = ci;

                draw->AddRect(p0, p1,
                              ImGui::GetColorU32(exact ? ImVec4(1.0f, 0.85f, 0.25f, 1.0f)
                                                       : ImVec4(1.0f, 0.85f, 0.25f, 0.35f)),
                              0.0f, 0, exact ? 3.0f : 1.5f);
            }
        }

        if (tm.groupByChunk) {
            const ImU32 groupEdge = ImGui::GetColorU32(withAlpha(kText, 0.22f));
            for (const TreemapRect& gr : tm.groupRects) {
                if (gr.width() < 6.0f || gr.height() < 6.0f) continue;
                draw->AddRect(ImVec2(gr.x0, gr.y0), ImVec2(gr.x1, gr.y1), groupEdge);
            }
        }

        draw->AddRect(ImVec2(bounds.x0, bounds.y0), ImVec2(bounds.x1, bounds.y1),
                      ImGui::GetColorU32(kBorder));

        if (hovered != UINT32_MAX) {
            const CacheTreemap::Cell& c = tm.cells[hovered];
            draw->AddRect(ImVec2(c.rect.x0, c.rect.y0), ImVec2(c.rect.x1, c.rect.y1),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            // MEMORY -> VIEWPORT. A block knows its chunk and its cascade, which is exactly
            // the address the 3D cursor takes. An aggregate cell has no single cascade, so
            // it hands over its first block's -- the largest, which is the one drawn.
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const core::GeometryCacheBlock& picked =
                    tm.blocks[c.block == CacheTreemap::kAggregate
                                  ? tm.order[tm.groups[c.group].first]
                                  : c.block];

                cacheSelection.wanted = true;
                cacheSelection.lod    = picked.lod;
                cacheSelection.cx     = static_cast<int32_t>(picked.cx);
                cacheSelection.cy     = static_cast<int32_t>(picked.cy);
                cacheSelection.cz     = static_cast<int32_t>(picked.cz);
                cacheSelection.source = "Cache Treemap";

                showPickerPanel = true;
            }

            char reserved[32], used[32];
            ImGui::BeginTooltip();

            if (c.block == CacheTreemap::kAggregate) {
                const CacheTreemap::Group& g = tm.groups[c.group];
                formatBytes(g.bytes,     reserved, sizeof(reserved));
                formatBytes(g.usedBytes, used,     sizeof(used));

                ImGui::Text("Chunk (%u, %u, %u)", g.cx, g.cy, g.cz);
                ImGui::TextDisabled("macro #%u", g.macroIdx);
                ImGui::Separator();
                ImGui::Text("%u blocks -- too small to break down here", g.count);
                ImGui::Text("%s reserved, %s used", reserved, used);
                ImGui::TextDisabled("Turn off \"Group by chunk\", or enlarge the panel.");
            } else {
                const core::GeometryCacheBlock& b = tm.blocks[c.block];
                ImGui::Text("Chunk (%u, %u, %u)", b.cx, b.cy, b.cz);
                ImGui::TextDisabled("macro #%u", b.macroIdx);
                ImGui::Separator();

                formatBytes(b.bytes,     reserved, sizeof(reserved));
                formatBytes(b.usedBytes, used,     sizeof(used));

                ImGui::Text("LOD%u  mesh", b.lod);
                ImGui::Text("%u vertices in a %u-vertex class", b.elements, b.capacity);
                ImGui::Text("%s reserved  (%llu B exactly)",
                            reserved, static_cast<unsigned long long>(b.bytes));
                ImGui::Text("%s used  --  %.2fx overhead", used,
                            b.usedBytes ? static_cast<double>(b.bytes) / static_cast<double>(b.usedBytes) : 0.0);
                ImGui::Separator();
                ImGui::Text("State: %s     gen %llu",
                            stateName(b.state), static_cast<unsigned long long>(b.generation));
                if (totalBytes > 0) {
                    ImGui::TextDisabled("%.2f%% of everything cached",
                                        100.0 * static_cast<double>(b.bytes) / static_cast<double>(totalBytes));
                }
            }
            ImGui::Separator();
            ImGui::TextDisabled("Click to put the 3D cursor on this block.");
            ImGui::EndTooltip();
        }

        if (cursorLink.active && cursorCell == UINT32_MAX) {
            char note[160];
            snprintf(note, sizeof(note),
                     "3D cursor: L%u chunk (%d,%d,%d) -- NOT in this cache",
                     cursorLink.lod, cursorLink.anchorCx, cursorLink.anchorCy,
                     cursorLink.anchorCz);
            draw->AddText(ImVec2(bounds.x0 + 5.0f, bounds.y0 + 4.0f),
                          ImGui::GetColorU32(ImVec4(1.0f, 0.85f, 0.25f, 0.95f)), note);
        }

        if (tooSmall > 0) {
            char note[96];
            snprintf(note, sizeof(note), "%u cells below a pixel (area still counted)", tooSmall);
            draw->AddText(ImVec2(bounds.x0 + 5.0f, bounds.y1 - ImGui::GetTextLineHeight() - 4.0f),
                          ImGui::GetColorU32(withAlpha(kText, 0.75f)), note);
        }
    }

    void EditorUI::drawBitstreamCache() {
        ImGui::SetNextWindowSize(ImVec2(660.0f, 560.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Bitstream Cache (L2)", &showBitstreamCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryBitstreamCache) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so there are no layers and no L2.");
            ImGui::End();
            return;
        }

        BitstreamCacheView& bv = bitstreamCache;
        if (!bv.frozen) context->queryBitstreamCache(bv.snapshot);

        const core::BitstreamCacheView& snap = bv.snapshot;

        if (!snap.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "No voxelized layers.");
            ImGui::TextWrapped(
                "L2 holds COMPRESSED sectors for voxelized layers, and this world has none. "
                "That is the normal state for a purely procedural scene: live CSG has no "
                "compressed form worth keeping -- shift 21 measured banking it and got 7 "
                "decodes out of 7,669 -- so its fault-in is a kernel rather than a decode, and "
                "the radius streamer has nothing to fault in here.\n\n"
                "Voxelize a layer (right-click it in the Outliner) and this fills up.");
            ImGui::End();
            return;
        }

        for (const core::BitstreamCacheLayer& L : snap.layers) {
            char stored[32], budget[32], onDisk[32];
            formatBytes(L.storedBytes, stored, sizeof(stored));
            formatBytes(L.budgetBytes, budget, sizeof(budget));
            formatBytes(L.fileBytes,   onDisk, sizeof(onDisk));

            ImGui::SeparatorText(L.name.empty() ? "(unnamed layer)" : L.name.c_str());

            if (L.fileBacked) {
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1.0f),
                                   "On disk: %u sector(s), %s", L.fileSectors, onDisk);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "The layer has a .voxel behind it, so its sectors are WARM: the pool\n"
                        "may drop one and get it back with a read. That is what makes this a\n"
                        "cache and what makes radius streaming bounded.");
                }
            } else {
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                   "In memory only -- never saved");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "No .voxel behind this layer, so every sector it holds is the ONLY\n"
                        "copy of that density and the pool is forbidden to drop one. The\n"
                        "residency can therefore only grow, and it will grow to the whole\n"
                        "layer.\n\n"
                        "Save the scene: the layer is written beside it and its sectors are\n"
                        "re-filed as droppable in the same step.");
                }
            }

            const float used = L.budgetBytes
                             ? (float)((double)L.storedBytes / (double)L.budgetBytes) : 0.0f;
            char overlay[64];
            snprintf(overlay, sizeof(overlay), "%s / %s -- %u sector(s), %u chunk(s)",
                     stored, budget, L.residentSectors, L.residentChunks);
            ImGui::ProgressBar(std::min(used, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay);

            ImGui::TextDisabled("Faults %llu | Evictions %llu | Unpack %llu hit / %llu decode",
                                (unsigned long long)L.sectorFaults,
                                (unsigned long long)L.poolEvictions,
                                (unsigned long long)L.unpackHits,
                                (unsigned long long)L.unpackDecodes);

            ImGui::TextDisabled("VRAM bitstreams %llu hit / %llu upload (%.1f MiB) | %llu chunk(s) skipped on GPU",
                                (unsigned long long)L.bitstreamHits,
                                (unsigned long long)L.bitstreamUploads,
                                L.bitstreamUploadedBytes / (1024.0 * 1024.0),
                                (unsigned long long)L.chunksSkipped);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "The compressed container's own cache, in VRAM, one tier in from the\n"
                    "unpack cache above. A hit is a sector decoded again without the\n"
                    "container crossing the bus a second time.\n\n"
                    "Skipped chunks are the CPU container rewrite that used to happen\n"
                    "instead: the decoder is handed the WHOLE sector and a mask, and the\n"
                    "chunks nobody asked for are never decompressed or written. Uploads\n"
                    "climbing with hits flat means the ring is smaller than the working\n"
                    "set of sectors.");
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Faults are reads off disk into L2; evictions are sectors the budget\n"
                    "dropped. BOTH climbing steadily while the camera moves is the tier\n"
                    "working. Evictions climbing with a stationary camera means the budget\n"
                    "is smaller than one view's worth of sectors.\n\n"
                    "Unpack is the layer's own decode cache, one tier further in: hits\n"
                    "vastly outnumbering decodes means the compositor is walking sectors\n"
                    "in order, which is what a 64-chunk decode is for.");
            }

            if (L.sectorMisses > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "Sector read failures: %llu -- density this layer claims and "
                                   "cannot produce.", (unsigned long long)L.sectorMisses);
            }
        }

        static const char* kColourNames[] = { "Residency", "Layer", "Size" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(BitstreamCacheView::Colour::Count),
                      "colour mode names out of step with the enum");

        ImGui::SeparatorText("Resident sectors, by cascade");

        int colourIdx = static_cast<int>(bv.colour);
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("##l2Colour", &colourIdx, kColourNames, IM_ARRAYSIZE(kColourNames))) {
            bv.colour = static_cast<BitstreamCacheView::Colour>(colourIdx);
        }
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &bv.frozen);

        ImGui::SameLine();
        if (bv.colour == BitstreamCacheView::Colour::Residency) {
            ImGui::TextDisabled("| green = RESIDENT (also unpacked in the density cache), "
                                "blue = PACKED (compressed here and nowhere else)");
        } else if (bv.colour == BitstreamCacheView::Colour::Size) {
            ImGui::TextDisabled("| brighter = more compressed bytes");
        } else {
            ImGui::TextDisabled("| one hue per layer");
        }

        {
            char totalBytes[32];
            formatBytes(snap.totalBytes, totalBytes, sizeof(totalBytes));
            ImGui::Text("%u chunk(s) over %u cascade(s), %s compressed | %u also unpacked (%.0f%%)",
                        snap.totalChunks, (uint32_t)snap.cascades.size(), totalBytes,
                        snap.totalResident,
                        snap.totalChunks
                            ? 100.0 * (double)snap.totalResident / (double)snap.totalChunks
                            : 0.0);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Every rectangle is one CHUNK, sized by its own compressed bytes read\n"
                    "out of its container's table of contents -- not by a sector total\n"
                    "shared out evenly, and not by anything to do with distance.\n\n"
                    "The outer boxes are cascades. A cascade whose box is large is one\n"
                    "spending most of L2's bytes, which at a coarse cascade means the bake\n"
                    "wrote a lot there and at LOD0 is simply what a fine cascade costs.");
            }
        }

        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.x = std::max(avail.x, 64.0f);
        avail.y = std::max(avail.y, 120.0f);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                            ImGui::GetColorU32(kSurface0));
        ImGui::InvisibleButton("##l2Canvas", avail);
        const bool canvasHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (snap.chunks.empty()) {
            draw->AddText(ImVec2(origin.x + 8.0f, origin.y + 8.0f),
                          ImGui::GetColorU32(kTextDim),
                          "No containers resident. Fly towards the layer.");
            draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                          ImGui::GetColorU32(kBorder));
            ImGui::End();
            return;
        }

        // Outer level: one box per cascade, weighted by that cascade's compressed bytes.
        bv.cascadeWeights.resize(snap.cascades.size());
        for (size_t i = 0; i < snap.cascades.size(); ++i) {
            bv.cascadeWeights[i] = (double)std::max<uint64_t>(1, snap.cascades[i].bytes);
        }

        const TreemapRect bounds{ origin.x, origin.y, origin.x + avail.x, origin.y + avail.y };
        squarifiedTreemap(bv.cascadeWeights, bounds, bv.cascadeRects);

        const uint32_t cascadeCount = liveCascades();

        uint32_t hoveredCascade = UINT32_MAX;
        uint32_t hoveredChunk   = UINT32_MAX;
        TreemapRect hoveredRect{};

        uint32_t tooSmall = 0;

        for (size_t c = 0; c < snap.cascades.size(); ++c) {
            const core::BitstreamCacheCascade& cascade = snap.cascades[c];
            const TreemapRect& box = bv.cascadeRects[c];
            if (box.width() < 2.0f || box.height() < 2.0f) continue;

            float lodRgb[3] = { 0.5f, 0.5f, 0.5f };
            core::pageIdCascadeColour(cascade.lod, cascadeCount, lodRgb);

            draw->AddRectFilled(ImVec2(box.x0, box.y0), ImVec2(box.x1, box.y1),
                                ImGui::GetColorU32(ImVec4(lodRgb[0] * 0.18f, lodRgb[1] * 0.18f,
                                                          lodRgb[2] * 0.18f, 1.0f)));

            // Inner level: this cascade's own chunks, inside its own box. Inset so the
            // cascade's border stays readable when its chunks fill it edge to edge.
            const TreemapRect inner{ box.x0 + 2.0f, box.y0 + 16.0f,
                                     std::max(box.x0 + 3.0f, box.x1 - 2.0f),
                                     std::max(box.y0 + 17.0f, box.y1 - 2.0f) };

            if (cascade.count > 0 && inner.width() > 4.0f && inner.height() > 4.0f) {
                bv.weights.resize(cascade.count);
                for (uint32_t k = 0; k < cascade.count; ++k) {
                    bv.weights[k] =
                        (double)std::max(1u, snap.chunks[cascade.first + k].bytes);
                }

                squarifiedTreemap(bv.weights, inner, bv.rects);

                for (uint32_t k = 0; k < cascade.count; ++k) {
                    const core::BitstreamCacheChunk& cell = snap.chunks[cascade.first + k];
                    const TreemapRect& r = bv.rects[k];

                    if (r.width() < 1.0f || r.height() < 1.0f) { ++tooSmall; continue; }

                    ImU32 fill = 0;
                    switch (bv.colour) {
                        case BitstreamCacheView::Colour::Residency:
                            fill = cell.resident
                                 ? hsvColour(0.33f, 0.65f, 0.90f, 1.0f)
                                 : hsvColour(0.58f, 0.55f, 0.55f, 1.0f);
                            break;

                        case BitstreamCacheView::Colour::Layer:
                            fill = hsvColour(std::fmod(0.13f + 0.37f * (float)cell.layer, 1.0f),
                                             0.65f, 0.85f, 1.0f);
                            break;

                        case BitstreamCacheView::Colour::Size: {
                            const float t = std::min(1.0f, (float)cell.bytes / (8.0f * 1024.0f));
                            fill = hsvColour(0.58f, 0.25f + 0.55f * t, 0.45f + 0.45f * t, 1.0f);
                            break;
                        }

                        case BitstreamCacheView::Colour::Count:
                            break;
                    }

                    draw->AddRectFilled(ImVec2(r.x0, r.y0),
                                        ImVec2(std::max(r.x0, r.x1 - 1.0f),
                                               std::max(r.y0, r.y1 - 1.0f)),
                                        fill);

                    if (canvasHovered && r.contains(mouse.x, mouse.y)) {
                        hoveredChunk   = cascade.first + k;
                        hoveredCascade = (uint32_t)c;
                        hoveredRect    = r;
                    }
                }
            }

            draw->AddRect(ImVec2(box.x0, box.y0), ImVec2(box.x1, box.y1),
                          ImGui::GetColorU32(ImVec4(lodRgb[0], lodRgb[1], lodRgb[2], 0.85f)));

            char label[96];
            char cascadeBytes[32];
            formatBytes(cascade.bytes, cascadeBytes, sizeof(cascadeBytes));
            snprintf(label, sizeof(label), "L%u  %s  %u chunk(s)",
                     cascade.lod, cascadeBytes, cascade.chunks);

            draw->AddText(ImVec2(box.x0 + 4.0f, box.y0 + 2.0f),
                          ImGui::GetColorU32(ImVec4(lodRgb[0], lodRgb[1], lodRgb[2], 1.0f)),
                          label);

            if (canvasHovered && hoveredChunk == UINT32_MAX && box.contains(mouse.x, mouse.y)) {
                hoveredCascade = (uint32_t)c;
            }
        }

        draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                      ImGui::GetColorU32(kBorder));

        if (tooSmall > 0) {
            char note[96];
            snprintf(note, sizeof(note), "%u chunk(s) below a pixel (bytes still counted)",
                     tooSmall);
            draw->AddText(ImVec2(origin.x + 5.0f, origin.y + avail.y - ImGui::GetTextLineHeight() - 4.0f),
                          ImGui::GetColorU32(withAlpha(kText, 0.75f)), note);
        }

        if (hoveredChunk != UINT32_MAX) {
            const core::BitstreamCacheChunk& cell = snap.chunks[hoveredChunk];

            draw->AddRect(ImVec2(hoveredRect.x0, hoveredRect.y0),
                          ImVec2(hoveredRect.x1 - 1.0f, hoveredRect.y1 - 1.0f),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            char bytes[32];
            formatBytes(cell.bytes, bytes, sizeof(bytes));

            ImGui::BeginTooltip();
            ImGui::Text("LOD%u unit (%u, %u, %u)", cell.lod, cell.ux, cell.uy, cell.uz);
            if (cell.layer < snap.layers.size()) {
                ImGui::TextDisabled("%s", snap.layers[cell.layer].name.c_str());
            }
            ImGui::Separator();
            if (cell.resident) {
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1.0f), "RESIDENT");
                ImGui::TextDisabled("Compressed here AND unpacked in the density cache,\n"
                                    "so it is costing both.");
            } else {
                ImGui::TextColored(ImVec4(0.45f, 0.65f, 0.95f, 1.0f), "PACKED");
                ImGui::TextDisabled("Compressed here and not unpacked. Paging it in costs a\n"
                                    "decode, not a read -- the bytes are already in RAM.");
            }
            ImGui::Separator();
            ImGui::Text("%s compressed", bytes);
            ImGui::Text("Sector %u, index %u in its cascade", cell.sectorIndex, cell.unitIdx);
            ImGui::EndTooltip();
        } else if (hoveredCascade != UINT32_MAX) {
            const core::BitstreamCacheCascade& cascade = snap.cascades[hoveredCascade];

            char bytes[32];
            formatBytes(cascade.bytes, bytes, sizeof(bytes));

            ImGui::BeginTooltip();
            ImGui::Text("Cascade LOD%u", cascade.lod);
            ImGui::Separator();
            ImGui::Text("%u sector(s), %u chunk(s), %s", cascade.sectors, cascade.chunks, bytes);
            ImGui::Text("%u resident, %u packed only",
                        cascade.resident, cascade.chunks - cascade.resident);
            ImGui::Text("%.0f B per chunk on average",
                        cascade.chunks ? (double)cascade.bytes / (double)cascade.chunks : 0.0);
            if (cascade.elidedChunks > 0) {
                char elided[32];
                formatBytes(cascade.elidedBytes, elided, sizeof(elided));
                ImGui::Separator();
                ImGui::TextDisabled("%u smaller chunk(s) not drawn (%s). The view keeps the\n"
                                    "biggest of each cascade; the totals above are complete.",
                                    cascade.elidedChunks, elided);
            }
            ImGui::EndTooltip();
        }

        ImGui::End();
    }

    // Every level draws from the same flat pool, so there is no per-level capacity to
    // show and nothing here has a denominator. The table this replaced drew a progress bar
    // of resident-over-ADDRESSABLE per level, which pinned at 100% for the coarse levels
    // exactly when they were completely resident -- four groups exist at L6, so a healthy
    // L6 read as "4 / 4" and looked like starvation. The one capacity figure in this window
    // is the pool bar above.
    void EditorUI::drawSvoLevels(const core::DensityArenaMetrics& metrics) {
        ImGui::SeparatorText("SVO Levels");

        if (!ImGui::BeginTable("##svoLevels", 6,
                               ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            return;
        }

        ImGui::TableSetupColumn("LOD",      ImGuiTableColumnFlags_WidthFixed, 52.0f);
        ImGui::TableSetupColumn("Resident", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("Covers",   ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Fills",    ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("Blends",   ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("Full",     ImGuiTableColumnFlags_WidthStretch, 0.7f);
        ImGui::TableHeadersRow();

        const uint32_t cascades = metrics.liveCascades ? metrics.liveCascades
                                                       : core::DensityArenaMetrics::kCascades;

        for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
            const core::DensityCascadeResidency& c = metrics.cascade[lod];
            if (!c.live) continue;

            ImGui::TableNextRow();

            ImGui::TableNextColumn();
            {
                float rgb[3] = {};
                core::pageIdCascadeColour(lod, cascades, rgb);

                char swatchId[24];
                snprintf(swatchId, sizeof(swatchId), "##levelSwatch%u", lod);
                ImGui::ColorButton(swatchId, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                   ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                   | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                   ImVec2(10.0f, 10.0f));
                ImGui::SameLine(0.0f, 5.0f);
                ImGui::Text("%u", lod);
            }

            ImGui::TableNextColumn();
            if (c.pinned > 0) ImGui::Text("%u  (%u pinned)", c.inUse, c.pinned);
            else              ImGui::Text("%u", c.inUse);

            ImGui::TableNextColumn();
            if (c.chunksPerGroup > 1) {
                ImGui::Text("%llu grp x%llu",
                            (unsigned long long)c.groups, (unsigned long long)c.chunksPerGroup);
            } else {
                ImGui::Text("%llu chunk", (unsigned long long)c.groups);
            }

            ImGui::TableNextColumn();
            ImGui::Text("%llu", (unsigned long long)c.fills);

            ImGui::TableNextColumn();
            if (lod == 0) {
                ImGui::TextDisabled("--");
            } else if (c.fills > 0 && c.layerBlends == 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "0");
            } else {
                ImGui::Text("%llu", (unsigned long long)c.layerBlends);
            }

            ImGui::TableNextColumn();
            if (c.arenaFull > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.35f, 1.0f),
                                   "%llu", (unsigned long long)c.arenaFull);
            } else {
                ImGui::TextDisabled("0");
            }
        }

        ImGui::EndTable();

        ImGui::TextDisabled("Residency only -- no level has a capacity of its own.");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Every level acquires from the one flat pool above, in the order\n"
                              "the addition queue hands out. A level is never denied a page\n"
                              "because of what level it is; the only pressure is the pool\n"
                              "running out, which is the Full column.\n\n"
                              "Covers says the SCALE: 16 groups at LOD5 is the whole world at\n"
                              "that level, not a budget.\n\n"
                              "Blends: coarse groups a VoxelLayer's own bitstream went into.\n"
                              "Zero with fills climbing, on a scene whose terrain is a baked\n"
                              "layer, means the far field is resident and made of air.");
        }
    }

    uint32_t EditorUI::liveCascades() const {
        if (context && context->queryDensityArenaMetrics) {
            const core::DensityArenaMetrics m = context->queryDensityArenaMetrics();
            if (m.available && m.liveCascades > 0) return m.liveCascades;
        }
        return core::kPageIdPaletteCascades;
    }

    void EditorUI::drawDensityCache() {
        ImGui::SetNextWindowSize(ImVec2(660.0f, 620.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Density Cache", &showDensityCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryDensityArenaMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("No residency metrics available.");
            ImGui::End();
            return;
        }

        const core::DensityArenaMetrics m = context->queryDensityArenaMetrics();
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "The density pager is off.");
            ImGui::TextWrapped("Density is fully resident, so there is no arena to page through. "
                               "This window is about the paged path.");
            ImGui::End();
            return;
        }

        DensityCacheView& dv = densityCache;
        const uint32_t cascades = m.liveCascades ? m.liveCascades
                                                 : core::DensityArenaMetrics::kCascades;

        char poolBytes[32];
        formatBytes(static_cast<uint64_t>(m.slotCount) * m.slotBytes, poolBytes, sizeof(poolBytes));
        ImGui::Text("Unified page pool: %u slots -- %s, %u B each",
                    m.slotCount, poolBytes, m.slotBytes);
        if (!kProceduralEditor && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("ONE flat pool, shared by every level. A LOD2 page covers 4x4x4\n"
                              "chunks of world at a 4x voxel step, and is still 32 KiB -- which\n"
                              "is why one slot serves any level and this pool needs no size\n"
                              "classes, no splitting and no compaction.\n\n"
                              "Nothing is reserved per level. LOD10 can hold slot 0 and LOD0\n"
                              "slot 1; what protects the coarse horizon is the addition\n"
                              "queue's coarse-first order, not a quota. This bar is the only\n"
                              "capacity in the engine.");
        }

        const float used = m.slotCount ? (float)m.slotsInUse / (float)m.slotCount : 0.0f;
        char overlay[64];
        snprintf(overlay, sizeof(overlay), "Resident chunks: %u / %u  (%u free)",
                 m.slotsInUse, m.slotCount, m.freeSlots);
        ImGui::ProgressBar(used, ImVec2(-FLT_MIN, 0.0f), overlay);

        if (!kProceduralEditor) ImGui::Text("Pinned %u", m.pinnedSlots);

        if (m.mipChainsChecked) {
            ImGui::SameLine();
            if (m.brokenMipChains == 0) {
                ImGui::TextDisabled("| Broken mip-chains: 0");
            } else {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "| Broken mip-chains: %u", m.brokenMipChains);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Resident pages whose PARENT is missing. A puller that cannot\n"
                                  "find a chunk climbs to its ancestors, so a gap in that chain\n"
                                  "is a hole nothing above it can fill.\n\n"
                                  "Zero is the only healthy reading. Additions go coarse-to-fine\n"
                                  "and the eviction queue refuses any page with resident\n"
                                  "children, so a non-zero here means one of those two rules\n"
                                  "has been broken rather than that the pool is short.");
            }
        }

        const float ghostShare = m.slotsInUse ? (float)m.ghostSlots / (float)m.slotsInUse : 0.0f;
        if (kProceduralEditor) {
            ImGui::TextDisabled("Marching Cubes samples the positive halo in the density dispatch.");
        } else if (ghostShare > 0.5f) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Ghost neighbours: %u (%.0f%% of what is held)",
                               m.ghostSlots, 100.0f * ghostShare);
        } else {
            ImGui::Text("Ghost neighbours: %u (%.0f%% of what is held)",
                        m.ghostSlots, 100.0f * ghostShare);
        }
        if (!kProceduralEditor && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Slots holding a chunk NOTHING ASKED TO SEE -- faulted in only so\n"
                              "a neighbour's marching cubes could sample one voxel across the\n"
                              "boundary, and deliberately not queued for meshing.\n\n"
                              "A thin rind around whatever is baking is correct. A large share\n"
                              "means the bake's halo is reaching further than the arena can\n"
                              "afford, which is a job-size or arena-size question.\n\n"
                              "Suppressed announcements: %llu -- of which %llu were later\n"
                              "wanted properly and announced after all. The second staying at\n"
                              "zero forever would mean the debt is never paid, which is holes\n"
                              "in the world rather than a saving.",
                              (unsigned long long)m.boundarySampleFaults,
                              (unsigned long long)m.deferredAnnouncements);
        }

        drawDiagnosticsDumpButton();

        static const char* kColourNames[] = { "Cascade", "Status", "Age", "Hold" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(DensityCacheView::Colour::Count),
                      "colour mode names out of step with the enum");

        ImGui::SeparatorText("Slots -- every cascade");
        int colourIdx = static_cast<int>(dv.colour);
        ImGui::SetNextItemWidth(140.0f);
        const int colourCount = IM_ARRAYSIZE(kColourNames) - (kProceduralEditor ? 1 : 0);
        if (ImGui::Combo("##densityColour", &colourIdx, kColourNames, colourCount)) {
            dv.colour = static_cast<DensityCacheView::Colour>(colourIdx);
        }
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &dv.frozen);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stops re-reading the arenas. A bake churns hundreds of slots a\n"
                              "second, so a live grid re-colours under the cursor.");
        }

        if (!dv.frozen) {
            if (context->queryDensityArenaSlots) context->queryDensityArenaSlots(dv.slots);
            else                                 dv.slots.clear();
        }

        const auto swatch = [](float h, float s, float v, const char* label) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
            ImGui::ColorButton(label, ImVec4(r, g, b, 1.0f),
                               ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                               | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                               ImVec2(10.0f, 10.0f));
            ImGui::SameLine(0.0f, 4.0f);
            ImGui::TextUnformatted(label);
            ImGui::SameLine(0.0f, 10.0f);
        };

        switch (dv.colour) {
            case DensityCacheView::Colour::Cascade: {
                for (uint32_t lod = 0; lod < cascades; ++lod) {
                    float rgb[3] = {};
                    core::pageIdCascadeColour(lod, cascades, rgb);

                    char id[16];
                    snprintf(id, sizeof(id), "%u", lod);
                    ImGui::ColorButton(id, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                       ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                       | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                       ImVec2(10.0f, 10.0f));
                    ImGui::SameLine(0.0f, 3.0f);
                    ImGui::TextUnformatted(id);
                    ImGui::SameLine(0.0f, 9.0f);
                }
                swatch(0.0f, 0.0f, 0.20f, "free");
                ImGui::NewLine();
                ImGui::TextDisabled("hot = fine, cold = coarse; free slots stay dark");
                break;
            }
            case DensityCacheView::Colour::Status:
                swatch(0.0f,  0.0f,  0.20f, "free");
                swatch(0.33f, 0.60f, 0.80f, "resident");
                swatch(0.09f, 0.85f, 0.90f, "ghost neighbour");
                swatch(0.58f, 0.65f, 0.85f, "encoding");
                ImGui::NewLine();
                ImGui::TextDisabled("what the slot is doing, not why it cannot be taken");
                break;
            case DensityCacheView::Colour::Age:
                swatch(0.33f, 0.60f, 0.85f, "just used");
                swatch(0.10f, 0.60f, 0.75f, "cold");
                swatch(0.0f,  0.0f,  0.20f, "free");
                ImGui::NewLine();
                ImGui::TextDisabled("the LRU's own ranking -- the cold end is evicted first");
                break;
            case DensityCacheView::Colour::Hold:
                swatch(0.0f,  0.0f,  0.28f, "takeable");
                swatch(0.55f, 0.70f, 0.90f, "pinned");
                swatch(0.80f, 0.55f, 0.85f, "working-set locked");
                swatch(0.02f, 0.75f, 0.85f, "unencoded edit");
                ImGui::NewLine();
                ImGui::TextDisabled("ordered by which refusal wins, which is the arena's own order");
                break;
            case DensityCacheView::Colour::Count:
                break;
        }

        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.x = std::max(avail.x, 64.0f);
        avail.y = std::max(avail.y, 120.0f);

        const float tableHeight = ImGui::GetTextLineHeightWithSpacing()
                                * static_cast<float>(cascades + 4);
        avail.y = std::max(avail.y - tableHeight, 120.0f);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                            ImGui::GetColorU32(kSurface0));
        ImGui::InvisibleButton("##densityGrid", avail);
        const bool gridHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        const uint32_t count = static_cast<uint32_t>(dv.slots.size());
        if (count == 0) {
            draw->AddText(ImVec2(origin.x + 8.0f, origin.y + 8.0f),
                          ImGui::GetColorU32(kTextDim), "The arenas are not reporting any slots.");
            drawSvoLevels(m);
            ImGui::End();
            return;
        }

        const float aspect  = avail.x / avail.y;
        uint32_t    columns = static_cast<uint32_t>(std::sqrt((double)count * aspect) + 0.5);
        columns = std::clamp(columns, 1u, count);
        const uint32_t rows = (count + columns - 1) / columns;

        const float cellW = avail.x / (float)columns;
        const float cellH = avail.y / (float)rows;
        const float pad   = (cellW > 4.0f && cellH > 4.0f) ? 1.0f : 0.0f;

        uint32_t hovered = UINT32_MAX;
        uint32_t cursorSlot = UINT32_MAX;

        for (uint32_t i = 0; i < count; ++i) {
            const core::DensityArenaSlot& s = dv.slots[i];
            const uint32_t col = i % columns, row = i / columns;

            const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
            const ImVec2 p1(p0.x + cellW - pad, p0.y + cellH - pad);

            ImU32 fill = 0;
            float h = 0.0f, sat = 0.0f, v = 0.20f;

            switch (dv.colour) {
                case DensityCacheView::Colour::Cascade: {
                    if (s.kind == core::DensitySlotKind::Free) { v = 0.20f; break; }
                    float rgb[3] = {};
                    core::pageIdCascadeColour(s.lod, cascades, rgb);
                    fill = ImGui::ColorConvertFloat4ToU32(ImVec4(rgb[0], rgb[1], rgb[2], 1.0f));
                    break;
                }

                case DensityCacheView::Colour::Status:
                    switch (s.kind) {
                        case core::DensitySlotKind::Free:           v = 0.20f; break;
                        case core::DensitySlotKind::Resident:       h = 0.33f; sat = 0.60f; v = 0.80f; break;
                        case core::DensitySlotKind::GhostNeighbour: h = 0.09f; sat = 0.85f; v = 0.90f; break;
                    }
                    break;

                case DensityCacheView::Colour::Age: {
                    if (s.kind == core::DensitySlotKind::Free) { v = 0.20f; break; }

                    const float t = std::min(1.0f, (float)s.age / 240.0f);
                    h   = 0.33f - 0.23f * t;
                    sat = 0.60f;
                    v   = 0.85f - 0.10f * t;
                    break;
                }

                case DensityCacheView::Colour::Hold:
                    if (s.kind == core::DensitySlotKind::Free)      { v = 0.20f; }
                    else if (s.pins > 0)                           { h = 0.55f; sat = 0.70f; v = 0.90f; }
                    else if (s.locked)                             { h = 0.80f; sat = 0.55f; v = 0.85f; }
                    else                                           { v = 0.28f; }
                    break;

                case DensityCacheView::Colour::Count:
                    break;
            }

            draw->AddRectFilled(p0, p1, fill ? fill : hsvColour(h, sat, v, 1.0f));
            if (gridHovered && mouse.x >= p0.x && mouse.x < p1.x &&
                               mouse.y >= p0.y && mouse.y < p1.y) {
                hovered = i;
            }

            // VIEWPORT -> MEMORY, the density half. A slot holds a page for one unit at one
            // cascade, keyed by the unit's anchor chunk -- the same address the cursor
            // carries, so the match is exact.
            if (cursorLink.active && s.kind != core::DensitySlotKind::Free
                && s.lod == cursorLink.lod
                && static_cast<int32_t>(s.cx) == cursorLink.anchorCx
                && static_cast<int32_t>(s.cy) == cursorLink.anchorCy
                && static_cast<int32_t>(s.cz) == cursorLink.anchorCz) {
                cursorSlot = i;
                draw->AddRect(p0, p1, ImGui::GetColorU32(ImVec4(1.0f, 0.85f, 0.25f, 1.0f)),
                              0.0f, 0, 3.0f);
            }
        }

        {
            const ImU32 divider = ImGui::GetColorU32(withAlpha(kText, 0.35f));
            for (uint32_t i = 1; i < count; ++i) {
                if (dv.slots[i].lod == dv.slots[i - 1].lod) continue;
                const uint32_t col = i % columns, row = i / columns;
                const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
                draw->AddLine(p0, ImVec2(p0.x, p0.y + cellH), divider, 1.5f);
            }
        }

        draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                      ImGui::GetColorU32(kBorder));

        if (cursorLink.active && cursorSlot == UINT32_MAX) {
            char note[176];
            snprintf(note, sizeof(note),
                     "3D cursor: L%u chunk (%d,%d,%d) -- no density page resident",
                     cursorLink.lod, cursorLink.anchorCx, cursorLink.anchorCy,
                     cursorLink.anchorCz);
            draw->AddText(ImVec2(origin.x + 6.0f, origin.y + 4.0f),
                          ImGui::GetColorU32(ImVec4(1.0f, 0.85f, 0.25f, 0.95f)), note);
        }

        if (hovered != UINT32_MAX) {
            const core::DensityArenaSlot& s = dv.slots[hovered];
            const uint32_t col = hovered % columns, row = hovered / columns;
            const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
            draw->AddRect(p0, ImVec2(p0.x + cellW - pad, p0.y + cellH - pad),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            // MEMORY -> VIEWPORT. A free slot addresses nothing, so it moves nothing.
            if (!kProceduralEditor && s.kind != core::DensitySlotKind::Free
                && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                cacheSelection.wanted = true;
                cacheSelection.lod    = s.lod;
                cacheSelection.cx     = static_cast<int32_t>(s.cx);
                cacheSelection.cy     = static_cast<int32_t>(s.cy);
                cacheSelection.cz     = static_cast<int32_t>(s.cz);
                cacheSelection.source = "Density Cache";

                showPickerPanel = true;
            }

            ImGui::BeginTooltip();
            ImGui::Text("LOD%u slot", static_cast<uint32_t>(s.lod));
            if (s.kind == core::DensitySlotKind::Free) {
                ImGui::TextDisabled("Free -- on the free list, next acquire may take it");
            } else {
                ImGui::Separator();

                if (s.lod == 0) {
                    ImGui::Text("Chunk (%u, %u, %u)", s.cx, s.cy, s.cz);
                } else {
                    ImGui::Text("Group (%u, %u, %u) of the LOD%u grid",
                                s.cx, s.cy, s.cz, static_cast<uint32_t>(s.lod));
                }
                ImGui::TextDisabled("index #%u", s.macroIdx);
                ImGui::Separator();

                switch (s.kind) {
                    case core::DensitySlotKind::Resident:
                        ImGui::TextUnformatted("Resident -- somebody asked for this page");
                        break;
                    case core::DensitySlotKind::GhostNeighbour:
                        ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                           "Ghost neighbour -- held only so a neighbour's");
                        ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                           "mesh can read across it. Not queued for meshing.");
                        break;
                    case core::DensitySlotKind::Free:
                        break;
                }

                if (!kProceduralEditor) ImGui::Text("Pins %u", s.pins);
                ImGui::Text("Last used %llu tick(s) ago", (unsigned long long)s.age);
                if (s.locked) {
                    ImGui::TextDisabled("Working-set locked: on screen too recently to evict.");
                }
                ImGui::TextDisabled("Derived output: losing this slot costs a re-evaluation");
                ImGui::TextDisabled("and nothing else."); 
            }
            ImGui::EndTooltip();
        }

        drawSvoLevels(m);

        ImGui::End();
    }

    void EditorUI::drawDiagnosticsDumpButton() {
        if (!context || !context->cmdDumpDebugDiagnostics) return;

        if (ImGui::Button("Dump diagnostics")) {
            densityCache.lastDumpPath = context->cmdDumpDebugDiagnostics();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Writes logs/diagnostics/<timestamp>/ --\n\n"
                              "  density_slots.csv    every slot of every live cascade\n"
                              "  geometry_blocks.csv  what the geometry cache holds\n"
                              "  pageid_requests.csv  the last raster readback, verbatim\n\n"
                              "The request list and the block list are the pair that\n"
                              "separates a hole nobody asked for from one that was asked\n"
                              "for and never arrived.\n\n"
                              "The readback SYNCHRONISES the CUDA context, so this costs a\n"
                              "frame. It is a button and not a per-frame readout for\n"
                              "exactly that reason.");
        }

        if (!densityCache.lastDumpPath.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("-> %s", densityCache.lastDumpPath.c_str());
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", densityCache.lastDumpPath.c_str());
            }
        }
    }

    void EditorUI::drawStreamingMetrics() {
        ImGui::SetNextWindowSize(ImVec2(390, 470), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Streaming Metrics", &showStreamingMetrics)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryWaterfallMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so there is nothing to stream.");
            ImGui::End();
            return;
        }

        const core::WaterfallMetrics m = context->queryWaterfallMetrics();
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "Packet streaming is off.");
            ImGui::TextWrapped("The packet cache directory could not be opened, or the packet "
                               "space could not be built for this grid. The density path is "
                               "unaffected -- see the console for the reason.");
            ImGui::End();
            return;
        }

        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

        ImGui::SeparatorText("Tier 1 - VRAM");
        if (!m.hasVram) {
            ImGui::TextDisabled("No VRAM ring; packets stage in RAM only.");
        } else {
            ImGui::Text("Packets:  %u resident  (want %u)", m.packetsInVram, m.desiredVram);
            ImGui::Text("Memory:   %.1f / %.1f MiB", mib(m.vramBytesUsed), mib(m.vramBytesPool));
            const float fill = m.vramBytesPool
                ? static_cast<float>(m.vramBytesUsed) / static_cast<float>(m.vramBytesPool) : 0.0f;
            ImGui::ProgressBar(fill, ImVec2(-1.0f, 0.0f));

            if (m.vramPressure > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                   "Pool pressure: %llu refusals",
                                   static_cast<unsigned long long>(m.vramPressure));
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Uploads refused for want of pool space. The governor evicts "
                                      "the farthest resident packet to make room. Climbing steadily "
                                      "means the streaming radius wants more than the ring holds.");
            }
        }

        ImGui::Spacing();
        ImGui::Text("  ^ up %u    v down %u", m.uploadsInFlight, m.downloadsInFlight);
        ImGui::TextDisabled("     %.1f MiB up, %.1f MiB down this session",
                            mib(m.uploadBytes), mib(m.downloadBytes));

        ImGui::Spacing();
        ImGui::SeparatorText("Tier 2 - RAM staging");
        ImGui::Text("Packets:  %u resident  (want %u)", m.packetsInRam, m.desiredRam);
        ImGui::Text("Memory:   %.1f / %.1f MiB", mib(m.ramBytesUsed), mib(m.ramBytesBudget));
        {
            const float fill = m.ramBytesBudget
                ? static_cast<float>(m.ramBytesUsed) / static_cast<float>(m.ramBytesBudget) : 0.0f;
            ImGui::ProgressBar(fill, ImVec2(-1.0f, 0.0f));
        }

        const uint64_t lookups = m.ramCacheHits + m.ramCacheMisses;
        ImGui::Text("Hit rate: %.1f%%  (%llu hits, %llu misses)",
                    lookups ? 100.0 * static_cast<double>(m.ramCacheHits) / static_cast<double>(lookups) : 0.0,
                    static_cast<unsigned long long>(m.ramCacheHits),
                    static_cast<unsigned long long>(m.ramCacheMisses));

        ImGui::Spacing();
        ImGui::Text("  ^ reads %u    v writes %u", m.diskReadsInFlight, m.diskWritesInFlight);
        ImGui::TextDisabled("     %.1f MiB read, %.1f MiB written this session",
                            mib(m.diskBytesRead), mib(m.diskBytesWritten));

        ImGui::Spacing();
        ImGui::SeparatorText("Tier 3 - Disk");
        ImGui::Text("Tracked packets: %u", m.packetsTracked);

        if (m.dirtyPackets > 0) {
            ImGui::TextColored(ImVec4(0.55f, 0.80f, 0.95f, 1.0f),
                               "Dirty (unsaved): %u", m.dirtyPackets);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Packets whose contents differ from what is on disk. "
                                  "They are written back as they leave the streaming radius, "
                                  "and all at once on save.");
        } else {
            ImGui::TextDisabled("Dirty (unsaved): 0");
        }

        ImGui::Spacing();
        ImGui::SeparatorText("Health");
        ImGui::Text("Pending I/O: %u", m.pendingIo());

        if (m.failedPackets > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                               "Failed packets: %u", m.failedPackets);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("A packet on disk did not validate, or could not be read. "
                                  "It is retried on a backoff rather than every frame. "
                                  "See the console.");
        }

        if (m.illegalTransitions > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.25f, 0.25f, 1.0f),
                               "ILLEGAL TRANSITIONS: %llu",
                               static_cast<unsigned long long>(m.illegalTransitions));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("This must always be zero. A packet moved between tiers by a "
                                  "route the state machine forbids. Report it with the console log.");
        } else {
            ImGui::TextDisabled("State machine: consistent");
        }

        ImGui::Spacing();
        ImGui::TextDisabled("Window: VRAM %.0f m, RAM %.0f m", m.vramRadius, m.ramRadius);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Both follow the streaming radius in World Settings.");

        ImGui::End();
    }

    void EditorUI::drawStatistics() {
        if (ImGui::Begin("Statistics", &showStatistics)) {
            const ImGuiIO& io = ImGui::GetIO();
            const ViewportState& view = viewportPanel.state();

            size_t entityCount = 0;
            if (scene) {
                for ([[maybe_unused]] const entt::entity entity : scene->registry().view<entt::entity>()) {
                    ++entityCount;
                }
            }

            if (ImGui::BeginTable("##stats", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
                const auto label = [](const char* text) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextDisabled("%s", text);
                    ImGui::TableNextColumn();
                };

                label("Frame");
                ImGui::Text("%.2f ms", io.Framerate > 0.0f ? 1000.0 / static_cast<double>(io.Framerate) : 0.0);
                label("FPS");
                ImGui::Text("%.1f", static_cast<double>(io.Framerate));
                label("Viewport");
                ImGui::Text("%u x %u", view.width, view.height);
                label("Entities");
                ImGui::Text("%zu", entityCount);
                label("UI vertices");
                ImGui::Text("%d", io.MetricsRenderVertices);
                label("UI indices");
                ImGui::Text("%d", io.MetricsRenderIndices);
                label("Visible windows");
                ImGui::Text("%d", io.MetricsRenderWindows);

                ImGui::EndTable();
            }

            ImGui::Spacing();
            ImGui::SeparatorText("Input routing");
            ImGui::TextDisabled("Viewport hovered: %s", view.hovered ? "yes" : "no");
            ImGui::TextDisabled("Viewport focused: %s", view.focused ? "yes" : "no");
            ImGui::TextDisabled("Gizmo active: %s", view.gizmoActive ? "yes" : "no");
            ImGui::TextDisabled("ImGui wants mouse: %s", ImGui::GetIO().WantCaptureMouse ? "yes" : "no");
        }
        ImGui::End();
    }
}

namespace editor {
void EditorUI::drawVoxelizeStorage() {
    if (!context || !context->queryVoxelStorage || !context->cmdApplyVoxelStorage) return;

    core::VoxelStorageSettings storage = context->queryVoxelStorage();

    bool compress = storage.enableCompression;
    if (ImGui::Checkbox("Compress the baked density", &compress)) {
        storage.enableCompression = compress;
        context->cmdApplyVoxelStorage(storage);
    }

    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("On: every page goes through the bitstream/SVO encoder, about\n"
                          "11 KiB per chunk of real terrain and far less over empty space.\n\n"
                          "Off: the page is stored as a raw dense array of one byte per\n"
                          "voxel -- a fixed %u B per chunk whatever is in it, with no\n"
                          "encode and no decode kernel on the way back. Larger on disk and\n"
                          "in RAM; useful when the density has to be inspected byte for\n"
                          "byte, or when the codec itself is what is under suspicion.",
                          static_cast<unsigned>(compute::svo::SVO_PAGE_VOXELS));
    }

    ImGui::TextDisabled(compress ? "Next bake: compressed containers"
                                 : "Next bake: raw dense containers");
}

void EditorUI::drawVoxelizeConfirm() {
    static constexpr const char* kTitle = "Voxelize Procedural Layer";

    if (voxelizePrompt.open) {
        ImGui::OpenPopup(kTitle);
        voxelizePrompt.open = false;
    }

    const ImVec2 centre = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(centre, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

    if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;

    ImGui::TextUnformatted("Bake composed density into an editable voxel layer.");
    ImGui::Separator();
    ImGui::Text("Candidate pages  %llu", (unsigned long long)voxelizePrompt.pages);
    ImGui::Text("Maximum density and mask data  %.1f MiB", voxelizePrompt.bytes / (1024.0 * 1024.0));
    ImGui::Spacing();
    ImGui::TextUnformatted("Only changed samples will be stored. The editor waits for the bake.\n"
                           "Undo outside Sculpt mode restores the live source.");
    ImGui::Spacing();
    if (ImGui::Button("Voxelize", ImVec2(120, 0))) {
        voxelizeConfirmed = voxelizePrompt.layer;
        voxelizePrompt = VoxelizePrompt{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::SetItemDefaultFocus();
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(120, 0))) {
        voxelizePrompt = VoxelizePrompt{};
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

}
