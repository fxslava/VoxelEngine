#pragma once
#include "core/engineContext.h"
#include "core/debugRegistry.h"
#include <imgui.h>
#include <numeric>
#include <string>
#include <cmath>

namespace core {
    class DebugUI {
    private:
        EngineContext* engine = nullptr;
        
        // Main kill switch for the top panel (toggled by F5)
        bool showMainMenuBar = true; 

        // Toggles for the individual windows
        bool showStatsWindow = false;
        bool showSettingsWindow = false;
        bool showRegistryWindow = false;
        bool showRockWindow = false;

        // ====================================================================
        // PROCEDURAL ROCK
        //
        // The authored state of the one rock the runtime can place. It lives
        // here rather than in the ECS because this is the Option B path: there
        // is no editor viewport to select an entity in and no gizmo to drag, so
        // the panel *is* the entity. The component type is the real one, so the
        // day the modifier moves into the editor's registry nothing about the
        // parameters or the dispatch below changes.
        // ====================================================================
        VoxelRockComponent rock;
        transform rockTransform;

        /// Set when the rock has been stamped at least once, so Remove knows it
        /// has something to undo and the status line can say what happened.
        bool rockApplied = false;
        bool rockLastDispatchFailed = false;

        void applyRock() {
            if (!engine || !engine->cmdApplyRock) return;
            rockTransform.currentMatrix = rockTransform.getMatrix();
            engine->cmdApplyRock(EngineContext::kDebugRockKey, rock, rockTransform);
            rockApplied = true;
        }

        void drawRockWindow() {
            ImGui::SetNextWindowSize(ImVec2(360, 520), ImGuiCond_FirstUseEver);
            if (!ImGui::Begin("Procedural Rock", &showRockWindow)) {
                ImGui::End();
                return;
            }

            if (!engine || !engine->cmdApplyRock) {
                ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f),
                                   "Voxel editing unavailable.");
                ImGui::TextWrapped("CUDA is not running, or the world has not been voxelised yet.");
                ImGui::End();
                return;
            }

            // Every widget feeds one flag, and the dispatch happens once at the
            // bottom. Dispatching per-widget would re-stamp the rock up to a
            // dozen times in a frame that edited several fields.
            bool edited = false;

            if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
                edited |= ImGui::DragFloat3("Position", &rockTransform.position.x, 0.25f);

                // Radians in the component, degrees in the UI -- the same split
                // the editor's inspector makes, so the two cannot disagree about
                // what a number on screen means.
                float degrees[3] = {
                    rockTransform.rotation.x * 57.2957795f,
                    rockTransform.rotation.y * 57.2957795f,
                    rockTransform.rotation.z * 57.2957795f,
                };
                if (ImGui::DragFloat3("Rotation", degrees, 1.0f, 0.0f, 0.0f, "%.1f deg")) {
                    rockTransform.rotation = { degrees[0] * 0.01745329f,
                                               degrees[1] * 0.01745329f,
                                               degrees[2] * 0.01745329f };
                    edited = true;
                }

                edited |= ImGui::DragFloat3("Scale", &rockTransform.scale.x, 0.01f, 0.01f, 20.0f);
            }

            if (ImGui::CollapsingHeader("Shape", ImGuiTreeNodeFlags_DefaultOpen)) {
                // The same widgets, ranges and flags the editor's Details panel
                // uses -- the limits themselves live next to the component (see
                // sceneComponents.h) so the two inspectors cannot drift apart.
                // AlwaysClamp matters here for the reason it matters there: these
                // numbers become a dispatch footprint, and an out-of-range radius
                // asks the modifier for a volume the page pool cannot hold.
                constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

                edited |= ImGui::SliderFloat("Radius", &rock.radius,
                                             kRockRadiusMin, kRockRadiusMax, "%.2f m",
                                             kClamp | ImGuiSliderFlags_Logarithmic);
                edited |= ImGui::SliderFloat("Ridge Amplitude", &rock.ridgeAmplitude,
                                             kRockRidgeMin, kRockRidgeMax, "%.2f x radius", kClamp);
                edited |= ImGui::SliderFloat("Noise Frequency", &rock.noiseFrequency,
                                             kRockFrequencyMin, kRockFrequencyMax, "%.3f cyc/m", kClamp);
                edited |= ImGui::SliderFloat("Warp Strength", &rock.warpStrength,
                                             kRockWarpMin, kRockWarpMax, "%.2f m", kClamp);

                int octaves = static_cast<int>(rock.octaves);
                if (ImGui::SliderInt("Octaves", &octaves,
                                     kRockOctavesMin, kRockOctavesMax, "%d", kClamp)) {
                    rock.octaves = static_cast<uint32_t>(octaves);
                    edited = true;
                }

                int seed = static_cast<int>(rock.seed);
                if (ImGui::InputInt("Seed", &seed)) {
                    rock.seed = static_cast<uint32_t>(seed < 0 ? 0 : seed);
                    edited = true;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Randomise")) {
                    // Cheap LCG step; the kernel hashes it thoroughly anyway.
                    rock.seed = rock.seed * 1664525u + 1013904223u;
                    edited = true;
                }

                edited |= ImGui::SliderFloat("Blend Radius", &rock.blendRadius,
                                             kRockBlendMin, kRockBlendMax, "%.2f m",
                                             ImGuiSliderFlags_AlwaysClamp);
                if (rock.blendRadius > 0.0f) {
                    ImGui::TextDisabled("Smooth union with the terrain.");
                } else {
                    ImGui::TextDisabled("Hard union: a crease where the surfaces cross.");
                }
            }

            ImGui::Separator();

            if (ImGui::Button("Apply", ImVec2(-1, 28))) edited = true;

            if (ImGui::Button("Remove", ImVec2(-1, 0))) {
                if (engine->cmdRemoveRock) engine->cmdRemoveRock(EngineContext::kDebugRockKey);
                rockApplied = false;
            }

            ImGui::Spacing();
            if (rockApplied) {
                ImGui::TextColored(ImVec4(0.5f, 1.0f, 0.5f, 1.0f), "Rock is in the world.");
            } else {
                ImGui::TextDisabled("Not placed.");
            }
            ImGui::TextDisabled("Editing rebuilds the affected chunks and their LODs.");

            // The single dispatch point. Held to the end of the frame's UI so a
            // drag across several fields costs one rebuild, not one per field.
            if (edited) applyRock();

            ImGui::End();
        }

        std::string getAspectRatioStr(uint32_t w, uint32_t h) const {
            if (w == 1366 && h == 768) return "16:9"; // Hack for the popular laptop resolution
            
            uint32_t divisor = std::gcd(w, h);
            uint32_t rx = w / divisor;
            uint32_t ry = h / divisor;
            
            if (rx == 8 && ry == 5) return "16:10"; // 16:10 reads more naturally than 8:5
            
            return std::to_string(rx) + ":" + std::to_string(ry);
        }

    public:
        void initialize(EngineContext* ctx) {
            engine = ctx;
        }

        void draw() {
            if (!showMainMenuBar) return;

            // ==========================================
            // TOP MENU (MAIN MENU BAR)
            // ==========================================
            if (ImGui::BeginMainMenuBar()) {
                
                // Plain (non-clickable) text, as requested
                ImGui::TextDisabled("(Game WIP)");
                ImGui::TextDisabled("(Engine WIP)");
                
                ImGui::Separator(); // Vertical separator bar

                // Menu item: Render
                if (ImGui::BeginMenu("Render")) {
                    // Clicking the MenuItem toggles the bool flag
                    ImGui::MenuItem("Stats", nullptr, &showStatsWindow);
                    ImGui::MenuItem("Settings", nullptr, &showSettingsWindow);
                    ImGui::EndMenu();
                }

                // Menu item: Debug
                if (ImGui::BeginMenu("Debug")) {
                    ImGui::MenuItem("Debug Registry", nullptr, &showRegistryWindow);
                    ImGui::EndMenu();
                }

                // Menu item: Voxel
                if (ImGui::BeginMenu("Voxel")) {
                    ImGui::MenuItem("Procedural Rock", nullptr, &showRockWindow);
                    ImGui::EndMenu();
                }

                ImGui::EndMainMenuBar();
            }

            // ==========================================
            // SEPARATE FLOATING WINDOWS
            // ==========================================
            
            if (showStatsWindow) {
                if (ImGui::Begin("Stats", &showStatsWindow)) {
                    ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
                    ImGui::Text("Frame Time: %.3f ms", 1000.0f / ImGui::GetIO().Framerate);
                }
                ImGui::End();
            }

            if (showSettingsWindow) {
                if (ImGui::Begin("Settings", &showSettingsWindow)) {
                    if (engine && engine->device) {
                        const auto& displayMgr = engine->device->getDisplayManager();
                        const auto& modes = displayMgr.getSupportedModes();
                        const auto& nativeMode = displayMgr.getNativeMode();
                        const auto& currentSettings = engine->device->getSettings();

                        // Local state for the TWO lists
                        static int displaySelectedIdx = -1;
                        static int renderSelectedIdx = -1;
                        static bool vsync = currentSettings.vsync;
                        static bool fullscreen = currentSettings.fullscreen;

                        // Initialize the indices on first open
                        if (displaySelectedIdx == -1 && !modes.empty()) {
                            for (int i = 0; i < modes.size(); ++i) {
                                if (modes[i].width == static_cast<uint32_t>(currentSettings.width) &&
                                    modes[i].height == static_cast<uint32_t>(currentSettings.height)) {
                                    displaySelectedIdx = i; break;
                                }
                            }
                            if (displaySelectedIdx == -1) displaySelectedIdx = 0;
                        }

                        if (renderSelectedIdx == -1 && !modes.empty()) {
                            for (int i = 0; i < modes.size(); ++i) {
                                if (modes[i].width == static_cast<uint32_t>(currentSettings.renderWidth) &&
                                    modes[i].height == static_cast<uint32_t>(currentSettings.renderHeight)) {
                                    renderSelectedIdx = i; break;
                                }
                            }
                            if (renderSelectedIdx == -1) renderSelectedIdx = displaySelectedIdx; // Fall back to the display resolution
                        }

                        if (!modes.empty()) {
                            
                            // ==========================================
                            // Lambda that draws a ComboBox
                            // ==========================================
                            auto drawResCombo = [&](const char* label, int& outIdx) {
                                std::string preview = std::to_string(modes[outIdx].width) + "x" + 
                                                      std::to_string(modes[outIdx].height) + " (" + 
                                                      std::to_string(modes[outIdx].refreshRateNum / std::max(1u, modes[outIdx].refreshRateDen)) + "Hz) [" + 
                                                      getAspectRatioStr(modes[outIdx].width, modes[outIdx].height) + "]";

                                if (ImGui::BeginCombo(label, preview.c_str(), ImGuiComboFlags_HeightLarge)) {
                                    float nativeRatio = (float)nativeMode.width / (float)nativeMode.height;

                                    ImGui::Selectable("--- Preferred (Native Aspect Ratio) ---", false, ImGuiSelectableFlags_Disabled);
                                    for (int i = 0; i < modes.size(); ++i) {
                                        float ratio = (float)modes[i].width / (float)modes[i].height;
                                        if (std::abs(ratio - nativeRatio) < 0.01f) {
                                            ImGui::PushID(i); 
                                            bool isSelected = (outIdx == i);
                                            std::string modeStr = std::to_string(modes[i].width) + "x" + std::to_string(modes[i].height) + 
                                                                  " (" + std::to_string(modes[i].refreshRateNum / std::max(1u, modes[i].refreshRateDen)) + "Hz) [" + 
                                                                  getAspectRatioStr(modes[i].width, modes[i].height) + "]";
                                            if (ImGui::Selectable(modeStr.c_str(), isSelected)) outIdx = i;
                                            if (isSelected) ImGui::SetItemDefaultFocus();
                                            ImGui::PopID();
                                        }
                                    }

                                    ImGui::Selectable("--- All Other Modes ---", false, ImGuiSelectableFlags_Disabled);
                                    for (int i = 0; i < modes.size(); ++i) {
                                        float ratio = (float)modes[i].width / (float)modes[i].height;
                                        if (std::abs(ratio - nativeRatio) >= 0.01f) {
                                            ImGui::PushID(i); 
                                            bool isSelected = (outIdx == i);
                                            std::string modeStr = std::to_string(modes[i].width) + "x" + std::to_string(modes[i].height) + 
                                                                  " (" + std::to_string(modes[i].refreshRateNum / std::max(1u, modes[i].refreshRateDen)) + "Hz) [" + 
                                                                  getAspectRatioStr(modes[i].width, modes[i].height) + "]";
                                            if (ImGui::Selectable(modeStr.c_str(), isSelected)) outIdx = i;
                                            if (isSelected) ImGui::SetItemDefaultFocus();
                                            ImGui::PopID();
                                        }
                                    }
                                    ImGui::EndCombo();
                                }
                            };

                            // ==========================================
                            // Draw the UI elements
                            // ==========================================
                            ImGui::Text("Display Settings (Window / SwapChain)");
                            drawResCombo("##DisplayRes", displaySelectedIdx);
                            ImGui::Checkbox("Fullscreen (Borderless)", &fullscreen);
                            ImGui::Checkbox("VSync", &vsync);
                            
                            ImGui::Spacing();
                            ImGui::Separator();
                            ImGui::Spacing();

                            ImGui::Text("3D Render Settings (Internal Scale)");
                            drawResCombo("##RenderRes", renderSelectedIdx);
                            
                            // Compute the current scaling percentage
                            float scalePct = ((float)modes[renderSelectedIdx].width / (float)modes[displaySelectedIdx].width) * 100.0f;
                            if (std::abs(scalePct - 100.0f) < 1.0f) {
                                ImGui::TextColored(ImVec4(0.5f, 1.0f, 0.5f, 1.0f), "Render Scale: Native (100%%)");
                            } else if (scalePct < 100.0f) {
                                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.0f, 1.0f), "Render Scale: Downsampled (%.0f%%) - Performance Mode", scalePct);
                            } else {
                                ImGui::TextColored(ImVec4(0.0f, 0.8f, 1.0f, 1.0f), "Render Scale: Super-Sampled (%.0f%%) - Quality Mode", scalePct);
                            }
                        }
                        
                        ImGui::Spacing();
                        ImGui::Separator();
                        ImGui::TextDisabled("Native Display: %dx%d (%s)", nativeMode.width, nativeMode.height, getAspectRatioStr(nativeMode.width, nativeMode.height).c_str());
                        ImGui::Separator();
                        ImGui::Spacing();

                        // ==========================================
                        // Apply button
                        // ==========================================
                        if (ImGui::Button("Apply Settings", ImVec2(-1, 30))) {
                            rhi::graphicsSettings newSettings = currentSettings;
                            if (!modes.empty()) {
                                // 1. Window (SwapChain) settings
                                newSettings.width = modes[displaySelectedIdx].width;
                                newSettings.height = modes[displaySelectedIdx].height;
                                newSettings.refreshRateNumerator = modes[displaySelectedIdx].refreshRateNum;
                                newSettings.refreshRateDenominator = modes[displaySelectedIdx].refreshRateDen;
                                
                                // 2. Internal 3D render settings
                                newSettings.renderWidth = modes[renderSelectedIdx].width;
                                newSettings.renderHeight = modes[renderSelectedIdx].height;
                            }
                            newSettings.vsync = vsync;
                            newSettings.fullscreen = fullscreen;

                            engine->enqueueCommand([ctx = engine, newSettings]() {
                                if (ctx->cmdApplyGraphics) {
                                    ctx->cmdApplyGraphics(newSettings);
                                }
                            });
                        }
                    }
                }
                ImGui::End();
            }

            if (showRegistryWindow) {
                // Set the default window size when it opens for the first time
                ImGui::SetNextWindowSize(ImVec2(300, 400), ImGuiCond_FirstUseEver);
                
                if (ImGui::Begin("Debug Registry", &showRegistryWindow)) {
                    // Invoke our variable registry (it draws the sliders and checkboxes)
                    DebugRegistry::get().renderImGui();
                }
                ImGui::End();
            }

            if (showRockWindow) drawRockWindow();
        }
        
        void toggle() { showMainMenuBar = !showMainMenuBar; }
    };
}