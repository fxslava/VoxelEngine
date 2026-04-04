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
        
        // Главный рубильник верхней панели (по F5)
        bool showMainMenuBar = true; 

        // Рубильники отдельных окон
        bool showStatsWindow = false;
        bool showSettingsWindow = false;
        bool showRegistryWindow = false;

        std::string getAspectRatioStr(uint32_t w, uint32_t h) const {
            if (w == 1366 && h == 768) return "16:9"; // Хак для популярного ноутбучного разрешения
            
            uint32_t divisor = std::gcd(w, h);
            uint32_t rx = w / divisor;
            uint32_t ry = h / divisor;
            
            if (rx == 8 && ry == 5) return "16:10"; // 16:10 привычнее звучит, чем 8:5
            
            return std::to_string(rx) + ":" + std::to_string(ry);
        }

    public:
        void initialize(EngineContext* ctx) {
            engine = ctx;
        }

        void draw() {
            if (!showMainMenuBar) return;

            // ==========================================
            // ВЕРХНЕЕ МЕНЮ (MAIN MENU BAR)
            // ==========================================
            if (ImGui::BeginMainMenuBar()) {
                
                // Просто текст (некликабельный), как ты просил
                ImGui::TextDisabled("(Game WIP)");
                ImGui::TextDisabled("(Engine WIP)");
                
                ImGui::Separator(); // Вертикальная палочка-разделитель

                // Пункт меню: Render
                if (ImGui::BeginMenu("Render")) {
                    // Клик по MenuItem переключает bool флаг
                    ImGui::MenuItem("Stats", nullptr, &showStatsWindow);
                    ImGui::MenuItem("Settings", nullptr, &showSettingsWindow);
                    ImGui::EndMenu();
                }

                // Пункт меню: Debug
                if (ImGui::BeginMenu("Debug")) {
                    ImGui::MenuItem("Debug Registry", nullptr, &showRegistryWindow);
                    ImGui::EndMenu();
                }

                ImGui::EndMainMenuBar();
            }

            // ==========================================
            // ОТДЕЛЬНЫЕ ПЛАВАЮЩИЕ ОКНА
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

                        // Локальные состояния для ДВУХ списков
                        static int displaySelectedIdx = -1;
                        static int renderSelectedIdx = -1;
                        static bool vsync = currentSettings.vsync;
                        static bool fullscreen = currentSettings.fullscreen;

                        // Инициализируем индексы при первом открытии
                        if (displaySelectedIdx == -1 && !modes.empty()) {
                            for (int i = 0; i < modes.size(); ++i) {
                                if (modes[i].width == currentSettings.width && modes[i].height == currentSettings.height) {
                                    displaySelectedIdx = i; break;
                                }
                            }
                            if (displaySelectedIdx == -1) displaySelectedIdx = 0;
                        }

                        if (renderSelectedIdx == -1 && !modes.empty()) {
                            for (int i = 0; i < modes.size(); ++i) {
                                if (modes[i].width == currentSettings.renderWidth && modes[i].height == currentSettings.renderHeight) {
                                    renderSelectedIdx = i; break;
                                }
                            }
                            if (renderSelectedIdx == -1) renderSelectedIdx = displaySelectedIdx; // Фолбек на дисплейное
                        }

                        if (!modes.empty()) {
                            
                            // ==========================================
                            // Лямбда для отрисовки ComboBox'а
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
                            // Отрисовываем UI элементы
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
                            
                            // Подсчитываем текущий процент скейлинга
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
                        // Кнопка Apply
                        // ==========================================
                        if (ImGui::Button("Apply Settings", ImVec2(-1, 30))) {
                            rhi::graphicsSettings newSettings = currentSettings;
                            if (!modes.empty()) {
                                // 1. Настройки окна (SwapChain)
                                newSettings.width = modes[displaySelectedIdx].width;
                                newSettings.height = modes[displaySelectedIdx].height;
                                newSettings.refreshRateNumerator = modes[displaySelectedIdx].refreshRateNum;
                                newSettings.refreshRateDenominator = modes[displaySelectedIdx].refreshRateDen;
                                
                                // 2. Настройки внутреннего 3D Рендера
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
                // Задаем размер окна по умолчанию, если оно открывается впервые
                ImGui::SetNextWindowSize(ImVec2(300, 400), ImGuiCond_FirstUseEver);
                
                if (ImGui::Begin("Debug Registry", &showRegistryWindow)) {
                    // Вызываем наш реестр переменных (он нарисует ползунки и чекбоксы)
                    DebugRegistry::get().renderImGui();
                }
                ImGui::End();
            }
        }
        
        void toggle() { showMainMenuBar = !showMainMenuBar; }
    };
}