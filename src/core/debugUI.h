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

                        static int selectedIdx = -1;
                        static bool vsync = currentSettings.vsync;
                        static bool fullscreen = currentSettings.fullscreen;

                        if (selectedIdx == -1 && !modes.empty()) {
                            for (int i = 0; i < modes.size(); ++i) {
                                if (modes[i].width == currentSettings.width && modes[i].height == currentSettings.height) {
                                    selectedIdx = i; break;
                                }
                            }
                            if (selectedIdx == -1) selectedIdx = 0;
                        }

                        if (!modes.empty()) {
                            // Формируем красивое превью для ComboBox
                            std::string preview = std::to_string(modes[selectedIdx].width) + "x" + 
                                                  std::to_string(modes[selectedIdx].height) + " (" + 
                                                  std::to_string(modes[selectedIdx].refreshRateNum / std::max(1u, modes[selectedIdx].refreshRateDen)) + "Hz) [" + 
                                                  getAspectRatioStr(modes[selectedIdx].width, modes[selectedIdx].height) + "]";

                            // Увеличиваем высоту ComboBox, чтобы влезло больше пунктов
                            if (ImGui::BeginCombo("Resolution", preview.c_str(), ImGuiComboFlags_HeightLarge)) {
                                
                                float nativeRatio = (float)nativeMode.width / (float)nativeMode.height;

                                // ГРУППА 1: Предпочтительные режимы (соотношение сторон совпадает с Native)
                                ImGui::Selectable("--- Preferred (Native Aspect Ratio) ---", false, ImGuiSelectableFlags_Disabled);
                                for (int i = 0; i < modes.size(); ++i) {
                                    float ratio = (float)modes[i].width / (float)modes[i].height;
                                    if (std::abs(ratio - nativeRatio) < 0.01f) {
                                        ImGui::PushID(i); // ИСПРАВЛЕНИЕ ОШИБКИ ИНДЕНТИФИКАТОРОВ IMGUI
                                        
                                        bool isSelected = (selectedIdx == i);
                                        std::string modeStr = std::to_string(modes[i].width) + "x" + std::to_string(modes[i].height) + 
                                                              " (" + std::to_string(modes[i].refreshRateNum / std::max(1u, modes[i].refreshRateDen)) + "Hz) [" + 
                                                              getAspectRatioStr(modes[i].width, modes[i].height) + "]";
                                        
                                        if (ImGui::Selectable(modeStr.c_str(), isSelected)) selectedIdx = i;
                                        if (isSelected) ImGui::SetItemDefaultFocus();
                                        
                                        ImGui::PopID();
                                    }
                                }

                                // ГРУППА 2: Остальные режимы (квадратные, ультраширокие и т.д.)
                                ImGui::Selectable("--- All Other Modes ---", false, ImGuiSelectableFlags_Disabled);
                                for (int i = 0; i < modes.size(); ++i) {
                                    float ratio = (float)modes[i].width / (float)modes[i].height;
                                    if (std::abs(ratio - nativeRatio) >= 0.01f) {
                                        ImGui::PushID(i); 
                                        
                                        bool isSelected = (selectedIdx == i);
                                        std::string modeStr = std::to_string(modes[i].width) + "x" + std::to_string(modes[i].height) + 
                                                              " (" + std::to_string(modes[i].refreshRateNum / std::max(1u, modes[i].refreshRateDen)) + "Hz) [" + 
                                                              getAspectRatioStr(modes[i].width, modes[i].height) + "]";
                                        
                                        if (ImGui::Selectable(modeStr.c_str(), isSelected)) selectedIdx = i;
                                        if (isSelected) ImGui::SetItemDefaultFocus();
                                        
                                        ImGui::PopID();
                                    }
                                }
                                ImGui::EndCombo();
                            }
                        }

                        ImGui::Checkbox("VSync", &vsync);
                        ImGui::Checkbox("Fullscreen (Borderless)", &fullscreen);
                        
                        // [NEW] Информационный блок о мониторе
                        ImGui::Spacing();
                        ImGui::Separator();
                        ImGui::TextDisabled("Display Information:");
                        ImGui::Text("Native Resolution: %dx%d", nativeMode.width, nativeMode.height);
                        ImGui::Text("Native Refresh Rate: %dHz", nativeMode.refreshRateNum / std::max(1u, nativeMode.refreshRateDen));
                        ImGui::Text("Native Aspect Ratio: %s", getAspectRatioStr(nativeMode.width, nativeMode.height).c_str());
                        ImGui::Separator();
                        ImGui::Spacing();

                        // Кнопка Apply
                        if (ImGui::Button("Apply Settings", ImVec2(-1, 30))) {
                            rhi::graphicsSettings newSettings = currentSettings;
                            if (!modes.empty()) {
                                newSettings.width = modes[selectedIdx].width;
                                newSettings.height = modes[selectedIdx].height;
                                newSettings.refreshRateNumerator = modes[selectedIdx].refreshRateNum;
                                newSettings.refreshRateDenominator = modes[selectedIdx].refreshRateDen;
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