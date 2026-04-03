#pragma once
#include "core/engineContext.h"
#include "core/debugRegistry.h" // [NEW] Подключаем реестр
#include <imgui.h>

namespace core {
    class DebugUI {
    private:
        EngineContext* engine = nullptr;
        bool showMenu = true; // По умолчанию включено (или сделай false)

    public:
        void initialize(EngineContext* ctx) {
            engine = ctx;
        }

        void draw() {
            if (!showMenu) return;

            // Задаем дефолтный размер окна при первом запуске
            ImGui::SetNextWindowSize(ImVec2(400, 500), ImGuiCond_FirstUseEver);
            
            if (ImGui::Begin("Engine Control Panel", &showMenu)) {
                
                if (ImGui::BeginTabBar("MainTabs")) {
                    
                    // ==========================================
                    // 1. ВКЛАДКА RENDER
                    // ==========================================
                    if (ImGui::BeginTabItem("Render")) {
                        
                        // --- Подпункт: Статистика ---
                        if (ImGui::CollapsingHeader("Stats", ImGuiTreeNodeFlags_DefaultOpen)) {
                            ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
                            ImGui::Text("Frame Time: %.3f ms", 1000.0f / ImGui::GetIO().Framerate);
                            
                            // Здесь в будущем можно добавить счетчик Draw Calls и треугольников
                        }
                        
                        ImGui::Spacing();

                        // --- Подпункт: Настройки ---
                        if (ImGui::CollapsingHeader("Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
                            if (engine && engine->device) {
                                const auto& settings = engine->device->getSettings();
                                ImGui::Text("Resolution: %dx%d", settings.width, settings.height);
                                ImGui::Text("VSync: %s", settings.vsync ? "On" : "Off");
                                
                                // TODO: Позже заменим это на выпадающий список из DisplayManager!
                            }
                        }

                        ImGui::EndTabItem();
                    }

                    // ==========================================
                    // 2. ВКЛАДКА DEBUG
                    // ==========================================
                    if (ImGui::BeginTabItem("Debug")) {
                        
                        // --- Подпункт: Переменные реестра ---
                        if (ImGui::CollapsingHeader("Variables", ImGuiTreeNodeFlags_DefaultOpen)) {
                            // Так как мы убрали Begin/End из renderImGui, элементы нарисуются прямо тут!
                            DebugRegistry::get().renderImGui(); 
                        }

                        ImGui::EndTabItem();
                    }

                    ImGui::EndTabBar();
                }
            }
            ImGui::End();
        }
        
        void toggle() { showMenu = !showMenu; }
    };
}