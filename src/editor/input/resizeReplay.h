#pragma once
#include "editor/editorRenderer.h"
#include "editor/panels/viewportPanel.h"
#include "core/logger.h"
#include <stdexcept>

namespace editor {
    // Opt-in qualification only. Exercise the normal Win32 and ImGui paths,
    // then request exact render-pixel sizes independently of desktop DPI.
    class ResizeReplay {
        bool minimized=false;
        ImVec2 divider{};
    public:
        void window(HWND hwnd,uint64_t frame) {
            if (frame>=20 && frame<32) {
                const int step=int(frame-20);
                if (!SetWindowPos(hwnd,nullptr,0,0,1331+13*step,749+7*step,
                                  SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE))
                    throw std::runtime_error("Resize replay window change failed");
            }
            if (frame==35) {
                if (!minimized) {
                    ShowWindow(hwnd,SW_SHOWMINNOACTIVE);
                    if (!IsIconic(hwnd)) throw std::runtime_error("Resize replay could not minimize");
                    minimized=true;
                } else {
                    ShowWindow(hwnd,SW_SHOWNOACTIVATE);
                    if (IsIconic(hwnd)) throw std::runtime_error("Resize replay could not restore");
                    LOG_INFO("[ResizeReplay] restored");
                }
            }
        }
        void input(EditorRenderer& renderer,ViewportPanel& viewport,uint64_t frame) {
            if (frame<39 || frame>58) return;
            if (frame==39) {
                const auto a=viewport.imageOrigin(),size=viewport.imageExtent();
                divider={a.x-2.f,a.y+.5f*size.y};
            }
            const float dx=frame<=41 ? 0.f : float(frame-41)*5.f;
            renderer.replayMouse({divider.x+dx,divider.y},frame>=41 && frame<58);
        }
        bool request(EditorRenderer& renderer,uint64_t frame,uint32_t& width,uint32_t& height) {
            if (frame>=20 && frame<=93)
                LOG_INFO("[ResizeReplay] frame={} target={}x{} window={}x{}",frame,
                         renderer.getSceneWidth(),renderer.getSceneHeight(),
                         renderer.getDevice()->getSettings().width,renderer.getDevice()->getSettings().height);
            if (frame==59 && (renderer.resizeSceneTarget(0,719) || renderer.resizeSceneTarget(1279,0)))
                throw std::runtime_error("Resize replay accepted an empty target");
            if (frame<60 || frame>=90) return false;
            static constexpr uint32_t sizes[][2]={
                {1279,719},{1281,721},{1365,767},{1919,1079},{1921,1081}};
            const auto& size=sizes[(frame-60)%5];
            width=size[0];
            height=size[1];
            return true;
        }
    };
}
