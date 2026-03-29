#include <windows.h>
#include "core/window.h"
#include "renderer/dx12Renderer.h"

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    core::window appWindow;
    renderer::dx12Renderer renderer;

    const int width = 1280;
    const int height = 720;

    if (appWindow.initialize(width, height, L"DX12 Engine", hInstance)) {
        renderer.initialize(appWindow.getHandle(), width, height);
        
        appWindow.run(&renderer);
        
        renderer.destroy();
    }

    return 0;
}