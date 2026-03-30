#include <windows.h>
#include "core/window.h"
#include "renderer/dx12Renderer.h"

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    const int width = 1280;
    const int height = 720;
    
    core::window appWindow(width, height);
    renderer::dx12Renderer renderer;

    if (appWindow.initialize("DX12 Engine")) {
        renderer.initialize(appWindow.getHandle(), width, height);
        
        appWindow.run(&renderer);
        
        renderer.destroy();
    }

    return 0;
}