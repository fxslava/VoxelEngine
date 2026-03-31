#include <windows.h>
#include "core/engine.h"

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    core::Engine engine;
    if (engine.initialize()) {
        engine.run();
    }
    return 0;
}