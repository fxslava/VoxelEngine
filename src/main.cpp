#include <windows.h>
#include "core/logger.h"
#include "core/engine.h"

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    core::Logger::init();
    core::Engine engine;

    if (engine.initialize()) {
        engine.run();
    }
    return 0;
}
