#pragma once

#include <windows.h>
#include <thread>

namespace core { class AsyncProgress; }

namespace editor {
    // The device and pipeline constructors can block the main message pump.
    // The splash owns a separate pump and reads only thread-safe boot status.
    class StartupSplash {
    public:
        ~StartupSplash() { close(); }
        void show(const core::AsyncProgress& progress);
        bool visible() const { return window != nullptr; }
        void close();
    private:
        std::thread thread;
        HWND window = nullptr;
    };
}
