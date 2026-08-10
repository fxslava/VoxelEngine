#include <windows.h>
#include <shellapi.h>

#include "core/logger.h"
#include "editor/editorApp.h"

namespace {
    // --exit-after-frame <N> : draw exactly N frames, then shut down cleanly.
    // Mirrors the game's switch so the editor can be smoke-tested unattended.
    editor::EditorRunOptions parseCommandLine() {
        editor::EditorRunOptions options;

        int argc = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        if (!argv) return options;

        for (int i = 1; i < argc; ++i) {
            if (wcscmp(argv[i], L"--exit-after-frame") == 0 && i + 1 < argc) {
                options.exitAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            }
        }

        LocalFree(argv);
        return options;
    }
}

int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) {
    core::Logger::init();

    const editor::EditorRunOptions options = parseCommandLine();
    if (options.exitAfterFrame > 0) {
        LOG_INFO("[Editor] Headless mode: exiting after {} frame(s)", options.exitAfterFrame);
    }

    editor::EditorApp app;
    app.setRunOptions(options);

    if (!app.initialize()) {
        return 1;
    }

    app.run();
    return 0;
}
