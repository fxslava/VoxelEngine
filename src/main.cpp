#include <windows.h>
#include <shellapi.h>
#include <cstdio>
#include <string>
#include "core/logger.h"
#include "core/engine.h"

namespace {
    // --exit-after-frame <N> : run exactly N frames, then shut down cleanly (exit 0).
    // --dump-buffers <node>  : on the final frame, request an intermediate-buffer dump for <node>.
    core::EngineRunOptions parseCommandLine() {
        core::EngineRunOptions options;

        int argc = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        if (!argv) return options;

        for (int i = 1; i < argc; ++i) {
            if (wcscmp(argv[i], L"--exit-after-frame") == 0 && i + 1 < argc) {
                options.exitAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--dump-buffers") == 0 && i + 1 < argc) {
                const LPWSTR nodeArg = argv[++i];
                const int len = WideCharToMultiByte(CP_UTF8, 0, nodeArg, -1, nullptr, 0, nullptr, nullptr);
                if (len > 1) {
                    std::string node(static_cast<size_t>(len - 1), '\0');
                    WideCharToMultiByte(CP_UTF8, 0, nodeArg, -1, node.data(), len, nullptr, nullptr);
                    options.dumpBuffersNode = std::move(node);
                }
            }
        }
        LocalFree(argv);
        return options;
    }
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    core::Logger::init();

    const core::EngineRunOptions options = parseCommandLine();
    if (options.exitAfterFrame > 0) {
        LOG_INFO("[CLI] Headless mode: exiting after {} frame(s)", options.exitAfterFrame);
    }

    core::Engine engine;
    engine.setRunOptions(options);

    if (engine.initialize()) {
        engine.run();
    }
    return 0;
}
