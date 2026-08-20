#include <windows.h>
#include <shellapi.h>

#include <string>

#include "core/logger.h"
#include "editor/editorApp.h"

namespace {
    // Narrows a command line argument to the ANSI string the rest of the editor
    // uses for paths. WideCharToMultiByte rather than a std::string(begin, end)
    // truncation, so a path with non-Latin characters survives.
    std::string narrow(const wchar_t* text) {
        const int needed = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
        if (needed <= 1) return {};

        std::string result(static_cast<size_t>(needed - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), needed, nullptr, nullptr);
        return result;
    }

    // --exit-after-frame <N> : draw exactly N frames, then shut down cleanly.
    //                          Mirrors the game's switch so the editor can be
    //                          smoke-tested unattended.
    // --scene <path>         : open this .scene at startup.
    // --play                 : enter Play mode immediately after opening it.
    // --voxel-smooth         : draw the voxel world as the Marching Cubes
    //                          surface rather than as discrete cubes. The same
    //                          switch the Viewport Settings panel flips, exposed
    //                          on the command line so an unattended run can
    //                          exercise both representations.
    // --voxelize-layer [uuid]: press "Voxelize Procedural Layer" once the scene
    //                          has settled, on that layer or on the first one in
    //                          the scene. The only way to exercise the bake's
    //                          EDITOR wiring without a hand on the mouse -- see
    //                          EditorRunOptions::voxelizeOnStartup.
    // --voxelize-after <N>   : how many frames to wait first. Default 120.
    editor::EditorRunOptions parseCommandLine() {
        editor::EditorRunOptions options;

        int argc = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        if (!argv) return options;

        for (int i = 1; i < argc; ++i) {
            if (wcscmp(argv[i], L"--exit-after-frame") == 0 && i + 1 < argc) {
                options.exitAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--scene") == 0 && i + 1 < argc) {
                options.startupScene = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--play") == 0) {
                options.autoPlay = true;
            } else if (wcscmp(argv[i], L"--voxel-smooth") == 0) {
                options.smoothVoxels = true;
            } else if (wcscmp(argv[i], L"--voxelize-layer") == 0) {
                options.voxelizeOnStartup = true;

                // The uuid is OPTIONAL, so the next token is only consumed when
                // it is not another switch. `--voxelize-layer --exit-after-frame
                // 400` has to mean "the first layer", not "the layer whose uuid
                // is --exit-after-frame".
                if (i + 1 < argc && argv[i + 1][0] != L'-') {
                    options.voxelizeLayer = _wcstoui64(argv[++i], nullptr, 16);
                }
            } else if (wcscmp(argv[i], L"--voxelize-after") == 0 && i + 1 < argc) {
                options.voxelizeAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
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
