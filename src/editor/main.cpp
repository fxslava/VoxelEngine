#include <windows.h>
#include <shellapi.h>

#include <cctype>
#include <string>

#include "compute/svo/sectorCodec.h"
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
    // --view-mode <name>     : start in a viewport debug view. One of the names
    //                          in renderer::kViewportRenderModeNames, matched
    //                          case-insensitively with spaces removed, so
    //                          `pagelods` and "Page LODs" are the same thing.
    //                          Chiefly for `pagelods`, which is the only direct
    //                          evidence about what the paging feedback asks for
    //                          and was otherwise unreachable without a mouse.
    // --headless             : follow a fixed camera route and render the scene
    //                          at a pinned 1920x1080 instead of reading the
    //                          mouse and the dock layout. Implied by
    //                          --exit-after-frame, which is the only way a run
    //                          ends without a hand on the window. See
    //                          EditorRunOptions::headless.
    // --dump-diagnostics     : take the "Dump diagnostics" snapshot on the last
    //                          frame -- every density slot, every cached
    //                          geometry block, the last PageID readback and the
    //                          scout's per-ray records, under
    //                          logs/diagnostics/. Needs --exit-after-frame,
    //                          which is what defines "the last frame".
    // --raw-codec            : store voxelized density UNCOMPRESSED, so neither
    //                          pack_bitstream_kernel nor the decoder runs. A
    //                          diagnostic that leaves the sector keys, the
    //                          cascades and the page indices exactly as they
    //                          are -- see sectorCodec.h. Costs ~3x the L2 bytes.
    //                          Equivalent to setting DX12_RAW_CODEC.

    /// Lowercased with spaces stripped, so the combo's labels can be typed on a
    /// command line without quoting.
    std::string normalizeModeName(const std::string& text) {
        std::string out;
        out.reserve(text.size());
        for (const char c : text) {
            if (c == ' ' || c == '-' || c == '_') continue;
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return out;
    }

    /// The mode @p name selects, or Count when nothing matches -- which is the
    /// "leave it alone" value, so a typo is a warning rather than a black
    /// viewport somebody spends ten minutes on.
    renderer::ViewportRenderMode parseViewMode(const std::string& name) {
        const std::string wanted = normalizeModeName(name);
        for (size_t i = 0; i < static_cast<size_t>(renderer::ViewportRenderMode::Count); ++i) {
            if (normalizeModeName(renderer::kViewportRenderModeNames[i]) == wanted) {
                return static_cast<renderer::ViewportRenderMode>(i);
            }
        }
        return renderer::ViewportRenderMode::Count;
    }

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
            } else if (wcscmp(argv[i], L"--headless") == 0) {
                options.headless = true;
            } else if (wcscmp(argv[i], L"--dump-diagnostics") == 0) {
                options.dumpDiagnosticsOnExit = true;
            } else if (wcscmp(argv[i], L"--raw-codec") == 0) {
                compute::svo::setSectorCodecBypass(true);
            } else if (wcscmp(argv[i], L"--view-mode") == 0 && i + 1 < argc) {
                const std::string name = narrow(argv[++i]);
                options.viewMode = parseViewMode(name);
                if (options.viewMode == renderer::ViewportRenderMode::Count) {
                    LOG_WARN("[Editor] --view-mode '{}' names no viewport mode; starting Lit. "
                             "The names are the ones in the viewport's combo.", name);
                }
            }
        }

        LocalFree(argv);

        // A frame limit is the only thing that ends a run without a window
        // close, so it is by construction unattended -- and an unattended run
        // that reads the mouse is the one that flew the camera off the terrain.
        if (options.exitAfterFrame > 0) options.headless = true;

        return options;
    }
}

int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) {
    core::Logger::init();

    const editor::EditorRunOptions options = parseCommandLine();
    if (options.headless) {
        LOG_INFO("[Editor] Headless: fixed camera route, scene target pinned to {}x{}, "
                 "exiting after {} frame(s).",
                 options.headlessWidth, options.headlessHeight, options.exitAfterFrame);
    }

    editor::EditorApp app;
    app.setRunOptions(options);

    if (!app.initialize()) {
        return 1;
    }

    app.run();
    return 0;
}
