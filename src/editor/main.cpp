#include <windows.h>
#include <shellapi.h>

#include <cctype>
#include <cwchar>
#include <vector>
#include <d3d12sdklayers.h>
#include <string>
#include <stdexcept>

#ifdef VOXEL_DX12_ONLY
#include "editor/nativeEntry.h"
#include "editor/input/sectionReplay.h"
#include <filesystem>
#else
#include "compute/svo/sectorCodec.h"
#include "editor/contentDirectory.h"
#endif
#include "core/logger.h"
#include "editor/editorApp.h"
#include "editor/input/splineGesture.h"
#include "editor/backendSelection.h"

namespace {
    std::string narrow(const wchar_t* text) {
        const int needed = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
        if (needed <= 1) return {};

        std::string result(static_cast<size_t>(needed - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), needed, nullptr, nullptr);
        return result;
    }

    std::string normalizeModeName(const std::string& text) {
        std::string out;
        out.reserve(text.size());
        for (const char c : text) {
            if (c == ' ' || c == '-' || c == '_') continue;
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return out;
    }

    // Matched the same way parseViewMode matches: against the panel's own combo labels,

    // case-insensitively with spaces stripped, so the flag and the UI can never name

    // two different sets of modes.

    std::string squash(std::string text) {

        std::string out;

        for (const char c : text) {

            if (c == ' ' || c == '_' || c == '-') continue;

            out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        }

        return out;

    }


    editor::ToroidalSliceMode parseToroidalSlice(const std::string& name) {

        const std::string wanted = squash(name);

        for (uint32_t i = 0; i < (uint32_t)editor::ToroidalSliceMode::Count; ++i) {

            if (squash(editor::kToroidalSliceModeNames[i]) == wanted) {

                return (editor::ToroidalSliceMode)i;

            }

        }

        LOG_WARN("[Editor] --toroidal-slice '{}' names no slice mode; using 3D.", name);

        return editor::ToroidalSliceMode::Volume;

    }


    editor::Toroidal2DPlane parseToroidal2DPlane(const std::string& name) {


        const std::string wanted = squash(name);


        for (uint32_t i = 0; i < (uint32_t)editor::Toroidal2DPlane::Count; ++i) {


            if (squash(editor::kToroidal2DPlaneNames[i]) == wanted) {


                return (editor::Toroidal2DPlane)i;


            }


        }


        LOG_WARN("[Editor] --toroidal-2d-plane '{}' names no plane; using XZ.", name);


        return editor::Toroidal2DPlane::XZ;


    }



    editor::ToroidalColorMode parseToroidalColor(const std::string& name) {

        const std::string wanted = squash(name);

        for (uint32_t i = 0; i < (uint32_t)editor::ToroidalColorMode::Count; ++i) {

            if (squash(editor::kToroidalColorModeNames[i]) == wanted) {

                return (editor::ToroidalColorMode)i;

            }

        }

        LOG_WARN("[Editor] --toroidal-color '{}' names no colour mode; using LOD Level.", name);

        return editor::ToroidalColorMode::Cascade;

    }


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
            if (wcscmp(argv[i], L"--exercise-splines") == 0 || wcscmp(argv[i], L"--exercise-spline-gizmos") == 0) {
                options.exerciseSplineGizmos |= wcscmp(argv[i], L"--exercise-spline-gizmos") == 0;
                options.exerciseSplines = true;
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-camera") == 0) {
                options.exerciseCamera = true;
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-shortcuts") == 0) {
                options.exerciseShortcuts = true;
                continue;
            }
            if (wcscmp(argv[i], L"--no-splash") == 0) {
                options.noSplash = true;
                continue;
            }
            if (wcscmp(argv[i], L"--initial-camera") == 0 && i+5 < argc) {
                options.headlessCameraSet = true;
                for (auto& v : options.headlessEye) v = static_cast<float>(_wtof(argv[++i]));
                options.headlessPitch = static_cast<float>(_wtof(argv[++i]));
                options.headlessPivot = static_cast<float>(_wtof(argv[++i]));
                continue;
            }
            if (wcscmp(argv[i], L"--sculpt-start") == 0) {
                if (++i>=argc) throw std::invalid_argument("Missing --sculpt-start tick");
                wchar_t* end=nullptr;
                const auto tick=std::wcstoul(argv[i],&end,10);
                if (*end || tick<20 || tick>100000)
                    throw std::invalid_argument("--sculpt-start expects a tick from 20 to 100000");
                options.sculptStart=static_cast<uint32_t>(tick);
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-stroke") == 0 && i+1 < argc) {
                options.strokeReplay=narrow(argv[++i]);
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-clay") == 0) {
                if (i+2>=argc) throw std::invalid_argument("Expected alpha index and radius");
                wchar_t* end=nullptr;
                const auto index=std::wcstol(argv[++i],&end,10);
                if (*end || index<0 || index>9) throw std::invalid_argument("Expected built-in alpha 0..9");
                options.clayAlpha=int(index);
                options.clayRadius=std::wcstof(argv[++i],&end);
                if (*end || !(options.clayRadius>=.05f && options.clayRadius<=500))
                    throw std::invalid_argument("Expected radius between 0.05 and 500 metres");
                options.exerciseSculpt=options.showSculpt=true;
                options.liveSculpt="voxel";
                continue;
            }
            if (wcscmp(argv[i], L"--clay-cut") == 0) {
                options.clayCut=true;
                continue;
            }
            if (wcscmp(argv[i], L"--stationary-sculpt") == 0) {
                options.stationarySculpt=true;
                continue;
            }
            if (wcscmp(argv[i], L"--sculpt-travel") == 0) {
                options.sculptTravel=true;
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-sculpt-live") == 0) {
                if (++i>=argc) throw std::invalid_argument("Missing --exercise-sculpt-live mode");
                const auto mode=narrow(argv[i]);
                if (mode!="height" && mode!="voxel" && mode!="cancel-height" && mode!="cancel-voxel")
                    throw std::invalid_argument("Unknown --exercise-sculpt-live mode");
                options.liveSculpt=mode;
                options.exerciseSculpt=options.showSculpt=true;
                continue;
            }
            if (wcscmp(argv[i], L"--exercise-sculpt") == 0) {
                options.exerciseSculpt = options.showSculpt = true;
                continue;
            }
            if (wcscmp(argv[i], L"--show-sculpt") == 0 || wcscmp(argv[i], L"--show-sculpt-voxel") == 0) {
                options.showSculpt = true;
                options.startVoxelSculpt = wcscmp(argv[i], L"--show-sculpt-voxel") == 0;
                continue;
            }
            if (wcscmp(argv[i], L"--terrain-script") == 0 && i+1 < argc) {
                options.terrainScript = std::filesystem::absolute(argv[++i]).string();
                continue;
            }
            if (wcscmp(argv[i], L"--capture-dir") == 0 && i+1 < argc) {
                options.captureDir = std::filesystem::absolute(argv[++i]).string();
                continue;
            }
            if (wcscmp(argv[i], L"--debug-layer") == 0) { options.debugLayer = true; continue; }
#ifdef VOXEL_DX12_ONLY
            const std::wstring_view flag = argv[i];
            if (flag == L"--gpu-validation" || flag == L"--dred") continue;
            if (flag == L"--exercise-device-removal") { options.exerciseDeviceRemoval = true; continue; }
            if (flag == L"--exercise-authoring") { options.exerciseAuthoring = true; continue; }
            if (flag == L"--exercise-edits") { options.exerciseEdits = true; continue; }
            if (flag != L"--play" && flag != L"--no-feedback" && flag != L"--switch-scene" && flag != L"--scene" && flag != L"--headless" && flag != L"--headless-size" &&
                flag != L"--headless-camera" && flag != L"--headless-pitch" &&
                flag != L"--headless-pivot" && flag != L"--exit-after-frame" &&
                flag != L"--voxelize-layer" && flag != L"--voxelize-after" &&
                flag != L"--save-scene" && flag != L"--save-after" &&
                flag != L"--profile-dump" && flag != L"--profiler" && flag != L"--view-mode")
                throw std::invalid_argument("Unsupported DX12 editor option: " + narrow(argv[i]));
#endif
            if (wcscmp(argv[i], L"--exit-after-frame") == 0 && i + 1 < argc) {
                options.exitAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--switch-scene") == 0 && i + 1 < argc) {
                options.switchScene = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--scene") == 0 && i + 1 < argc) {
                options.startupScene = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--play") == 0) {
                options.autoPlay = true;
            } else if (wcscmp(argv[i], L"--voxel-smooth") == 0) {
                options.smoothVoxels = true;
            } else if (wcscmp(argv[i], L"--voxelize-layer") == 0) {
                options.voxelizeOnStartup = true;

                if (i + 1 < argc && argv[i + 1][0] != L'-') {
                    options.voxelizeLayer = _wcstoui64(argv[++i], nullptr, 16);
                }
            } else if (wcscmp(argv[i], L"--voxelize-after") == 0 && i + 1 < argc) {
                options.voxelizeAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--save-scene") == 0 && i + 1 < argc) {
                options.saveScenePath = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--save-after") == 0 && i + 1 < argc) {
                options.saveAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--headless") == 0) {
                options.headless = true;
            } else if (wcscmp(argv[i], L"--profiler") == 0) {
                options.showProfiler = true;
            } else if (wcscmp(argv[i], L"--toroidal-debug") == 0) {
                options.showToroidal = true;
            } else if (wcscmp(argv[i], L"--toroidal-2d") == 0) {
                options.showToroidal2D = true;
            } else if (wcscmp(argv[i], L"--toroidal-2d-plane") == 0 && i + 1 < argc) {
                options.showToroidal2D  = true;
                options.toroidal2DPlane = parseToroidal2DPlane(narrow(argv[++i]));
            } else if (wcscmp(argv[i], L"--toroidal-slice") == 0 && i + 1 < argc) {
                options.showToroidal  = true;
                options.toroidalSlice = parseToroidalSlice(narrow(argv[++i]));
            } else if (wcscmp(argv[i], L"--toroidal-color") == 0 && i + 1 < argc) {
                options.showToroidal  = true;
                options.toroidalColor = parseToroidalColor(narrow(argv[++i]));
            } else if (wcscmp(argv[i], L"--toroidal-lod") == 0 && i + 1 < argc) {
                // Cascade only. It is shared by both toroidal views, so it must not decide
                // WHICH of them opens -- that is what --toroidal-debug and --toroidal-2d
                // are for, and a flag that silently opens a second window makes a run's
                // configuration something you have to read the parser to know.
                options.toroidalLod = _wtoi(argv[++i]);
            } else if (wcscmp(argv[i], L"--profile-dump") == 0 && i + 1 < argc) {
                options.profileDumpPath = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--dump-diagnostics") == 0) {
                options.dumpDiagnosticsOnExit = true;
            } else if (wcscmp(argv[i], L"--raw-codec") == 0) {
#ifndef VOXEL_DX12_ONLY
                compute::svo::setSectorCodecBypass(true);
#endif
            } else if (wcscmp(argv[i], L"--render-list") == 0) {
                options.renderListModeSet = true;

                if (i + 1 < argc && argv[i + 1][0] != L'-') {
                    const std::string mode = narrow(argv[++i]);
                    options.renderListSeamless = (normalizeModeName(mode) != "maxdetail");
                }
            } else if (wcscmp(argv[i], L"--no-feedback") == 0) {
                options.disableFeedback = true;
            } else if (wcscmp(argv[i], L"--trace-holes") == 0) {
                options.traceHoles = true;
            } else if (wcscmp(argv[i], L"--trace-geometry") == 0 && i + 1 < argc) {
                options.traceGeometryPath = narrow(argv[++i]);
                options.traceHoles        = true;
            } else if (wcscmp(argv[i], L"--replay-geometry") == 0 && i + 1 < argc) {
                options.replayGeometryPath = narrow(argv[++i]);
            } else if (wcscmp(argv[i], L"--replay-seek") == 0 && i + 1 < argc) {
                options.replaySeekSet   = true;
                options.replaySeekFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--replay-until") == 0 && i + 1 < argc) {
                options.replayUntilSet   = true;
                options.replayUntilFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--cursor-walk") == 0 && i + 1 < argc) {
                options.cursorWalk = static_cast<uint32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--cursor-lod") == 0 && i + 1 < argc) {
                options.cursorLod = static_cast<uint32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--pick-lod") == 0 && i + 1 < argc) {
                options.rayLod = static_cast<uint32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--probe-unit") == 0 && i + 4 < argc) {
                options.probeRequested = true;
                options.probeIsChunk   = false;
                options.probeLod = static_cast<uint32_t>(_wtoi(argv[++i]));
                options.probeX   = static_cast<int32_t>(_wtoi(argv[++i]));
                options.probeY   = static_cast<int32_t>(_wtoi(argv[++i]));
                options.probeZ   = static_cast<int32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--probe-chunk") == 0 && i + 4 < argc) {
                options.probeRequested = true;
                options.probeIsChunk   = true;
                options.probeLod = static_cast<uint32_t>(_wtoi(argv[++i]));
                options.probeX   = static_cast<int32_t>(_wtoi(argv[++i]));
                options.probeY   = static_cast<int32_t>(_wtoi(argv[++i]));
                options.probeZ   = static_cast<int32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--probe-after") == 0 && i + 1 < argc) {
                options.probeAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--probe-finest") == 0 && i + 1 < argc) {
                options.probeFinestLod = static_cast<uint32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--pick-settle") == 0 && i + 1 < argc) {
                options.pickSettleFrames = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--headless-camera") == 0 && i + 3 < argc) {
                options.headlessCameraSet = true;
                options.headlessEye[0] = static_cast<float>(_wtof(argv[++i]));
                options.headlessEye[1] = static_cast<float>(_wtof(argv[++i]));
                options.headlessEye[2] = static_cast<float>(_wtof(argv[++i]));
                options.headless = true;
            } else if (wcscmp(argv[i], L"--headless-pitch") == 0 && i + 1 < argc) {
                options.headlessPitch = static_cast<float>(_wtof(argv[++i]));
            } else if (wcscmp(argv[i], L"--headless-pivot") == 0 && i + 1 < argc) {
                options.headlessPivot = static_cast<float>(_wtof(argv[++i]));
            } else if (wcscmp(argv[i], L"--headless-size") == 0 && i + 2 < argc) {
                options.headlessWidth  = static_cast<uint32_t>(_wtoi(argv[++i]));
                options.headlessHeight = static_cast<uint32_t>(_wtoi(argv[++i]));
                options.headless       = true;
            } else if (wcscmp(argv[i], L"--pick-pixel") == 0 && i + 2 < argc) {
                options.pickRequested = true;
                options.pickPixelX = static_cast<uint32_t>(_wtoi(argv[++i]));
                options.pickPixelY = static_cast<uint32_t>(_wtoi(argv[++i]));
            } else if (wcscmp(argv[i], L"--pick-after") == 0 && i + 1 < argc) {
                options.pickAfterFrame = static_cast<uint64_t>(_wtoi64(argv[++i]));
            } else if (wcscmp(argv[i], L"--view-mode") == 0 && i + 1 < argc) {
                const std::string name = narrow(argv[++i]);
                options.viewMode = parseViewMode(name);
                if (options.viewMode == renderer::ViewportRenderMode::Count) {
                    LOG_WARN("[Editor] --view-mode '{}' names no viewport mode; starting Lit. "
                             "The names are the ones in the viewport's combo.", name);
                }
            }
#ifdef VOXEL_DX12_ONLY
            else throw std::invalid_argument("Missing value for " + narrow(argv[i]));
#endif
        }

        LocalFree(argv);

        if (options.exitAfterFrame > 0) options.headless = true;
#ifdef VOXEL_DX12_ONLY
        if (options.exitAfterFrame >= 130 && options.headlessCameraSet) {
            editor::sectionReplay().start();
            // The camera controller and viewport must receive the replayed input.
            if (editor::sectionReplay().enabled()) options.headless=false;
        }
#endif
        if (options.exerciseCamera && (!options.headlessCameraSet || options.exitAfterFrame < 65 ||
            options.exerciseShortcuts || options.exerciseSculpt || options.exerciseSplines))
            throw std::invalid_argument("Camera input replay needs a fixed camera, exclusive input and at least 65 frames");
        if (options.exerciseShortcuts) options.exitAfterFrame = 130;
        if (options.exerciseSplines) {
            if (!options.headlessCameraSet || options.exerciseShortcuts || options.exerciseSculpt ||
                !options.terrainScript.empty() || !options.switchScene.empty())
                throw std::invalid_argument("Spline replay requires a fixed camera and exclusive input.");
            options.headless = true;
            options.exitAfterFrame = options.exerciseSplineGizmos ? editor::SplineGesture::end : 135;
        }
        if (!options.strokeReplay.empty()) {
            if (options.sculptStart<30 || options.clayAlpha<0 || !options.headlessCameraSet)
                throw std::invalid_argument("Stroke replay requires --exercise-clay, a camera and start >=30");
            options.showSculpt=false;
            if (options.strokeReplay=="docked") options.headless=false;
        }

        return options;
    }
}

#ifdef VOXEL_DX12_ONLY
int editor::runNativeEditor(Microsoft::WRL::ComPtr<ID3D12InfoQueue>* debugQueue) {
    auto options = parseCommandLine();
    if (options.startupScene.empty()) options.startupScene = "assets/scenes/Mountain.scene";
    if (options.startupScene=="assets/scenes/Mountain.scene" && !options.headlessCameraSet &&
        !options.headless && options.terrainScript.empty() && !options.exerciseCamera && !options.exerciseSculpt) {
        options.headlessCameraSet=true;
        options.headlessEye[0]=-105.47f;
        options.headlessEye[1]=32.24f;
        options.headlessEye[2]=17.f;
        options.headlessPitch=.22f;
        options.headlessPivot=3.f;
    }
    if (renderer::isPageFeedbackMode(options.viewMode))
        throw std::invalid_argument("PageID feedback views require the CUDA editor");
    if (options.exerciseDeviceRemoval && (!options.headless || options.exitAfterFrame < 65))
        throw std::invalid_argument("--exercise-device-removal requires --exit-after-frame 65 or later");
    if (options.exerciseEdits && (!options.headless || options.exitAfterFrame < 125))
        throw std::invalid_argument("--exercise-edits requires --exit-after-frame 125 or later");
    if (!options.headlessWidth || !options.headlessHeight ||
        options.headlessWidth > 8192 || options.headlessHeight > 8192)
        throw std::invalid_argument("Invalid viewport");
#else
int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) {
    try {
        editor::selectContentDirectory();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n",e.what());
        return 1;
    }
    core::Logger::init();

    const editor::EditorRunOptions options = parseCommandLine();
    if (options.debugLayer || std::getenv("ISOLITH_DRED")) {
        Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings> report;
        if(SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&report)))) {
            report->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            report->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
    }
    if (options.debugLayer) {
        Microsoft::WRL::ComPtr<ID3D12Debug> debug;
        if (FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            LOG_ERROR("D3D12 debug layer unavailable");
            return 2;
        }
        debug->EnableDebugLayer();
        LOG_INFO("D3D12 debug layer enabled");
    }
#endif
    if (!options.captureDir.empty()) std::filesystem::create_directories(options.captureDir);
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

#ifdef VOXEL_DX12_ONLY
    if (debugQueue) DX_CHECK(app.nativeDevice()->QueryInterface(IID_PPV_ARGS(debugQueue->GetAddressOf())));
    Microsoft::WRL::ComPtr<ID3D12InfoQueue1> diagnostics;
    DWORD cookie = 0;
    if (debugQueue && SUCCEEDED(debugQueue->As(&diagnostics))) {
        DX_CHECK(diagnostics->RegisterMessageCallback(
            [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY severity, D3D12_MESSAGE_ID id,
               LPCSTR message, void*) {
                if (severity <= D3D12_MESSAGE_SEVERITY_ERROR)
                    LOG_ERROR("[D3D12] #{} {}", unsigned(id), message);
            }, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &cookie));
    }
    int result = 0;
    try {
        app.run();
    } catch (const std::exception& e) {
        LOG_ERROR("Native editor failed: {}",e.what());
        result = 1;
    }
    const HRESULT reason = app.nativeDevice()->GetDeviceRemovedReason();
    if (FAILED(reason)) {
        LOG_ERROR("Device removed: {:#x} scene={} debug={}", unsigned(reason),
                  options.startupScene, debugQueue != nullptr);
        result = 1;
        Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> dred;
        if (SUCCEEDED(app.nativeDevice()->QueryInterface(IID_PPV_ARGS(&dred)))) {
            D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT breadcrumbs{};
            const auto hr = dred->GetAutoBreadcrumbsOutput(&breadcrumbs);
            LOG_ERROR("DRED breadcrumbs hr={:#x} lists={}", unsigned(hr),
                      breadcrumbs.pHeadAutoBreadcrumbNode != nullptr);
            if (SUCCEEDED(hr)) {
                auto name=[](const char* a, const wchar_t* w) {
                    return a ? std::string(a) : w ? narrow(w) : std::string("unnamed");
                };
                for (auto* p = breadcrumbs.pHeadAutoBreadcrumbNode; p; p = p->pNext) {
                    if (!p->pLastBreadcrumbValue) continue;
                    const auto n = *p->pLastBreadcrumbValue;
                    if (n >= p->BreadcrumbCount) continue;
                    LOG_ERROR("Incomplete queue={} list={} ptr={} completed={}/{} next op={}",
                              name(p->pCommandQueueDebugNameA,p->pCommandQueueDebugNameW),
                              name(p->pCommandListDebugNameA,p->pCommandListDebugNameW),
                              static_cast<const void*>(p->pCommandList),
                              n,p->BreadcrumbCount,p->pCommandHistory ? int(p->pCommandHistory[n]) : -1);
                }
            }
            Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData1> extended;
            D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 events{};
            if(SUCCEEDED(dred.As(&extended)) && SUCCEEDED(extended->GetAutoBreadcrumbsOutput1(&events))) {
                for(auto* node=events.pHeadAutoBreadcrumbNode; node; node=node->pNext) {
                    if(!node->pLastBreadcrumbValue || !node->pBreadcrumbContexts) continue;
                    const UINT done=*node->pLastBreadcrumbValue;
                    if(done>=node->BreadcrumbCount) continue;
                    const D3D12_DRED_BREADCRUMB_CONTEXT* last=nullptr;
                    for(UINT i=0;i<node->BreadcrumbContextsCount;++i) {
                        auto& entry=node->pBreadcrumbContexts[i];
                        if(entry.pContextString && entry.BreadcrumbIndex<=done &&
                            (!last || entry.BreadcrumbIndex>=last->BreadcrumbIndex)) last=&entry;
                    }
                    if(last) LOG_ERROR("DRED list={} marker[{}]={}",static_cast<const void*>(node->pCommandList),
                                       last->BreadcrumbIndex,narrow(last->pContextString));
                }
            }
            D3D12_DRED_PAGE_FAULT_OUTPUT fault{};
            const auto faultResult = dred->GetPageFaultAllocationOutput(&fault);
            LOG_ERROR("DRED page fault hr={:#x} address={:#x}", unsigned(faultResult),fault.PageFaultVA);
            if (SUCCEEDED(faultResult)) {
                auto allocations=[](const char* state, const D3D12_DRED_ALLOCATION_NODE* node) {
                    for (; node; node=node->pNext)
                        LOG_ERROR("DRED {} type={} name={}",state,unsigned(node->AllocationType),
                                  node->ObjectNameA ? std::string(node->ObjectNameA) : node->ObjectNameW ? narrow(node->ObjectNameW) : "unnamed");
                };
                allocations("live",fault.pHeadExistingAllocationNode);
                allocations("released",fault.pHeadRecentFreedAllocationNode);
            }
        }
    }
    if (diagnostics) diagnostics->UnregisterMessageCallback(cookie);
    if (FAILED(reason))
        throw std::runtime_error("The Direct3D 12 device was removed. Check the graphics driver and restart ISOLITH.");
    return app.failedToBoot() ? 1 : result;
#else
    app.run();
    if (app.failedComputeStartup()) return editor::kCudaBootFailed;
    if (options.debugLayer) {
        Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
        if (FAILED(app.nativeDevice()->QueryInterface(IID_PPV_ARGS(&info)))) return 2;
        const auto count = info->GetNumStoredMessages();
        bool failed = info->GetNumMessagesDiscardedByMessageCountLimit() != 0;
        for (UINT64 i = 0; i < count; ++i) {
            SIZE_T bytes = 0;
            if (FAILED(info->GetMessage(i, nullptr, &bytes))) return 2;
            std::vector<char> data(bytes);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(data.data());
            if (FAILED(info->GetMessage(i, msg, &bytes))) return 2;
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
                LOG_WARN("D3D12 #{} {}", unsigned(msg->ID), msg->pDescription);
            failed |= msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR;
        }
        if (failed) return 2;
    }
    return app.failedToBoot() ? 1 : 0;
#endif
}
