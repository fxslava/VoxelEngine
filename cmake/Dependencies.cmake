# Silence the timestamp warning for downloaded ZIP archives. Must come first.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

macro(declare_external_lib name repo tag)
    FetchContent_Declare(${name} GIT_REPOSITORY ${repo} GIT_TAG ${tag})
endmacro()

# Every dependency must be pinned to an immutable tag or commit. Tracking a branch
# makes the build non-reproducible: it silently breaks whenever upstream moves.
declare_external_lib(D3D12MemoryAllocator "https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator.git" "v2.0.1")
# dx12Renderer.cpp initializes the backend through ImGui_ImplDX12_InitInfo with
# SRV allocator callbacks (the API introduced by upstream commit 40b2286d1), so
# any tag from v1.91.6-docking onward works. Still an immutable tag rather than
# the moving "docking" branch -- tracking a branch is what silently broke this
# build when upstream removed the legacy 6-argument overload in 1.93.
declare_external_lib(imgui "https://github.com/ocornut/imgui.git" "v1.91.8-docking")
declare_external_lib(entt "https://github.com/skypjack/entt.git" "v3.13.1")
declare_external_lib(cgltf "https://github.com/jkuhlmann/cgltf.git" "v1.14")
# stb has no release tags; pin the exact commit that the tree was last built against.
declare_external_lib(stb "https://github.com/nothings/stb.git" "2c980bb59875b0d32144a71867fbdebb2f77cd20")
declare_external_lib(json "https://github.com/nlohmann/json.git" "v3.11.3")

# spdlog build slimming: skip its tests and examples.
set(SPDLOG_BUILD_TESTS OFF CACHE INTERNAL "")
set(SPDLOG_BUILD_EXAMPLE OFF CACHE INTERNAL "")
declare_external_lib(spdlog "https://github.com/gabime/spdlog.git" "v1.13.0")

# Google Test
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
declare_external_lib(googletest "https://github.com/google/googletest.git" "v1.14.0")

# Agility SDK (NuGet)
FetchContent_Declare(AgilitySDK URL "https://www.nuget.org/api/v2/package/Microsoft.Direct3D.D3D12/1.614.0#.zip")

# PIX Runtime & RenderDoc API
if(ENABLE_PROFILING)
    FetchContent_Declare(WinPixEventRuntime URL https://www.nuget.org/api/v2/package/WinPixEventRuntime/1.0.240308001)

    set(RENDERDOC_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/renderdoc")
    set(RENDERDOC_HEADER "${RENDERDOC_API_DIR}/renderdoc_app.h")

    if(NOT EXISTS "${RENDERDOC_HEADER}")
        message(STATUS "Downloading renderdoc_app.h from GitHub...")
        file(MAKE_DIRECTORY "${RENDERDOC_API_DIR}")
        file(DOWNLOAD 
            "https://raw.githubusercontent.com/baldurk/renderdoc/v1.x/renderdoc/api/app/renderdoc_app.h" 
            "${RENDERDOC_HEADER}"
            TIMEOUT 10
            SHOW_PROGRESS
            STATUS DOWNLOAD_STATUS
        )
        list(GET DOWNLOAD_STATUS 0 STATUS_CODE)
        if(NOT STATUS_CODE EQUAL 0)
            message(FATAL_ERROR "Failed to download renderdoc_app.h")
        endif()
    endif()
endif()

# Materialize every library. All of them must be declared above this line.
FetchContent_MakeAvailable(D3D12MemoryAllocator AgilitySDK imgui entt cgltf stb json spdlog googletest)

# --- IMGUI SOURCES ---
# Split along ImGui's own core/backend seam so the layered targets can consume it.
# The core widgets are platform-agnostic and are used by engine_core
# (debugRegistry.cpp draws the debug variable panel); only the backends touch
# d3d12 and the Win32 message loop, so they belong to engine_renderer.
set(IMGUI_CORE_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
)

set(IMGUI_BACKEND_SOURCES
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
)

# Aggregate, kept for SourceFilters and any consumer expecting the old name.
set(IMGUI_SOURCES ${IMGUI_CORE_SOURCES} ${IMGUI_BACKEND_SOURCES})

if(ENABLE_PROFILING)
    FetchContent_MakeAvailable(WinPixEventRuntime)
endif()

find_package(CUDAToolkit REQUIRED)