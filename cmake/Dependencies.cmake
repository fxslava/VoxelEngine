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

# ---------------------------------------------------------------------------
# IMGUIZMO -- the editor viewport's transform manipulator.
#
# Pinned to 1.9 rather than the newest tag, and the version has to track ImGui's
# rather than simply move forward: tag 1.10 exists solely to adopt the
# ImDrawList::AddPolyline signature introduced in ImGui 1.92.8, so it does not
# compile against the 1.91.8-docking pinned above. Anyone bumping ImGui past
# 1.92.8 has to bump this to 1.10 in the same commit, and vice versa.
#
# SOURCE_SUBDIR points at a directory with no CMakeLists.txt, which is the
# documented way to make FetchContent_MakeAvailable populate the source without
# calling add_subdirectory(). Upstream's own CMakeLists would build five files
# this project does not use (the sequencer, the curve and gradient editors, the
# graph editor) and would not give them ImGui's include path -- it only links
# ImGui in its standalone example configuration. The target below is built the
# same way the vendored ImGui targets are, for the same reason: so /W4 never
# applies to upstream code.
# ---------------------------------------------------------------------------
FetchContent_Declare(ImGuizmo
    GIT_REPOSITORY "https://github.com/CedricGuillemet/ImGuizmo.git"
    GIT_TAG        "1.9"
    SOURCE_SUBDIR  "src")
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

# ---------------------------------------------------------------------------
# JOLT PHYSICS
#
# Pinned to v5.5.0 rather than the newest tag: v5.6.0 added an optional GPU
# compute backend that defaults to JPH_USE_DX12=ON and compiles HLSL with DXC as
# part of its build. engine_physics is required to stay free of D3D12, and this
# project already drives DXC itself (see DXC_EXE in the root CMakeLists), so
# that machinery would be both redundant and a layering violation.
#
# Jolt's CMake lives in Build/, not at the repository root -- hence SOURCE_SUBDIR.
# It is written to be used standalone and configures a number of things that are
# wrong for an embedded build. Every option below is a correction, not a
# preference:
#
#   USE_STATIC_MSVC_RUNTIME_LIBRARY  Jolt would set CMAKE_MSVC_RUNTIME_LIBRARY
#       to /MT for its own subtree. The rest of this project is /MD (see
#       CMAKE_MSVC_RUNTIME_LIBRARY in the root CMakeLists); mixing the two CRTs
#       in one binary is undefined behaviour, and usually a duplicate-symbol
#       link failure.
#   CPP_EXCEPTIONS_ENABLED  With exceptions off, Jolt publishes
#       _HAS_EXCEPTIONS=0 as a *PUBLIC* compile definition. That macro changes
#       the MSVC standard library's ABI, so it would reach every engine_physics
#       translation unit and put its std::string/std::vector at odds with the
#       spdlog, EnTT and STL code compiled everywhere else. This one is not
#       optional.
#   ENABLE_ALL_WARNINGS  Appends /Wall /WX to Jolt's own flags. Upstream code is
#       not subject to our warning policy (same reasoning as the /W0 on the
#       ImGui targets), and a future MSVC finding one new warning inside Jolt
#       must not break this build.
#   INTERPROCEDURAL_OPTIMIZATION  Puts /GL on Jolt's objects in Release. Our
#       Release link passes /DEBUG /OPT:REF /OPT:ICF but no /LTCG, so link.exe
#       would silently restart with LTCG and emit LNK4075 -- and this build is
#       warning-free.
#   FLOATING_POINT_EXCEPTIONS_ENABLED  Unmasks floating point exceptions for the
#       duration of PhysicsSystem::Update. This process also hosts the D3D12 and
#       CUDA drivers, whose threads have no expectation that someone else edited
#       the x87/SSE control word. Turn it back on locally if you are hunting a
#       NaN in physics code.
#   ENABLE_INSTALL  Adds install() and export() rules and writes a
#       JoltConfig.cmake into our build tree. Jolt is a static dependency here
#       and is never installed on its own.
#
# DOUBLE_PRECISION carries the actual requirement: it makes Jolt publish
# JPH_DOUBLE_PRECISION and switch RVec3/RMat44 to double, so world positions stay
# exact at planetary distances (a float's spacing is already ~0.5 m at Earth
# radius). Note that it must be set here and not #define'd by hand -- the macro
# changes Jolt's ABI, so the library and everything that includes its headers
# have to agree on it, which is exactly what a PUBLIC compile definition on the
# Jolt target guarantees.
set(DOUBLE_PRECISION                  ON  CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED            ON  CACHE BOOL "" FORCE)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY   OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS               OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION      OFF CACHE BOOL "" FORCE)
set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL                    OFF CACHE BOOL "" FORCE)
FetchContent_Declare(JoltPhysics
    GIT_REPOSITORY "https://github.com/jrouwe/JoltPhysics.git"
    GIT_TAG        "23dadd0e603f1b321142d4c74df07fce85064989" # v5.5.0
    SOURCE_SUBDIR  "Build")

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
FetchContent_MakeAvailable(D3D12MemoryAllocator AgilitySDK imgui ImGuizmo entt cgltf stb json spdlog googletest)
FetchContent_MakeAvailable(JoltPhysics)

# Jolt does not set optimisation flags for configurations it does not know about,
# and "Retail" is ours. Without this the whole physics library would build at /Od
# in Retail, and its asserts would stay live. Target-scoped on purpose: the same
# gap exists for the other vendored libraries, and silently changing the global
# CMAKE_CXX_FLAGS_RETAIL would alter how all of them are built.
if(MSVC AND TARGET Jolt)
    target_compile_options(Jolt PRIVATE $<$<CONFIG:Retail>:/O2 /Ob2 /Oi /Ot /Gy /GS->)
    target_compile_definitions(Jolt PRIVATE $<$<CONFIG:Retail>:NDEBUG>)
endif()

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
    # ShowDemoWindow(), reachable from the editor's Window menu -- the reference
    # for every widget, and the fastest way to check a style change against the
    # whole set. /OPT:REF drops it from any binary that does not call it, so
    # DX12App is unaffected.
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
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
