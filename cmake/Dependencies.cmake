# В самом начале файла глушим предупреждение для ZIP-архивов
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

macro(declare_external_lib name repo tag)
    FetchContent_Declare(${name} GIT_REPOSITORY ${repo} GIT_TAG ${tag})
endmacro()

declare_external_lib(D3D12MemoryAllocator "https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator.git" "v2.0.1")
declare_external_lib(imgui "https://github.com/ocornut/imgui.git" "docking")
declare_external_lib(entt "https://github.com/skypjack/entt.git" "v3.13.1")
declare_external_lib(cgltf "https://github.com/jkuhlmann/cgltf.git" "v1.14")
declare_external_lib(stb "https://github.com/nothings/stb.git" "master")
declare_external_lib(json "https://github.com/nlohmann/json.git" "v3.11.3")

# Оптимизация сборки spdlog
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

# Инициализируем все библиотеки (ОШИБКА БЫЛА ЗДЕСЬ, spdlog не был объявлен выше)
FetchContent_MakeAvailable(D3D12MemoryAllocator AgilitySDK imgui entt cgltf stb json spdlog googletest)

# --- ИСХОДНИКИ IMGUI ---
set(IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
)

if(ENABLE_PROFILING)
    FetchContent_MakeAvailable(WinPixEventRuntime)
endif()

find_package(CUDAToolkit REQUIRED)