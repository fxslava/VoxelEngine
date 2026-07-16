cmake_minimum_required(VERSION 3.15)
project(DX12App LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # Interpret all C++ sources as UTF-8 regardless of the system codepage.
    # Scoped to CXX so the flag never leaks into nvcc (CUDA) invocations.
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} "-gencode=arch=compute_75,code=compute_75")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release;Retail" CACHE STRING "Available build configurations" FORCE)
endif()

option(ENABLE_PROFILING "Enable GPU Profiling Markers" ON)

include(Dependencies)
include(ProjectSources)
include(CudaPTX)
include(PostBuild) # <-- Наш новый файл

# Поиск DXC (нужен для функции PostBuild)
find_program(DXC_EXE NAMES dxc)
if(DXC_EXE)
    get_filename_component(DXC_DIR "${DXC_EXE}" DIRECTORY)
    set(DXCOMPILER_DLL "${DXC_DIR}/dxcompiler.dll")
    set(DXIL_DLL "${DXC_DIR}/dxil.dll")
endif()

# Отключаем дефолтную сборку .cu
set_source_files_properties(${CUDA_KERNELS} PROPERTIES HEADER_FILE_ONLY TRUE LANGUAGE "" VS_TOOL_OVERRIDE "None")

# ===========================================================================
# 1. БИБЛИОТЕКА ДВИЖКА (ENGINE CORE)
# ===========================================================================
add_library(EngineCore STATIC ${ENGINE_SOURCES} ${IMGUI_SOURCES} ${CUDA_KERNELS})

# Ключевой момент: PUBLIC делает эти пути доступными для DX12App и CudaAlgoTests
target_include_directories(EngineCore PUBLIC 
    src
    ${d3d12memoryallocator_SOURCE_DIR}/include
    ${agilitysdk_SOURCE_DIR}/build/native/include
    ${imgui_SOURCE_DIR} 
    ${imgui_SOURCE_DIR}/backends
    ${entt_SOURCE_DIR}/src
    ${cgltf_SOURCE_DIR}
    ${stb_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${spdlog_SOURCE_DIR}/include
    ${json_SOURCE_DIR}/include
)

target_link_libraries(EngineCore PUBLIC
    d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib
    D3D12MemoryAllocator
    EnTT::EnTT
    CUDA::cuda_driver
    delayimp.lib
    nlohmann_json::nlohmann_json
    spdlog::spdlog
)

if(ENABLE_PROFILING)
    target_compile_definitions(EngineCore PUBLIC USE_PROFILING)
    target_include_directories(EngineCore PUBLIC ${winpixeventruntime_SOURCE_DIR}/Include/WinPixEventRuntime)
    target_link_libraries(EngineCore PUBLIC ${winpixeventruntime_SOURCE_DIR}/bin/x64/WinPixEventRuntime.lib)
endif()

if(MSVC)
    # Прячем /W4 от CUDA, отдаем только C++
    target_compile_options(EngineCore PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    target_compile_definitions(EngineCore PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX __CUDACC__)
    set_target_properties(EngineCore PROPERTIES VS_GLOBAL_IncludePath "${CUDAToolkit_INCLUDE_DIRS};$(IncludePath)")

    target_link_options(EngineCore PUBLIC /DELAYLOAD:nvcuda.dll)

    # Release флаги: объединяем /O2 /Zi /Zo и прячем их от CUDA
    target_compile_options(EngineCore PUBLIC $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/O2 /Zi /Zo>)
    target_link_options(EngineCore PUBLIC $<$<CONFIG:Release>:/DEBUG /OPT:REF /OPT:ICF>)

    # Retail флаги: тоже прячем от CUDA
    target_compile_options(EngineCore PUBLIC $<$<AND:$<CONFIG:Retail>,$<COMPILE_LANGUAGE:CXX>>:/O2 /GL /Gw /GS->)
    target_compile_definitions(EngineCore PUBLIC $<$<CONFIG:Retail>:NDEBUG RETAIL_BUILD>)
    target_link_options(EngineCore PUBLIC $<$<CONFIG:Retail>:/LTCG /OPT:REF /OPT:ICF>)

    target_compile_definitions(EngineCore PUBLIC 
    FMT_CONSTEVAL=constexpr 
    FMT_USE_NONTYPE_TEMPLATE_PARAMETERS=0
)
endif()

# Восстанавливаем папочки для Visual Studio
include(SourceFilters)

# ===========================================================================
# 2. CUDA PTX КОМПИЛЯЦИЯ
# ===========================================================================
compile_kernels_to_ptx("${CUDA_KERNELS}" GENERATED_PTX_FILES)
add_custom_target(CompileKernels ALL DEPENDS ${GENERATED_PTX_FILES})

# ===========================================================================
# 3. ОСНОВНОЕ ПРИЛОЖЕНИЕ
# ===========================================================================
add_executable(${PROJECT_NAME} WIN32 src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE EngineCore)
add_dependencies(${PROJECT_NAME} CompileKernels)
setup_runtime_environment(${PROJECT_NAME}) # Деплоим ресурсы

# ===========================================================================
# 4. UNIT ТЕСТЫ
# ===========================================================================
enable_testing()
add_executable(CudaAlgoTests 
    tests/cuda_algo_tests.cpp 
    tests/test_end_to_end.cpp 
    tests/test_equivalence.cpp
    tests/test_robustness.cpp
    tests/test_benchmarks.cpp
)
target_link_libraries(CudaAlgoTests PRIVATE EngineCore GTest::gtest)
add_dependencies(CudaAlgoTests CompileKernels)
setup_runtime_environment(CudaAlgoTests) # Деплоим те же ресурсы для тестов

add_test(NAME CudaAlgorithms COMMAND CudaAlgoTests)

# ==============================================================================
# ПРОФАЙЛЕРЫ И БЕНЧМАРКИ
# ==============================================================================
# Задаем путь к nvcomp до вызова поддиректории, чтобы find_package внутри сработал
set(nvcomp_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/nvcomp/lib/cmake/nvcomp")

# Подключаем изолированную папку
add_subdirectory(profiler)