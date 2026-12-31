cmake_minimum_required(VERSION 3.15)
project(DX12App VERSION 0.15.3 LANGUAGES CXX)

# Keep nvcc and all Toolkit imports outside the native D3D12 application.
# Explicit ON requires a working Toolkit; AUTO also supports a fresh Windows SDK install.
set(VOXEL_ENABLE_CUDA AUTO CACHE STRING "Build the CUDA editor, PTX and CUDA tests (AUTO, ON, OFF)")
set_property(CACHE VOXEL_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
if(VOXEL_ENABLE_CUDA STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    set(VOXEL_ENABLE_CUDA ${CMAKE_CUDA_COMPILER})
endif()
if(VOXEL_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
else()
    message(STATUS "Native D3D12 only. CUDA targets disabled.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # Interpret all C++ sources as UTF-8 regardless of the system codepage.
    # Scoped to CXX so the flag never leaks into nvcc (CUDA) invocations.
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} "-gencode=arch=compute_75,code=compute_75")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Group targets into folders in IDE generators (Visual Studio / Xcode). Inert
# under Ninja; see the "vs" configure preset for a generator that honours it.
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release;Retail" CACHE STRING "Available build configurations" FORCE)
endif()

option(ENABLE_PROFILING "Enable GPU Profiling Markers" ON)

include(Dependencies)
include(ProjectSources)
if(VOXEL_ENABLE_CUDA)
    include(CudaPTX)
endif()
include(PostBuild)

# Locate DXC (required by setup_runtime_environment in PostBuild.cmake)
find_program(DXC_EXE NAMES dxc)
if(DXC_EXE)
    get_filename_component(DXC_DIR "${DXC_EXE}" DIRECTORY)
    set(DXCOMPILER_DLL "${DXC_DIR}/dxcompiler.dll")
    set(DXIL_DLL "${DXC_DIR}/dxil.dll")
endif()

# Disable the default .cu build rules: kernels are compiled to PTX separately below.
if(VOXEL_ENABLE_CUDA)
    set_source_files_properties(${CUDA_KERNELS} PROPERTIES HEADER_FILE_ONLY TRUE LANGUAGE "" VS_TOOL_OVERRIDE "None")
endif()

# Uniform CRT across every target and dependency. googletest is the usual source
# of an /MT vs /MD split (hence gtest_force_shared_crt in Dependencies.cmake);
# stating it here makes the choice explicit rather than incidental.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

# ===========================================================================
# VENDORED IMGUI
#
# Built as its own targets so our /W4 policy never applies to upstream code.
# (Setting /W0 as a source-file property instead would append it after the
# target's /W4 and trigger command-line warning D9025 on every such file.)
#
# Kept split along ImGui's core/backend seam to match the engine layering:
# the core widgets are platform-agnostic and used by engine_core, while only the
# backends touch d3d12 and the Win32 message loop.
# ===========================================================================
add_library(imgui_core_vendor STATIC ${IMGUI_CORE_SOURCES})
target_include_directories(imgui_core_vendor PUBLIC ${imgui_SOURCE_DIR})

add_library(imgui_backends_vendor STATIC ${IMGUI_BACKEND_SOURCES})
target_include_directories(imgui_backends_vendor PUBLIC ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui_backends_vendor PUBLIC imgui_core_vendor)

# ImGuizmo, built from the one file the editor uses. It reaches into
# imgui_internal.h, so it is a peer of the ImGui targets rather than a consumer
# of them -- hence PUBLIC imgui_core_vendor, which is where that header lives.
add_library(imguizmo_vendor STATIC ${imguizmo_SOURCE_DIR}/src/ImGuizmo.cpp)
target_include_directories(imguizmo_vendor PUBLIC ${imguizmo_SOURCE_DIR}/src)
target_link_libraries(imguizmo_vendor PUBLIC imgui_core_vendor)

if(MSVC)
    foreach(_v imgui_core_vendor imgui_backends_vendor imguizmo_vendor)
        target_compile_options(${_v} PRIVATE /W0)
        target_compile_definitions(${_v} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    endforeach()
endif()

# ===========================================================================
# SHARED COMPILE SETTINGS
#
# Applied to each engine target via a helper instead of being inherited PUBLIC
# from one monolith. Warnings and optimisation flags are PRIVATE: they describe
# how a target is built, not how it is consumed, so they must not propagate.
# ===========================================================================
function(engine_target_defaults TARGET_NAME)
    target_compile_features(${TARGET_NAME} PUBLIC cxx_std_17)

    if(MSVC)
        # Keep /W4 away from nvcc; apply it to C++ only.
        target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)

        # Release: /O2 /Zi /Zo, hidden from nvcc.
        target_compile_options(${TARGET_NAME} PRIVATE
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/O2 /Zi /Zo>)

        # Retail: whole-program optimisation, no security cookies.
        target_compile_options(${TARGET_NAME} PRIVATE
            $<$<AND:$<CONFIG:Retail>,$<COMPILE_LANGUAGE:CXX>>:/O2 /GL /Gw /GS->)
        target_compile_definitions(${TARGET_NAME} PUBLIC $<$<CONFIG:Retail>:NDEBUG RETAIL_BUILD>)
    endif()

    # ------------------------------------------------------------------------
    # ENGINE_PROFILING -- the frame profiler's scopes, compiled in or compiled out.
    #
    # Applied HERE rather than on each target, and PUBLIC, because src/core/profiler.h
    # is a shared header whose macros expand differently either way: one engine target
    # compiled with it and another without would be two definitions of the same
    # ProfileScope, which is an ODR violation waiting for a link.
    #
    # Off in Retail: what is left is the runtime shape, where nothing is instrumented
    # and core::Profiler's ring is never written to.
    # ------------------------------------------------------------------------
    target_compile_definitions(${TARGET_NAME} PUBLIC $<$<NOT:$<CONFIG:Retail>>:ENGINE_PROFILING>)
endfunction()

# ===========================================================================
# 1. ENGINE_CORE -- foundation: logging, hashing, window, ECS data, contracts.
#
# Links no graphics or compute library. It does need the d3d12 and CUDA headers
# because scene/components.h embeds a D3D12_VERTEX_BUFFER_VIEW and
# scene/simComponents.h a CUdeviceptr; replacing those with PODs would let both
# include paths go away.
# ===========================================================================
add_library(engine_core STATIC ${ENGINE_CORE_SOURCES})

target_include_directories(engine_core PUBLIC
    src
    ${entt_SOURCE_DIR}/src
    ${spdlog_SOURCE_DIR}/include
    ${json_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}   # cuda.h only -- no driver library is linked here
)

# PUBLIC because these types appear in engine_core's own headers:
#   spdlog -> logger.h macros, EnTT -> components.h / iRenderer.h,
#   ImGui -> debugRegistry.h / debugUI.h expose ImGui calls to their callers.
target_link_libraries(engine_core PUBLIC
    nlohmann_json::nlohmann_json
    EnTT::EnTT
    spdlog::spdlog
    imgui_core_vendor
)

if(MSVC)
    target_compile_definitions(engine_core PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
    # spdlog/fmt compatibility, needed by every consumer of logger.h.
    target_compile_definitions(engine_core PUBLIC
        FMT_CONSTEVAL=constexpr
        FMT_USE_NONTYPE_TEMPLATE_PARAMETERS=0
    )
endif()

engine_target_defaults(engine_core)

# ===========================================================================
# 2. ENGINE_PHYSICS -- rigid body simulation. Owns Jolt Physics.
#
# A sibling of engine_rhi rather than a layer above it: it sits directly on
# engine_core and links no graphics or compute library.
#
# Jolt is PRIVATE, and that is not a stylistic choice. The Jolt target publishes
# PUBLIC both /arch:AVX2 and a set of defines that change its ABI
# (JPH_DOUBLE_PRECISION, JPH_USE_AVX2, JPH_OBJECT_LAYER_BITS, JPH_PROFILE_ENABLED,
# ...). Linking it PUBLIC would push all of that into engine_renderer and, through
# it, onto the nvcc command lines in engine_compute -- silently making the whole
# engine AVX2-only and handing CUDA a flag it does not understand.
#
# Keeping it PRIVATE is what forces physicsEngine.h to be Jolt-free (it holds a
# pimpl) and confines planetGravity.h to this target's .cpp files.
# ===========================================================================
add_library(engine_physics STATIC ${ENGINE_PHYSICS_SOURCES})

target_link_libraries(engine_physics PUBLIC engine_core)
target_link_libraries(engine_physics PRIVATE Jolt)

engine_target_defaults(engine_physics)

# ===========================================================================
# 3. ENGINE_RHI -- Render Hardware Interface. Owns Direct3D 12.
# ===========================================================================
add_library(engine_rhi STATIC ${ENGINE_RHI_SOURCES})

target_include_directories(engine_rhi PUBLIC
    ${d3d12memoryallocator_SOURCE_DIR}/include  # D3D12MA::Allocation in gpuResource.h
    ${agilitysdk_SOURCE_DIR}/build/native/include
)

# PUBLIC: d3d12 types and D3D12MA::Allocation are exposed by rhi headers.
target_link_libraries(engine_rhi PUBLIC
    engine_core
    d3d12.lib dxgi.lib dxguid.lib
    D3D12MemoryAllocator
)
# PRIVATE: only shaderSystem.cpp / shaderReflector.cpp call into the compiler.
target_link_libraries(engine_rhi PRIVATE
    d3dcompiler.lib
)

# PIX markers are used exclusively by src/rhi/device. USE_PROFILING is PUBLIC
# because it gates inline helpers in rhi headers.
if(ENABLE_PROFILING)
    target_compile_definitions(engine_rhi PUBLIC USE_PROFILING)
    target_include_directories(engine_rhi PUBLIC ${winpixeventruntime_SOURCE_DIR}/Include/WinPixEventRuntime)
    target_link_libraries(engine_rhi PRIVATE ${winpixeventruntime_SOURCE_DIR}/bin/x64/WinPixEventRuntime.lib)
endif()

engine_target_defaults(engine_rhi)

enable_testing()
include(NativeDX12)

add_executable(TerrainPhysicsTests
    src/editor/terrainCollisionSource.cpp
    tests/suites/test_collision_topology.cpp
    tests/suites/test_terrain_demand.cpp
    tests/suites/test_terrain_publication.cpp
    tests/suites/test_terrain_physics_world.cpp)
target_link_libraries(TerrainPhysicsTests PRIVATE engine_physics voxel_dx12_shared GTest::gtest_main)
add_test(NAME TerrainPhysics COMMAND TerrainPhysicsTests)

add_executable(ProbeSchedulerTests tests/test_probe_scheduler.cpp)
target_link_libraries(ProbeSchedulerTests PRIVATE voxel_dx12_shared nlohmann_json::nlohmann_json)
add_test(NAME ProbeScheduler COMMAND ProbeSchedulerTests)

# Device-free tests use the shared editor code in both build configurations.
add_executable(SplineSweepTests tests/spline_sweep.cpp)
target_include_directories(SplineSweepTests PRIVATE src)
target_compile_definitions(SplineSweepTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
add_test(NAME SplineSweep COMMAND SplineSweepTests)

add_executable(TerrainEditingTests tests/suites/test_terrain_editing.cpp tests/suites/test_hybrid_fields.cpp)
target_link_libraries(TerrainEditingTests PRIVATE engine_core GTest::gtest_main)
add_test(NAME TerrainEditing COMMAND TerrainEditingTests)

add_executable(EditorShortcutTests
    tests/suites/test_editor_shortcuts.cpp
    src/editor/input/editorShortcuts.cpp
    src/editor/input/editorInput.cpp
    src/editor/input/shortcutProfiles.cpp
    src/editor/input/shortcutSettings.cpp
    src/editor/sculptPalette.cpp
    src/editor/brushAlphas.cpp
    src/editor/brushPresets.cpp
    tests/suites/test_brush_alphas.cpp)
target_include_directories(EditorShortcutTests PRIVATE src)
target_compile_definitions(EditorShortcutTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(EditorShortcutTests PRIVATE GTest::gtest_main imgui_core_vendor nlohmann_json::nlohmann_json)
add_test(NAME EditorShortcuts COMMAND EditorShortcutTests)

if(NOT VOXEL_ENABLE_CUDA)
    return()
endif()

# ===========================================================================
# 4. ENGINE_COMPUTE -- CUDA / GPGPU. Owns the CUDA driver API.
# ===========================================================================
add_library(engine_compute STATIC ${ENGINE_COMPUTE_SOURCES} ${CUDA_KERNELS})

# PUBLIC: CUdeviceptr / CUstream appear throughout compute headers.
#
# Note: there is deliberately no /DELAYLOAD:nvcuda.dll here. The CUDA 13 cuda.lib
# resolves the driver itself at runtime, so the linked binaries carry no static
# nvcuda.dll import for a delay-load stub to hook (verified with dumpbin
# /dependents: nvcuda appears in neither the normal nor the delay-load table).
# Graceful degradation on a machine with no NVIDIA driver is preserved by the
# cuInit() check in CudaManager::isAvailable(), not by delay loading.
target_link_libraries(engine_compute PUBLIC
    engine_core
    engine_rhi
    CUDA::cuda_driver
)

engine_target_defaults(engine_compute)

# ===========================================================================
# 5. ENGINE_RENDERER -- high-level pipeline, asset I/O, app composition root.
# ===========================================================================
add_library(engine_renderer STATIC ${ENGINE_RENDERER_SOURCES})

# PRIVATE: cgltf and stb are implementation details of the asset loaders. Neither
# appears in this target's public headers, so consumers must not inherit them.
# (The platform-agnostic ImGui include path comes through engine_core.)
target_include_directories(engine_renderer PRIVATE
    ${cgltf_SOURCE_DIR}
    ${stb_SOURCE_DIR}
)

# PUBLIC because engine_renderer owns the app composition root (src/core/engine.h),
# which is where a PhysicsEngine member belongs. Note that engine_physics keeps
# Jolt PRIVATE, so nothing Jolt arrives here along with it.
target_link_libraries(engine_renderer PUBLIC
    engine_core
    engine_physics
    engine_rhi
    engine_compute
)
# PRIVATE: only dx12Renderer.cpp talks to the ImGui DX12/Win32 backends, and
# only materialLibrary.cpp parses JSON (.mat files). Neither appears in a public
# header of this target, so neither propagates to the editor or the app.
target_link_libraries(engine_renderer PRIVATE
    imgui_backends_vendor
    nlohmann_json::nlohmann_json
)

engine_target_defaults(engine_renderer)

if(MSVC)
    # Retail LTCG must be set on every target that contributes /GL objects.
    foreach(_t engine_core engine_physics engine_rhi engine_compute engine_renderer)
        target_link_options(${_t} PUBLIC $<$<CONFIG:Retail>:/LTCG /OPT:REF /OPT:ICF>)
        target_link_options(${_t} PUBLIC $<$<CONFIG:Release>:/DEBUG /OPT:REF /OPT:ICF>)
    endforeach()
endif()

# Backwards-compatible alias so out-of-tree targets (profiler/) keep working
# while they migrate to the specific layer they actually need.
add_library(EngineCore INTERFACE)
target_link_libraries(EngineCore INTERFACE engine_renderer)

# ===========================================================================
# IDE ORGANISATION
#
# Only consumed by IDE generators (Visual Studio / Xcode); harmless under Ninja.
# ===========================================================================
set_target_properties(engine_core engine_physics engine_rhi engine_compute engine_renderer
                      PROPERTIES FOLDER "Engine")
set_target_properties(imgui_core_vendor imgui_backends_vendor
                      PROPERTIES FOLDER "Vendors")

# Mirror the on-disk tree in Solution Explorer (must follow the target defs).
include(SourceFilters)

# ===========================================================================
# 6. CUDA PTX COMPILATION
# ===========================================================================
compile_kernels_to_ptx("${CUDA_KERNELS}" GENERATED_PTX_FILES)
add_custom_target(CompileKernels ALL DEPENDS ${GENERATED_PTX_FILES})

# ===========================================================================
# 7. MAIN APPLICATION
# ===========================================================================
add_executable(${PROJECT_NAME} WIN32 src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE engine_renderer)
add_dependencies(${PROJECT_NAME} CompileKernels)
setup_runtime_environment(${PROJECT_NAME}) # Deploy runtime assets

# ===========================================================================
# 8. EDITOR APPLICATION
#
# Must come after the PTX target above: src/editor consumes GENERATED_PTX_FILES
# and HLSL_SHADER_SOURCES for its own runtime deployment.
# ===========================================================================
add_subdirectory(src/editor)
add_dependencies(EditorApp EditorCuda deploy_ptx_EditorCuda)
# Existing scripts name these deployment targets explicitly.
add_custom_target(deploy_ptx_EditorApp)
add_dependencies(deploy_ptx_EditorApp deploy_ptx_EditorCuda)

# ===========================================================================
# 9. UNIT TESTS
# ===========================================================================
enable_testing()
# TEST_REFERENCE / TEST_SUPPORT are headers; listing them makes them visible in
# the IDE tree alongside the suites that consume them.
add_executable(CudaAlgoTests ${TEST_SUITES} ${TEST_SUPPORT} ${TEST_REFERENCE} ${TEST_EDITOR_SOURCES})

# Lets the suites include "support/..." and "reference/..." rather than reaching
# across directories with relative paths.
target_include_directories(CudaAlgoTests PRIVATE tests ${imgui_SOURCE_DIR})

# Where test_cache_replay.cpp looks for a recorded geometry trace. An absent trace
# skips that suite rather than failing it; DX12_GEOMETRY_TRACE_DIR overrides at runtime.
target_compile_definitions(CudaAlgoTests PRIVATE
    DX12_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")

# engine_renderer rather than engine_compute alone: the descriptor-lifetime
# suite drives the real renderGraph across viewport resizes rather than a
# re-creation of it, so that a pass added to the pipeline later is covered
# without anyone remembering to update the test. engine_compute arrives with it.
target_link_libraries(CudaAlgoTests PRIVATE engine_renderer GTest::gtest)
add_dependencies(CudaAlgoTests CompileKernels)
setup_runtime_environment(CudaAlgoTests) # Deploy the same assets for the tests

add_dependencies(VoxelTests CudaAlgoTests deploy_ptx_CudaAlgoTests deploy_hlsl_CudaAlgoTests)
add_dependencies(VoxelRelease deploy_ptx_DX12App)
add_test(NAME CudaAlgorithms COMMAND CudaAlgoTests)

# The suites all live in one binary, so ctest -R can only select them if each
# addressable group is registered separately with a GTest filter. The flag wins
# over the GTEST_FILTER environment variable set by the test presets.
add_test(NAME MarchingCubesTopology COMMAND CudaAlgoTests --gtest_filter=MarchingCubes*)
# Pure data, no device: this is the group a GPU-less runner can still execute.
add_test(NAME SceneIdentity COMMAND CudaAlgoTests --gtest_filter=SceneIdentity*)
add_test(NAME VramBudget COMMAND CudaAlgoTests --gtest_filter=VramBudget*:McCostEstimate*)
# Device-free: the mesh pool's segregated free lists are pure bookkeeping.
add_test(NAME MeshBlockAllocator COMMAND CudaAlgoTests --gtest_filter=MeshBlockAllocator*)
# Device-free: publish() is bookkeeping over two maps. The memo that says a
# chunk baked to NOTHING is what stops the priming pass re-queueing every air
# and every solid chunk on each arena fault-in -- measured at 45,656 LOD0 bakes
# for 653 chunks of geometry before it existed.
add_test(NAME MeshCacheEmptyMemo COMMAND CudaAlgoTests --gtest_filter=MeshCacheEmptyMemo*)
# Needs CUDA and a D3D12 device: the four-phase geometry frame end to end over a
# real mesh pool -- dependency halo, queue exclusivity, demand-driven eviction,
# and one batch finished inside the tick that opened it.
add_test(NAME VoxelBake COMMAND CudaAlgoTests --gtest_filter=VirtualGeometryBake*)
# Needs CUDA and D3D12: the same pipeline against a pool that CANNOT hold the
# world -- 24 arena slots for 64 chunks, the rest compressed. The seam between
# the bake path and the arena, which is where a compressed positive neighbour
# would silently close the surface off along a chunk face.
add_test(NAME VoxelBakePaged COMMAND CudaAlgoTests --gtest_filter=VoxelBakePagedTest*)
# Needs CUDA and D3D12: the SIGNALLING between the two, on the same paged world.
# Every other bake entry reaches the pipeline by calling invalidate() itself,
# which proves the bake is AST-free and says nothing about who tells it. This is
# the half the voxelize tool broke -- a chunk faulted in from a bitstream with no
# CSG anywhere behind it has to announce itself, or the density cache fills while
# the geometry cache stays at zero blocks.
add_test(NAME VoxelizedGeometry COMMAND CudaAlgoTests --gtest_filter=VoxelizedGeometryTest*)
# Needs CUDA and D3D12: the same pipeline against a MESH POOL that cannot hold
# the world at LOD0. The coarse-first scheduler's reason for existing -- the old
# chunk-at-a-time drain spent the whole pool on the near chunks at full detail
# and left everything behind them with no geometry at all.
# StarvedScratch is the same pipeline against a STAGING AREA too small for one batch: a
# refusal that has nothing to do with what is in the chunk, arriving at publish() looking
# exactly like "there is nothing here".
add_test(NAME StarvedMeshPool COMMAND CudaAlgoTests
         --gtest_filter=StarvedMeshPoolTest*:StarvedScratchTest*)
# Needs CUDA and D3D12: the +1 voxel Marching Cubes overlap at a chunk border.
# There is no padding buffer and there cannot be one -- 32768 bytes per chunk is
# the codec's, the arena's and the packet's shared constant -- so the overlap is
# a cross-chunk READ, and this is what says it happens.
add_test(NAME ChunkBoundaryPadding COMMAND CudaAlgoTests --gtest_filter=ChunkBoundaryPaddingTest*)
# Needs CUDA. Not a pass/fail on the engine so much as the measurement the mesh
# cache's size-class table is derived from; it prints the distribution and fails
# only if the table can no longer serve it.
# Device-free: the PageKey algebra, the strict MIP pyramid and the transactional
# rollback, plus the page pool beneath them. The filter names THREE fixtures --
# PageKeyTest, CascadeBudgetTest and UnifiedPagePoolTest -- and a filter that
# misses one leaves it dark rather than failing.
add_test(NAME CascadeBudget COMMAND CudaAlgoTests
         --gtest_filter=PageKeyTest*:CascadeBudgetTest*:UnifiedPagePoolTest*)
add_test(NAME VoxelDataProvider COMMAND CudaAlgoTests --gtest_filter=VoxelProviderTest*)
# Device-free: the victim order over the density ledger. The filter names ONE
# fixture -- PlannerTest -- and a filter that misses it leaves it dark rather
# than failing.
add_test(NAME PageResidencyPlanner COMMAND CudaAlgoTests --gtest_filter=PlannerTest*)
# Device-free: the shared fence's value schedule. It is what makes the queue's Wait an
# ordering rather than a formality, and it is invisible at runtime -- a handshake that
# orders nothing looks exactly like one that works until the compaction is slow enough.
add_test(NAME FrameSync COMMAND CudaAlgoTests --gtest_filter=FrameSyncTest*)
# Device-free: the four-phase frame's ordering laws against fakes. The filter
# names THREE fixtures -- VirtualGeometryQueueTest, VirtualGeometryMatchTest and
# VirtualGeometryFrameTest -- and a filter that misses one leaves it dark rather
# than failing.
add_test(NAME VirtualGeometry COMMAND CudaAlgoTests
         --gtest_filter=VirtualGeometryQueueTest*:VirtualGeometryMatchTest*:VirtualGeometryFrameTest*:VirtualGeometryFrameIsolation*)
# Device-free spherical-clipmap laws: the achieved-radius hole, rotation invariance and
# the sparse rule. The fixture is VistaTest -- check this filter against the file (0.5.5).
add_test(NAME Vista COMMAND CudaAlgoTests --gtest_filter=VistaTest*)
# Device-free: the top-down render list over the vista's own units. Both failures a
# clipmap has -- a volume drawn twice and a volume drawn by nobody -- are counted here
# rather than argued about over a screenshot. The fixture is VistaRenderTest.
add_test(NAME VistaRender COMMAND CudaAlgoTests --gtest_filter=VistaRenderTest*)
add_test(NAME CacheReplay COMMAND CudaAlgoTests --gtest_filter=CacheReplayTest*)
# Device-free: the SVO ray picker's traversal. The fixture is SvoRayPickerTest. It is the
# ground-truth half of the two-tool cross-check, so it is asserted without a renderer --
# a picker that agreed with the renderer because it asked the renderer proves nothing.
add_test(NAME SvoRayPicker COMMAND CudaAlgoTests --gtest_filter=SvoRayPickerTest*)
# Device-free: the density quantisation. The fixture is DensityBandTest. A density byte is
# a signed distance folded into a band, which is the only thing that can tell a mesher that
# failed from a cascade whose samples the surface passes between -- every [UnitProbe]
# reading is fiction if this drifts from src/kernels/density_csg.cuh.
add_test(NAME DensityBand COMMAND CudaAlgoTests --gtest_filter=DensityBandTest*)
# Device-free: the Camera Properties panel's JSON. The fixture is CameraStateTest -- the
# schema is what makes a traced vantage reproducible by hand, so a silent change to it is
# a change to every camera state anyone has written down.
add_test(NAME CameraState COMMAND CudaAlgoTests --gtest_filter=CameraStateTest*)
# Device-free: the frame profiler's store. The fixture is ProfilerTest -- check this
# filter against tests/suites/test_profiler.cpp, because a filter that misses its fixture
# leaves the suite dark under ctest rather than failing (0.5.5).
add_test(NAME Profiler COMMAND CudaAlgoTests --gtest_filter=ProfilerTest*)
add_test(NAME MeshCacheSizing COMMAND CudaAlgoTests --gtest_filter=MeshCacheSizing*)
# Needs CUDA and D3D12: promotion, invalidation and compaction of the ping-pong
# geometry pool, asserted against the device's own indirection table rather than
# the host mirror. The filter matches the fixture name PingPongMeshCacheTest --
# a filter that misses its fixture leaves the whole suite dark under ctest.
add_test(NAME PingPongMeshCache COMMAND CudaAlgoTests --gtest_filter=PingPongMeshCache*)
# Device-free: the rock modifier's bounds and chunk coverage are CPU maths.
add_test(NAME RockModifier COMMAND CudaAlgoTests --gtest_filter=RockBounds*:RockChunk*)
# Device-free: the CSG bounds algebra, the composed affine and the reach mirror.
# The property test here is the only thing standing between a support function
# that under-estimates and a world with pieces missing on chunk planes.
add_test(NAME CsgBounds COMMAND CudaAlgoTests --gtest_filter=Csg*Bounds*:CsgAffine*:CsgReach*)
# Device-free: the transform cascade, tree safety and the dirty rects.
add_test(NAME CsgTree COMMAND CudaAlgoTests --gtest_filter=CsgTransform*:CsgTree*:CsgDirty*)
# Device-free: the per-chunk prune, the simplification lattice and the bytecode.
# The lattice matrix is the test matrix -- see the file header.
add_test(NAME CsgCompiler COMMAND CudaAlgoTests --gtest_filter=CsgCompiler*:CsgLayerStack*)
# Both fixtures in one entry: the index and the primitive contract it is built over are
# one change and a filter that named only the first would leave the second dark.
add_test(NAME CsgSpatialIndex COMMAND CudaAlgoTests --gtest_filter=CsgSpatialIndexTest*:ProceduralPrimitiveTest*)
# Device-free: the query-box split. An overflow is not an empty box, and the pieces have
# to partition the page and each carry everything its own box touches -- otherwise the far
# field is drawn from a program that has quietly forgotten most of the world.
add_test(NAME CsgPageSplit COMMAND CudaAlgoTests --gtest_filter=CsgPageSplit*)
# Device-free: the deletion set. Deleting one entity out of an expression leaves
# its operands behind as roots, and a root is composited -- so the "phantom"
# blends with live geometry instead of merely persisting. See the file header.
add_test(NAME CsgDeletion COMMAND CudaAlgoTests --gtest_filter=CsgDeletion*)
# Device-free: the mesh cache's LOD rings and its hard VRAM ceiling.
add_test(NAME MeshBudget COMMAND CudaAlgoTests --gtest_filter=MeshBudget*)
# Device-free: the eviction governor's CASCADE ORDER. Coverage (LOD1+) is
# never surrendered while any detail (LOD0) remains, which is the half a
# headless run cannot assert because its visible set is empty.
add_test(NAME MeshEvictionGovernor COMMAND CudaAlgoTests --gtest_filter=MeshEvictionGovernorTest*)
# Needs a GPU: the SDF, its quantisation and the CSG union in rock.cu.
add_test(NAME RockKernel COMMAND CudaAlgoTests --gtest_filter=RockKernel*)
# Needs a GPU: a rock entity from the editor's registry through the modifier into
# the global density pool, and out again through the mesher.
#
# ⚠️ EVERY FIXTURE IN THE FILE IS NAMED, not just the one the entry is called
# after. `EditorRockWorld*` matched one of the five, so the empty-world write
# path, the paged edit path and the streamer round trip had been dark under
# `ctest --preset correctness` since the day they were written -- they ran only
# when somebody launched the binary with no filter at all. A suite that is not
# in the entry is a suite that is not run.
add_test(NAME EditorRockWorld COMMAND CudaAlgoTests
         --gtest_filter=EditorRockWorld*:EmptyVoxelWorld*:PagedEdit*:RegeneratedEdit*:VoxelizedLayerTest*:VoxelStreamerTest*:TerrainCanvas*)
# Needs a D3D12 device (WARP is enough) but no window: descriptor lifetime across
# internal viewport resizes, driven through the real render graph.
add_test(NAME ViewportResize COMMAND CudaAlgoTests --gtest_filter=ViewportResize*:DescriptorPool*:PersistentBuffer*:ImportedResource*)
# Device-free: the undo history against a real EditorScene. No GPU and no ImGui
# -- see the header of test_editor_undo.cpp for where that boundary falls.
add_test(NAME EditorUndo COMMAND CudaAlgoTests --gtest_filter=EditorUndo*)
# Device-free: the viewport unprojection behind the sculpt brush. Its own entry
# because the fixture is its own -- EditorUndo* would not match it, and a suite
# no add_test() names runs nowhere.
add_test(NAME EditorCameraRay COMMAND CudaAlgoTests --gtest_filter=EditorCameraRayTest*)
# Device-free: the squarified layout behind the Geometry Cache profiler. The
# picture is not testable; the claim it makes -- area IS the VRAM share -- is.
add_test(NAME TreemapLayout COMMAND CudaAlgoTests --gtest_filter=TreemapLayout*)
# Device-free, and split off the picker panel for the same reason as the treemap:
# the isometric tile view is a picture, but the claims it makes -- a cascade is a
# height, finer stands taller, cubes are spaced, near faces paint last -- are
# arithmetic. The fixture is IsoTileLayoutTest.
add_test(NAME IsoTileLayout COMMAND CudaAlgoTests --gtest_filter=IsoTileLayoutTest*)
# Device-free: whether a freshly voxelized layer is kept or collected. Shift 24
# lost a whole migration to the completion callback being handed the BAKED uuid
# through a parameter named `sourceUuid`, after which nothing in the scene
# claimed the layer and the reconcile dropped it -- with a log line that reads
# like a tidy-up. See the header of test_voxel_layer_reconcile.cpp.
add_test(NAME VoxelLayerReconcile COMMAND CudaAlgoTests --gtest_filter=VoxelLayerReconcileTest*)
# The offline bake. Registered as TWO entries because the halves fail for
# different reasons and a runner with no GPU can still run the first: the
# footprint arithmetic is pure integer work and is where the coordinate drift
# that made chunks fly off is pinned, while the bake itself needs a device.
#
# BOTH FIXTURES NAMED, per 0.5.5 -- a filter that misses one makes it dark.
add_test(NAME VoxelizeFootprint COMMAND CudaAlgoTests --gtest_filter=VoxelizeFootprintTest*)
# Device-free: what the vista is allowed to cull as air. Registered on its own because
# it fails for a reason neither half above can report -- not "the bake is wrong" but
# "the world forgot the bake happened".
add_test(NAME LayerOccupancy COMMAND CudaAlgoTests --gtest_filter=LayerOccupancyTest*)
# BOTH fixtures in test_layer_occupancy.cpp are named. The storage half fails for a
# different reason -- the ratio the outliner draws divided by the wrong denominator --
# and a filter that named only the first would leave it dark.
add_test(NAME LayerStorage COMMAND CudaAlgoTests --gtest_filter=LayerStorageTest*)
add_test(NAME OfflineVoxelizer COMMAND CudaAlgoTests --gtest_filter=OfflineVoxelizerTest*)
# The codec-vs-raw oracle, registered separately from the bake above because it
# fails for a different reason: not "the bake is wrong" but "the two storage
# modes disagree". Expected RED on first landing -- see the compression clause
# under "Isolated voxelization" in ARCHITECTURE_ROADMAP.md.
add_test(NAME VoxelizerCompression COMMAND CudaAlgoTests
         --gtest_filter=VoxelizerCompressionTest*)
# BOTH fixtures. GpuBitstreamCacheTest is the VRAM ring's eviction algebra;
# SectorDecodeMaskTest is the GPU skip mask against real encoder output. They fail
# for different reasons -- "the ring retired the wrong entry" against "the kernel
# ranked the mask wrongly" -- and a filter naming only one would leave the other
# dark. See [[test-filters-can-hide-suites]] in the handoff.
add_test(NAME GpuBitstreamCache COMMAND CudaAlgoTests
         --gtest_filter=GpuBitstreamCacheTest*:SectorDecodeMaskTest*)
# ALL THREE FIXTURES. ToroidalTableTest is the device-free addressing algebra;
# ToroidalPageCacheTest is the uncompressed cube's slot bookkeeping; SpatialBitstreamTest
# is the compressed cube and the double-buffered indirection over the ring. They fail for
# three unrelated reasons -- "the modulo is wrong", "a sector's chunks landed in the wrong
# pages", "the flip published early" -- and a filter naming fewer would leave the others
# dark. See [[test-filters-can-hide-suites]] in the handoff.
add_test(NAME ToroidalStreaming COMMAND CudaAlgoTests
         --gtest_filter=ToroidalTableTest*:ToroidalPageCacheTest*:SpatialBitstreamTest*)
# Device-free: WHERE the clipmap window sits, and the debug view that draws it. THREE
# fixtures. ToroidalWindowOriginTest is the placement law -- symmetric about the camera,
# independent of any render bound, one whole sector per step; ToroidalCacheLayoutTest and
# ToroidalMemoryLayoutTest are the inspector's own arithmetic, which is the one bug a
# picture of the clipmap cannot show you. The placement half was dark under every filter
# until 2026-08-30 -- see [[test-filters-can-hide-suites]] in the handoff.
add_test(NAME ToroidalWindowPlacement COMMAND CudaAlgoTests
         --gtest_filter=ToroidalWindowOriginTest*:ToroidalCacheLayoutTest*:ToroidalMemoryLayoutTest*:ToroidalOverlayTest*)
# Device-free: the OTHER half of the same law -- that a window this size contains the box
# the vista draws plus the mesher's halo. The fixture is ClipWindowContainmentTest, and it
# lives in the vista's file because it is a statement about the box.
add_test(NAME ClipWindowContainment COMMAND CudaAlgoTests
         --gtest_filter=ClipWindowContainmentTest*)
# Device-free: THE UDC's SECTOR ALLOCATOR AND ITS TWO RADIX KEYS.
#
# ⚠️ This suite landed with no add_test() at all and was dark under ctest until now --
# see [[test-filters-can-hide-suites]] in the handoff. It is the index-stability half:
# a sector neither added nor evicted keeps its slot, Pending reads as a hole, and a
# starved addition seats nothing and says so.
add_test(NAME SectorIndexPool COMMAND CudaAlgoTests --gtest_filter=SectorIndexPoolTest*)
# Device-free: THE VISTA'S FALLBACK MIP IS ALWAYS THERE, which is two separate claims.
#
# ADDRESSABILITY -- a cell's parent is inside the parent cascade's window at every camera
# residue, under the world clamp and the per-cascade dimension cap. A parent outside its
# window is unreachable rather than late, and no queue order rescues one.
#
# ORDER -- the addition queue builds the trunk before the leaves and the eviction queue
# trims them in the opposite direction. Carries its own NEGATIVE CONTROL: the distance-first
# comparator that used to live in sweepDirtyZones() is asserted to BREAK the invariant, so
# a queue that was accidentally never sorted cannot pass.
add_test(NAME VistaMipGuarantee COMMAND CudaAlgoTests --gtest_filter=VistaMipGuaranteeTest*)
# BOTH fixtures, and the pair is not optional. SvoAncestorTest is the device-free
# algebra; SvoLayerTopologyTest is the stamp and the conservative ancestor closure
# over it. A filter naming only the second would leave rule 3's arithmetic dark --
# see [[test-filters-can-hide-suites]] in the handoff.
add_test(NAME SvoLayerTopology COMMAND CudaAlgoTests
         --gtest_filter=SvoLayerTopologyTest*:SvoAncestorTest*)

add_test(NAME MesherPlug COMMAND CudaAlgoTests --gtest_filter=MesherPlugTest*)
# Needs CUDA: the batched mesh pass against the per-chunk one as an oracle. The per-chunk
# kernels are still compiled, so "same bytes" is checkable directly -- which is the only
# thing standing between a wrong offset in the batch tables and geometry that looks
# plausible but belongs to the wrong chunk.
add_test(NAME MesherBatch COMMAND CudaAlgoTests --gtest_filter=MesherBatchTest*)
# Device-free: the engine config file. Small suite, but it is the only thing
# standing between a hand-edited "meshPoolMB: 0" and a cache that can never
# allocate -- a failure whose symptom is silence, not an error.
add_test(NAME EngineConfig COMMAND CudaAlgoTests --gtest_filter=EngineConfig*)
# Device-free: the atomic progress struct the loading screen reads. Its own entry
# because the fixture is its own -- EngineConfig* would not match it, and a suite
# no add_test() names runs nowhere (0.5.5). One of its cases is a real two-thread
# race, so it is worth having in the correctness preset rather than only in a
# full unfiltered run.
add_test(NAME AsyncProgress COMMAND CudaAlgoTests --gtest_filter=AsyncProgressTest*)
# Device-free: the PageID feedback wire format. Four lines of bit twiddling
# whose every failure mode is silent -- a chunk index that wraps into the
# cascade nibble names a different chunk at a different detail and nothing
# reports anything. The producer is a shader and carries its own copy of the
# constants; see the file header for what that does and does not pin.
add_test(NAME PageIdFeedback COMMAND CudaAlgoTests --gtest_filter=PageIdFeedbackTest*)
# Device-free: the debug views over that same buffer. Registered separately
# because the fixture is a different one -- PageIdFeedbackTest* would not match
# it, and a suite no add_test() names runs nowhere (§0.5.5).
add_test(NAME PageIdVisualiser COMMAND CudaAlgoTests
         --gtest_filter=PageIdVisualiserTest*:VoxelShellCascadeRamp*)
# Device-free: which group of chunks a coarse 32^3 page covers, and where its
# anchor is. The first landed piece of the uniform-page migration, and nothing
# in the engine calls it yet -- these tests are what make it safe to point the
# consumers at it one at a time rather than in one pass.
add_test(NAME CoarsePageSpace COMMAND CudaAlgoTests --gtest_filter=CoarsePageSpaceTest*)
# ---------------------------------------------------------------------------
# THE DRAW SIDE OF THE SAME MIGRATION. Device-free: VoxelMeshCache::publish()
# and buildDrawLists() touch only the host record map, so a hand-built record
# table is enough to reproduce both ways the per-chunk draw rule fails once a
# block covers 8 or 64 chunks -- seven eighths of a group drawing nothing, and
# coarse geometry drawn over fine. Neither shows up as a refusal or a count.
add_test(NAME CoarseDraw COMMAND CudaAlgoTests --gtest_filter=CoarseDrawTest*)
# ---------------------------------------------------------------------------
# THE WATERFALL -- tiered packet streaming, Disk <-> RAM <-> VRAM.
#
# Split by what each tier needs, because three of the four need nothing. The
# coordinate algebra, the state graph, the disk store and the RAM cache are all
# CPU bookkeeping and run on a machine with no GPU at all; only the VRAM tier
# and its transfer queue need a device.
# ---------------------------------------------------------------------------
# Device-free: the density arena's residency policy. A freeform sculpt brush is
# planned, which makes the bitstream the save format, so recycling a dirty slot
# before its encode lands destroys user work. Most of this suite is about what
# the arena REFUSES to do.
add_test(NAME DensityArena COMMAND CudaAlgoTests --gtest_filter=DensityArenaTest*)
# Needs CUDA. The Zero-VRAM loop end to end: stamp, encode, evict, confirm the
# page table says COMPRESSED, decode back, compare byte for byte. Every piece
# has its own unit test; this is the one that catches the pieces disagreeing.
#
# DensityPagerSourceTest is the same loop with source tagging on: a procedural
# chunk must go round it WITHOUT touching the codec and come back rebuilt, while
# an edited one in the same arena still encodes and decodes exactly as before.
#
# DensityPagerAnnounceTest is the third axis: residency is not bakeability. A
# page taken so a NEIGHBOUR's mesh can read across it must not queue its own
# chunk for meshing -- and must still be announced if somebody later wants it,
# or the suppression is a hole in the world instead of a fix.
#
# ⚠️ EVERY FIXTURE IN THE FILE HAS TO BE NAMED HERE. §0.5.5: a filter that
# misses one leaves it dark under ctest and passing only when somebody runs the
# binary bare, which is how five suites went unrun for a shift.
add_test(NAME DensityPager COMMAND CudaAlgoTests
         --gtest_filter=DensityPagerTest*:DensityPagerSourceTest*:DensityPagerAnnounceTest*)
# The L2 warm cache, both halves.
#
# BitstreamArenaTest is device-free: the pooled block accounting, and the
# EVICTION PRIORITY -- that a warm entry is dropped to stay inside the budget and
# a durable one never is. Getting that backwards produces a store which reports
# somebody's sculpted chunk as never authored, which the pager cannot tell from
# the truth (bitstreamStore.h) and which therefore has no symptom but lost work.
#
# ForcedEvictionTest needs CUDA and is the shift's deliverable: a procedural chunk
# generated in L1, BANKED into L2 by the GPU compressor, forced out under real
# memory pressure, and unpacked back into L1 by the GPU decompressor -- asserted
# byte-for-byte against the original AND against a poisoned regenerator, so that
# "it decompressed" cannot be confused with "it was rebuilt".
#
# TieredBitstreamStoreTest is device-free and is the routing between them. The
# pager has ONE store slot and the save format already occupies it whenever packet
# streaming is on, so the cache is only installable through a store that dispatches
# on class -- and the bug that store can produce is a sculpted chunk filed in the
# tier which is allowed to forget it. Nothing reports that; the chunk just comes
# back as procedural terrain.
#
# (See the BitstreamL2 registration below for the fourth fixture, added with P5.)
# Needs CUDA. THE COMPOSITING PIPELINE: a VoxelLayer owns its own bitstreams and
# its own unpack cache, and the global density arena is composited OUTPUT rather
# than a store. The fixture passes nullptr for RockModifierSystem deliberately --
# no CSG stack, no evaluator, nothing in the scene, which is exactly the world
# "Voxelize Procedural Layer" leaves behind and the one the engine used to read
# as empty.
add_test(NAME Compositor COMMAND CudaAlgoTests --gtest_filter=CompositorTest*)

# The persistence half of the same architecture: a layer written to a .voxel,
# read back into a fresh object, and composited byte-for-byte -- plus the two
# polarities of what a file does to L2 (a saved layer's sectors are droppable, an
# unsaved layer's are not). Registered as its own entry rather than folded into
# Compositor above so that "persistence is red" and "compositing is red" are
# distinguishable from the ctest summary alone.
add_test(NAME VoxelLayerIo COMMAND CudaAlgoTests --gtest_filter=VoxelLayerIoTest*)
# PagerBitstreamCacheTest closes risk P5: DensityPager and CoarsePager decoded through
# SectorDecoder without ever handing it a GpuBitstreamCache, so every fault re-uploaded a
# whole container that was already sitting in VRAM. It asserts both polarities -- a second
# fault into one sector uploads nothing, and a sector re-banked over itself uploads again --
# because a cache that never invalidates and a cache that never hits both look like "green".
#
# ⚠️ FOUR FIXTURES NAMED, per §0.5.5. A filter that misses one makes it dark under ctest.
add_test(NAME BitstreamL2 COMMAND CudaAlgoTests
         --gtest_filter=BitstreamArenaTest*:TieredBitstreamStoreTest*:ForcedEvictionTest*:PagerBitstreamCacheTest*)
# Device-free: the 4x4x4 addressing every cascade's sectors are keyed by, and the
# store's schema over the pool. Its failure mode is the silent one -- a key or a
# slot that is plausibly wrong pairs one chunk's bytes with another chunk's page
# and decodes without complaint -- so it lands with its own suite and no GPU.
#
# ⚠️ BOTH FIXTURES NAMED, per §0.5.5.
add_test(NAME SectorSpace COMMAND CudaAlgoTests
         --gtest_filter=SectorSpaceTest*:SectorStoreTest*)
# Device-free: packet-space arithmetic, the state machine, the blob container,
# and the decode plan that pairs a container's chunks with destination pages.
add_test(NAME PacketSpace COMMAND CudaAlgoTests --gtest_filter=PacketSpace*:PacketState*:PacketBlob*:PacketDecodePlanTest*)
# Device-free: splicing codec containers by slot -- the operation that lets the
# pager encode one chunk at a time while the tiers store whole packets. A bad
# splice decodes perfectly into the wrong cells, so it needs its own suite.
add_test(NAME PacketContainer COMMAND CudaAlgoTests --gtest_filter=PacketContainerTest*)
# Device-free but genuinely concurrent: real worker threads against a mock disk
# with injected latency and faults. The assertions are about what the CALLING
# thread did not wait for, which is the property the whole design rests on.
add_test(NAME PacketIo COMMAND CudaAlgoTests --gtest_filter=PacketStore*:PacketIoTest*:RamCacheTest*)
# Needs CUDA but NOT D3D12: the compressed ring is a plain device allocation,
# because nothing in the rasteriser reads a bitstream.
add_test(NAME PacketVram COMMAND CudaAlgoTests --gtest_filter=VramPacketTest*)
# Device-free: the coordinator drives a MOCK VRAM tier, so the cascade a camera
# produces is a property of the test rather than of the runner's card. This is
# the group that asserts the whole Disk -> RAM -> VRAM -> RAM -> Disk path.
add_test(NAME Waterfall COMMAND CudaAlgoTests --gtest_filter=WaterfallTest*:PacketStateComposition*)
# Device-free: DensityPager's IBitstreamStore over the RAM tier. The splice is
# pure bytes -- retag, merge, extract -- so the one bug it can produce (a chunk
# stored against the wrong slot) is provable without a card.
add_test(NAME WaterfallStore COMMAND CudaAlgoTests --gtest_filter=WaterfallStoreTest*)
# Needs CUDA. What the codec has to guarantee before a bake job can page density
# in through it: a decode that scatters to arbitrary pages, and the X/Z axis
# convention between the codec's voxel order and the pool's -- which every
# round-trip test is blind to, because the CA is symmetric under that swap.
add_test(NAME CodecDensitySource COMMAND CudaAlgoTests --gtest_filter=DecoderScatter*:CodecAxisConvention*)

# IDE folders for the executables (the engine/vendor libs are set further up).
set_target_properties(${PROJECT_NAME} PROPERTIES FOLDER "App")
set_target_properties(CudaAlgoTests   PROPERTIES FOLDER "Tests")

# ==============================================================================
# PROFILERS AND BENCHMARKS
# ==============================================================================
# Set the nvcomp path before descending, so find_package() succeeds in the subdirectory.
set(nvcomp_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/nvcomp/lib/cmake/nvcomp")

# nvcomp ships as prebuilt binaries under external/nvcomp, and .gitignore's global
# *.lib / *.dll rules keep them out of the repository -- only the headers and the
# CMake package config are tracked. A fresh clone (CI in particular) therefore has
# a package config whose IMPORTED_IMPLIB points at a file that does not exist,
# which makes find_package(nvcomp REQUIRED) a hard configure error.
#
# Probe for the import library and skip the profiler when it is absent, so the
# engine and its tests still configure. Set BUILD_PROFILER=ON to force it.
set(_nvcomp_implib "${CMAKE_CURRENT_SOURCE_DIR}/external/nvcomp/lib/nvcomp.lib")
if(EXISTS "${_nvcomp_implib}")
    set(_nvcomp_available ON)
else()
    set(_nvcomp_available OFF)
endif()

option(BUILD_PROFILER "Build VoxelCodecProfiler (requires the nvcomp binaries in external/nvcomp)" ${_nvcomp_available})

if(BUILD_PROFILER)
    if(NOT _nvcomp_available)
        message(FATAL_ERROR
            "BUILD_PROFILER=ON but the nvcomp import library was not found at\n"
            "  ${_nvcomp_implib}\n"
            "Install the nvcomp redistributable into external/nvcomp, or configure with -DBUILD_PROFILER=OFF.")
    endif()
    add_subdirectory(profiler)
else()
    message(STATUS "VoxelCodecProfiler skipped: nvcomp binaries not present in external/nvcomp")
endif()

# ===========================================================================
# IDE FOLDERS FOR IMPORTED / GENERATED TARGETS
#
# Must run last: these targets are created by FetchContent_MakeAvailable and by
# add_subdirectory, so they do not exist earlier in this file. Guarded with
# if(TARGET ...) because the set depends on ENABLE_PROFILING, BUILD_PROFILER and
# on which googletest components the version in use defines.
# ===========================================================================
foreach(_vendor_target spdlog D3D12MemoryAllocator Jolt)
    if(TARGET ${_vendor_target})
        set_property(TARGET ${_vendor_target} PROPERTY FOLDER "Vendors")
    endif()
endforeach()

foreach(_test_vendor gtest gtest_main gmock gmock_main)
    if(TARGET ${_test_vendor})
        set_property(TARGET ${_test_vendor} PROPERTY FOLDER "Vendors/Testing")
    endif()
endforeach()

# Custom target driving nvcc -ptx over src/kernels; belongs with the engine.
if(TARGET CompileKernels)
    set_property(TARGET CompileKernels PROPERTY FOLDER "Engine")
endif()

# Device-free CUDA ledger and cover fixtures without the full GPU suite.
add_executable(VistaPriorityTests EXCLUDE_FROM_ALL
    tests/suites/test_backend_selection.cpp
    tests/suites/test_cuda_vista_priority.cpp
    tests/suites/test_vista_render_manager.cpp)
target_link_libraries(VistaPriorityTests PRIVATE engine_renderer GTest::gtest)
