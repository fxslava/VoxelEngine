# The launcher runs either editor as a separate process, so even a CUDA-enabled
# distribution remains loadable on machines missing the NVIDIA DLLs.
set(_editor_dir "${CMAKE_CURRENT_BINARY_DIR}/src/editor")
add_executable(EditorApp src/editor/backendLauncher.cpp)
if(VOXEL_ENABLE_CUDA)
    target_compile_definitions(EditorApp PRIVATE VOXEL_HAS_CUDA)
    target_link_libraries(EditorApp PRIVATE dxgi)
endif()
set_target_properties(EditorApp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_editor_dir}")

set(_native_renderer ${SOURCE_RENDERER_CORE} ${SOURCE_RENDERER_GRAPH}
                     ${SOURCE_RENDERER_PASSES})
list(REMOVE_ITEM _native_renderer
    src/renderer/passes/worldPosProbePass.cpp)
file(GLOB _native_compute CONFIGURE_DEPENDS RELATIVE "${CMAKE_SOURCE_DIR}" src/dxcompute/*.cpp)
list(REMOVE_ITEM _native_compute src/dxcompute/terrainSampler.cpp src/dxcompute/offlineBake.cpp src/dxcompute/authoring.cpp src/dxcompute/density.cpp src/dxcompute/rawLayer.cpp)
add_library(voxel_dx12_shared STATIC
    src/editor/editorCamera.cpp
    src/editor/cameraState.cpp
    src/compute/svo/voxelDataProvider.cpp
    src/compute/svo/terrainStore.cpp
    src/compute/svo/terrainImport.cpp
    src/compute/svo/terrainVoxel.cpp
    src/compute/svo/terrainHeight.cpp
    src/compute/svo/vistaManager.cpp
    src/compute/svo/rockModifier.cpp
    src/compute/svo/sectorSpace.cpp
    src/compute/svo/voxelizeFootprint.cpp
    src/compute/svo/coarsePageSpace.cpp
    src/compute/svo/virtualGeometryFrame.cpp
    src/compute/svo/csgSpatialIndex.cpp
    src/compute/svo/proceduralPrimitive.cpp
    src/compute/svo/csgBounds.cpp
    src/compute/svo/csgTree.cpp
    src/compute/svo/csgCompiler.cpp)
engine_target_defaults(voxel_dx12_shared)
target_link_libraries(voxel_dx12_shared PUBLIC engine_core)
target_compile_definitions(voxel_dx12_shared PUBLIC VOXEL_DX12_ONLY)

add_library(voxel_dx12_density STATIC
    src/dxcompute/terrainSampler.cpp
    src/geometry/terrainExport.cpp
    src/compute/svo/terrainDispatch.cpp
    src/dxcompute/authoring.cpp
    src/dxcompute/offlineBake.cpp
    src/compute/streaming/portableVoxelDecoder.cpp
    src/dxcompute/density.cpp
    src/dxcompute/rawLayer.cpp
    src/compute/svo/voxelLayerFile.cpp
    src/compute/streaming/packetContainer.cpp)
engine_target_defaults(voxel_dx12_density)
# The very first drag synchronously consumes its brush preview. Compile the
# exact SM5.1 kernels at build time so FXC is never on that input path.
# Keep runtime compilation for developer environments without SDK tools.
find_program(ISOLITH_FXC NAMES fxc.exe fxc)
if(ISOLITH_FXC)
    set(_brush_dir "${CMAKE_CURRENT_BINARY_DIR}/brush")
    file(MAKE_DIRECTORY "${_brush_dir}")
    foreach(_kernel IN ITEMS voxel height)
        if(_kernel STREQUAL "voxel")
            set(_brush_source terrainBrush)
        else()
            set(_brush_source terrainHeight)
        endif()
        set(_header "${_brush_dir}/${_brush_source}.inc")
        set(_shader "${CMAKE_SOURCE_DIR}/src/shaders/${_brush_source}.hlsl")
        add_custom_command(OUTPUT "${_header}"
            COMMAND "${ISOLITH_FXC}" /nologo /Ges /T cs_5_1 /E terrain_${_kernel}_brush
                    /Vn ${_brush_source}Bytecode /Fh "${_header}" "${_shader}"
            DEPENDS "${_shader}" "${CMAKE_SOURCE_DIR}/src/shaders/terrainProjection.hlsli"
            VERBATIM)
        target_sources(voxel_dx12_density PRIVATE "${_header}")
    endforeach()
    target_include_directories(voxel_dx12_density PRIVATE "${_brush_dir}")
    target_compile_definitions(voxel_dx12_density PRIVATE ISOLITH_BUILT_BRUSH)
endif()
target_link_libraries(voxel_dx12_density PUBLIC voxel_dx12_shared nlohmann_json::nlohmann_json PRIVATE d3d12 d3dcompiler)

add_library(voxel_dx12_scene STATIC ${SOURCE_ASSETS}
    src/editor/editorScene.cpp src/editor/commands/commandHistory.cpp
    src/editor/commands/editorCommands.cpp)
engine_target_defaults(voxel_dx12_scene)
target_include_directories(voxel_dx12_scene PRIVATE ${cgltf_SOURCE_DIR} ${stb_SOURCE_DIR})
target_link_libraries(voxel_dx12_scene PUBLIC voxel_dx12_density engine_rhi PRIVATE nlohmann_json::nlohmann_json)

# Use the same composition root, panels and commands as EditorCuda. The camera
# already lives in voxel_dx12_shared for the device-free tests.
include(src/editor/editorSources.cmake)
list(REMOVE_ITEM EDITOR_SOURCES
    editorCamera.cpp cameraState.cpp editorPhysics.cpp editorVoxelWorld.cpp
    traceReplay.cpp editorScene.cpp
    commands/commandHistory.cpp commands/editorCommands.cpp)
list(TRANSFORM EDITOR_SOURCES PREPEND "src/editor/")
enable_language(RC)
set(ISOLITH_ICON "${CMAKE_CURRENT_SOURCE_DIR}/assets/branding/ISOLITH.ico" CACHE FILEPATH "Verified editor icon")
configure_file(src/editor/ISOLITH.rc.in ISOLITH.rc @ONLY)
set_property(SOURCE "${CMAKE_CURRENT_BINARY_DIR}/ISOLITH.rc" PROPERTY
    OBJECT_DEPENDS "${ISOLITH_ICON}")
target_sources(EditorApp PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/ISOLITH.rc")
target_sources(engine_physics PRIVATE src/physics/buggy.cpp)
set(_runtime_bodies src/editor/runtimeBodies.cpp src/editor/editorPhysics.cpp)
add_executable(EditorDx12 WIN32 ${_runtime_bodies} src/editor/buggyVisual.cpp ${_native_compute} ${_native_renderer} ${EDITOR_SOURCES}
    "${CMAKE_CURRENT_BINARY_DIR}/ISOLITH.rc" src/editor/ISOLITH.manifest
    src/renderer/frameCapture.cpp src/editor/dx12EditorWorld.cpp)
target_link_options(EditorDx12 PRIVATE /ENTRY:wmainCRTStartup)
# Emit matching link symbols for both launcher configurations and the
# stand-alone native editor, including when CUDA targets are disabled.
if(MSVC)
    foreach(target EditorApp EditorDx12)
        target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/Zi>)
        target_link_options(${target} PRIVATE $<$<CONFIG:Release>:/DEBUG /OPT:REF /OPT:ICF>)
    endforeach()
endif()
target_compile_definitions(EditorDx12 PRIVATE ENGINE_EDITOR)
target_sources(EditorDx12 PRIVATE src/editor/driveRuntime.cpp src/editor/driveTape.cpp src/editor/driverUI.cpp)
target_sources(EditorDx12 PRIVATE src/editor/collisionDx12.cpp src/editor/geometryPanel.cpp
    src/editor/vegetationAsset.cpp src/editor/vegetationBake.cpp src/editor/vegetationInspector.cpp)
target_sources(EditorDx12 PRIVATE src/editor/mcpTransport.cpp src/editor/mcpDispatcher.cpp
    src/editor/mcpSpatial.cpp src/editor/mcpAuthor.cpp)
target_link_libraries(EditorDx12 PRIVATE d3d11 advapi32 psapi)
execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE ISOLITH_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE)
set_source_files_properties(src/editor/mcpDispatcher.cpp PROPERTIES COMPILE_DEFINITIONS
    "ISOLITH_REVISION=\"${ISOLITH_REVISION}\";ISOLITH_VERSION=\"${PROJECT_VERSION}\"")
engine_target_defaults(EditorDx12)
target_include_directories(EditorDx12 PRIVATE ${cgltf_SOURCE_DIR} ${stb_SOURCE_DIR})
target_link_libraries(EditorDx12 PRIVATE voxel_dx12_scene engine_physics engine_rhi imgui_backends_vendor imguizmo_vendor
    nlohmann_json::nlohmann_json d3dcompiler)
set_target_properties(EditorDx12 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_editor_dir}")

# Both front ends share the editor runtime directory. Copy source and include
# files on every invocation, even after shader-only changes.
file(GLOB _native_shaders CONFIGURE_DEPENDS RELATIVE "${CMAKE_SOURCE_DIR}"
    src/shaders/*.hlsl src/shaders/*.hlsli)
set(_saved_shaders "${HLSL_SHADER_SOURCES}")
set(HLSL_SHADER_SOURCES "${_native_shaders}")
# The approved, immutable four-field seed follows the runtime during deployment.
list(APPEND HLSL_SHADER_SOURCES research/uhd630/fields/granite/Mountain.vvf)
setup_runtime_environment(EditorDx12)
set(HLSL_SHADER_SOURCES "${_saved_shaders}")
add_custom_target(deploy_hlsl_EditorApp)
add_dependencies(deploy_hlsl_EditorApp deploy_hlsl_EditorDx12)
add_dependencies(EditorApp EditorDx12 deploy_hlsl_EditorApp)

# Host contracts shared with CUDA. These tests run without any CUDA installation.
add_executable(NativeVoxelTests
    tests/suites/test_voxel_masks.cpp
    tests/suites/test_terrain_contract.cpp
    tests/suites/test_environment_lighting.cpp
    tests/suites/test_terrain_height.cpp
    tests/suites/test_sculpt_path.cpp
    tests/suites/test_terrain_voxel.cpp
    tests/suites/test_terrain_import.cpp
    tests/suites/test_terrain_store.cpp
    tests/dxcompute/editorScene.cpp
    tests/dxcompute/geometryScene.cpp
    tests/suites/test_dx12_residency.cpp
    tests/suites/test_vista_priority.cpp
    tests/suites/test_voxel_data_provider.cpp
    tests/suites/test_portable_codec.cpp
    src/compute/svo/cascadeBudgetCoordinator.cpp
    src/compute/memory/unifiedPagePool.cpp
    tests/suites/test_page_residency_planner.cpp
    tests/suites/test_cascade_budget_coordinator.cpp
    tests/suites/test_editor_undo.cpp
    tests/suites/test_csg_deletion.cpp
    tests/suites/test_backend_selection.cpp
    tests/suites/test_camera_state.cpp
    tests/suites/test_editor_camera_ray.cpp
    tests/suites/test_parameter_handle.cpp
    tests/suites/test_frame_sync.cpp
    tests/suites/test_engine_config.cpp
    tests/suites/test_page_id_feedback.cpp
    tests/suites/test_csg_bounds.cpp
    tests/suites/test_csg_compiler.cpp
    tests/suites/test_csg_spatial_index.cpp
    tests/suites/test_csg_tree.cpp
    tests/suites/test_coarse_page_space.cpp
    tests/suites/test_virtual_geometry_frame.cpp
    tests/suites/test_vista_manager.cpp)
target_sources(NativeVoxelTests PRIVATE tests/suites/test_drive_tape.cpp src/editor/driveTape.cpp)
target_sources(NativeVoxelTests PRIVATE tests/suites/test_buggy.cpp tests/suites/test_runtime.cpp src/editor/commands/editorUndo.cpp ${_runtime_bodies})
target_link_libraries(NativeVoxelTests PRIVATE engine_physics psapi)
target_include_directories(NativeVoxelTests PRIVATE ${imgui_SOURCE_DIR})
target_link_libraries(NativeVoxelTests PRIVATE voxel_dx12_scene GTest::gtest)
add_test(NAME NativeVoxelContracts COMMAND NativeVoxelTests)

# Device-free diagnostics. The mesh and export drivers accept a private
# output directory for their fixtures, so they are run explicitly.
foreach(kind mesh density export)
    add_executable(Geometry_${kind} EXCLUDE_FROM_ALL tools/test_w14_${kind}.cpp)
    target_link_libraries(Geometry_${kind} PRIVATE voxel_dx12_density)
    engine_target_defaults(Geometry_${kind})
endforeach()
add_custom_target(GeometryChecks DEPENDS Geometry_mesh Geometry_density Geometry_export)

add_executable(MeshGpuTests tests/dxcompute/meshGpu.cpp src/dxcompute/mesh.cpp)
target_include_directories(MeshGpuTests PRIVATE src)
target_compile_definitions(MeshGpuTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VOXEL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(MeshGpuTests PRIVATE d3d12 d3dcompiler)
# Keep shader-only rebuilds live even when building just the GPU test binary.
set(_gpu_test_dir "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>")
set_target_properties(MeshGpuTests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_gpu_test_dir}")
add_custom_target(deploy_gpu_test_shaders
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_gpu_test_dir}/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/src/shaders/terrainHeight.hlsl"
        "${CMAKE_SOURCE_DIR}/src/shaders/terrainBrush.hlsl"
        "${CMAKE_SOURCE_DIR}/src/shaders/terrainProjection.hlsli"
        "${CMAKE_SOURCE_DIR}/src/shaders/splineDistance.hlsli"
        "${CMAKE_SOURCE_DIR}/src/shaders/meshDistance.hlsli"
        "${CMAKE_SOURCE_DIR}/src/shaders/computeDensity.hlsl"
        "${CMAKE_SOURCE_DIR}/src/shaders/computeMesh.hlsl"
        "${CMAKE_SOURCE_DIR}/src/shaders/mcCases.hlsli"
        "${_gpu_test_dir}/shaders"
    VERBATIM)
add_dependencies(MeshGpuTests deploy_gpu_test_shaders)
add_test(NAME NativeMeshGPU COMMAND MeshGpuTests)
set_tests_properties(NativeMeshGPU PROPERTIES SKIP_RETURN_CODE 77)

add_executable(NativeDensityTest tests/test_dx12_density.cpp)
target_link_libraries(NativeDensityTest PRIVATE voxel_dx12_density)
set_target_properties(NativeDensityTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_gpu_test_dir}")
add_dependencies(NativeDensityTest deploy_gpu_test_shaders)
add_test(NAME NativeDensity COMMAND NativeDensityTest)
set_tests_properties(NativeDensity PROPERTIES SKIP_RETURN_CODE 77)

add_custom_target(VoxelTests)
add_dependencies(VoxelTests NativeVoxelTests MeshGpuTests NativeDensityTest)
add_custom_target(VoxelRelease)
add_dependencies(VoxelRelease VoxelTests EditorApp)

add_executable(NativeTerrainIsolation tests/suites/test_terrain_isolation.cpp)
target_link_libraries(NativeTerrainIsolation PRIVATE voxel_dx12_density)
set_target_properties(NativeTerrainIsolation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_gpu_test_dir}")
add_dependencies(NativeTerrainIsolation deploy_gpu_test_shaders)
add_test(NAME NativeTerrainIsolation COMMAND NativeTerrainIsolation)
add_dependencies(VoxelTests NativeTerrainIsolation)

add_executable(VgBench tests/dxcompute/vgBench.cpp src/dxcompute/mesh.cpp)
target_link_libraries(VgBench PRIVATE voxel_dx12_density)
set_target_properties(VgBench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_gpu_test_dir}")
add_dependencies(VgBench deploy_gpu_test_shaders)

add_library(isolith_graph STATIC src/graph/Graph.cpp)
target_include_directories(isolith_graph PUBLIC src)
target_link_libraries(isolith_graph PRIVATE nlohmann_json::nlohmann_json)
add_executable(GraphTests tests/graphTests.cpp)
target_link_libraries(GraphTests PRIVATE isolith_graph nlohmann_json::nlohmann_json)
add_test(NAME GraphTests COMMAND GraphTests)
target_compile_definitions(EditorDx12 PRIVATE ISOLITH_GRAPH_RUNTIME)
target_sources(EditorDx12 PRIVATE src/graph/Images.cpp src/editor/graphPanel.cpp)
target_link_libraries(EditorDx12 PRIVATE isolith_graph)
target_sources(EditorDx12 PRIVATE src/graph/Instances.cpp src/graph/Runtime.cpp src/graph/Dxc.cpp)
add_custom_target(deploy_graph
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/src/graph/nodes" "${_editor_dir}/shaders/nodes"
    COMMAND ${CMAKE_COMMAND} -DROOT=${_editor_dir} -DSOURCE=${CMAKE_SOURCE_DIR}/src/graph/examples -P "${CMAKE_SOURCE_DIR}/cmake/SeedGraph.cmake"
    VERBATIM)
add_dependencies(EditorDx12 deploy_graph)
