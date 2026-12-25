# The launcher runs either editor as a separate process, so even a CUDA-enabled
# distribution remains loadable on machines missing the NVIDIA DLLs.
set(_editor_dir "${CMAKE_CURRENT_BINARY_DIR}/src/editor")
add_executable(EditorApp src/editor/backendLauncher.cpp)
target_link_libraries(EditorApp PRIVATE dxgi)
set_target_properties(EditorApp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_editor_dir}")

set(_native_renderer ${SOURCE_RENDERER_CORE} ${SOURCE_RENDERER_GRAPH}
                     ${SOURCE_RENDERER_PASSES} ${SOURCE_ASSETS})
list(REMOVE_ITEM _native_renderer
    src/renderer/passes/debugViewPass.cpp
    src/renderer/passes/worldPosProbePass.cpp
    src/renderer/passes/pageIdFeedbackPass.cpp)
file(GLOB _native_compute CONFIGURE_DEPENDS src/dxcompute/*.cpp)
add_executable(EditorDx12
    ${_native_compute} ${_native_renderer}
    src/editor/editorCamera.cpp
    src/editor/cameraState.cpp
    src/compute/svo/vistaManager.cpp
    src/compute/svo/rockModifier.cpp
    src/compute/svo/voxelLayerFile.cpp
    src/compute/streaming/packetContainer.cpp
    src/compute/svo/sectorSpace.cpp
    src/compute/svo/voxelizeFootprint.cpp
    src/compute/svo/coarsePageSpace.cpp
    src/compute/svo/virtualGeometryFrame.cpp
    src/compute/svo/csgBounds.cpp
    src/compute/svo/csgTree.cpp
    src/compute/svo/csgCompiler.cpp)
engine_target_defaults(EditorDx12)
target_compile_definitions(EditorDx12 PRIVATE VOXEL_DX12_ONLY)
target_include_directories(EditorDx12 PRIVATE ${cgltf_SOURCE_DIR} ${stb_SOURCE_DIR})
target_link_libraries(EditorDx12 PRIVATE engine_core engine_rhi imgui_backends_vendor
    nlohmann_json::nlohmann_json d3dcompiler)
set_target_properties(EditorDx12 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_editor_dir}")

# Both front ends share the editor runtime directory. Copy source and include
# files on every invocation, even after shader-only changes.
file(GLOB _native_shaders CONFIGURE_DEPENDS RELATIVE "${CMAKE_SOURCE_DIR}"
    src/shaders/*.hlsl src/shaders/*.hlsli)
set(_saved_shaders "${HLSL_SHADER_SOURCES}")
set(HLSL_SHADER_SOURCES "${_native_shaders}")
setup_runtime_environment(EditorDx12)
set(HLSL_SHADER_SOURCES "${_saved_shaders}")
add_custom_target(deploy_hlsl_EditorApp DEPENDS deploy_hlsl_EditorDx12)
add_dependencies(EditorApp EditorDx12 deploy_hlsl_EditorApp)
