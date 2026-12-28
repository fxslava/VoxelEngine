# ==============================================================================
# EDITORAPP -- standalone editor front end.
#
# Its own composition root rather than a mode of DX12App: the editor composes a
# different frame (the swap chain carries Dear ImGui draw data only, and the 3D
# scene goes to an offscreen target the Viewport panel samples), and it owns UI
# state no engine target should know about.
#
# The dependency runs strictly one way. Everything under src/editor may include
# engine headers; no engine target may include an editor header. There is no
# editor entry in cmake/ProjectSources.cmake for exactly that reason -- the
# source list lives next to the sources it names.
# ==============================================================================

include(editorSources.cmake)

# WIN32: a GUI subsystem binary (WinMain), so launching it opens no console.
add_executable(EditorCuda WIN32 ../renderer/frameCapture.cpp ${EDITOR_SOURCES} "${CMAKE_BINARY_DIR}/ISOLITH.rc")
target_sources(EditorCuda PRIVATE collisionCuda.cpp)

# engine_renderer, engine_compute and engine_physics are linked ahead of the
# code that uses them: the editor shell needs neither today, but the Viewport is
# built to take the engine's scene render and every layer below it comes along
# when it does. imgui_backends_vendor has to be named explicitly --
# engine_renderer keeps it PRIVATE, so the Win32/DX12 backend symbols and their
# include path do not propagate through it.
target_link_libraries(EditorCuda PRIVATE
    engine_core
    nlohmann_json::nlohmann_json
    engine_rhi
    engine_compute
    engine_renderer
    engine_physics
    imgui_core_vendor
    imgui_backends_vendor
    imguizmo_vendor
)

# ==============================================================================
# ENGINE_EDITOR -- the authoring surface, compiled in or compiled out.
#
# It gates the parts of this binary that only make sense with a person driving
# it: the EDIT/PLAY state machine and its scene snapshot, the ImGuizmo
# manipulator, and the ticking that turns UI intent (a drop, a focus request, a
# selection highlight) into scene edits.
#
# Absent, what is left is a runtime: the scene loads, physics starts as soon as
# the meshes have streamed in, and it never stops. That is the shape a shipped
# game runs in, and Retail is where it is exercised -- so the define is switched
# off there rather than being tied to whether this target is built at all. A
# macro nothing ever compiles without is a macro whose other branch has already
# rotted; wiring it to the configuration means both paths are built by CI.
#
# PRIVATE, and it must stay that way. No engine target may be compiled twice
# with different definitions of a shared header -- the components below the
# editor are identical either way, and this is what keeps that true.
# ==============================================================================
target_compile_definitions(EditorCuda PRIVATE $<$<NOT:$<CONFIG:Retail>>:ENGINE_EDITOR>)

# Same /W4 and per-configuration optimisation settings as every engine target.
engine_target_defaults(EditorCuda)
target_include_directories(EditorCuda PRIVATE ${stb_SOURCE_DIR})

set_property(TARGET EditorCuda PROPERTY FOLDER "App")

# Same runtime layout as DX12App. Nothing here is used by the editor shell yet,
# but the deployment has to already be right for the frame the Viewport will
# render, and add_custom_command(TARGET ...) only works in the defining
# directory -- hence the call here rather than in the root CMakeLists.
add_dependencies(EditorCuda CompileKernels)
# The standalone CUDA runtime also needs the full cinematic shader set.
# Use the same tracked glob as the native editor even without EditorApp.
set(HLSL_SHADER_SOURCES "${_native_shaders}")
setup_runtime_environment(EditorCuda)

# Mirror the on-disk layout in Solution Explorer, matching cmake/SourceFilters.
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${EDITOR_SOURCES})
