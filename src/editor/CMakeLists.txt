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

set(EDITOR_SOURCES
    main.cpp
    editorApp.h         editorApp.cpp

    # Startup, off the main thread. A generic list of labelled steps run on one
    # worker while the frame loop keeps pumping messages and presenting, so the
    # window is alive and drawing a progress bar from the first frame rather
    # than from whenever CUDA, the SVO and the scene happen to be ready.
    bootTask.h          bootTask.cpp
    editorAssetSource.h
    editorCamera.h      editorCamera.cpp

    # The camera pose as text. Free of ImGui, of EditorCamera and of every engine
    # header -- the JSON below is what a person pastes between sessions and
    # between machines, so the schema is compiled into the test binary and
    # asserted directly (cmake/ProjectSources.cmake, TEST_EDITOR_SOURCES).
    cameraState.h       cameraState.cpp

    # Playback half of the record/replay harness, for a person rather than for a
    # test. It walks a recorded trace and steers exactly one thing, the camera,
    # so the live cache can be watched answering the recorded vantages.
    traceReplay.h       traceReplay.cpp

    editorPhysics.h     editorPhysics.cpp
    editorRenderer.h    editorRenderer.cpp
    editorScene.h       editorScene.cpp
    editorUI.h          editorUI.cpp
    editorVoxelWorld.h  editorVoxelWorld.cpp
    fileDialog.h        fileDialog.cpp
    thumbnailCache.h    thumbnailCache.cpp

    # Squarified treemap geometry, behind the Geometry Cache panel's WizTree
    # view. Deliberately free of ImGui and of every engine header -- it is
    # arithmetic on rectangles, which is what lets the test binary compile it
    # (cmake/ProjectSources.cmake, TEST_EDITOR_SOURCES).
    treemapLayout.h     treemapLayout.cpp

    # Which registered voxel layers no scene entity claims any more. Free of
    # ImGui, of entt and of every engine header for the same reason
    # treemapLayout is: it decides what gets DELETED, so the rule is compiled
    # into the test binary and asserted directly rather than only through
    # EditorVoxelWorld, which cannot run without CUDA and a world.
    voxelLayerReconcile.h  voxelLayerReconcile.cpp

    # "Voxelize Procedural Layer", start to finish. Out of the frame loop
    # because the migration runs against the pagers and spans seconds of ticks;
    # out of the outliner because a panel's state does not.
    voxelizeService.h   voxelizeService.cpp

    # Undo/redo. The Command pattern, one edit per object: iEditorCommand is the
    # contract, editorCommands the concrete edits, commandHistory the two stacks,
    # and editorUndo the face the panels see -- it is the only one of the four
    # that knows Dear ImGui exists, because grouping a dragged slider into one
    # entry is the only part of this that depends on the UI's input model.
    commands/iEditorCommand.h
    commands/editorCommands.h   commands/editorCommands.cpp
    commands/commandHistory.h   commands/commandHistory.cpp
    commands/editorUndo.h       commands/editorUndo.cpp

    # Keyboard routing. One table of chord -> action, polled once a frame, so
    # precedence between panels is decided in a single place rather than by
    # whichever panel happens to test a key first.
    input/editorShortcuts.h     input/editorShortcuts.cpp

    # Panels. Each owns one dock window and the state behind it; EditorUI hosts
    # them and decides the layout, so a panel never has to know about another.
    panels/assetBrowser.h    panels/assetBrowser.cpp
    panels/cameraPanel.h     panels/cameraPanel.cpp
    panels/pickerPanel.h     panels/pickerPanel.cpp
    panels/isoTileLayout.h   panels/isoTileLayout.cpp
    panels/sceneHierarchy.h  panels/sceneHierarchy.cpp
    panels/viewportPanel.h   panels/viewportPanel.cpp

    # The Gantt timeline over core::Profiler's ring. Owns nothing: it copies one
    # frame out per draw and renders the copy, which is what makes Pause mean
    # "hold this frame still" rather than "stop the engine".
    panels/profilerPanel.h   panels/profilerPanel.cpp

    # Diagnostic overlays drawn over the viewport image. Separate from the panel
    # so retiring a debug view takes its overlay with it rather than leaving a
    # dead branch in the editing surface.
    panels/debugOverlays.h   panels/debugOverlays.cpp
    panels/toroidalCacheLayout.h panels/toroidalCacheLayout.cpp
    panels/toroidalCachePanel.h  panels/toroidalCachePanel.cpp
    panels/toroidal2dInspector.h panels/toroidal2dInspector.cpp

    # The loading screen. Reads a core::AsyncProgress a worker publishes into
    # and nothing else -- it never waits on the thing it is reporting on, which
    # is what lets the same panel report startup and a running bake.
    panels/loadingOverlay.h  panels/loadingOverlay.cpp
)

# WIN32: a GUI subsystem binary (WinMain), so launching it opens no console.
add_executable(EditorCuda WIN32 ${EDITOR_SOURCES})

# engine_renderer, engine_compute and engine_physics are linked ahead of the
# code that uses them: the editor shell needs neither today, but the Viewport is
# built to take the engine's scene render and every layer below it comes along
# when it does. imgui_backends_vendor has to be named explicitly --
# engine_renderer keeps it PRIVATE, so the Win32/DX12 backend symbols and their
# include path do not propagate through it.
target_link_libraries(EditorCuda PRIVATE
    engine_core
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

set_property(TARGET EditorCuda PROPERTY FOLDER "App")

# Same runtime layout as DX12App. Nothing here is used by the editor shell yet,
# but the deployment has to already be right for the frame the Viewport will
# render, and add_custom_command(TARGET ...) only works in the defining
# directory -- hence the call here rather than in the root CMakeLists.
add_dependencies(EditorCuda CompileKernels)
setup_runtime_environment(EditorCuda)

# Mirror the on-disk layout in Solution Explorer, matching cmake/SourceFilters.
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${EDITOR_SOURCES})
