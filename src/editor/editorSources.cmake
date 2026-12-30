set(EDITOR_SOURCES
    main.cpp
    brushPresets.cpp brushAlphas.cpp brushAlphas.h
    brushValidation.cpp brushValidation.h
    sculptPalette.h sculptPalette.cpp
    terrainPanel.h terrainPanel.cpp terrainScript.h terrainScript.cpp
    editorApp.h         editorApp.cpp
    terrainContact.cpp terrainContact.h terrainCollisionSource.cpp terrainCollisionSource.h
    collisionEmitter.h
    startupSplash.h     startupSplash.cpp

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
    input/editorInput.cpp       input/shortcutProfiles.cpp
    input/shortcutSettings.cpp  input/shortcutReplay.h
    input/sectionReplay.h input/sectionReplay.cpp

    # Panels. Each owns one dock window and the state behind it; EditorUI hosts
    # them and decides the layout, so a panel never has to know about another.
    panels/assetBrowser.h    panels/assetBrowser.cpp
    panels/cameraPanel.h     panels/cameraPanel.cpp
    panels/pickerPanel.h     panels/pickerPanel.cpp
    panels/isoTileLayout.h   panels/isoTileLayout.cpp
    panels/splineEditor.h    panels/splineEditor.cpp
    panels/parameterGizmo.h  panels/parameterGizmo.cpp
    panels/sceneHierarchy.h  panels/sceneHierarchy.cpp
    panels/viewportPanel.h   panels/viewportPanel.cpp
    panels/fieldPanel.h      panels/fieldPanel.cpp
    panels/boxGizmo.h        panels/boxGizmo.cpp
    panels/sectionGizmo.h    panels/sectionGizmo.cpp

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
