# ============================================================================
# IDE source tree layout.
#
# Uses source_group(TREE ...) so the folders shown in Visual Studio's Solution
# Explorer mirror the on-disk layout under src/ and tests/ exactly, instead of a
# hand-maintained set of flat filters that drifts every time a file moves.
#
# NOTE: source_group only affects IDE generators (Visual Studio, Xcode). With the
# Ninja generator used by the default presets these calls are inert -- configure
# with the "vs" preset to get an actual .sln with these folders.
#
# Adding a file to a target is now the only step required; its IDE folder follows
# from its path automatically.
# ============================================================================

source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES
    ${SOURCE_ROOT}
    ${ENGINE_CORE_SOURCES}
    ${ENGINE_PHYSICS_SOURCES}
    ${ENGINE_RHI_SOURCES}
    ${ENGINE_COMPUTE_SOURCES}
    ${ENGINE_RENDERER_SOURCES}
    ${CUDA_KERNELS}
    ${TEST_SOURCES}
)

# Vendored ImGui lives under the build tree (_deps), outside the TREE root above,
# so it gets an explicit group.
source_group("External\\ImGui" FILES ${IMGUI_SOURCES})
