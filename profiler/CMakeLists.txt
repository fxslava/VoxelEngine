# ==============================================================================
# VOXEL CODEC PROFILER
# ==============================================================================

# Locate nvCOMP. nvcomp_DIR is set by the root CMakeLists (or already cached).
find_package(nvcomp REQUIRED)

# Declare the target
add_executable(VoxelCodecProfiler VoxelProfiler.cu)

# Link only what the profiler actually needs
target_link_libraries(VoxelCodecProfiler 
    PRIVATE 
    EngineCore
    nvcomp::nvcomp
)

# C++17, matching the rest of the project.
# CUDA_ARCHITECTURES 75 matches the -arch=sm_75 used for the PTX kernels in
# CudaPTX.cmake. Leaving it empty raised a CMP0104 dev warning under Ninja and
# hard-failed generation under the Visual Studio generator.
# FOLDER groups the target under "Tools" in IDE generators.
set_target_properties(VoxelCodecProfiler PROPERTIES
    CXX_STANDARD 17
    CUDA_STANDARD 17
    CUDA_ARCHITECTURES 75
    FOLDER "Tools"
)

# Copy the runtime DLL next to the executable on Windows
if(WIN32)
    set(NVCOMP_DLL_PATH "${CMAKE_SOURCE_DIR}/external/nvcomp/bin/nvcomp64_5.dll")
    add_custom_command(TARGET VoxelCodecProfiler POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${NVCOMP_DLL_PATH}"
        "$<TARGET_FILE_DIR:VoxelCodecProfiler>"
        COMMENT "Copying nvcomp.dll to profiler directory..."
    )
endif()