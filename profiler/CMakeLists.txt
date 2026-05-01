# ==============================================================================
# VOXEL CODEC PROFILER
# ==============================================================================

# Находим nvCOMP (путь мы зададим из корня или он уже есть в кэше)
find_package(nvcomp REQUIRED)

# Создаем таргет
add_executable(VoxelCodecProfiler VoxelProfiler.cu)

# Линкуем только то, что нужно профайлеру
target_link_libraries(VoxelCodecProfiler 
    PRIVATE 
    EngineCore
    nvcomp::nvcomp
)

# ИСПОЛЬЗУЕМ C++17, КАК И ВО ВСЕМ ПРОЕКТЕ
set_target_properties(VoxelCodecProfiler PROPERTIES 
    CXX_STANDARD 17
    CUDA_STANDARD 17
)

# Копируем DLL для Windows после сборки
if(WIN32)
    set(NVCOMP_DLL_PATH "${CMAKE_SOURCE_DIR}/external/nvcomp/bin/nvcomp64_5.dll")
    add_custom_command(TARGET VoxelCodecProfiler POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${NVCOMP_DLL_PATH}"
        "$<TARGET_FILE_DIR:VoxelCodecProfiler>"
        COMMENT "Copying nvcomp.dll to profiler directory..."
    )
endif()