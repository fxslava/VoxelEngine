# Deploys shaders, PTX and the vendored runtime DLLs next to TARGET_NAME.
#
# Must be called from the directory that defines TARGET_NAME -- add_custom_command
# (TARGET ...) cannot reach a target created elsewhere. Paths below are therefore
# anchored to CMAKE_SOURCE_DIR rather than CMAKE_CURRENT_SOURCE_DIR, so the
# function works from a subdirectory (src/editor) as well as from the root.
function(setup_runtime_environment TARGET_NAME)
    # Create the runtime output folders
    add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${TARGET_NAME}>/D3D12"
    )

    # Deploy HLSL shader sources
    foreach(_shader ${HLSL_SHADER_SOURCES})
        get_filename_component(_shader_name ${_shader} NAME)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_SOURCE_DIR}/${_shader}"
                "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders/${_shader_name}"
        )
    endforeach()

    # Deploy compiled CUDA PTX
    foreach(_ptx ${GENERATED_PTX_FILES})
        get_filename_component(_ptx_name "${_ptx}" NAME)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_ptx}"
                "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders/${_ptx_name}"
        )
    endforeach()

    # Agility SDK
    add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${agilitysdk_SOURCE_DIR}/build/native/bin/x64/D3D12Core.dll"
            "$<TARGET_FILE_DIR:${TARGET_NAME}>/D3D12/D3D12Core.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${agilitysdk_SOURCE_DIR}/build/native/bin/x64/d3d12SDKLayers.dll"
            "$<TARGET_FILE_DIR:${TARGET_NAME}>/D3D12/d3d12SDKLayers.dll"
    )

    # PIX runtime (only when profiling is enabled)
    if(ENABLE_PROFILING)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${winpixeventruntime_SOURCE_DIR}/bin/x64/WinPixEventRuntime.dll"
            "$<TARGET_FILE_DIR:${TARGET_NAME}>/WinPixEventRuntime.dll"
        )
    endif()

    # DXC Compiler
    if(EXISTS "${DXCOMPILER_DLL}" AND EXISTS "${DXIL_DLL}")
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DXCOMPILER_DLL}" $<TARGET_FILE_DIR:${TARGET_NAME}>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DXIL_DLL}" $<TARGET_FILE_DIR:${TARGET_NAME}>
        )
    endif()
endfunction()