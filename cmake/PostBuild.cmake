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

    # ==========================================================================
    # Deploy HLSL shader sources
    #
    # AN ALWAYS-RUN TARGET, for exactly the reason the PTX block below spells
    # out -- and this had the bug that block was written to fix. HLSL is loaded
    # and compiled at RUN time, so editing a .hlsl touches no C++ translation
    # unit, the executable stays up to date, POST_BUILD never fires, and the
    # runtime keeps reading the previous copy out of shaders/.
    #
    # Observed: a debug_view.hlsl palette edit did not reach the test binary, and
    # the shader-parsing test correctly failed against a file sixteen minutes
    # older than the source. That test is the only reason it was noticed rather
    # than being measured as "the new debug view paints the wrong colours".
    # ==========================================================================
    if(HLSL_SHADER_SOURCES)
        set(_hlsl_deploy_target "deploy_hlsl_${TARGET_NAME}")

        set(_hlsl_sources "")
        set(_hlsl_commands "")
        foreach(_shader ${HLSL_SHADER_SOURCES})
            get_filename_component(_shader_name "${_shader}" NAME)
            list(APPEND _hlsl_sources "${CMAKE_SOURCE_DIR}/${_shader}")
            list(APPEND _hlsl_commands
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_SOURCE_DIR}/${_shader}"
                    "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders/${_shader_name}")
        endforeach()

        add_custom_target(${_hlsl_deploy_target} ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders"
            ${_hlsl_commands}
            DEPENDS ${_hlsl_sources}
            COMMENT "Deploying HLSL shaders next to ${TARGET_NAME}"
            VERBATIM
        )
    endif()

    # ==========================================================================
    # Deploy compiled CUDA PTX
    #
    # A DEDICATED ALWAYS-RUN TARGET, not a POST_BUILD step, and the difference is
    # the whole point of this block.
    #
    # POST_BUILD commands run only when the target itself RELINKS. Editing a
    # kernel changes a .ptx and nothing else -- no C++ translation unit is
    # touched, so the executable is still up to date and never relinks, so the
    # copy never fires and the freshly compiled PTX is left sitting in
    # ptx_intermediate/ while the runtime keeps loading the previous one out of
    # shaders/. The kernel edit then appears to have no effect whatsoever, and
    # every subsequent attempt to "fix" it is measured against stale code. This
    # was observed: a deliberately broken CSG operator went on passing its own
    # tests because the PTX under test was sixteen minutes old.
    #
    # A custom target is always considered out of date, so its command runs on
    # every build. copy_if_different then makes it a no-op stat when nothing
    # changed, which is the right cost for a guarantee of freshness.
    #
    # DEPENDS on the intermediates orders it after the compile and ALL puts it in
    # the default build, which together are sufficient. Note there is NO
    # add_dependencies(${TARGET_NAME} ...) here: $<TARGET_FILE_DIR> already makes
    # this target depend on TARGET_NAME, so adding the reverse edge closes a
    # cycle CMake refuses to generate. The deploy therefore runs AFTER the
    # executable is linked, which is fine -- PTX is loaded at run time, not at
    # link time.
    # ==========================================================================
    if(GENERATED_PTX_FILES)
        set(_deploy_target "deploy_ptx_${TARGET_NAME}")

        set(_copy_commands "")
        foreach(_ptx ${GENERATED_PTX_FILES})
            get_filename_component(_ptx_name "${_ptx}" NAME)
            list(APPEND _copy_commands
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_ptx}"
                    "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders/${_ptx_name}")
        endforeach()

        add_custom_target(${_deploy_target} ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:${TARGET_NAME}>/shaders"
            ${_copy_commands}
            DEPENDS ${GENERATED_PTX_FILES}
            COMMENT "Deploying CUDA PTX next to ${TARGET_NAME}"
            VERBATIM
        )
    endif()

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