function(compile_kernels_to_ptx KERNEL_SOURCES PTX_OUT_LIST)
    set(PTX_INTERMEDIATE_DIR "${CMAKE_CURRENT_BINARY_DIR}/ptx_intermediate")
    set(TMP_LIST "")

    foreach(KERNEL_PATH ${KERNEL_SOURCES})
        get_filename_component(_abs_source "${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_PATH}" ABSOLUTE)
        get_filename_component(_name "${KERNEL_PATH}" NAME_WE)

        # Key fix: make the output path configuration-dependent (Debug/Release),
        # otherwise both configs fight over the same .ptx file.
        set(_out_ptx "${PTX_INTERMEDIATE_DIR}/${CMAKE_CFG_INTDIR}/${_name}.ptx")

        add_custom_command(
            OUTPUT "${_out_ptx}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${PTX_INTERMEDIATE_DIR}/${CMAKE_CFG_INTDIR}"
            COMMAND ${CMAKE_CUDA_COMPILER} 
                -ptx "${_abs_source}" 
                -o "${_out_ptx}" 
                -arch=sm_75 
                -std=c++17 
                "-I${CMAKE_CURRENT_SOURCE_DIR}/src" 
                -m64 
                -lineinfo 
                $<$<CONFIG:Debug>:-G>
            DEPENDS "${_abs_source}"
            COMMAND_EXPAND_LISTS
            VERBATIM
            COMMENT "Compiling CUDA Kernel for configuration: ${_name}.ptx"
        )
        
        # No copy_if_different here on purpose: PostBuild.cmake already deploys the
        # .ptx files into the final output directory.

        list(APPEND TMP_LIST "${_out_ptx}")
    endforeach()
    
    set(${PTX_OUT_LIST} ${TMP_LIST} PARENT_SCOPE)
endfunction()