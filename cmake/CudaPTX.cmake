# ==============================================================================
# CUDA -> PTX
#
# HEADER DEPENDENCIES ARE TRACKED, and they have to be. This used to DEPEND on
# the .cu file alone, which meant editing a shared kernel header -- density_csg.cuh
# is included by rock.cu, sphere.cu and cave.cu -- rebuilt NOTHING. The stale PTX
# then loaded silently at runtime and the change simply did not take effect, with
# no error anywhere to say so. That is a particularly bad failure for this
# codebase because density_csg.cuh holds the CSG operators: a fix to the
# subtraction would appear not to work, and the natural next move is to "fix" it
# again somewhere else.
#
# -MD writes a depfile that ninja reads, so any header nvcc actually opened
# becomes a dependency automatically. DEPFILE is Ninja-only; the Visual Studio
# generator falls back to the explicit list of kernel headers, which is coarser
# (every kernel rebuilds when any of them changes) but never stale.
# ==============================================================================
function(compile_kernels_to_ptx KERNEL_SOURCES PTX_OUT_LIST)
    set(PTX_INTERMEDIATE_DIR "${CMAKE_CURRENT_BINARY_DIR}/ptx_intermediate")
    set(TMP_LIST "")

    # The fallback dependency set for generators that cannot consume a depfile.
    file(GLOB _kernel_headers "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/splineDistance.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/meshDistance.hlsli")

    foreach(KERNEL_PATH ${KERNEL_SOURCES})
        get_filename_component(_abs_source "${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_PATH}" ABSOLUTE)
        get_filename_component(_name "${KERNEL_PATH}" NAME_WE)

        # Key fix: make the output path configuration-dependent (Debug/Release),
        # otherwise both configs fight over the same .ptx file.
        set(_out_ptx "${PTX_INTERMEDIATE_DIR}/${CMAKE_CFG_INTDIR}/${_name}.ptx")
        set(_dep_file "${PTX_INTERMEDIATE_DIR}/${CMAKE_CFG_INTDIR}/${_name}.ptx.d")

        if(CMAKE_GENERATOR MATCHES "Ninja")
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
                    -MD -MF "${_dep_file}"
                    $<$<CONFIG:Debug>:-G>
                DEPENDS "${_abs_source}"
                DEPFILE "${_dep_file}"
                COMMAND_EXPAND_LISTS
                VERBATIM
                COMMENT "Compiling CUDA Kernel for configuration: ${_name}.ptx"
            )
        else()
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
                DEPENDS "${_abs_source}" ${_kernel_headers}
                COMMAND_EXPAND_LISTS
                VERBATIM
                COMMENT "Compiling CUDA Kernel for configuration: ${_name}.ptx"
            )
        endif()

        # No copy_if_different here on purpose: PostBuild.cmake already deploys the
        # .ptx files into the final output directory.

        list(APPEND TMP_LIST "${_out_ptx}")
    endforeach()
    
    set(${PTX_OUT_LIST} ${TMP_LIST} PARENT_SCOPE)
endfunction()