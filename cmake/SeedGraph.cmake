# Samples are editable. Never overwrite an authored project revision during build.
file(MAKE_DIRECTORY "${ROOT}/assets/materials" "${ROOT}/assets/nodes")
file(GLOB samples RELATIVE "${SOURCE}" "${SOURCE}/*")
foreach(name IN LISTS samples)
    if(NOT EXISTS "${ROOT}/assets/materials/${name}")
        file(COPY "${SOURCE}/${name}" DESTINATION "${ROOT}/assets/materials")
    endif()
endforeach()
