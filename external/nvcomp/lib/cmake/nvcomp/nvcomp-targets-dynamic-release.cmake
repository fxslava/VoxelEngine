#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "nvcomp::nvcomp" for configuration "Release"
set_property(TARGET nvcomp::nvcomp APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp PROPERTIES
  IMPORTED_IMPLIB_RELEASE "${nvcomp_LIBRARY_DIR}/nvcomp.lib"
  IMPORTED_LOCATION_RELEASE "${nvcomp_BINARY_DIR}/nvcomp64_5.dll"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp "${nvcomp_LIBRARY_DIR}/nvcomp.lib" "${nvcomp_BINARY_DIR}/nvcomp64_5.dll" )

# Import target "nvcomp::nvcomp_cpu" for configuration "Release"
set_property(TARGET nvcomp::nvcomp_cpu APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp_cpu PROPERTIES
  IMPORTED_IMPLIB_RELEASE "${nvcomp_LIBRARY_DIR}/nvcomp_cpu.lib"
  IMPORTED_LOCATION_RELEASE "${nvcomp_BINARY_DIR}/nvcomp_cpu64_5.dll"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp_cpu )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp_cpu "${nvcomp_LIBRARY_DIR}/nvcomp_cpu.lib" "${nvcomp_BINARY_DIR}/nvcomp_cpu64_5.dll" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
