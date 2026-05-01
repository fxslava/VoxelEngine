#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "nvcomp::nvcomp_static" for configuration "Release"
set_property(TARGET nvcomp::nvcomp_static APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp_static PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "CUDA;CXX"
  IMPORTED_LOCATION_RELEASE "${nvcomp_LIBRARY_DIR}/nvcomp_static.lib"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp_static )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp_static "${nvcomp_LIBRARY_DIR}/nvcomp_static.lib" )

# Import target "nvcomp::nvcomp_cpu_static" for configuration "Release"
set_property(TARGET nvcomp::nvcomp_cpu_static APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp_cpu_static PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "C;CXX"
  IMPORTED_LOCATION_RELEASE "${nvcomp_LIBRARY_DIR}/nvcomp_cpu_static.lib"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp_cpu_static )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp_cpu_static "${nvcomp_LIBRARY_DIR}/nvcomp_cpu_static.lib" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
