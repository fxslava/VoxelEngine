#=============================================================================
# Copyright (c) 2018-2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#==========================================================================

#[=======================================================================[

nvCOMP is a CUDA library that features generic compression interfaces to enable
developers to use high-performance GPU compressors and decompressors in their applications.

Result Variables
^^^^^^^^^^^^^^^^

This module will construct the following targets::
  nvcomp::nvcomp
  nvcomp::nvcomp_cpu
  nvcomp::nvcomp_static
  nvcomp::nvcomp_cpu_static

This module will set the following variables::

  nvcomp_FOUND
  nvcomp_nvcomp_FOUND
  nvcomp_nvcomp_cpu_FOUND
  nvcomp_nvcomp_static_FOUND
  nvcomp_nvcomp_cpu_static_FOUND
  nvcomp_VERSION
  nvcomp_VERSION_MAJOR
  nvcomp_VERSION_MINOR
  nvcomp_VERSION_PATCH
  nvcomp_INCLUDE_DIR
  nvcomp_LIBRARY_DIR
  nvcomp_BINARY_DIR
  nvcomp_CONFIG
  nvcomp_CONSIDERED_CONFIGS
  nvcomp_CONSIDERED_VERSIONS

#]=======================================================================]


####### Expanded from @PACKAGE_INIT@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run ####
####### The input file was nvcomp-config.cmake.in                            ########

get_filename_component(PACKAGE_PREFIX_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../" ABSOLUTE)

macro(set_and_check _var _file)
  set(${_var} "${_file}")
  if(NOT EXISTS "${_file}")
    message(FATAL_ERROR "File or directory ${_file} referenced by variable ${_var} does not exist !")
  endif()
endmacro()

macro(check_required_components _NAME)
  foreach(comp ${${_NAME}_FIND_COMPONENTS})
    if(NOT ${_NAME}_${comp}_FOUND)
      if(${_NAME}_FIND_REQUIRED_${comp})
        set(${_NAME}_FOUND FALSE)
      endif()
    endif()
  endforeach()
endmacro()

####################################################################################

set(nvcomp_VERSION       5.2.0.10)
set(nvcomp_VERSION_MAJOR 5)
set(nvcomp_VERSION_MINOR 2)
set(nvcomp_VERSION_PATCH 0)

## Find header and lib directories via known header and lib names
set(_nvcomp_search_header_name nvcomp.h)
if(MSVC)
    set(_nvcomp_search_lib_name nvcomp_static.lib nvcomp.lib)
    set(_nvcomp_search_bin_name nvcomp64_5.dll)
else()
    set(_nvcomp_search_lib_name libnvcomp_static.a libnvcomp.so.5)
    set(_nvcomp_search_bin_name nvlzcat)
endif()

file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}" _nvcomp_cmake_config_realpath) # path to the location of nvcomp-config.cmake, with symlinks resolved
file(REAL_PATH "../../" _nvcomp_search_prefix BASE_DIRECTORY "${_nvcomp_cmake_config_realpath}")

if(MSVC)
    find_path(nvcomp_INCLUDE_DIR
              NAMES ${_nvcomp_search_header_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ../include
                ../../include
              NO_DEFAULT_PATH
              NO_CACHE)

    find_path(nvcomp_LIBRARY_DIR
              NAMES ${_nvcomp_search_lib_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ../lib
                ../lib/13
                ../../lib
                ../../lib/13
              NO_DEFAULT_PATH
              NO_CACHE)

    find_path(nvcomp_BINARY_DIR
              NAMES ${_nvcomp_search_bin_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ../bin
                ../bin/13
                ../../bin
                ../../bin/13
              NO_DEFAULT_PATH
              NO_CACHE)
else()
    find_path(nvcomp_INCLUDE_DIR
              NAMES ${_nvcomp_search_header_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ../include
                ../include/nvcomp # Symlink
                ../../include
                ../../include/nvcomp # Symlink
                ../../../include
                ../../../include/nvcomp # Symlink
                ../../../../include # Debian/Ubuntu <multiarch-tuple>
                ../../../../include/nvcomp # Debian/Ubuntu <multiarch-tuple> + Symlink
              NO_DEFAULT_PATH
              NO_CACHE)

    find_path(nvcomp_LIBRARY_DIR
              NAMES ${_nvcomp_search_lib_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ./
                ../../ # for cmake.prefix ("nvcomp: nvidia.libnvcomp") to work 
                ../lib
                ../lib/13
                ../lib64
                ../lib64/13
              NO_DEFAULT_PATH
              NO_CACHE)

    find_path(nvcomp_BINARY_DIR
              NAMES ${_nvcomp_search_bin_name}
              PATHS ${_nvcomp_search_prefix}
              PATH_SUFFIXES
                ../bin
                ../bin/13
                ../../bin
                ../../bin/13
                ../../../bin
                ../../../bin/13
                ../../../../bin # Debian/Ubuntu <multiarch-tuple>
                ../../../../bin/13 # Debian/Ubuntu <multiarch-tuple>
              NO_DEFAULT_PATH
              NO_CACHE)

endif()

# Check headers and library directories are found
if(NOT EXISTS "${nvcomp_INCLUDE_DIR}")
    message(FATAL_ERROR "Header directory containing file ${_nvcomp_search_header_name} was not found relative to ${CMAKE_CURRENT_LIST_DIR}!")
endif()
if(NOT EXISTS "${nvcomp_LIBRARY_DIR}")
    message(FATAL_ERROR "Library directory containing file ${_nvcomp_search_lib_name} was not found relative to ${CMAKE_CURRENT_LIST_DIR}!")
endif()
if(NOT EXISTS "${nvcomp_BINARY_DIR}")
    message(FATAL_ERROR "Binary directory containing file ${_nvcomp_search_bin_name} was not found relative to ${CMAKE_CURRENT_LIST_DIR}!")
endif()

# Normalize nvcomp_INCLUDE_DIR and set cache variable
get_filename_component(nvcomp_INCLUDE_DIR "${nvcomp_INCLUDE_DIR}" ABSOLUTE)
set(nvcomp_INCLUDE_DIR ${nvcomp_INCLUDE_DIR} CACHE STRING "Location of nvcomp headers")

# Normalize nvcomp_LIBRARY_DIR and set cache variable
get_filename_component(nvcomp_LIBRARY_DIR "${nvcomp_LIBRARY_DIR}" ABSOLUTE)
set(nvcomp_LIBRARY_DIR ${nvcomp_LIBRARY_DIR} CACHE STRING "Location of nvcomp libraries")

# Normalize nvcomp_BINARY_DIR and set cache variable
get_filename_component(nvcomp_BINARY_DIR "${nvcomp_BINARY_DIR}" ABSOLUTE)
set(nvcomp_BINARY_DIR ${nvcomp_BINARY_DIR} CACHE STRING "Location of nvcomp binaries")

unset(_nvcomp_search_header_name)
unset(_nvcomp_search_lib_name)
unset(_nvcomp_search_bin_name)
unset(_nvcomp_search_prefix)

# CUDAToolkit is not necessary for nvcomp_cpu and nvcomp_cpu_static
find_package(CUDAToolkit QUIET)

# Warning or error if CUDAToolkit was not found and nvcomp or nvcomp_static are being looked for
if(NOT CUDAToolkit_FOUND AND
   (NOT nvcomp_FIND_COMPONENTS OR
    nvcomp IN_LIST nvcomp_FIND_COMPONENTS OR
    nvcomp_static IN_LIST nvcomp_FIND_COMPONENTS))
    if(nvcomp_FIND_REQUIRED_nvcomp OR nvcomp_FIND_REQUIRED_nvcomp_static)
        message(FATAL_ERROR "CUDAToolkit was not found but is required for the nvcomp and nvcomp_static targets.")
    else()
        message(WARNING "CUDAToolkit was not found. The nvcomp and nvcomp_static targets may not be usable.")
    endif()
endif()


if("nvcomp_cpu_static" IN_LIST ${CMAKE_FIND_PACKAGE_NAME}_FIND_COMPONENTS
   OR "nvcomp_cpu" IN_LIST ${CMAKE_FIND_PACKAGE_NAME}_FIND_COMPONENTS
   OR NOT ${CMAKE_FIND_PACKAGE_NAME}_FIND_COMPONENTS)
  include(CMakeFindDependencyMacro)
  find_dependency(Threads)
endif()

## PackageConfig COMPONENTS
# Find installed components
set(_components)

include("${CMAKE_CURRENT_LIST_DIR}/nvcomp-targets-dynamic.cmake")

set(nvcomp_FOUND 1)
set(nvcomp_nvcomp_FOUND 1)
set(nvcomp_nvcomp_cpu_FOUND 1)
list(APPEND _components nvcomp)
list(APPEND _components nvcomp_cpu)

if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/nvcomp-targets-static.cmake")
    if(NOT ${CMAKE_FIND_PACKAGE_NAME}_FIND_QUIETLY)
        message(STATUS "Detected and included nvcomp-targets-static.cmake")
    endif()
    include("${CMAKE_CURRENT_LIST_DIR}/nvcomp-targets-static.cmake"
                OPTIONAL RESULT_VARIABLE _static_targets_found)
    if (NOT "${_static_targets_found}" STREQUAL "NOTFOUND")
        set(nvcomp_nvcomp_static_FOUND 1)
        set(nvcomp_nvcomp_cpu_static_FOUND 1)
        list(APPEND _components nvcomp_static)
        list(APPEND _components nvcomp_cpu_static)            
    endif()
    if(nvcomp_FIND_REQUIRED_nvcomp_static OR nvcomp_FIND_REQUIRED_nvcomp_cpu_static)
        if(NOT DEFINED nvcomp_nvcomp_static_FOUND OR NOT DEFINED nvcomp_nvcomp_cpu_static_FOUND)
            message(FATAL_ERROR "nvcomp_static or nvcomp_cpu_static component is tagged REQUIRED
            and nvcomp-targets-static.cmake was found but did not contain the specified target(s). Please contact NVIDIA.")
        endif()
    endif()
else()
    if(nvcomp_FIND_REQUIRED_nvcomp_static OR nvcomp_FIND_REQUIRED_nvcomp_cpu_static)
        message(FATAL_ERROR "nvcomp_static or nvcomp_cpu_static component is tagged REQUIRED
        but nvcomp-targets-static.cmake cannot be found. Please note that static libraries are not shipped with nvidia-libnvcomp-cu<X> package. 
        If looking to link against nvCOMP static libraries, please use the package from https://developer.nvidia.com/nvcomp-downloads.")
    endif()    
endif()

check_required_components(nvcomp)

## Report status
if(NOT ${CMAKE_FIND_PACKAGE_NAME}_FIND_QUIETLY)
    message(STATUS
"Found nvcomp: (Version:${nvcomp_VERSION}
           CMakePackageDir:${CMAKE_CURRENT_LIST_DIR}
           IncludeDir:${nvcomp_INCLUDE_DIR}
           LibraryDir:${nvcomp_LIBRARY_DIR}
           BinaryDir:${nvcomp_BINARY_DIR}
           ComponentsFound:[${_components}])"
    )
endif()
unset(_components)

# The full path to the configuration file is stored in the cmake variable
# <PackageName>_CONFIG.
set(${CMAKE_FIND_PACKAGE_NAME}_CONFIG "${CMAKE_CURRENT_LIST_FILE}")

#include(FindPackageHandleStandardArgs)
#find_package_handle_standard_args(${CMAKE_FIND_PACKAGE_NAME} CONFIG_MODE)
