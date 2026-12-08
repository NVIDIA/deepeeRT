# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(CUDAToolkit REQUIRED)

# use at your own risk!!!! this will trace rays as if they were floats,
# which will be much faster BUT GENERALLY WRONG!
option(DPRT_EXP_SP "Build experimental single-precision backend" OFF)
mark_as_advanced(DPRT_EXP_SP)

# use at your own risk!!!! this will trace rays as if they were
# floats, which will be much faster BUT GENERALLY WRONG!
option(DPRT_EXP_OWL "Build experimental owl backend " OFF)
mark_as_advanced(DPRT_EXP_OWL)

if (DPRT_EXP_OWL)
  find_package(owl REQUIRED)
endif()

add_library(dprt_common INTERFACE)

target_include_directories(dprt_common INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>/include
)
target_link_libraries(dprt_common INTERFACE
  cuBQL
  CUDA::cuda_driver
  CUDA::cudart_static
)

target_compile_definitions(dprt_common INTERFACE
  -Ddprt_STATIC=1)
if (DPRT_EXP_SP)
  target_compile_definitions(dprt_common INTERFACE
    -DDPRT_EXP_SP=1)
endif()

add_library(dprt STATIC
  ../include/dprt/dprt.h
  Backend.h
  Backend.cpp
  common.h
  Triangles.h
  Triangles.cpp
  Instances.h
  Group.h
  Context.h
  Context.cpp
  dprt.cpp
)
target_include_directories(dprt PUBLIC
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
)

if (DPRT_EXP_OWL)
  add_subdirectory(owl)
else()
  add_subdirectory(cuBQL)
endif()

target_link_libraries(dprt PRIVATE
#  $<BUILD_INTERFACE:dprt_cuBQL>
  $<BUILD_INTERFACE:dprt_common>
  # listed directly (not only through dprt_common) so they also end
  # up in the exported target: users of the installed static library
  # need to link the cuda runtime and driver, too
  CUDA::cuda_driver
  CUDA::cudart_static
)

set_target_properties(dprt
  PROPERTIES
  CXX_VISIBILITY_PRESET  hidden
  CUDA_VISIBILITY_PRESET hidden
  CUDA_SEPARABLE_COMPILATION   ON
  POSITION_INDEPENDENT_CODE    ON
  CUDA_USE_STATIC_CUDA_RUNTIME ON
  CUDA_RESOLVE_DEVICE_SYMBOLS  ON
)

add_library(dprt::dprt ALIAS dprt)

