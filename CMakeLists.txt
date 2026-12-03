cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(KMeans LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(kmeans_core STATIC
  src/core/app.cpp
  src/core/args.cpp
  src/core/io.cpp
  src/cpu/kmeans_cpu.cpp
  src/gpu/kmeans_gpu1.cu
  src/gpu/kmeans_gpu2.cu
)
target_include_directories(kmeans_core PUBLIC src)

target_compile_options(kmeans_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

if(MSVC)
  target_compile_options(kmeans_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(KMEANS_WARNINGS $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
  target_compile_options(kmeans_core PRIVATE ${KMEANS_WARNINGS})
endif()

add_executable(KMeans src/core/main.cpp)
target_link_libraries(KMeans PRIVATE kmeans_core)
target_compile_options(KMeans PRIVATE ${KMEANS_WARNINGS})

option(KMEANS_VIS "Build KMeansVis (3D visualization)" OFF)

if(KMEANS_VIS)
  enable_language(C)
  find_package(OpenGL REQUIRED)

  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
  add_subdirectory(external/glfw EXCLUDE_FROM_ALL)

  add_library(glad STATIC external/glad/src/gl.c)
  target_include_directories(glad PUBLIC external/glad/include)

  add_executable(KMeansVis src/vis/vis_main.cpp src/vis/vis.cpp)
  target_link_libraries(KMeansVis PRIVATE kmeans_core glfw glad OpenGL::GL)
  target_compile_options(KMeansVis PRIVATE ${KMEANS_WARNINGS})
endif()
