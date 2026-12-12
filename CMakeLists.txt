cmake_minimum_required(VERSION 3.20...4.0)

project(Waterfall
    DESCRIPTION "Waterfall simulation with spray cloud (PBS course project)"
    LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Default to an optimized build when no build type is given. Multi-config
# generators (Visual Studio, Xcode) choose per build instead, so leave those
# alone.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        Debug Release RelWithDebInfo MinSizeRel)
endif()

# libigl 2.6.4 still calls FetchContent_Populate() internally to fetch Eigen,
# which CMP0169 (CMake 3.30) promotes from a warning to a hard error. Opt out
# for libigl's scope only; remove once libigl moves to FetchContent_MakeAvailable.
cmake_policy(PUSH)
if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()
include(libigl)                 # FetchContent -> igl::core
cmake_policy(POP)

include(glfw)                   # GLFW 3.4 -> glfw

set(POLYSCOPE_BACKEND_OPENGL3_GLFW ON CACHE BOOL "" FORCE)
add_subdirectory(ThirdParty/polyscope/deps/glad)
add_subdirectory(ThirdParty/polyscope/deps/glm)
add_subdirectory(ThirdParty/polyscope/deps/imgui)

# Optional CUDA support (targets Pascal GTX 1070: sm_61 / sm_60).
# Arch Linux installs CUDA under /opt/cuda, which non-login shells may not have in PATH.
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDA_PATH} AND EXISTS "/opt/cuda/bin/nvcc")
    set(CUDAToolkit_ROOT "/opt/cuda")
endif()
find_package(CUDAToolkit QUIET)

# Optional on purpose: AppleClang ships no OpenMP runtime, so macOS degrades
# to a serial build rather than failing to configure.
find_package(OpenMP)

# ---------------------------------------------------------------------------
# Simulation, GPU context, Render, and App library
# ---------------------------------------------------------------------------
file(GLOB_RECURSE WATERFALL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER WATERFALL_SOURCES EXCLUDE REGEX "/src/main\\.cpp$")

add_library(waterfall_core STATIC ${WATERFALL_SOURCES})

target_include_directories(waterfall_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_compile_features(waterfall_core PUBLIC cxx_std_20)
target_compile_definitions(waterfall_core PUBLIC
    IGL_VIEWER_VIEWER_QUIET
    GLFW_INCLUDE_NONE)
target_link_libraries(waterfall_core PUBLIC
    igl::core
    glfw
    glad
    glm::glm
    imgui)

if(CUDAToolkit_FOUND)
    message(STATUS "CUDA Toolkit ${CUDAToolkit_VERSION} found; enabling CUDA-OpenGL interop (sm_60/61)")
    set(CMAKE_CUDA_ARCHITECTURES "60;61" CACHE STRING "CUDA architectures (Pascal GTX 1070)")
    target_compile_definitions(waterfall_core PUBLIC WATERFALL_HAS_CUDA=1)
    target_link_libraries(waterfall_core PUBLIC CUDA::cudart)
else()
    message(STATUS "CUDA Toolkit not found; building gpu_context with CPU staging fallback")
    target_compile_definitions(waterfall_core PUBLIC WATERFALL_HAS_CUDA=0)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(waterfall_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(waterfall src/main.cpp)
target_link_libraries(waterfall PRIVATE waterfall_core)

foreach(target waterfall_core waterfall)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall>
        $<$<CXX_COMPILER_ID:MSVC>:/W3>)
endforeach()
