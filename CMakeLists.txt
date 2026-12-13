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

# ---------------------------------------------------------------------------
# Optional CUDA simulation backend (target Pascal GTX 1070: sm_61 / sm_60).
# Arch Linux installs CUDA under /opt/cuda, which non-login shells may not
# have in PATH.
# ---------------------------------------------------------------------------
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDA_PATH} AND EXISTS "/opt/cuda/bin/nvcc")
    set(CUDAToolkit_ROOT "/opt/cuda")
endif()
find_package(CUDAToolkit QUIET)

# CUDAToolkit_FOUND can be true for partial installs that ship the runtime
# libraries but no nvcc; require the compiler explicitly and fall back to
# the stub instead of failing inside enable_language().
set(WATERFALL_CUDA_OK FALSE)
if(CUDAToolkit_FOUND AND CUDAToolkit_NVCC_EXECUTABLE)
    set(WATERFALL_CUDA_OK TRUE)
else()
    find_program(CMAKE_CUDA_COMPILER NAMES nvcc
        HINTS "${CUDAToolkit_ROOT}" PATH_SUFFIXES bin
        PATHS /opt/cuda/bin)
    if(CMAKE_CUDA_COMPILER AND NOT CMAKE_CUDA_COMPILER MATCHES "NOTFOUND")
        set(WATERFALL_CUDA_OK TRUE)
        set(CUDAToolkit_NVCC_EXECUTABLE "${CMAKE_CUDA_COMPILER}")
    else()
        if(CUDAToolkit_FOUND)
            message(WARNING
                "CUDAToolkit found at ${CUDAToolkit_ROOT_DIR} but nvcc is missing "
                "(partial install?). Using the no-CUDA stub; install the full "
                "toolkit or set -DCMAKE_CUDA_COMPILER=/path/to/nvcc.")
        endif()
    endif()
endif()

if(WATERFALL_CUDA_OK)
    # Pin the compiler explicitly: enable_language()'s auto-detection misses
    # nvcc when it is outside of PATH (it leaves CMAKE_CUDA_COMPILER-NOTFOUND
    # in the cache, which then defeats the search).
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}" CACHE FILEPATH
        "Path to the CUDA (nvcc) compiler" FORCE)
    # Set before enable_language(): CMake 4.x otherwise defaults
    # CMAKE_CUDA_ARCHITECTURES to the toolkit minimum (75 on CUDA 13.x).
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "60;61" CACHE STRING
            "CUDA architectures (default: Pascal GTX 1070)")
    endif()
    # CUDA 13+ dropped Maxwell/Pascal/Volta, and CMake silently clamps an
    # unsupported architecture to the toolkit minimum — producing a binary
    # that cannot run on the requested GPU. Verify explicitly.
    execute_process(COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --list-gpu-arch
                    OUTPUT_VARIABLE _wf_cuda_archs OUTPUT_STRIP_TRAILING_WHITESPACE)
    foreach(_wf_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        if(_wf_arch MATCHES "^[0-9]+$")
            if(NOT _wf_cuda_archs MATCHES "(^|\n)compute_${_wf_arch}( |\n|$)")
                message(FATAL_ERROR
                    "CUDA toolkit ${CUDAToolkit_VERSION} cannot target sm_${_wf_arch} "
                    "(it supports: ${_wf_cuda_archs}). The default target (GTX 1070, "
                    "sm_61) requires a CUDA 12.x toolkit: install it and set "
                    "-DCUDAToolkit_ROOT=/path/to/cuda-12, or override with "
                    "-DCMAKE_CUDA_ARCHITECTURES=<arches your GPU supports>.")
            endif()
        endif()
    endforeach()
    message(STATUS "CUDA Toolkit ${CUDAToolkit_VERSION} found; enabling the CUDA simulation backend "
                   "(architectures: ${CMAKE_CUDA_ARCHITECTURES}, compiler ${CMAKE_CUDA_COMPILER})")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
    message(STATUS "CUDA toolkit with nvcc not found; building with the no-CUDA stub (the app exits with an error)")
endif()

include(glfw)                    # GLFW 3.4 -> glfw

# ---------------------------------------------------------------------------
# Third-party: imgui 1.92.6, glm 1.0.1 (fetched), glad (vendored)
# ---------------------------------------------------------------------------
include(FetchContent)

# imgui has no upstream CMakeLists; create the target manually. The OpenGL3
# backend uses imgui's embedded imgl3w loader, so no GL loader is required.
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.6
)
FetchContent_MakeAvailable(imgui)
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC "${imgui_SOURCE_DIR}")
target_compile_definitions(imgui PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(imgui PRIVATE glfw)

FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 1.0.1
)
FetchContent_MakeAvailable(glm)      # -> glm::glm

# Pre-generated OpenGL 3.3 loader (re-vendored from polyscope's deps; glad is
# a generated artifact, not a versioned upstream repo).
add_subdirectory(ThirdParty/glad)    # -> glad

# ---------------------------------------------------------------------------
# Simulation, GPU context, Render, and App library
# ---------------------------------------------------------------------------
file(GLOB_RECURSE WATERFALL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER WATERFALL_SOURCES EXCLUDE REGEX "/src/main\\.cpp$")
if(CUDAToolkit_FOUND)
    list(FILTER WATERFALL_SOURCES EXCLUDE REGEX "SimDeviceStub\\.cpp$")
    file(GLOB_RECURSE WATERFALL_CUDA_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
else()
    set(WATERFALL_CUDA_SOURCES "")
endif()

add_library(waterfall_core STATIC ${WATERFALL_SOURCES} ${WATERFALL_CUDA_SOURCES})

target_include_directories(waterfall_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_compile_features(waterfall_core PUBLIC cxx_std_20)
target_compile_definitions(waterfall_core PUBLIC
    GLFW_INCLUDE_NONE)
# MSVC's <cmath> only defines M_PI & co. when _USE_MATH_DEFINES is set before
# it is first included; define it target-wide (applies to nvcc too).
if(MSVC)
    target_compile_definitions(waterfall_core PUBLIC _USE_MATH_DEFINES)
endif()
target_link_libraries(waterfall_core PUBLIC
    glfw
    glad
    glm::glm
    imgui)

if(CUDAToolkit_FOUND)
    target_compile_definitions(waterfall_core PUBLIC WATERFALL_HAS_CUDA=1)
    target_link_libraries(waterfall_core PUBLIC CUDA::cudart)
else()
    target_compile_definitions(waterfall_core PUBLIC WATERFALL_HAS_CUDA=0)
endif()

# ---------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------
add_executable(waterfall src/main.cpp)
target_link_libraries(waterfall PRIVATE waterfall_core)

# Headless pipeline smoke test (no window / OpenGL context needed).
if(WATERFALL_CUDA_OK)
    add_executable(waterfall_smoke tests/smoke_sim.cpp)
    target_link_libraries(waterfall_smoke PRIVATE waterfall_core)
endif()

foreach(target waterfall_core waterfall)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall>>
        $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:MSVC>:/W3>>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVCC>>:-Xcompiler=-Wall>)
endforeach()
