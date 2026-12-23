cmake_minimum_required(VERSION 3.20...4.0)

project(Waterfall
    DESCRIPTION "Waterfall simulation with spray cloud (PBS course project)"
    LANGUAGES CXX C)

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
include(glfw)                   # Explicit GLFW 3.4 dependency
add_subdirectory(ThirdParty/glad/src)

include(FetchContent)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.9b
)
FetchContent_MakeAvailable(imgui)
add_library(imgui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp"
)
target_include_directories(imgui PUBLIC
    "${imgui_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}/backends")
target_link_libraries(imgui PUBLIC glfw glad)

# Optional on purpose: AppleClang ships no OpenMP runtime, so macOS degrades
# to a serial build rather than failing to configure.
find_package(OpenMP)

option(WATERFALL_BUILD_CUDA "Build the separate CUDA executable and backend" OFF)
set(WATERFALL_CUDA_ARCHITECTURES "60;61" CACHE STRING
    "CUDA architectures as compute capability values (default: GTX 1070)")

# ---------------------------------------------------------------------------
# Simulation code: everything in src/ except main.cpp, shared by all programs
# ---------------------------------------------------------------------------
file(GLOB_RECURSE WATERFALL_COMMON_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/*.cpp")
list(FILTER WATERFALL_COMMON_SOURCES EXCLUDE REGEX
    "/src/sim/backends/")

add_library(waterfall_core STATIC ${WATERFALL_COMMON_SOURCES})

target_include_directories(waterfall_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

# C++20 for <numbers>. Set on our targets rather than via CMAKE_CXX_STANDARD,
# which would also rebuild GLFW and ImGui as C++20. PUBLIC so
# every program linking waterfall_core is compiled as C++20 too.
target_compile_features(waterfall_core PUBLIC cxx_std_20)
target_compile_definitions(waterfall_core PUBLIC IGL_VIEWER_VIEWER_QUIET)
file(GLOB_RECURSE WATERFALL_EIGEN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/backends/eigen/*.cpp")
list(FILTER WATERFALL_EIGEN_SOURCES EXCLUDE REGEX
    "/CpuBackendFactory\\.cpp$")
add_library(waterfall_eigen STATIC ${WATERFALL_EIGEN_SOURCES})
target_include_directories(waterfall_eigen PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(waterfall_eigen PUBLIC cxx_std_20)
target_link_libraries(waterfall_eigen PUBLIC waterfall_core igl::core)

if(OpenMP_CXX_FOUND)
    target_link_libraries(waterfall_eigen PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
# Full waterfall simulation.
add_executable(waterfall_cpu
    src/main.cpp
    src/app/App.cpp
    src/render/Renderer.cpp
    src/render/ShaderProgram.cpp
    src/render/WaterSurface.cpp
    src/gpu_context/CudaGLBuffer.cpp
    src/gpu_context/GpuContext.cpp
    src/sim/backends/eigen/CpuBackendFactory.cpp)
target_link_libraries(waterfall_cpu PRIVATE waterfall_eigen glfw glad imgui)
target_compile_definitions(waterfall_cpu PRIVATE WATERFALL_HAS_CUDA=0)
set_target_properties(waterfall_cpu PROPERTIES OUTPUT_NAME waterfall)

add_executable(waterfall_baseline
    tools/baseline.cpp
    src/sim/backends/eigen/CpuBackendFactory.cpp)
target_link_libraries(waterfall_baseline PRIVATE waterfall_eigen)

add_executable(waterfall_scene_check tools/scene_check.cpp)
target_link_libraries(waterfall_scene_check PRIVATE waterfall_eigen)

if(WATERFALL_BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "WATERFALL_BUILD_CUDA=ON requires a CUDA toolkit with nvcc")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
        message(FATAL_ERROR
            "CUDA 13 and newer no longer provide the required Pascal sm_60/sm_61 toolchain; use CUDA 12.9 in the container")
    endif()
    if(CUDAToolkit_VERSION VERSION_LESS 12.0)
        message(FATAL_ERROR
            "A CUDA 12.x toolkit is required to generate sm_60 and sm_61")
    endif()

    set(CMAKE_CUDA_ARCHITECTURES ${WATERFALL_CUDA_ARCHITECTURES})
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

    if(NOT "60" IN_LIST CMAKE_CUDA_ARCHITECTURES OR
       NOT "61" IN_LIST CMAKE_CUDA_ARCHITECTURES)
        message(FATAL_ERROR
            "WATERFALL_CUDA_ARCHITECTURES must include 60 and 61")
    endif()

    add_library(waterfall_cuda_backend STATIC
        src/sim/backends/cuda/CudaBackend.cu)
    set_target_properties(waterfall_cuda_backend PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
    target_include_directories(waterfall_cuda_backend PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(waterfall_cuda_backend PUBLIC cxx_std_20)
    target_link_libraries(waterfall_cuda_backend PUBLIC
        waterfall_core CUDA::cudart)

    add_executable(waterfall_cuda
        src/main.cpp
        src/app/App.cpp
        src/render/Renderer.cpp
        src/render/ShaderProgram.cpp
        src/render/WaterSurface.cpp
        src/gpu_context/CudaGLBuffer.cpp
        src/gpu_context/GpuContext.cpp
        src/sim/backends/cuda/CudaBackendFactory.cpp)
    target_compile_definitions(waterfall_cuda PRIVATE WATERFALL_HAS_CUDA=1)
    set_target_properties(waterfall_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
    target_link_libraries(waterfall_cuda PRIVATE
        waterfall_cuda_backend glfw glad imgui CUDA::cudart)

    add_executable(waterfall_cuda_check tools/cuda_water_check.cpp)
    target_link_libraries(waterfall_cuda_check PRIVATE
        waterfall_eigen waterfall_cuda_backend CUDA::cudart)
endif()
