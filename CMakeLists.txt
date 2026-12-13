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

# ---------------------------------------------------------------------------
# Simulation code: everything in src/ except main.cpp, shared by all programs
# ---------------------------------------------------------------------------
file(GLOB_RECURSE WATERFALL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/backends/eigen/*.cpp")

add_library(waterfall_core STATIC ${WATERFALL_SOURCES})

target_include_directories(waterfall_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

# C++20 for <numbers>. Set on our targets rather than via CMAKE_CXX_STANDARD,
# which would also rebuild GLFW and ImGui as C++20. PUBLIC so
# every program linking waterfall_core is compiled as C++20 too.
target_compile_features(waterfall_core PUBLIC cxx_std_20)
target_compile_definitions(waterfall_core PUBLIC IGL_VIEWER_VIEWER_QUIET)
target_link_libraries(waterfall_core PUBLIC igl::core)

if(OpenMP_CXX_FOUND)
    target_link_libraries(waterfall_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
# Full waterfall simulation.
add_executable(waterfall src/main.cpp)
target_link_libraries(waterfall PRIVATE waterfall_core glfw glad imgui)
target_sources(waterfall PRIVATE src/app/App.cpp)

add_executable(waterfall_baseline tools/baseline.cpp)
target_link_libraries(waterfall_baseline PRIVATE waterfall_core)
