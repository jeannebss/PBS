cmake_minimum_required(VERSION 3.20...4.0)

project(Waterfall
    DESCRIPTION "Waterfall simulation with spray cloud (PBS course project)"
    LANGUAGES CXX)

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
include(glfw)                   # GLFW 3.4 -> glfw, before polyscope can vendor 3.3.9
add_subdirectory(ThirdParty)    # -> polyscope (brings its own glad/imgui)

# Optional on purpose: AppleClang ships no OpenMP runtime, so macOS degrades
# to a serial build rather than failing to configure.
find_package(OpenMP)

# ---------------------------------------------------------------------------
# Simulation code: everything in src/ except main.cpp, shared by all programs
# ---------------------------------------------------------------------------
file(GLOB_RECURSE WATERFALL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER WATERFALL_SOURCES EXCLUDE REGEX "/src/main\\.cpp$")

add_library(waterfall_core STATIC ${WATERFALL_SOURCES})

target_include_directories(waterfall_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")

# C++20 for <numbers>. Set on our targets rather than via CMAKE_CXX_STANDARD,
# which would also rebuild polyscope, glfw, imgui and glm as C++20. PUBLIC so
# every program linking waterfall_core is compiled as C++20 too.
target_compile_features(waterfall_core PUBLIC cxx_std_20)
target_compile_definitions(waterfall_core PUBLIC IGL_VIEWER_VIEWER_QUIET)
target_link_libraries(waterfall_core PUBLIC igl::core polyscope)

if(OpenMP_CXX_FOUND)
    target_link_libraries(waterfall_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
# Full waterfall simulation.
add_executable(waterfall src/main.cpp)
target_link_libraries(waterfall PRIVATE waterfall_core)

# Stand-alone test bed for the cloud solver (src/grid/) with a fake spray
# emitter, so the grid can be developed before SPH and spray exist.
add_executable(cloud_demo demos/cloud_demo.cpp)
target_link_libraries(cloud_demo PRIVATE waterfall_core)

foreach(target waterfall_core waterfall cloud_demo)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall>
        $<$<CXX_COMPILER_ID:MSVC>:/W3>)
endforeach()