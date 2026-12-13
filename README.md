# Waterfall

Waterfall is a real-time 3D fluid, spray and cloud simulation.

## Supported development platform

The primary supported development host is Linux on an NVIDIA GPU. The
application uses X11 or Wayland through GLFW and OpenGL 3.3 Core.

## Build

Configure and build the Eigen CPU variant:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/waterfall
```

Dependencies fetched by CMake: Eigen/libigl, GLFW 3.4, GLAD and Dear ImGui
1.91.9b.

## Regression baseline

The fixed 300-step Eigen baseline is recorded in `docs/baseline.txt`. Reproduce
it with:

```bash
./build/waterfall_baseline 300
```