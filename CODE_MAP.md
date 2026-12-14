# Code Map

A folder-by-folder guide to the Waterfall project. This describes the current
repository layout; generated build output is listed separately from
project-maintained source.

## Project folders

| Folder | Responsibility |
| --- | --- |
| [`cmake/`](./cmake/) | CMake helper modules for configuring external dependencies such as GLFW and libigl. |
| [`docs/`](./docs/) | Project reference material and recorded simulation results, including the regression baseline and course paper. |
| [`src/`](./src/) | Application, rendering, graphics-context support, and simulation code. `src/main.cpp` is the application entry point. |
| [`src/app/`](./src/app/) | Application lifecycle and frame loop, including window setup, UI controls, and coordination of simulation and rendering. |
| [`src/gpu_context/`](./src/gpu_context/) | Graphics/compute setup and CUDA–OpenGL interop helpers used to transfer simulation data to graphics buffers. |
| [`src/render/`](./src/render/) | Backend-independent OpenGL renderer, camera, and rendering settings for the scene, the screen-space water and spray surfaces, and the simulation particles/cloud. |
| [`src/sim/`](./src/sim/) | Backend-neutral simulation facade, interfaces, types, parameters, and shared scene geometry. This is the boundary between the application and solver implementations. |
| [`src/sim/backends/`](./src/sim/backends/) | Concrete simulation implementations, separated by compute backend. |
| [`src/sim/backends/eigen/`](./src/sim/backends/eigen/) | CPU simulation backend implemented in C++ with Eigen. Contains its backend factory and CPU-specific data types. |
| [`src/sim/backends/eigen/grid/`](./src/sim/backends/eigen/grid/) | MAC-grid storage and the Stable Fluids solver for the spray-coupled cloud/air simulation. |
| [`src/sim/backends/eigen/sph/`](./src/sim/backends/eigen/sph/) | CPU smoothed-particle hydrodynamics (SPH) water solver, kernels, and particle injection. |
| [`src/sim/backends/eigen/spray/`](./src/sim/backends/eigen/spray/) | CPU spray-particle generation and evolution. |
| [`src/sim/backends/cuda/`](./src/sim/backends/cuda/) | Optional CUDA simulation backend and its factory. CUDA runtime details and device-side work stay isolated here. |
| [`ThirdParty/`](./ThirdParty/) | Third-party code maintained or vendored directly in the repository. |
| [`ThirdParty/glad/`](./ThirdParty/glad/) | GLAD OpenGL function loader, including its headers, source, and license. |
| [`ThirdParty/glad/include/`](./ThirdParty/glad/include/) | GLAD and Khronos platform headers used by the loader and OpenGL code. |
| [`ThirdParty/glad/src/`](./ThirdParty/glad/src/) | GLAD implementation and its CMake target. |
| [`tools/`](./tools/) | Standalone command-line programs for the simulation baseline and scene/CUDA checks. |

## Generated output

| Folder | Purpose |
| --- | --- |
| `build/` | Local CMake build directory containing compiled targets, generated build files, and fetched dependency sources. It is generated output, not project source. |

## Useful navigation

- Start with `src/main.cpp` and `src/app/` for application startup and runtime flow.
- Follow `src/sim/Simulation.h` to see the shared simulation interface; choose
  `src/sim/backends/eigen/` or `src/sim/backends/cuda/` for solver details.
- Look in `src/render/` for drawing and `src/gpu_context/` for GPU/OpenGL
  integration.
- See `ARCHITECTURE.md` for component boundaries and runtime data flow, and
  `README.md` for build and run instructions.
