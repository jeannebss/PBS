cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target \
  waterfall_cpu waterfall_baseline waterfall_scene_check -j