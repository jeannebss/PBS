cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target waterfall_cpu waterfall_baseline -j