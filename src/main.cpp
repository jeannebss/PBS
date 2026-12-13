#include "app/App.h"

#ifdef _WIN32
// Fix for hybrid-graphics laptops running Windows
// This needs to be directly in the executable
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

int main() {
    App app;
    return app.run();
}
