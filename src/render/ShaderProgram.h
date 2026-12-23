#pragma once

// Compiles and links a vertex/fragment shader pair. Returns 0 and prints the
// compiler or linker log to stderr on failure.
unsigned int createShaderProgram(const char* vertexSource,
                                 const char* fragmentSource);
