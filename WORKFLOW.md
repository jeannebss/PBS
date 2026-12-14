# Working Together

## Sprint workflow

For every sprint iteration:

1. Read `ARCHITECTURE.md` and `SPRINTS.md` before planning or changing code.
   Use the architecture document for intended design and the sprint document
   for the current goal and acceptance criteria.
2. Implement the sprint scope, keeping architecture and sprint documentation
   up to date when the changes affect them.
3. Validate the changes with the project’s documented CMake build and the
   relevant available checks. Report what was run and clearly identify checks
   that require a display or manual testing.
4. Summarize the implementation and validation results for the user to check
   manually. Do not commit the sprint changes at this point.
5. Wait for the user’s manual check and explicit request before committing.
   If the user reports problems, address them and report the updated results;
   wait for another explicit commit request.

## Build and run

Use the repository scripts for the standard builds:

```bash
# CPU build and run
./build.sh
./build/waterfall

# CUDA build (CUDA 12.9 container) and run on the host
./build-container.sh
LD_LIBRARY_PATH="$PWD/build-cuda-container/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build-cuda-container/build/waterfall_cuda
```

The CUDA container is build-only; run the executable on the Linux host with its
NVIDIA driver and graphical session available. The `LD_LIBRARY_PATH` prefix
adds the CUDA runtime library produced by the container build while preserving
any existing library path. As an equivalent shortcut, use
`./run-waterfall.sh ./build-cuda-container/build/waterfall_cuda`.

## Commits

- Commit only after the user asks.
- Keep each commit scoped to the approved sprint or requested fix.
- Use a conventional commit type that reflects the change, such as `feat`,
  `fix`, or `refactor`.
- Report the resulting commit hash and message.
