# Agent Instructions — Argeo JJML

Argeo JJML provides low-level Java bindings for the [ggml](https://github.com/ggml-org/ggml) family of machine learning libraries, especially [llama.cpp](https://github.com/ggml-org/llama.cpp) which allows to run locally open-weights large language models (LLMs).

## Code & Diff Preferences

- Keep bug-fix diffs minimal and focused; do not mix urgent bug fixes with unrelated refactoring or defensive boilerplate.
- Omit `{}` braces on single-statement `if` blocks (especially guard checks at the top of a function).
- Separate guard checks, the core operation, and cleanup/resource release with a single blank line (no section-divider comments).
- For internal JNI interfaces, prefer performing argument/bounds validation on the Java side and using `assert` on the C++ side (rather than duplicating validation logic across Java and C++); factorize genuinely generic, project-agnostic native checks into `native/include/argeo/jni` only when warranted and after requiring an explicit authorization from the user.
- Always prefer using helpers from `native/include/argeo/jni/argeo_jni.h` (e.g., `argeo::jni::throw_to_java`, `as_pointer`, `to_string`, `array_elements`, `critical_array`, and exception class macros) when throwing exceptions or managing JNI arrays and buffers.

## Submodules

- `argeo-jjml/native/include/argeo/jni` is a separately maintained, generic git submodule (`argeo-include-jni`) shared across multiple projects. Keep it strictly project-agnostic (no JJML-specific logic), prefer solving project-specific issues in `argeo-jjml/native/`, and only propose changes to `argeo-include-jni` when adding a reusable generic JNI primitive (which requires a separate commit in the submodule and updating the submodule pointer).

## Build & Third-Party Sources

- The source code of `ggml`, `llama.cpp`, and `whisper.cpp` is usually available under `argeo-jjml/native/tp`.
- For a full build of `argeo-jjml`, always run the following commands from the `argeo-jjml` directory:
  ```sh
  make -f tooling.mk clean-local rebuild-force-tp
  ```
- For an incremental build of `argeo-jjml`, always run the following commands from the `argeo-jjml` directory:
  ```sh
  make -f tooling.mk clean-local rebuild-force-tp
  ```
- **Never run `cmake` directly in `/tmp`** (doing so overwrites `argeo-jjml/sdk.mk` via `argeo-build-setup.cmake` and breaks `SDK_BUILD_BASE`). The CMake build directory must **always** be `../output/argeo-jjml` relative to the `argeo-jjml` sources (i.e. `SDK_BUILD_BASE=../output`).
