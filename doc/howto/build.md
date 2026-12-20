# Building from Source

Argeo JJML builds both its Java modules and its JNI shared libraries with CMake and the [argeo-build](https://github.com/argeo/argeo-build) scripts (included as a git submodule alongside `argeo-include-jni`).

**Supported platform:** Only Debian (unstable/sid on `amd64`/`x86_64` and `arm64`/`aarch64`, using the official Debian packages for `ggml`, `llama.cpp`, and `whisper.cpp`) is officially supported. Build notes for Windows and RHEL below—as well as the GitHub release archives providing Windows/macOS binaries and instrumented JVMs—are provided for convenience only.

## Debian (reference build)

### 1. Install dependencies

```sh
sudo apt install default-jdk cmake gcc g++ git make
# Optional: use system ggml / llama.cpp / whisper.cpp development packages
sudo apt install libggml-dev libllama-dev libwhisper-dev
```

### 2. Clone the repository

Always clone and pull with submodules so `sdk/argeo-build` and `native/include/argeo/jni` are present:

```sh
git clone --recurse-submodules https://github.com/argeo/argeo-jjml
cd argeo-jjml
```

### 3. Optional: check out local third-party sources

If the `ggml`, `llama.cpp` (including `mtmd`), and `whisper.cpp` development packages are installed in standard locations (`/usr`, `/usr/local`, or Debian's `/usr/lib/*/ggml` and `/usr/lib/*/llama`), CMake uses them automatically and builds only the Java modules and JNI libraries.

If they are not installed—or if you want to build them from source—check out the pinned local third-party clones under `native/tp/` using `tooling.mk`:

```sh
make -f tooling.mk tp-checkout-debian
```

Available version profiles in `tooling.mk` are `tp-checkout-oldest`, `tp-checkout-frozen`, `tp-checkout-debian`, and `tp-checkout-latest`.

### 4. Configure and build

```sh
cmake -B build -DJAVA_HOME=/usr/lib/jvm/default-java
cmake --build build -j $(nproc)
```

In the default install mode (`A2_INSTALL_MODE=default`), all built artifacts (Java module JARs, JNI shared libraries, and any locally built third-party libraries) are placed directly inside the `build/` directory.

### 5. Run tests

Run the offline CTest suite (no models or network required):

```sh
ctest --test-dir build --output-on-failure
```

Or run the smoke test against the local build:

```sh
java -ea \
  -Djava.library.path=build \
  --module-path build \
  --add-modules org.argeo.jjml \
  sdk/java/examples/JjmlSmokeTests.java
```

## CMake options

- `-DA2_INSTALL_MODE=default|a2`: Controls build output and install layout. `default` (Debian packaging / standalone builds) keeps all outputs inside the build directory and installs to standard FHS paths (`share/java`, `lib/<arch>/jni`); `a2` (used by `tooling.mk`) stages outputs under `../output/a2/` and generates `sdk.mk`.
- `-DJJML_FORCE_BUILD_TP=ON`: Force building `ggml`, `llama.cpp`, and `whisper.cpp` from `native/tp/` even when system libraries are installed.
- `-DJJML_DO_NOT_BUILD_TP=ON`: Fail configuration unless all third-party libraries are found on the system (never fall back to building `native/tp/`).
- `-DJJML_FORCE_BUILD_LLAMA_GGML=ON`: When building locally, use the `ggml` tree bundled inside `native/tp/llama.cpp` instead of the standalone `native/tp/ggml` checkout.
- `-DA2_JAVA_RELEASE=<N>`: Target a specific Java release (defaults to `17`; tested on `17`, `21`, and `25`).
- Standard `GGML_*` and `LLAMA_*` CMake options (e.g. `-DGGML_VULKAN=ON`, `-DGGML_CUDA=ON`, `-DGGML_BACKEND_DL=ON`, `-DGGML_CPU_ALL_VARIANTS=ON`) are forwarded when building the local third-party libraries.

## Notes for other platforms (convenience only)

When reporting build issues, please first verify whether the reference Debian build works.

### Windows (MSVC)

In a PowerShell terminal (with `native/tp/` checked out, e.g. via `make -f tooling.mk tp-checkout-debian` in MSYS2/Git Bash):

```powershell
# Example JDK setup (use regular forward slashes for JAVA_HOME)
$env:JAVA_HOME = "C:/Program Files/Microsoft/jdk-21.0.8.9-hotspot"

# CMake from Visual Studio 2022 Build Tools
$env:CMAKE_HOME = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake"

& "$env:CMAKE_HOME\bin\cmake.exe" -B build -DJAVA_HOME=$env:JAVA_HOME -DJJML_FORCE_BUILD_TP=ON
& "$env:CMAKE_HOME\bin\cmake.exe" --build build --config Release
```

Run the smoke test:

```powershell
$env:Path = "build;$env:Path"
& "$env:JAVA_HOME/bin/java" -ea `
  --module-path build `
  --add-modules org.argeo.jjml `
  "-Djava.library.path=build" `
  sdk/java/examples/JjmlSmokeTests.java
```

### Red Hat Enterprise Linux 9

Build inside a modern GCC toolset:

```sh
scl enable gcc-toolset-14 -- cmake -B build -DJAVA_HOME=/usr/lib/jvm/java
scl enable gcc-toolset-14 -- cmake --build build -j $(nproc)
```

For CUDA, specify the CUDA compiler explicitly:

```sh
scl enable gcc-toolset-14 -- cmake -B build -DJAVA_HOME=/usr/lib/jvm/java \
  -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```
