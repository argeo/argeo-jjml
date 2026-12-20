# Architecture and Design

This page describes the technical structure of Argeo JJML and the mental model needed to use it safely. For the rationale and target use cases behind these choices, see [Motivation](motivation.md).

## Java modules

The Java layer is built with CMake (targeting `--release 17` by default, tested on Java 17, 21, and 25) and provides both JPMS (`module-info.java`) and OSGi (`META-INF/MANIFEST.MF`) metadata:

- **`org.argeo.jjml`** (depends only on `java.base`):
  - `org.argeo.jjml.ggml` & `org.argeo.jjml.ggml.params`: GGML backend discovery, dynamic backend loading (`GGML_BACKEND_DL`), and CPU thread pools.
  - `org.argeo.jjml.llm`, `org.argeo.jjml.llm.params`, `org.argeo.jjml.llm.instruct`: `llama.cpp` models, contexts, state persistence, vocabulary tokenization, parallel batching, embeddings, samplers (native chains and Java callbacks), and chat/instruct formatting.
  - `org.argeo.jjml.llm.util` & `org.argeo.jjml.llm.util.models`: Optional helpers such as `InstructDialogue`, model-specific instruct formatters, and tool-calling support.
  - `org.argeo.jjml.mtmd`: Multimodal (`mtmd`) context, bitmaps, and processor.
  - `org.argeo.jjml.whisper`: `whisper.cpp` context and audio transcription processor.
- **`org.argeo.jjml.multimedia`** (optional; depends on `java.desktop` and `org.argeo.jjml`):
  - `org.argeo.jjml.imageio.mtmd`: Java ImageIO bitmap loader for `mtmd`.
  - `org.argeo.jjml.sound.whisper`: Java Sound audio conversion helpers for `whisper.cpp`.

## Native JNI libraries and loading chain

### Why JNI instead of FFM (`java.lang.foreign`)?

- **Java 17 LTS and Android compatibility**: Argeo JJML targets Java 17 LTS as its baseline (tested on Java 17, 21, and 25) and also builds on **Android**, whereas the Foreign Function & Memory API was only finalized in Java 22 and is not available on Android.
- **A native C++ "buffer" layer**: Writing strict ISO C++17 JNI wrappers compiled directly against the public C headers (`ggml*.h`, `llama.h`, `mtmd.h`, `whisper.h`) catches C struct and signature mismatches at compile time, integrates cleanly with OS packaging, and gives a real C++ boundary where low-level optimizations, memory management, and upstream API smoothing can be implemented directly in C++—something less natural in FFM's Java-side binding model.
- **Future option**: Introducing an FFM backend is not ruled out in the future, it is simply not a priority.

### Split libraries and initialization order

The native layer is split into four JNI shared libraries matching the Java packages:

- `Java_org_argeo_jjml_ggml`
- `Java_org_argeo_jjml_llm`
- `Java_org_argeo_jjml_mtmd`
- `Java_org_argeo_jjml_whisper`

Library loading follows explicit dependency chains (`GgmlNative` → `LlamaCppNative` → `MtmdNative`, and `GgmlNative` → `WhisperNative`), each synchronized and idempotent. When built with dynamic GGML backends (`GGML_BACKEND_DL=ON`), `GgmlNative` automatically loads available backends from `java.library.path`, `LD_LIBRARY_PATH`, or `ggml`'s built-in backend search paths (`GGML_BACKEND_DIR`, such as Debian's `/usr/lib/<arch>-linux-gnu/ggml/backends1`).

## Threading and concurrency

Argeo JJML follows the underlying `llama.cpp` and `whisper.cpp` concurrency model:

- **`LlamaCppModel` is safe to share across threads**: once loaded, a single model instance can back multiple `LlamaCppContext` instances running concurrently on separate threads, avoiding duplicating model weights in RAM or VRAM.
- **Contexts and processors are not thread-safe**: a single `LlamaCppContext` (as well as wrappers over it such as `LlamaCppInstructProcessor`, `InstructDialogue`, `LlamaCppEmbeddingProcessor`, `MtmdProcessor`, and `WhisperCppContext`) holds mutable KV-cache / evaluation state and must be accessed by only one thread at a time.
- **Intra-context parallelism**: CPU thread parallelism within a single inference call is managed natively via `ContextParam.n_threads` / `n_threads_batch` (backed by `GgmlThreadPool` when supported).

## Resource lifecycle and data exchange

- **Deterministic native cleanup**: Native wrappers (`LlamaCppModel`, `LlamaCppContext`, `LlamaCppNativeSampler`, `GgmlThreadPool`, `MtmdContext`, `MtmdBitmap`, `WhisperCppContext`) implement `AutoCloseable` with guards against double-close and use-after-close. They intentionally do **not** rely on Java finalizers or `Cleaner`s: native model weights and KV caches can occupy gigabytes of RAM/VRAM, so callers must release them explicitly with `try`-with-resources.
- **Close ordering**: Close dependent resources (`LlamaCppSamplerChain`, `MtmdContext`, `LlamaCppContext`) **before** closing the `LlamaCppModel` they reference (Java's `try`-with-resources handles this automatically when the model is declared first).
- **Why `LongSupplier`?**: Native wrappers also implement `java.util.function.LongSupplier` so their native pointer handle can be passed between packages using a standard `java.base` interface without introducing custom internal marker types.
- **NIO buffers**: Tokenization, batch reading/writing, context state serialization, image bitmaps, and Whisper PCM audio operate on Java NIO buffers (`ByteBuffer`, `IntBuffer`, `FloatBuffer`), supporting direct buffers in native byte order for minimal copying as well as heap-backed fallbacks.
- **Strings and paths**: Text crosses JNI as standard UTF-8 `byte[]` (rather than JNI Modified UTF-8), and filesystem paths are encoded using `sun.jnu.encoding` (falling back to UTF-8).
