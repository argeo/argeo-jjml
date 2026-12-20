# Architecture and Design

This page describes the technical structure of Argeo JJML. For the rationale and target use cases behind these choices, see [Motivation](motivation.md).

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

The native layer is compiled as strict ISO C++17 against the public C headers (`ggml*.h`, `llama.h`, `mtmd.h`, `whisper.h`) and split into four JNI shared libraries matching the Java packages:

- `Java_org_argeo_jjml_ggml`
- `Java_org_argeo_jjml_llm`
- `Java_org_argeo_jjml_mtmd`
- `Java_org_argeo_jjml_whisper`

Library loading follows explicit dependency chains (`GgmlNative` → `LlamaCppNative` → `MtmdNative`, and `GgmlNative` → `WhisperNative`), each synchronized and idempotent. When built with dynamic GGML backends (`GGML_BACKEND_DL=ON`), `GgmlNative` automatically loads available backends from standard system paths (such as Debian's `/usr/lib/<arch>-linux-gnu/ggml/backends0`), `java.library.path`, and `LD_LIBRARY_PATH`.

## Resource lifecycle and data exchange

- **Explicit lifecycle**: Native wrappers (`LlamaCppModel`, `LlamaCppContext`, `LlamaCppNativeSampler`, `GgmlThreadPool`, `MtmdContext`, `MtmdBitmap`, `WhisperCppContext`) implement `LongSupplier` and `AutoCloseable`, guarding native pointers against double-close or use-after-close.
- **NIO buffers**: Tokenization, batch reading/writing, context state serialization, image bitmaps, and Whisper PCM audio operate on Java NIO buffers (`ByteBuffer`, `IntBuffer`, `FloatBuffer`), supporting direct buffers in native byte order for minimal copying as well as heap-backed fallbacks.
- **Strings and paths**: Text crosses JNI as standard UTF-8 `byte[]` (rather than JNI Modified UTF-8), and filesystem paths are encoded using `sun.jnu.encoding` (falling back to UTF-8).
