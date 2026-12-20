# Alternatives in the Java Ecosystem

Argeo JJML focuses on minimal, dependency-free low-level bindings directly over the public `ggml`, `llama.cpp` (`mtmd`), and `whisper.cpp` shared libraries. Depending on your requirements, another approach or project may be a better fit.

## In-process JNI vs. an HTTP inference server

Before choosing a Java binding, consider whether inference should run **in-process** at all.

- **Sidecar / HTTP server (`llama-server`, [Ollama](https://github.com/ollama/ollama), vLLM)**: Calling a local or remote OpenAI-compatible HTTP endpoint decouples the JVM from native memory, GPU drivers, and crash domains. It is usually the simplest choice when you already run containerized microservices or want to share one GPU server across multiple applications.
- **In-process bindings (Argeo JJML)**: Running in-process avoids network/serialization overhead, eliminates managing a separate daemon, gives direct programmatic access to tokens, KV-cache state persistence, custom samplers, and embeddings, and fits tightly controlled desktop, embedded, or monolithic enterprise Java deployments.

## Other Java libraries and frameworks

- **[java-llama.cpp](https://github.com/kherud/java-llama.cpp)**: The Java bindings historically referenced by the `llama.cpp` project. It builds on `llama.cpp`'s `common` layer and aims to expose a broader, `llama-server`-like feature set via Maven artifacts (bundling CPU binaries while requiring local CMake builds for GPU acceleration), at the cost of a heavier native surface and slower upstream tracking of recent `llama.cpp` releases.
- **[Jlama](https://github.com/tjake/Jlama)**: A pure-Java inference engine requiring Java 21+ and leveraging the Vector API. Focused on Hugging Face `*.safetensors` models (with its own quantization formats) rather than GGUF.
- **[llama3.java](https://github.com/mukel/llama3.java)**: A compact, single-file pure-Java reference implementation using the Vector API, targeting Meta's Llama 3.x models in GGUF format.
- **[LangChain4j](https://github.com/langchain4j/langchain4j)**: A mature, actively maintained application framework for LLM-backed Java applications (agents, RAG, tool orchestration) supporting many local and remote backends, including Ollama, OpenAI-compatible servers, and Jlama. It is complementary to—rather than a direct replacement for—a low-level binding.

## When to choose Argeo JJML

Argeo JJML is a good fit when you want:
- Direct, in-process access to `ggml`, `llama.cpp` (`mtmd`), and `whisper.cpp` from Java 17–25 with **zero third-party Java dependencies** (`java.base` only).
- OS-level native packaging (Debian `libjjml-java`) or `jlink`-based custom JVMs instead of fat JARs.
- Low-level control over contexts, state files, samplers, and NIO buffers with a small, auditable JNI surface.
