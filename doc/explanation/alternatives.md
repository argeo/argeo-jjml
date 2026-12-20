# Alternatives in the Java Ecosystem

Argeo JJML focuses on minimal, dependency-free low-level bindings directly over the public `ggml`, `llama.cpp`, `mtmd`, and `whisper.cpp` shared libraries. Depending on your requirements, other Java projects may be a better fit:

- **[java-llama.cpp](https://github.com/kherud/java-llama.cpp)**: The Java bindings referenced by the `llama.cpp` project. It builds on `llama.cpp`'s `common` layer and aims to expose a broader, `llama-server`-like feature set. It is more complete out of the box, at the cost of a heavier native surface.
- **[Jlama](https://github.com/tjake/Jlama)**: A pure-Java inference engine leveraging modern JVM features such as the Vector API. Focused on `*.safetensors` models rather than GGUF.
- **[llama3.java](https://github.com/mukel/llama3.java)**: A compact pure-Java implementation using the Vector API, targeting Meta's Llama 3.x models in GGUF format.
- **[LangChain4j](https://github.com/langchain4j/langchain4j)**: A full application framework for LLM-backed Java applications supporting many local and remote backends, including [Ollama](https://github.com/ollama/ollama) (which wraps `llama.cpp`).
