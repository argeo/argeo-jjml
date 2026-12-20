# Generative AI Locally, Integrated into Existing Java Systems

Argeo JJML provides low-level Java bindings for the [ggml](https://github.com/ggml-org/ggml) family of machine learning libraries—[llama.cpp](https://github.com/ggml-org/llama.cpp) (including `mtmd` for multimodal inputs) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for speech-to-text—allowing Java applications to run open-weights models locally.

The main goal of this lightweight component is to provide an enterprise-grade mechanism to integrate local AI inference into existing Java systems, with stable Java APIs, a small auditable codebase, and essentially no impact on other components.

## A "shock absorber" for the Java ecosystem

While the field of open-weights models is moving very fast, with new models published monthly, there is already a lot that can be done reliably, and the `ggml`, `llama.cpp`, and `whisper.cpp` projects have proven that they combine a vibrant community of contributors with solid software engineering. Argeo JJML acts as a "shock absorber" for the Java ecosystem: smoothing unavoidable native API breakages, supporting LTS Java versions (17, 21, and 25), and avoiding the deployment of Python-based stacks in an enterprise setting when only inference is needed.

The targeted applications are mostly enterprise Java systems in regulated, sovereign, or sustainable industries where running models on premise or in a private cloud is a requirement. It can also be useful when developing or patching `ggml`-based native libraries, by providing a simple way to write scripted tests or small prototypes using standard JDK tools such as `jshell`, `jdk.httpserver`, or the built-in WebSocket client.

No end-user application or orchestration framework is provided beyond small development examples. Focus is on stability rather than chasing every latest feature; higher-level capabilities such as chatbots, RAG pipelines, or HTTP APIs belong on top of this component.

## Why avoid `llama.cpp`'s `common` layer?

The native JNI layer relies solely on the public `ggml`, `llama`, `mtmd`, and `whisper` shared libraries and their public C headers. `llama.cpp`'s `common` library is an internal utility layer whose API changes frequently and is not packaged as a stable public shared library by distributions such as Debian. Linking only against the public libraries keeps the native surface small, auditable, and compatible with system packages.

## Why not Maven Central?

Distributing native machine learning libraries through Maven Central—typically as fat JARs bundling precompiled binaries for multiple platforms—raises false expectations. Unlike pure-Java dependencies, `ggml`, `llama.cpp`, and `whisper.cpp` evolve rapidly and are tightly coupled to the underlying hardware (CPU instruction sets, GPU drivers, and OS libraries), where users rightly have high performance expectations.

Trying to hide that complexity inside a traditional Maven dependency pipeline leads to bloated artifacts, fragile driver mismatches, or silent performance degradation. For real deployments, native inference belongs at the **operating system or JVM runtime layer**, not in a build-tool cache: either via proper OS packages (Debian's `libjjml-java` and its system `libggml` / `libllama` / `libwhisper` packages) or via custom, hardware-tailored JVMs (for example with `jlink`, facilitated by `org.argeo.jjml` depending only on `java.base`).

To evaluate Argeo JJML quickly without setting up a build environment, spin up a Debian unstable/sid container or download one of the prebuilt instrumented JVMs published under [GitHub Releases](https://github.com/argeo/argeo-jjml/releases).
