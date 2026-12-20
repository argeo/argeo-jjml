# Argeo JJML

Low-level Java bindings (JNI) for the [ggml](https://github.com/ggml-org/ggml) family of machine learning libraries: [ggml](https://github.com/ggml-org/ggml), [llama.cpp](https://github.com/ggml-org/llama.cpp) (including `mtmd`), and [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

The core module (`org.argeo.jjml`) depends only on `java.base` and links directly against the public `ggml`, `llama`, `mtmd`, and `whisper` shared libraries (without `llama.cpp`'s `common` layer). An optional `org.argeo.jjml.multimedia` module provides `java.desktop` helpers for ImageIO (`mtmd`) and Java Sound (`whisper.cpp`).

## Quick Look

```java
try (LlamaCppModel model = LlamaCppModel.load(Path.of("/path/to/model.gguf"));
		InstructDialogue dialogue = new InstructDialogue(
				model, 2048, Runtime.getRuntime().availableProcessors(),
				"You are a helpful assistant.")) {
	System.out.println(dialogue.apply("In one word, what is the capital of France?"));
}
```

## Features

**Capabilities**
- **LLM inference (`llama.cpp`)**:
  - Streaming generation and parallel batches
  - Context state persistence (save/load KV cache)
  - Embeddings
  - Native and custom instruct formatting, tool calling, and a simple `java.util.function`-based `InstructDialogue` helper
  - Native sampler chains and pure-Java samplers
- **Multimodal (`mtmd`)**: image-and-text inference (with optional `ImageIO` helper)
- **Speech-to-text (`whisper.cpp`)**: audio transcription (with optional Java Sound helper)
- **GGML**: dynamic backend discovery (`GGML_BACKEND_DL`) and explicit CPU thread pools

**Runtime & Packaging**
- Java 17, 21, and 25 support (`--release 17` bytecode by default); also builds on Android
- JPMS (`module-info.java`) and OSGi (`META-INF/MANIFEST.MF`) metadata, `jlink`-ready with zero third-party Java dependencies

## Installation & Distribution

**No Maven Central artifacts:** Argeo JJML is intentionally not published to Maven Central. Shipping fast-moving, hardware-sensitive native ML libraries inside JARs creates false expectations around portability, performance, and maintenance (see [Motivation](doc/explanation/motivation.md#why-not-maven-central)).

- **To try it quickly:** spin up a Debian unstable/sid container and install [`libjjml-java`](https://salsa.debian.org/mbaudier/libjjml-java), or download a prebuilt instrumented JVM from [GitHub Releases](https://github.com/argeo/argeo-jjml/releases) (provided for convenience only):

  ```sh
  sudo apt install libjjml-java
  ```

- **For real deployments:** manage the native stack at the OS or runtime level—either on **Debian** (the only officially supported platform) or by building **custom JVMs** tailored to your target hardware.

To build from source, see [doc/howto/build.md](doc/howto/build.md).

## Documentation

The documentation is organized following the [Diátaxis](https://diataxis.fr/) methodology:

- **Tutorial**
  - [Getting started](doc/tutorial/getting-started.md)
- **How-to**
  - [Using Argeo JJML](doc/howto/using-jjml.md) — GPU offloading, streaming, embeddings, vision (`mtmd`), speech-to-text (`whisper.cpp`), and runtime integration
  - [Building from source](doc/howto/build.md)
- **Explanation**
  - [Motivation](doc/explanation/motivation.md)
  - [Architecture and design](doc/explanation/design.md)
  - [Alternatives in the Java ecosystem](doc/explanation/alternatives.md)
- **Reference**
  - Modular Javadoc generated locally with `make -f tooling.mk doc-api` (output in `doc/reference/javadoc/`)

## Issues & Discussions

- **Bugs (Debian only)**: Only issues reproducible on Debian are considered. Report reproducible bugs and packaging issues on Debian Salsa: [salsa.debian.org/mbaudier/libjjml-java/-/issues](https://salsa.debian.org/mbaudier/libjjml-java/-/issues). Please do not use Debian bug trackers for feature requests or support on other platforms.
- **Discussions**: Use [GitHub Discussions](https://github.com/argeo/argeo-jjml/discussions) for general questions, feature ideas, or community discussion around other platforms.

## Commercial Support

For new features, integration into existing Java systems, or support beyond Debian, contact Mathieu Baudier via [LinkedIn](https://www.linkedin.com/in/mbaudier/). Argeo GmbH provides commercial support and consulting services around Argeo JJML.

## License

Dual-licensed under:
- **LGPL-2.1-or-later** (see [COPYING.LESSER](COPYING.LESSER))
- **EPL-2.0**, with **GPL-2.0-or-later** secondary license permissions (see [NOTICE](NOTICE))

```text
SPDX-License-Identifier: LGPL-2.1-or-later OR EPL-2.0 OR LicenseRef-argeo2-GPL-2.0-or-later-with-EPL-and-Apache-and-JCR-permissions
```
