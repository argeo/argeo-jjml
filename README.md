# Argeo JJML

Low-level Java bindings (JNI) for the [ggml](https://github.com/ggml-org/ggml) family of machine learning libraries: [ggml](https://github.com/ggml-org/ggml), [llama.cpp](https://github.com/ggml-org/llama.cpp) (including `mtmd`), and [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

The core module (`org.argeo.jjml`) depends only on `java.base` and links directly against the public `ggml`, `llama`, `mtmd`, and `whisper` shared libraries (without `llama.cpp`'s `common` layer). An optional `org.argeo.jjml.multimedia` module provides `java.desktop` helpers for ImageIO (`mtmd`) and Java Sound (`whisper.cpp`).

## Features

- Java 17, 21, and 25 support (`--release 17` bytecode by default) with JPMS and OSGi metadata
- GGML dynamic backend discovery and explicit CPU thread pools
- LLM inference (`llama.cpp`): context state persistence, parallel batches, embeddings, native and custom instruct formatting, tool calling, native sampler chains, and pure-Java samplers
- Multimodal image processing via `llama.cpp`'s `mtmd`
- Speech-to-text transcription via `whisper.cpp`
- Simple `java.util.function`-based dialogue helper (`InstructDialogue`)

## Installation

Only **Debian** is officially supported. Argeo JJML is packaged in Debian unstable/sid as [`libjjml-java`](https://salsa.debian.org/mbaudier/libjjml-java):

```sh
sudo apt install libjjml-java
```

Prebuilt Windows and macOS binaries and instrumented JVMs published under GitHub Releases are provided **for convenience only** and are not officially supported.

To build from source, see [doc/howto/build.md](doc/howto/build.md).

## Documentation

The documentation is organized following the [Diátaxis](https://diataxis.fr/) methodology:

- **Tutorial**
  - [Getting started](doc/tutorial/getting-started.md)
- **How-to**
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
