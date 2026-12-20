# Getting Started with Argeo JJML

This tutorial walks through installing Argeo JJML and running your first local LLM inference from Java in a few minutes.

## 1. Set up a runtime

Choose the fastest path for your environment:

- **Debian unstable/sid (officially supported)**—either directly or in a container:
  ```sh
  sudo apt install default-jdk libjjml-java
  ```
  This installs the JAR files under `/usr/share/java/` (including `org.argeo.jjml.jar`) and the JNI shared libraries in the system JNI directory, where OpenJDK finds them automatically.
- **Quick evaluation on other platforms (convenience only)**: download one of the prebuilt instrumented JVMs from [GitHub Releases](https://github.com/argeo/argeo-jjml/releases), which bundles the Java modules and native libraries in a ready-to-run JVM.
- **Building from source**: see [Building from source](../howto/build.md) for configuring and running against a local `../output/` build.

## 2. Get a small GGUF model

You need a local `.gguf` model file. Any instruct-tuned GGUF model from Hugging Face will work; for a quick CPU test, a small quantized model (under 500 MB) such as `granite-4.0-350m-Q4_0.gguf` or a 1B–3B `Q4_K_M` / `Q8_0` model is plenty.

> If you clone this repository and run the smoke test in Step 4 without arguments, it automatically downloads `granite-4.0-350m-Q4_0.gguf` to `${java.io.tmpdir}/jjml-smoke-tests-model.gguf` (typically `/tmp/jjml-smoke-tests-model.gguf`), which you can reuse here.

## 3. Write and run your first Java program

Save the following as `HelloJjml.java`. It loads a local GGUF model and sends a single prompt using `InstructDialogue`, which manages the `LlamaCppContext` and default sampler chain via `try`-with-resources:

```java
import java.nio.file.Path;
import org.argeo.jjml.llm.LlamaCppModel;
import org.argeo.jjml.llm.util.InstructDialogue;

public class HelloJjml {
	public static void main(String[] args) throws Exception {
		Path modelPath = Path.of(args[0]);
		int threads = Runtime.getRuntime().availableProcessors();
		try (LlamaCppModel model = LlamaCppModel.load(modelPath);
				InstructDialogue dialogue = new InstructDialogue(
						model, 2048, threads, "You are a helpful assistant.")) {
			System.out.println(dialogue.apply("In one word, what is the capital of France?"));
		}
	}
}
```

Run it directly with Java's single-file source launcher (no build tool required):

```sh
java -cp /usr/share/java/org.argeo.jjml.jar HelloJjml.java /path/to/model.gguf
```

On a working installation, `llama.cpp` logs backend and model initialization to stderr and prints the model's answer to stdout:

```text
Paris
```

*(If you are using an instrumented JVM from GitHub Releases, invoke its `bin/java` directly—`org.argeo.jjml` is already part of the runtime image, so `-cp` is not needed.)*

## 4. Optional: run the repository examples

If you want to verify a deployment or experiment interactively, clone the repository:

```sh
git clone https://github.com/argeo/argeo-jjml
cd argeo-jjml
```

### Smoke test

`sdk/java/examples/JjmlSmokeTests.java` checks that the native libraries load and runs a short non-destructive in-memory inference test. Without arguments, it downloads `granite-4.0-350m-Q4_0.gguf` into your temporary directory:

```sh
java -ea -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlSmokeTests.java
```

Or pass an existing local GGUF file:

```sh
java -ea -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlSmokeTests.java /path/to/model.gguf
```

### Minimal interactive CLI

`sdk/java/examples/JjmlDummyCli.java` provides a basic interactive (or piped) CLI for quick experiments:

```sh
java -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlDummyCli.java /path/to/model.gguf
```

Run with `--help` to see supported system properties (`-Djjml.llm.model.*`, `-Djjml.llm.context.*`, and `-Djjml.libpath.*`).

*(To run these examples against a local source build instead of `libjjml-java`, see [Run tests](../howto/build.md#5-run-tests) in the build guide.)*

## Next steps

- Learn how to offload to GPUs, stream tokens, compute embeddings, or use `mtmd` and `whisper.cpp` in [Using Argeo JJML](../howto/using-jjml.md).
- Read about concurrency, native lifecycle, and design choices in [Architecture and design](../explanation/design.md).
- Build from source or enable custom backends in [Building from source](../howto/build.md).
- Generate the full API Javadoc locally with `make -f tooling.mk doc-api` (written to `doc/reference/javadoc/`).
