# Getting Started with Argeo JJML

This tutorial walks through installing Argeo JJML, verifying that the native libraries load and run inference, and writing a minimal Java program that queries a local GGUF model.

## Prerequisites

- **Debian unstable/sid** (supported platform) with a JDK 17, 21, or 25 installed (`default-jdk`)
- Or a local build of Argeo JJML (see [Building from source](../howto/build.md))

## 1. Install `libjjml-java`

On Debian unstable/sid, install the packaged library and its native dependencies:

```sh
sudo apt install libjjml-java
```

This installs the JAR files under `/usr/share/java/` (including `org.argeo.jjml.jar`) and the JNI shared libraries in the system JNI directory, where OpenJDK finds them automatically.

## 2. Run the smoke test

The repository includes a single-file Java smoke test in `sdk/java/examples/JjmlSmokeTests.java`. When invoked without arguments, it downloads a small quantized GGUF model (`granite-4.0-350m-Q4_0.gguf`) into your temporary directory and runs a short prompt.

Using the Debian package:

```sh
java -ea -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlSmokeTests.java
```

To test a GGUF file you already have on disk, pass its path as an argument:

```sh
java -ea -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlSmokeTests.java /path/to/model.gguf
```

If you built Argeo JJML from source into `../output/argeo-jjml` (with local third-party libraries), point `--module-path` and `java.library.path` to the build output instead:

```sh
LD_LIBRARY_PATH=../output/a2/lib/$(uname -m)-linux-gnu/org.argeo.tp.ggml \
java -ea \
  -Djava.library.path=../output/a2/lib/$(uname -m)-linux-gnu/org.argeo.jjml:../output/a2/lib/$(uname -m)-linux-gnu/org.argeo.tp.ggml \
  --module-path ../output/a2/lib/org.argeo.jjml \
  --add-modules org.argeo.jjml \
  sdk/java/examples/JjmlSmokeTests.java
```

## 3. Try the minimal interactive CLI

`sdk/java/examples/JjmlDummyCli.java` provides a basic interactive (or piped) CLI for quick experiments with a local GGUF model:

```sh
java -cp /usr/share/java/org.argeo.jjml.jar \
  sdk/java/examples/JjmlDummyCli.java /path/to/model.gguf
```

Run with `--help` to see supported system properties (`-Djjml.llm.model.*`, `-Djjml.llm.context.*`, and `-Djjml.libpath.*`).

## 4. Write your first Java program

The example below loads a local GGUF model and sends a single prompt using `InstructDialogue` (which manages the `LlamaCppContext` and default sampler chain for you via `try`-with-resources):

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

Save this as `HelloJjml.java` and run it directly with Java's source-file launcher:

```sh
java -cp /usr/share/java/org.argeo.jjml.jar HelloJjml.java /path/to/model.gguf
```

## Next steps

- Learn how to build from source and configure backends in [Building from source](../howto/build.md).
- Read about the library's module structure and design choices in [Architecture and design](../explanation/design.md).
- Generate the full API Javadoc locally with `make -f tooling.mk doc-api` (written to `doc/reference/javadoc/`).
