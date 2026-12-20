# Using Argeo JJML

Task-oriented recipes for common inference workflows and runtime integration. For a first-time walkthrough, see [Getting started](../tutorial/getting-started.md); for threading and lifecycle rules, see [Architecture and design](../explanation/design.md).

## 1. Offloading to a GPU and configuring native libraries

When `ggml` is built with dynamic backends (`GGML_BACKEND_DL=ON`, the default on Debian and in `tooling.mk`), `GgmlNative` automatically loads available CPU and GPU backends (such as Vulkan or CUDA) from standard system paths, `java.library.path`, and `LD_LIBRARY_PATH`.

To offload model layers to the GPU, set `ModelParam.n_gpu_layers` (use a large value such as `99` to offload all layers):

```java
ModelParams modelParams = LlamaCppModel.defaultModelParams()
		.with(ModelParam.n_gpu_layers, 99);

try (LlamaCppModel model = LlamaCppModel.load(modelPath, modelParams)) {
	// ...
}
```

You can also override `ModelParam` and `ContextParam` defaults via system properties (`-Djjml.llm.model.<param>=...` and `-Djjml.llm.context.<param>=...`), or point directly to specific native shared libraries before accessing any JJML class:

- `-Djjml.libpath.ggml=/path/to/libggml.so`
- `-Djjml.libpath.jjml.ggml=/path/to/libJava_org_argeo_jjml_ggml.so`
- `-Djjml.libpath.llamacpp=/path/to/libllama.so`
- `-Djjml.libpath.jjml.llm=/path/to/libJava_org_argeo_jjml_llm.so`

For CUDA systems where VRAM needs to spill to host memory, set the environment variable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`.

## 2. Streaming tokens and persisting context state

For lower-level control than `InstructDialogue`—such as streaming tokens directly to `System.out` or a `Writer`, customizing samplers, or persisting the KV cache to disk—use `LlamaCppContext`, `LlamaCppSamplerChain`, and `LlamaCppInstructProcessor`:

```java
ContextParams ctxParams = LlamaCppContext.defaultContextParams()
		.with(ContextParam.n_ctx, 4096)
		.with(ContextParam.n_threads, Runtime.getRuntime().availableProcessors());

try (LlamaCppModel model = LlamaCppModel.load(modelPath);
		LlamaCppContext context = new LlamaCppContext(model, ctxParams);
		LlamaCppSamplerChain sampler = LlamaCppSamplers.newDefaultSampler(false)) {
	LlamaCppInstructProcessor processor = new LlamaCppInstructProcessor(context, sampler);
	processor.write(InstructRole.SYSTEM, "You are a concise assistant.");
	processor.write(InstructRole.USER, "Explain JNI in two sentences.");
	processor.readMessage(System.out);

	// Persist KV-cache state for fast reuse in a later session
	processor.saveStateFile(Path.of("session.state"));
}
```

A saved state file can be restored later with `processor.loadStateFile(path)` or via the `InstructDialogue(model, contextSize, parallelism, stateFile)` constructor.

For a full interactive CLI example with streaming and system-property configuration, see `sdk/java/examples/JjmlDummyCli.java`.

## 3. Computing embeddings

Enable `ContextParam.embeddings` on the context and pass prompts (or pre-tokenized `IntBuffer[]`) to `LlamaCppEmbeddingProcessor`:

```java
ContextParams ctxParams = LlamaCppContext.defaultContextParams()
		.with(ContextParam.embeddings, true);

try (LlamaCppModel model = LlamaCppModel.load(modelPath);
		LlamaCppContext context = new LlamaCppContext(model, ctxParams)) {
	LlamaCppEmbeddingProcessor processor = new LlamaCppEmbeddingProcessor(context);
	float[][] vectors = processor.processEmbeddings(List.of("First document", "Second document"));
}
```

See `sdk/java/examples/JjmlEmbeddings.java` for a complete CLI example supporting chunking and CSV/JSON output.

## 4. Multimodal image inference (`mtmd`)

Multimodal inference requires both the base LLM GGUF file and its matching multimodal projector (`mmproj`) GGUF file. To load standard image formats (PNG, JPEG) via `javax.imageio`, add the optional `org.argeo.jjml.multimedia` module (`org.argeo.jjml.multimedia.jar`):

```java
try (LlamaCppModel model = LlamaCppModel.load(modelPath);
		LlamaCppContext context = new LlamaCppContext(model,
				LlamaCppContext.defaultContextParams().with(ContextParam.n_ctx, 4096));
		LlamaCppSamplerChain sampler = LlamaCppSamplers.newDefaultSampler(false);
		MtmdContext mtmdContext = new MtmdContext(model, mmprojPath,
				Runtime.getRuntime().availableProcessors());
		InputStream imageIn = Files.newInputStream(imagePath)) {
	MtmdProcessor processor = new MtmdProcessor(context, sampler, mtmdContext);
	LlamaCppChatMessage userPrompt = new LlamaCppChatMessage(
			InstructRole.USER, MtmdBackend.getDefaultMarker() + "Describe this image.");
	String formatted = new LlamaCppNativeChatFormatter(model.getMetadataChatTemplate())
			.formatChatMessages(null, userPrompt);
	MtmdBitmap[] bitmaps = new MtmdBitmap[] { ImageIoBitmap.load(imageIn) };

	String response = processor.transcribe(formatted, bitmaps);
	System.out.println(response);
}
```

See `org.argeo.jjml.multimedia/src/org/argeo/jjml/imageio/mtmd/ImageDescription.java` for the complete runnable example.

## 5. Speech-to-text transcription (`whisper.cpp`)

`WhisperCppContext` and `WhisperCppProcessor` operate on 16 kHz mono 32-bit float PCM (`FloatBuffer`). The optional `org.argeo.jjml.multimedia` module provides `WhisperTranscription.convert(Path)` to convert WAV files using Java Sound:

```java
try (WhisperCppContext context = new WhisperCppContext(whisperModelPath)) {
	WhisperCppProcessor processor = new WhisperCppProcessor(context);
	FloatBuffer pcm = WhisperTranscription.convert(Path.of("sample.wav"));
	String text = processor.transcribe(pcm);
	System.out.println(text);
}
```

See `sdk/java/examples/JjmlWhisperRecorder.java` for an example that records from a microphone and transcribes with `whisper.cpp`.

## 6. Integrating into JPMS, `jlink`, and OSGi runtimes

- **JPMS**: Declare `requires org.argeo.jjml;` (and optionally `requires org.argeo.jjml.multimedia;`) in your `module-info.java`. Both JARs carry full `module-info.class` descriptors and OSGi `META-INF/MANIFEST.MF` headers.
- **Custom `jlink` runtimes**: Because `org.argeo.jjml` depends only on `java.base`, you can assemble a minimal self-contained runtime image with `jlink`:
  ```sh
  jlink --module-path "$JAVA_HOME/jmods:/usr/share/java/org.argeo.jjml.jar" \
    --add-modules java.base,org.argeo.jjml \
    --output my-jjml-runtime
  ```
  Deploy the matching native JNI and `ggml`/`llama`/`whisper` shared libraries alongside the runtime (or on the host OS via Debian packages) and pass `-Djava.library.path=...` if they are not in standard system library directories.
- **OSGi**: Install `org.argeo.jjml.jar` (and `org.argeo.jjml.multimedia.jar` if needed) as standard OSGi bundles; JNI references are managed without caching `jclass` handles across calls for OSGi classloader safety.
