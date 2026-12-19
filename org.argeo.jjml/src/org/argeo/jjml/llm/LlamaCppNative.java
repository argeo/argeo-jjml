package org.argeo.jjml.llm;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Optional;

import org.argeo.jjml.ggml.GgmlNative;

/**
 * Loads the llama.cpp native shared libraries, possibly using system properties
 * explicitly setting them. If it is used to set them programmatically, it must
 * be done before accessing any other class.
 */
public class LlamaCppNative {
	/**
	 * @deprecated Use {@link GgmlNative#SYSTEM_PROPERTY_LIBPATH_GGML}.
	 */
	@Deprecated
	public final static String SYSTEM_PROPERTY_LIBPATH_GGML = GgmlNative.SYSTEM_PROPERTY_LIBPATH_GGML;
	/**
	 * System property to explicitly specify the path of the llama.cpp shared
	 * library to use.
	 */
	public final static String SYSTEM_PROPERTY_LIBPATH_LLAMACPP = "jjml.libpath.llamacpp";
	/**
	 * System property to explicitly specify the path of the llama JNI shared
	 * library to use.
	 */
	public final static String SYSTEM_PROPERTY_LIBPATH_JJML_LLM = "jjml.libpath.jjml.llm";
	/**
	 * @deprecated Use {@link GgmlNative#SYSTEM_PROPERTY_LIBPATH_JJML_GGML}.
	 */
	@Deprecated
	public final static String SYSTEM_PROPERTY_LIBPATH_JJML_GGML = GgmlNative.SYSTEM_PROPERTY_LIBPATH_JJML_GGML;

	/**
	 * @deprecated Use {@link GgmlNative#ENV_GGML_CUDA_ENABLE_UNIFIED_MEMORY}.
	 */
	@Deprecated
	public final static String ENV_GGML_CUDA_ENABLE_UNIFIED_MEMORY = GgmlNative.ENV_GGML_CUDA_ENABLE_UNIFIED_MEMORY;

	private final static String JJML_LLM_LIBRARY_NAME = "Java_org_argeo_jjml_llm";

	private static boolean librariesLoaded = false;

	private static Path llamaLibraryPath;
	private static Path jjmlLlmLibraryPath;

	/*
	 * STATIC UTILITIES
	 */
	public static boolean isAvailable() {
		try {
			ensureLibrariesLoaded();
			return true;
		} catch (UnsatisfiedLinkError e) {
			return false;
		}
	}

	public synchronized static void ensureLibrariesLoaded() {
		if (librariesLoaded)
			return;
		GgmlNative.ensureLibrariesLoaded();
		loadLibraries();
	}

	synchronized static void loadLibraries() {
		checkLibrariesNotLoaded();

		Optional.ofNullable(System.getProperty(SYSTEM_PROPERTY_LIBPATH_LLAMACPP)).ifPresent((path) -> {
			llamaLibraryPath = Paths.get(path);
			if (!Files.exists(llamaLibraryPath))
				throw new IllegalArgumentException(
						SYSTEM_PROPERTY_LIBPATH_LLAMACPP + " " + llamaLibraryPath + " does not exist");
		});
		Optional.ofNullable(System.getProperty(SYSTEM_PROPERTY_LIBPATH_JJML_LLM)).ifPresent((path) -> {
			jjmlLlmLibraryPath = Paths.get(path);
			if (!Files.exists(jjmlLlmLibraryPath))
				throw new IllegalArgumentException(
						SYSTEM_PROPERTY_LIBPATH_JJML_LLM + " " + jjmlLlmLibraryPath + " does not exist");
		});

		if (llamaLibraryPath != null)
			System.load(llamaLibraryPath.toAbsolutePath().toString());

		if (jjmlLlmLibraryPath != null)
			System.load(jjmlLlmLibraryPath.toAbsolutePath().toString());
		else
			System.loadLibrary(JJML_LLM_LIBRARY_NAME);

		librariesLoaded = true;
	}

	public synchronized static void setJjmlLlamaLibraryPath(Path jjmlLlamaLibraryPath) {
		checkLibrariesNotLoaded();
		LlamaCppNative.jjmlLlmLibraryPath = jjmlLlamaLibraryPath;
	}

	public synchronized static void setLlamaLibraryPath(Path llamaLibraryPath) {
		checkLibrariesNotLoaded();
		LlamaCppNative.llamaLibraryPath = llamaLibraryPath;
	}

	/**
	 * @deprecated Use {@link GgmlNative#setGgmlLibraryPath(Path)}.
	 */
	@Deprecated
	public synchronized static void setGgmlLibraryPath(Path ggmlLibraryPath) {
		GgmlNative.setGgmlLibraryPath(ggmlLibraryPath);
	}

	/** Fails if libraries already loaded. */
	private static void checkLibrariesNotLoaded() {
		if (librariesLoaded)
			throw new IllegalStateException("Shared libraries are already loaded.");
	}

	/** singleton */
	private LlamaCppNative() {
	}
}
