package org.argeo.jjml.ggml;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Optional;

/**
 * Loads the GGML native shared libraries, possibly using system properties
 * explicitly setting them. If it is used to set them programmatically, it must
 * be done before accessing any other GGML or JJML class.
 */
public class GgmlNative {
	/**
	 * System property to explicitly specify the path of the GGML shared library to
	 * use.
	 */
	public final static String SYSTEM_PROPERTY_LIBPATH_GGML = "jjml.libpath.ggml";
	/**
	 * System property to explicitly specify the path of the GGML JNI shared library
	 * to use.
	 */
	public final static String SYSTEM_PROPERTY_LIBPATH_JJML_GGML = "jjml.libpath.jjml.ggml";

	/**
	 * Environment property enabling to swap VRAM to physical memory if needed.
	 * 
	 * @see <a href=
	 *      "https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md">llama.cpp
	 *      build documentation</a>
	 */
	public final static String ENV_GGML_CUDA_ENABLE_UNIFIED_MEMORY = "GGML_CUDA_ENABLE_UNIFIED_MEMORY";

	private final static String JJML_GGML_LIBRARY_NAME = "Java_org_argeo_jjml_ggml";

	private static boolean librariesLoaded = false;

	private static Path ggmlLibraryPath;
	private static Path jjmlGgmlLibraryPath;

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
		loadLibraries();
	}

	synchronized static void loadLibraries() {
		checkLibrariesNotLoaded();

		Optional.ofNullable(System.getProperty(SYSTEM_PROPERTY_LIBPATH_GGML)).ifPresent((path) -> {
			ggmlLibraryPath = Paths.get(path);
			if (!Files.exists(ggmlLibraryPath))
				throw new IllegalArgumentException(
						SYSTEM_PROPERTY_LIBPATH_GGML + " " + ggmlLibraryPath + " does not exist");
		});
		Optional.ofNullable(System.getProperty(SYSTEM_PROPERTY_LIBPATH_JJML_GGML)).ifPresent((path) -> {
			jjmlGgmlLibraryPath = Paths.get(path);
			if (!Files.exists(jjmlGgmlLibraryPath))
				throw new IllegalArgumentException(
						SYSTEM_PROPERTY_LIBPATH_JJML_GGML + " " + jjmlGgmlLibraryPath + " does not exist");
		});

		if (ggmlLibraryPath != null)
			System.load(ggmlLibraryPath.toAbsolutePath().toString());

		if (jjmlGgmlLibraryPath != null)
			System.load(jjmlGgmlLibraryPath.toAbsolutePath().toString());
		else
			System.loadLibrary(JJML_GGML_LIBRARY_NAME);

		GgmlBackend.loadAllBackendsInternal();

		librariesLoaded = true;
	}

	public synchronized static void setGgmlLibraryPath(Path ggmlLibraryPath) {
		checkLibrariesNotLoaded();
		GgmlNative.ggmlLibraryPath = ggmlLibraryPath;
	}

	public synchronized static void setJjmlGgmlLibraryPath(Path jjmlGgmlLibraryPath) {
		checkLibrariesNotLoaded();
		GgmlNative.jjmlGgmlLibraryPath = jjmlGgmlLibraryPath;
	}

	/** Fails if libraries already loaded. */
	private static void checkLibrariesNotLoaded() {
		if (librariesLoaded)
			throw new IllegalStateException("Shared libraries are already loaded.");
	}

	/** singleton */
	private GgmlNative() {
	}
}
