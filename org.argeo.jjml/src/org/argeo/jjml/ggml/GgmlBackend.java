package org.argeo.jjml.ggml;

import static java.nio.charset.StandardCharsets.UTF_8;

import java.io.File;
import java.io.IOException;
import java.nio.charset.Charset;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.LongSupplier;

/**
 * A registered GGML backend registry entry. (see
 * <code>ggml_backend_reg_t</code>, in ggml-backend.h)
 */
public class GgmlBackend implements LongSupplier {
	private final static String GGML_DL_PREFIX = "ggml-";

	private final static Map<Long, Path> loadedBackendPaths = new LinkedHashMap<>();
	private static boolean allBackendsLoaded = false;

	/** Pointer to ggml_backend_reg_t. */
	private final long pointer;
	private final String name;
	private final Path path;

	GgmlBackend(long pointer, String name, Path path) {
		if (pointer == 0)
			throw new IllegalArgumentException("GGML backend pointer cannot be 0");
		Objects.requireNonNull(name);
		this.pointer = pointer;
		this.name = name;
		this.path = path;
	}

	/*
	 * NATIVE
	 */
	private static native boolean doIsDynamicLoadingEnabled();

	private static native long doLoadBackend(byte[] backendPath);

	private static native void doLoadAllBackends(byte[] basePath);

	private static native long[] doGetRegisteredBackends();

	private static native byte[] doGetBackendName(long backendPointer);

	/*
	 * ACCESSORS
	 */
	@Override
	public long getAsLong() {
		return pointer;
	}

	public String getName() {
		return name;
	}

	/** Path the backend was explicitly loaded from, or {@code null} if unknown. */
	public Path getPath() {
		return path;
	}

	@Override
	public String toString() {
		return path != null ? name + " (" + path + ")" : name;
	}

	/*
	 * STATIC UTILITIES
	 */
	/**
	 * Whether dynamic GGML backend loading ({@code GGML_BACKEND_DL}) is enabled.
	 */
	public static boolean isDynamicLoadingEnabled() {
		GgmlNative.ensureLibrariesLoaded();
		return doIsDynamicLoadingEnabled();
	}

	/**
	 * Returns all GGML backends currently registered in the native registry.
	 */
	public static synchronized List<GgmlBackend> getRegisteredBackends() {
		GgmlNative.ensureLibrariesLoaded();
		long[] pointers = doGetRegisteredBackends();
		List<GgmlBackend> res = new ArrayList<>(pointers.length);
		for (long ptr : pointers) {
			if (ptr == 0)
				continue;
			byte[] nameBytes = doGetBackendName(ptr);
			String backendName = nameBytes != null ? new String(nameBytes, UTF_8) : "";
			res.add(new GgmlBackend(ptr, backendName, loadedBackendPaths.get(ptr)));
		}
		return Collections.unmodifiableList(res);
	}

	/**
	 * Load all available GGML backends from standard search paths (idempotent).
	 */
	public static synchronized void loadAllBackends() {
		GgmlNative.ensureLibrariesLoaded();
		loadAllBackendsInternal();
	}

	/**
	 * Internal entry point invoked by {@link GgmlNative#loadLibraries()} after the
	 * GGML JNI library has been loaded.
	 */
	static synchronized void loadAllBackendsInternal() {
		if (allBackendsLoaded)
			return;
		if (!doIsDynamicLoadingEnabled()) {
			allBackendsLoaded = true;
			return;
		}

		List<Path> basePaths = new ArrayList<>();

		// First try the "standard" deployment paths, so that they can be overridden
		// Debian
		String arch = System.getProperty("os.arch");
		String gnuArch;
		if ("arm64".equals(arch) || "aarch64".equals(arch))
			gnuArch = "aarch64";
		else
			gnuArch = "x86_64";
		Path path = Paths.get("/usr/lib/" + gnuArch + "-linux-gnu/ggml/backends0");
		if (Files.exists(path))
			basePaths.add(path);
		else // Argeo
			basePaths.add(Paths.get("/usr/libexec/" + gnuArch + "-linux-gnu/ggml"));

		// Try the JNI path
		String javaLibraryPath = System.getProperty("java.library.path");
		if (javaLibraryPath != null && !javaLibraryPath.trim().isEmpty()) {
			for (String p : javaLibraryPath.split(File.pathSeparator))
				basePaths.add(Paths.get(p));
		}

		// As a last override option, environment path LD_LIBRARY_PATH / DYLD_LIBRARY_PATH
		String ldLibraryPath = System.getenv("LD_LIBRARY_PATH");
		if (ldLibraryPath != null && !ldLibraryPath.trim().isEmpty()) {
			for (String p : ldLibraryPath.split(File.pathSeparator))
				basePaths.add(Paths.get(p));
		}
		String dyldLibraryPath = System.getenv("DYLD_LIBRARY_PATH");
		if (dyldLibraryPath != null && !dyldLibraryPath.trim().isEmpty()) {
			for (String p : dyldLibraryPath.split(File.pathSeparator))
				basePaths.add(Paths.get(p));
		}

		Path lastRelevantPath = null;
		for (Path basePath : basePaths) {
			if (!Files.exists(basePath))
				continue;

			// We cannot use System.mapLibraryName("ggml-cpu*"),
			// because backends are *.so and not *.dylib on MacOS
			try (DirectoryStream<Path> ds = Files.newDirectoryStream(basePath, "*ggml-cpu*")) {
				Iterator<Path> it = ds.iterator();
				// scanning some directories causes crashes on Windows,
				// so we skip irrelevant ones
				if (!it.hasNext())
					continue;
			} catch (IOException e) {
				continue;
			}
			lastRelevantPath = basePath;
		}

		if (lastRelevantPath != null)
			doLoadAllBackends(filePathToNative(lastRelevantPath));
		else if (doGetRegisteredBackends().length == 0)
			System.err.println("Could not find ggml backends in any of " + basePaths);

		allBackendsLoaded = true;
	}

	/** Load backends available in this directory. */
	public static synchronized void loadBackends(Path basePath) {
		Objects.requireNonNull(basePath);
		GgmlNative.ensureLibrariesLoaded();
		if (!doIsDynamicLoadingEnabled())
			throw new UnsupportedOperationException("Dynamic GGML backend loading is not enabled");

		List<GgmlBackend> registered = getRegisteredBackends();
		backendNames: for (StandardBackend backendName : StandardBackend.values()) {
			for (GgmlBackend backend : registered) {
				if (backendName.name().equalsIgnoreCase(backend.getName()))
					continue backendNames;
			}

			String dllName;
			if (File.separatorChar == '\\')
				dllName = GGML_DL_PREFIX + backendName.name() + ".dll";
			else
				dllName = "lib" + GGML_DL_PREFIX + backendName.name() + ".so";

			Path backendPath = basePath.resolve(dllName);
			if (Files.exists(backendPath)) {
				long pointer = doLoadBackend(filePathToNative(backendPath));
				if (pointer != 0)
					loadedBackendPaths.put(pointer, backendPath);
			}
		}
	}

	/** Path as bytes, based on the OS native encoding. */
	private static byte[] filePathToNative(Path path) {
		return path.toString().getBytes(Charset.forName(System.getProperty("sun.jnu.encoding", "UTF-8")));
	}
}
