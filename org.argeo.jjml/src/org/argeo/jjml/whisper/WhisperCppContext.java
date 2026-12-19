package org.argeo.jjml.whisper;

import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.LongSupplier;

import org.argeo.jjml.llm.LlamaCppNative;

public class WhisperCppContext implements LongSupplier, AutoCloseable {
	static {
		LlamaCppNative.ensureLibrariesLoaded();
		WhisperNative.ensureLibrariesLoaded();
	}

	private final long pointer;
	private volatile boolean destroyed = false;

	public WhisperCppContext(Path modelPath) {
		if (!Files.exists(modelPath))
			throw new IllegalArgumentException("Whisper model " + modelPath + " does not exist");
		this.pointer = doInit(filePathToNative(modelPath), true, true);
	}

	private static native long doInit(byte[] modelPath, boolean useGpu, boolean flashAttention);

	private native void doDestroy();

	@Override
	public long getAsLong() {
		checkDestroyed();
		return pointer;
	}

	@Override
	public synchronized void close() throws RuntimeException {
		checkDestroyed();
		try {
			doDestroy();
		} finally {
			destroyed = true;
		}
	}

	private void checkDestroyed() {
		if (destroyed)
			throw new IllegalStateException("WhisperCppContext #" + pointer + " was already destroyed");
	}

	/** Path as bytes, based on the OS native encoding. */
	private static byte[] filePathToNative(Path path) {
		return path.toString().getBytes(Charset.forName(System.getProperty("sun.jnu.encoding", "UTF-8")));
	}

}
