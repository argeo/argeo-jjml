package org.argeo.jjml.ggml;

import java.util.function.LongSupplier;

/**
 * Native GGML CPU thread pool. (see <code>ggml_threadpool</code>, in
 * ggml-cpu.h)
 */
public class GgmlThreadPool implements LongSupplier, AutoCloseable {

	static {
		GgmlNative.ensureLibrariesLoaded();
	}

	private final long pointer;
	private final int threadCount;

	private volatile boolean destroyed = false;

	public GgmlThreadPool(int threadCount) {
		this(threadCount, false);
	}

	public GgmlThreadPool(int threadCount, boolean paused) {
		if (threadCount < 1)
			throw new IllegalArgumentException("Thread count must be >= 1: " + threadCount);
		if (!doIsSupported())
			throw new UnsupportedOperationException("GGML CPU thread pool is not supported");

		this.pointer = doInit(threadCount, paused);
		this.threadCount = threadCount;
	}

	/*
	 * NATIVE
	 */
	private static native boolean doIsSupported();

	private static native long doInit(int threadCount, boolean paused);

	private native void doDestroy();

	/*
	 * LIFECYCLE
	 */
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
			throw new IllegalStateException("GgmlThreadPool #" + pointer + " was already destroyed");
	}

	/*
	 * ACCESSORS
	 */
	@Override
	public long getAsLong() {
		checkDestroyed();
		return pointer;
	}

	public int getThreadCount() {
		return threadCount;
	}

	/**
	 * Whether the loaded GGML CPU backend supports explicit thread pools.
	 */
	public static boolean isSupported() {
		return doIsSupported();
	}
}
