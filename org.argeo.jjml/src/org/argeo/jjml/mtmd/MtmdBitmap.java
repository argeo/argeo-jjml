package org.argeo.jjml.mtmd;

import java.util.function.LongSupplier;

public abstract class MtmdBitmap implements LongSupplier, AutoCloseable {
	private final long pointer;
	private volatile boolean destroyed = false;

	protected MtmdBitmap(long pointer) {
		this.pointer = pointer;
	}

	public abstract MtmdInputChunkType getType();

	private native void doDestroy();

	@Override
	public long getAsLong() {
		checkDestroyed();
		return pointer;
	}

	@Override
	public synchronized void close() throws Exception {
		checkDestroyed();
		try {
			doDestroy();
		} finally {
			destroyed = true;
		}
	}

	private void checkDestroyed() {
		if (destroyed)
			throw new IllegalStateException("MtmdBitmap #" + pointer + " was already destroyed");
	}

}
