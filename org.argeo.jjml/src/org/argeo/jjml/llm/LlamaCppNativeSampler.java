package org.argeo.jjml.llm;

import java.util.function.LongSupplier;

/** Access to a native llama.cpp sampler. */
public class LlamaCppNativeSampler implements LongSupplier, AutoCloseable, Cloneable {
	private final long pointer;

	private LlamaCppSamplerChain samplerChain = null;
	private volatile boolean destroyed = false;

	LlamaCppNativeSampler(long pointer) {
		this.pointer = pointer;
	}

	private native void doReset();

	private native void doDestroy();

	private native long doClone();

	@Override
	public synchronized void close() throws RuntimeException {
		if (samplerChain != null)
			throw new IllegalStateException("This sampler cannot be closed as it belong to chain " + samplerChain);
		checkDestroyed();
		try {
			doDestroy();
		} finally {
			destroyed = true;
		}
		// TODO remove it from the chain, and then destroy it?
	}

	private void checkDestroyed() {
		if (destroyed)
			throw new IllegalStateException("Sampler #" + pointer + " was already destroyed");
	}

	@Override
	public long getAsLong() {
		checkDestroyed();
		return pointer;
	}

	@Override
	protected Object clone() throws CloneNotSupportedException {
		return new LlamaCppNativeSampler(doClone());
	}

	public void reset() {
		doReset();
	}

	void setSamplerChain(LlamaCppSamplerChain currentChain) {
		this.samplerChain = currentChain;
	}

	LlamaCppSamplerChain getSamplerChain() {
		return samplerChain;
	}
}
