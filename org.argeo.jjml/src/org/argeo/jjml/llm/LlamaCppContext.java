package org.argeo.jjml.llm;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import java.util.function.LongSupplier;

import org.argeo.jjml.ggml.GgmlThreadPool;
import org.argeo.jjml.llm.params.ContextParam;
import org.argeo.jjml.llm.params.ContextParams;
import org.argeo.jjml.llm.params.PoolingType;

/**
 * Access to a llama.cpp context. (see <code>llama_context</code>, in llama.h)
 */
public class LlamaCppContext implements LongSupplier, AutoCloseable {

	private final static ContextParams DEFAULT_CONTEXT_PARAMS_NATIVE;

	static {
		DEFAULT_CONTEXT_PARAMS_NATIVE = LlamaCppBackend.newContextParams();
	}

	private final long pointer;
	private final LlamaCppModel model;
	private final GgmlThreadPool threadPool;
	private final GgmlThreadPool threadPoolBatch;

	private volatile boolean destroyed = false;

	private final ContextParams initParams;

	// effective parameters
	private final PoolingType poolingType;
	private final int contextSize;
	private final int batchSize;
	private final int maxSequenceCount;
	private final int threadCount;
	private final int batchThreadCount;

	public LlamaCppContext(LlamaCppModel model) {
		this(model, DEFAULT_CONTEXT_PARAMS_NATIVE);
	}

	public LlamaCppContext(LlamaCppModel model, ContextParams initParams) {
		Objects.requireNonNull(model);
		Objects.requireNonNull(initParams);
		if (initParams.n_threads() < 1)
			throw new IllegalArgumentException("n_threads must be >= 1: " + initParams.n_threads());
		if (initParams.n_threads_batch() < 1)
			throw new IllegalArgumentException("n_threads_batch must be >= 1: " + initParams.n_threads_batch());
		if (initParams.embeddings() && initParams.n_ubatch() != initParams.n_batch())
			initParams = initParams.with(ContextParam.n_batch, initParams.n_ubatch());

		this.pointer = doInit(model, initParams);
		this.model = model;
		this.initParams = initParams;

		GgmlThreadPool tp = null;
		GgmlThreadPool tpBatch = null;
		try {
			// effective parameters from native side
			int poolingTypeCode = doGetPoolingType();
			poolingType = PoolingType.byCode(poolingTypeCode);
			contextSize = doGetContextSize();
			batchSize = doGetBatchSize();
			maxSequenceCount = doGetMaxSequenceCount();
			threadCount = doGetThreadCount();
			batchThreadCount = doGetBatchThreadCount();

			if (GgmlThreadPool.isSupported()) {
				if (threadCount == batchThreadCount) {
					tp = new GgmlThreadPool(threadCount, false);
					doAttachThreadpool(tp.getAsLong(), 0);
				} else {
					tpBatch = new GgmlThreadPool(batchThreadCount, false);
					tp = new GgmlThreadPool(threadCount, true);
					doAttachThreadpool(tp.getAsLong(), tpBatch.getAsLong());
				}
			}
		} catch (Throwable t) {
			try {
				doDestroy();
			} catch (Throwable suppressed) {
				t.addSuppressed(suppressed);
			} finally {
				destroyed = true;
				closeThreadPool(tp, t);
				closeThreadPool(tpBatch, t);
			}
			throw t;
		}
		this.threadPool = tp;
		this.threadPoolBatch = tpBatch;
	}

	/*
	 * NATIVE
	 */
	private static native long doInit(LlamaCppModel model, ContextParams params);

	private native void doAttachThreadpool(long threadpoolPointer, long threadpoolBatchPointer);

	private native void doDestroy();

	private native int doGetPoolingType();

	private native int doGetContextSize();

	private native int doGetBatchSize();

	private native int doGetPhysicalBatchSize();

	private native int doGetMaxSequenceCount();

	private native int doGetThreadCount();

	private native int doGetBatchThreadCount();

	private native long doGetStateSize();

	private native byte[] doGetStateDataAsBytes();

	private native int doGetStateData(ByteBuffer buf, int offset);

	private native void doSetStateDataBytes(byte[] arr, int offset, int length);

	private native void doSetStateData(ByteBuffer buf, int offset, int length);

	private native void doSaveStateFile(byte[] path, IntBuffer buf, int offset, int length);

	private native int doLoadStateFile(byte[] path, IntBuffer buf, int offset);

	/*
	 * STATE
	 */
	long getStateSize() {
		return doGetStateSize();
	}

	void readState(ByteBuffer buf) {
		if (buf.isDirect()) {
			int offset = buf.position();
			int read = doGetStateData(buf, offset);
			buf.position(offset + read);
		} else {
			byte[] arr = doGetStateDataAsBytes();
			buf.put(arr);
		}
	}

	void writeState(ByteBuffer buf) {
		if (buf.isDirect()) {
			doSetStateData(buf, 0, buf.limit());
			buf.position(buf.limit());
		} else {
			byte[] arr = buf.array();
			doSetStateDataBytes(arr, 0, arr.length);
		}
	}

	void saveStateFile(Path path, IntBuffer tokens) throws IOException {
		if (!tokens.isDirect())
			throw new IllegalArgumentException("Tokens must be in a direct buffer");
		if (Files.exists(path) && !Files.isWritable(path))
			throw new IOException("Location " + path + " for session file is not writable");
		doSaveStateFile(filePathToNative(path), tokens, 0, tokens.position());
	}

	int loadStateFile(Path path, IntBuffer tokens) throws IOException {
		if (!Files.exists(path))
			throw new FileNotFoundException("Session file " + path + " does not exist");
		if (!tokens.isDirect())
			throw new IllegalArgumentException("Tokens must be in a direct buffer");
		int tokenCount = doLoadStateFile(filePathToNative(path), tokens, 0);
		tokens.position(tokenCount);
		return tokenCount;
	}

	/*
	 * LIFECYCLE
	 */
	@Override
	public synchronized void close() throws RuntimeException {
		checkDestroyed();
		Throwable failure = null;
		try {
			doDestroy();
		} catch (Throwable t) {
			failure = t;
		} finally {
			destroyed = true;
			failure = closeThreadPool(threadPool, failure);
			failure = closeThreadPool(threadPoolBatch, failure);
		}
		if (failure instanceof RuntimeException)
			throw (RuntimeException) failure;
		if (failure instanceof Error)
			throw (Error) failure;
	}

	private static Throwable closeThreadPool(GgmlThreadPool pool, Throwable primary) {
		if (pool == null)
			return primary;
		try {
			pool.close();
		} catch (Throwable t) {
			if (primary == null)
				return t;
			primary.addSuppressed(t);
		}
		return primary;
	}

	private void checkDestroyed() {
		if (destroyed)
			throw new IllegalStateException("Context #" + pointer + " was already destroyed");
	}

	/*
	 * ACCESSORS
	 */
	@Override
	public long getAsLong() {
		checkDestroyed();
		return pointer;
	}

	public LlamaCppModel getModel() {
		return model;
	}

	public ContextParams getInitParams() {
		return initParams;
	}

	public PoolingType getPoolingType() {
		return poolingType;
	}

	public int getContextSize() {
		return contextSize;
	}

	public int getBatchSize() {
		return batchSize;
	}

	public int getMaxSequenceCount() {
		return maxSequenceCount;
	}

	public int getThreadCount() {
		return threadCount;
	}

	public int getBatchThreadCount() {
		return batchThreadCount;
	}

	/*
	 * STATIC UTILTIES
	 */
	public static ContextParams defaultContextParams() {
		ContextParams res = DEFAULT_CONTEXT_PARAMS_NATIVE;
		for (ContextParam param : ContextParam.values()) {
			String sysProp = System.getProperty(param.asSystemProperty());
			if (sysProp != null)
				res = res.with(param, sysProp);
		}
		return res;
	}

	/** Path as bytes, based on the OS native encoding. */
	private static byte[] filePathToNative(Path path) {
		return path.toString().getBytes(Charset.forName(System.getProperty("sun.jnu.encoding", "UTF-8")));
	}
}
