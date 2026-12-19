package tests.llm;

import static org.argeo.jjml.llm.LlamaCppContext.defaultContextParams;
import static org.argeo.jjml.llm.params.ContextParam.n_batch;
import static org.argeo.jjml.llm.params.ContextParam.n_ctx;
import static org.argeo.jjml.llm.params.ContextParam.n_threads;
import static org.argeo.jjml.llm.params.ContextParam.n_threads_batch;
import static org.argeo.jjml.llm.util.InstructRole.SYSTEM;
import static org.argeo.jjml.llm.util.InstructRole.USER;

import java.io.IOException;
import java.io.StringWriter;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.argeo.jjml.llm.LlamaCppContext;
import org.argeo.jjml.llm.LlamaCppInstructProcessor;
import org.argeo.jjml.llm.LlamaCppModel;
import org.argeo.jjml.llm.LlamaCppSamplerChain;
import org.argeo.jjml.llm.LlamaCppSamplers;

class ContextThreadingTests extends AbstractLlmTests {

	ContextThreadingTests(LlamaCppModel model) {
		super(model);
	}

	@Override
	protected void all() throws IOException, InterruptedException {
		testInvalidThreadCounts();
		testEqualThreadCounts();
		testAsymmetricThreadCounts();
		testRepeatedCreateClose();
		testConcurrentContexts();
	}

	void testInvalidThreadCounts() {
		for (int invalid : new int[] { 0, -1 }) {
			boolean threwGen = false;
			try (LlamaCppContext ignored = new LlamaCppContext(getModel(),
					defaultContextParams().with(n_threads, invalid))) {
				throw new AssertionError("Expected IllegalArgumentException for n_threads=" + invalid);
			} catch (IllegalArgumentException expected) {
				threwGen = true;
			}
			assert threwGen;

			boolean threwBatch = false;
			try (LlamaCppContext ignored = new LlamaCppContext(getModel(),
					defaultContextParams().with(n_threads_batch, invalid))) {
				throw new AssertionError("Expected IllegalArgumentException for n_threads_batch=" + invalid);
			} catch (IllegalArgumentException expected) {
				threwBatch = true;
			}
			assert threwBatch;
		}
	}

	void testEqualThreadCounts() throws IOException {
		int threads = Math.min(2, getParallelism());
		String reply = runShortPrompt(threads, threads);
		assert !reply.isBlank();
	}

	void testAsymmetricThreadCounts() throws IOException {
		int genThreads = Math.min(2, getParallelism());
		int batchThreads = Math.min(4, Math.max(genThreads + 1, getParallelism()));
		String replyA = runShortPrompt(genThreads, batchThreads);
		assert !replyA.isBlank();

		String replyB = runShortPrompt(batchThreads, genThreads);
		assert !replyB.isBlank();
	}

	void testRepeatedCreateClose() {
		for (int i = 0; i < 8; i++) {
			int gen = (i % 2 == 0) ? 2 : 1;
			int batch = (i % 2 == 0) ? 2 : 3;
			try (LlamaCppContext context = new LlamaCppContext(getModel(), defaultContextParams() //
					.with(n_ctx, 256) //
					.with(n_threads, gen) //
					.with(n_threads_batch, batch) //
			)) {
				assert context.getThreadCount() == gen;
				assert context.getBatchThreadCount() == batch;
			}
		}
	}

	void testConcurrentContexts() throws InterruptedException {
		ExecutorService executor = Executors.newFixedThreadPool(2);
		try {
			Callable<String> task1 = () -> runShortPrompt(2, 4);
			Callable<String> task2 = () -> runShortPrompt(2, 2);
			Future<String> f1 = executor.submit(task1);
			Future<String> f2 = executor.submit(task2);
			try {
				String r1 = f1.get();
				String r2 = f2.get();
				assert !r1.isBlank();
				assert !r2.isBlank();
			} catch (ExecutionException e) {
				throw new IllegalStateException("Concurrent context inference failed", e.getCause());
			}
		} finally {
			executor.shutdownNow();
		}
	}

	private String runShortPrompt(int genThreads, int batchThreads) throws IOException {
		try (//
				LlamaCppContext context = new LlamaCppContext(getModel(), defaultContextParams() //
						.with(n_ctx, 1024) //
						.with(n_batch, 256) //
						.with(n_threads, genThreads) //
						.with(n_threads_batch, batchThreads) //
				); //
				LlamaCppSamplerChain chain = LlamaCppSamplers.newDefaultSampler(false); //
		) {
			assert context.getThreadCount() == genThreads;
			assert context.getBatchThreadCount() == batchThreads;

			LlamaCppInstructProcessor processor = new LlamaCppInstructProcessor(context, chain);
			processor.write(SYSTEM, "Answer with a single word.");
			processor.write(USER, "What is the capital of France?");
			StringWriter sw = new StringWriter();
			processor.readMessage(sw);
			return sw.toString();
		}
	}
}
