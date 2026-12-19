package ctests.ggml;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.argeo.jjml.ggml.GgmlThreadPool;

import ctests.AbstractJjmlCTests;

class GgmlThreadPoolCTests extends AbstractJjmlCTests {

	@Override
	protected void all() throws IOException, InterruptedException {
		assert GgmlThreadPool.isSupported();
		testValidation();
		testSingleAndCloseGuards();
		testRepeatedCreateCloseNoThreadLeak();
		testConcurrentCreateClose();
	}

	private void testValidation() {
		for (int invalid : new int[] { 0, -1, Integer.MIN_VALUE }) {
			boolean threw = false;
			try (GgmlThreadPool ignored = new GgmlThreadPool(invalid)) {
				throw new AssertionError("Expected IllegalArgumentException for threadCount=" + invalid);
			} catch (IllegalArgumentException expected) {
				threw = true;
			}
			assert threw;
		}
	}

	private void testSingleAndCloseGuards() {
		GgmlThreadPool single = new GgmlThreadPool(1);
		assert single.getThreadCount() == 1;
		assert single.getAsLong() != 0;
		single.close();

		boolean postCloseGetThrew = false;
		try {
			single.getAsLong();
		} catch (IllegalStateException expected) {
			postCloseGetThrew = true;
		}
		assert postCloseGetThrew;

		boolean doubleCloseThrew = false;
		try {
			single.close();
		} catch (IllegalStateException expected) {
			doubleCloseThrew = true;
		}
		assert doubleCloseThrew;
	}

	private void testRepeatedCreateCloseNoThreadLeak() throws IOException {
		int threadsBefore = readLinuxThreadCount();

		for (int i = 0; i < 16; i++) {
			try (GgmlThreadPool pool = new GgmlThreadPool(4, (i % 2) == 0)) {
				assert pool.getThreadCount() == 4;
				assert pool.getAsLong() != 0;
			}
		}

		int threadsAfter = readLinuxThreadCount();
		if (threadsBefore > 0 && threadsAfter > 0)
			// 16 leaked 4-thread pools would add 48 OS threads under non-OpenMP
			assert threadsAfter <= threadsBefore + 8 : "Possible OS thread leak: before=" + threadsBefore + ", after="
					+ threadsAfter;
	}

	private void testConcurrentCreateClose() throws InterruptedException {
		ExecutorService executor = Executors.newFixedThreadPool(4);
		try {
			List<Callable<Void>> tasks = new ArrayList<>();
			for (int t = 0; t < 4; t++) {
				final int nThreads = (t % 3) + 1;
				final boolean paused = (t % 2) == 0;
				tasks.add(() -> {
					for (int i = 0; i < 8; i++) {
						try (GgmlThreadPool pool = new GgmlThreadPool(nThreads, paused)) {
							assert pool.getThreadCount() == nThreads;
							assert pool.getAsLong() != 0;
						}
					}
					return null;
				});
			}
			for (Future<Void> f : executor.invokeAll(tasks)) {
				try {
					f.get();
				} catch (ExecutionException e) {
					throw new IllegalStateException("Concurrent GgmlThreadPool test failed", e.getCause());
				}
			}
		} finally {
			executor.shutdownNow();
		}
	}

	private static int readLinuxThreadCount() throws IOException {
		Path status = Paths.get("/proc/self/status");
		if (!Files.exists(status))
			return -1;
		for (String line : Files.readAllLines(status)) {
			if (line.startsWith("Threads:"))
				return Integer.parseInt(line.substring("Threads:".length()).trim());
		}
		return -1;
	}
}
