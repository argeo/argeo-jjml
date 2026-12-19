package ctests.llm;

import static java.lang.System.Logger.Level.ERROR;
import static java.lang.System.Logger.Level.INFO;
import static org.argeo.jjml.llm.LlamaCppContext.defaultContextParams;
import static org.argeo.jjml.llm.params.ContextParam.n_threads;
import static org.argeo.jjml.llm.params.ContextParam.n_threads_batch;

import java.lang.System.Logger;
import java.util.Arrays;
import java.util.List;

import org.argeo.jjml.llm.LlamaCppNative;
import org.argeo.jjml.llm.params.ContextParams;

import ctests.AbstractJjmlCTests;

public class AllLlmCTests {
	private final Logger logger = System.getLogger(getClass().getName());

	public void main(List<String> args) {
		try {
			if (!getClass().desiredAssertionStatus()) {
				throw new IllegalStateException("Assertions must be enabled. Please call Java with the -ea option.");
			}

			// even without a model we can check whether native libraries are loading
			LlamaCppNative.ensureLibrariesLoaded();
			logger.log(INFO, "PASSED - llama.cpp native libraries loaded");

			testContextParamsIndependence();
			logger.log(INFO, "PASSED - ContextParams thread fields are independent");
		} catch (Exception e) {
			logger.log(ERROR, "Tests could not run", e);
			e.printStackTrace();
			System.exit(2);
		} finally {
		}

		if (AbstractJjmlCTests.allPassed())
			System.exit(0);
		else
			System.exit(1);
	}

	private void testContextParamsIndependence() {
		ContextParams defaults = defaultContextParams();
		assert defaults.n_threads() >= 1;
		assert defaults.n_threads_batch() >= 1;

		ContextParams customGen = defaults.with(n_threads, 6);
		assert customGen.n_threads() == 6;
		assert customGen.n_threads_batch() == defaults.n_threads_batch();

		ContextParams customBoth = customGen.with(n_threads_batch, 12);
		assert customBoth.n_threads() == 6;
		assert customBoth.n_threads_batch() == 12;
	}

	public static void main(String[] args) throws Exception {
		new AllLlmCTests().main(Arrays.asList(args));
	}

}
