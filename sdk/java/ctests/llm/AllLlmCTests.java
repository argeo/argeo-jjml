package ctests.llm;

import static java.lang.System.Logger.Level.ERROR;
import static java.lang.System.Logger.Level.INFO;

import java.lang.System.Logger;
import java.util.Arrays;
import java.util.List;

import org.argeo.jjml.llm.LlamaCppNative;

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

	public static void main(String[] args) throws Exception {
		new AllLlmCTests().main(Arrays.asList(args));
	}

}
