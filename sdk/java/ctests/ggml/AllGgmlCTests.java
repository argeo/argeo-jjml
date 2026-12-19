package ctests.ggml;

import static java.lang.System.Logger.Level.ERROR;
import static java.lang.System.Logger.Level.INFO;

import java.lang.System.Logger;
import java.util.Arrays;
import java.util.List;

import org.argeo.jjml.ggml.GgmlBackend;
import org.argeo.jjml.ggml.GgmlNative;

import ctests.AbstractJjmlCTests;

public class AllGgmlCTests {
	private final Logger logger = System.getLogger(getClass().getName());

	public void main(List<String> args) {
		try {
			if (!getClass().desiredAssertionStatus())
				throw new IllegalStateException("Assertions must be enabled. Please call Java with the -ea option.");

			GgmlNative.ensureLibrariesLoaded();
			logger.log(INFO, "PASSED - ggml native libraries loaded (dynamic backend loading: "
					+ GgmlBackend.isDynamicLoadingEnabled() + ")");

			// loadAllBackends() must be safe/idempotent whether GGML_BACKEND_DL is ON or OFF
			GgmlBackend.loadAllBackends();

			List<GgmlBackend> backends = GgmlBackend.getRegisteredBackends();
			assert !backends.isEmpty();
			boolean hasCpu = false;
			for (GgmlBackend backend : backends) {
				assert backend.getAsLong() != 0;
				assert backend.getName() != null && !backend.getName().isEmpty();
				if ("CPU".equalsIgnoreCase(backend.getName()))
					hasCpu = true;
			}
			assert hasCpu;
			logger.log(INFO, "PASSED - GgmlBackend registry (" + backends + ")");

			new GgmlThreadPoolCTests().run();
		} catch (Exception e) {
			logger.log(ERROR, "Tests could not run", e);
			e.printStackTrace();
			System.exit(2);
		}

		if (AbstractJjmlCTests.allPassed())
			System.exit(0);
		else
			System.exit(1);
	}

	public static void main(String[] args) throws Exception {
		new AllGgmlCTests().main(Arrays.asList(args));
	}
}
