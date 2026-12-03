package tests.whisper;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Objects;

import tests.AbstractJjmlTests;

abstract class AbstractWhisperTests extends AbstractJjmlTests {
	private String modelHint;

	public AbstractWhisperTests(String modelHint) {
		Objects.requireNonNull(modelHint);
		this.modelHint = modelHint;
	}

	protected Path getModelPath() {
		Path modelPath = Paths.get(modelHint);
		if (!Files.exists(modelPath))
			modelPath = Paths.get("/usr/share/whisper-model/", modelHint);
		return modelPath;
	}
}
