/**
 * Core low-level Java bindings for the ggml ecosystem (ggml, llama.cpp
 * including mtmd, and whisper.cpp), with no dependencies outside
 * {@code java.base}.
 */
module org.argeo.jjml {
	exports org.argeo.jjml.llm.instruct;
	exports org.argeo.jjml.ggml;
	exports org.argeo.jjml.ggml.params;
	exports org.argeo.jjml.llm;
	exports org.argeo.jjml.llm.params;
	exports org.argeo.jjml.llm.util;
	exports org.argeo.jjml.llm.util.models;
	exports org.argeo.jjml.mtmd;
	exports org.argeo.jjml.whisper;
}
