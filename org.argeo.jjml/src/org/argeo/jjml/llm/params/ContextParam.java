package org.argeo.jjml.llm.params;

/** Supported parameters. */
public enum ContextParam {
	n_ctx, //
	n_batch, //
	n_ubatch, //
	n_seq_max, //
	n_threads, //
	n_threads_batch, //
//	rope_scaling_type, //
	pooling_type, //
//	attention_type, //
//	rope_freq_base, //
//	rope_freq_scale, //
//	yarn_ext_factor, //
//	yarn_attn_factor, //
//	yarn_beta_fast, //
//	yarn_beta_slow, //
//	yarn_orig_ctx, //
//	defrag_thold, //
	type_k, // only Q4_0 and Q8_0 supported at this stage
	type_v, // only Q4_0 and Q8_0 supported at this stage
	embeddings, //
	offload_kqv, //
	flash_attn, //
//	no_perf, //
//	op_offload, //
//	swa_full, //
	kv_unified, //
	;

	/** System property prefix used to override default context parameters. */
	final static String SYSTEM_PROPERTY_CONTEXT_PARAM_PREFIX = "jjml.llm.context.";

	/** As a system property used to override default value. */
	public String asSystemProperty() {
		return SYSTEM_PROPERTY_CONTEXT_PARAM_PREFIX + name();
	}

}
