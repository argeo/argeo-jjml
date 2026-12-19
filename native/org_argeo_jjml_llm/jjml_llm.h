#include <vector>

#include <llama.h>

#ifndef _jjml_llama_h
#define _jjml_llama_h

/*
 * SHARED UTILITIES
 */

/**
 * @brief Adds token to a batch.
 *
 * @param batch
 * @param id
 * @param pos
 * @param seq_ids
 * @param logits
 */
void jjml_llm_batch_add(struct llama_batch &batch, llama_token id,
		llama_pos pos, const std::vector<llama_seq_id> &seq_ids, bool logits);

/**
 * @brief Clears a batch.
 *
 * @param batch the batch to clear
 */
void jjml_llm_batch_clear(struct llama_batch &batch);

/**
 * @brief Non-copyable RAII guard for a llama_batch.
 *
 * Allocates a batch with llama_batch_init on construction and guarantees
 * llama_batch_free on scope exit (normal return or exception).
 */
struct jjml_batch_guard {
	llama_batch batch;

	jjml_batch_guard(int32_t n_tokens, int32_t embd, int32_t n_seq_max) :
			batch(llama_batch_init(n_tokens, embd, n_seq_max)) {
	}

	~jjml_batch_guard() {
		llama_batch_free(batch);
	}

	jjml_batch_guard(const jjml_batch_guard&) = delete;
	jjml_batch_guard& operator=(const jjml_batch_guard&) = delete;
};

#endif
