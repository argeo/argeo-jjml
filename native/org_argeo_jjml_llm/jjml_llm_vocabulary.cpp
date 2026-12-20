#include <algorithm>
#include <cassert>
#include <string>
#include <vector>

#include <ggml.h>
#include <llama.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_llm_LlamaCppVocabulary.h" // IWYU pragma: keep

#include "org_argeo_jjml_llm_.h"

/*
 * VOCABULARY
 */

// UTILITIES
static std::string jjml_tokens_to_cpp_string(const llama_vocab *vocab,
		const llama_token *tokens, int32_t n_tokens, bool remove_special,
		bool unparse_special) {
	assert(n_tokens > 0 && "No token");
	assert(tokens != nullptr && "No token");

	std::string text;
	text.reserve(n_tokens * 4);

	// stay on the stack for most cases
	char stack_buffer[16];

	for (int32_t i = 0; i < n_tokens; ++i) {
		llama_token token = tokens[i];

		if (llama_vocab_is_control(vocab, token)) {
			if (remove_special) {
				continue;
			}
			if (unparse_special) {
				int32_t n_chars = llama_token_to_piece(vocab, token,
						stack_buffer, sizeof(stack_buffer), 0, true);

				if (n_chars < 0) { // the token is expecially big
					std::vector<char> heap_buffer(-n_chars);
					n_chars = llama_token_to_piece(vocab, token,
							heap_buffer.data(), (int32_t) heap_buffer.size(), 0,
							true);
					if (n_chars > 0)
						text.append(heap_buffer.data(), n_chars);
				} else if (n_chars > 0) {
					text.append(stack_buffer, n_chars);
				}
				continue;
			}
		}

		// usual case
		int32_t n_chars = llama_token_to_piece(vocab, token, stack_buffer,
				sizeof(stack_buffer), 0, false);

		if (n_chars < 0) { // the token is especially big
			std::vector<char> heap_buffer(-n_chars);
			n_chars = llama_token_to_piece(vocab, token, heap_buffer.data(),
					(int32_t) heap_buffer.size(), 0, false);
			if (n_chars > 0)
				text.append(heap_buffer.data(), n_chars);
		} else if (n_chars > 0) {
			text.append(stack_buffer, n_chars);
		}
	}

	return text;
}

static std::vector<llama_token> jjml_cpp_string_to_tokens(
		const llama_vocab *vocab, char *u8_chars, int u8_size,
		jboolean add_special, jboolean parse_special) {
	// upper limit for the number of tokens
	int n_tokens = u8_size + 2 * add_special;
	std::vector<llama_token> tokens(n_tokens);
	n_tokens = llama_tokenize(vocab, u8_chars, u8_size, tokens.data(),
			tokens.size(), add_special, parse_special);
	if (n_tokens < 0) {
		tokens.resize(-n_tokens);
		int check = llama_tokenize(vocab, u8_chars, u8_size, tokens.data(),
				tokens.size(), add_special, parse_special);
		assert(check == -n_tokens && "Not the expected token count");
	} else {
		tokens.resize(n_tokens);
	}
	return tokens;
}

/*
 * UTF-8 from Java
 */

/** The input string's byte array MUST be encoded with standard UTF-8.*/
JNIEXPORT jintArray JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doTokenizeUtf8BytesAsArray(
		JNIEnv *env, jclass, jlong pointer, jbyteArray str, jint offset,
		jint length, jboolean addSpecial, jboolean parseSpecial) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		std::vector<llama_token> tokens;
		{
			argeo::jni::critical_array u8_arr(env, str, JNI_ABORT);
			char *u8_chars = u8_arr.as<char>() + offset;
			tokens = jjml_cpp_string_to_tokens(vocab, u8_chars, length,
					addSpecial, parseSpecial);
		}

		jintArray res = env->NewIntArray(tokens.size());
		env->SetIntArrayRegion(res, 0, tokens.size(),
				reinterpret_cast<jint*>(tokens.data()));
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jintArray JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doTokenizeUtf8AsArray(
		JNIEnv *env, jclass, jlong pointer, jobject u8Buf, jint offset,
		jint length, jboolean addSpecial, jboolean parseSpecial) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		// input
		void *u8_arr = env->GetDirectBufferAddress(u8Buf);
		if (u8_arr == NULL)
			throw std::invalid_argument("Input is not a direct buffer");
		assert(env->GetDirectBufferCapacity(u8Buf) >= offset + length);
		char *u8_chars = static_cast<char*>(u8_arr) + offset;

		std::vector<llama_token> tokens = jjml_cpp_string_to_tokens(vocab,
				u8_chars, length, addSpecial, parseSpecial);

		jintArray res = env->NewIntArray(tokens.size());
		env->SetIntArrayRegion(res, 0, tokens.size(),
				reinterpret_cast<jint*>(tokens.data()));

		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doTokenizeUtf8(
		JNIEnv *env, jclass, jlong pointer, jobject u8Buf, jint offset,
		jint length, jobject tokensBuf, jint pos, jint size,
		jboolean addSpecial, jboolean parseSpecial) {
	jint n_tokens = 0;
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		// input
		void *u8_arr = env->GetDirectBufferAddress(u8Buf);
		if (u8_arr == NULL)
			throw std::invalid_argument("Input is not a direct buffer");
		assert(env->GetDirectBufferCapacity(u8Buf) >= offset + length);
		char *u8_chars = static_cast<char*>(u8_arr) + offset;

		// output
		void *tokens_arr = env->GetDirectBufferAddress(tokensBuf);
		if (tokens_arr == NULL)
			throw std::invalid_argument("Output is not a direct buffer");
		llama_token *tokens = static_cast<llama_token*>(tokens_arr) + pos;

		n_tokens = llama_tokenize(vocab, u8_chars, length, tokens, size,
				addSpecial, parseSpecial);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
	return n_tokens;
}

JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doDeTokenizeArrayAsUtf8Bytes(
		JNIEnv *env, jclass, jlong pointer, jintArray tokenList, jint pos,
		jint size, jboolean removeSpecial, jboolean unparseSpecial) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		std::string text;
		{
			argeo::jni::critical_array tokens_arr(env, tokenList, JNI_ABORT);
			const llama_token *tokens = tokens_arr.as<const llama_token>()
					+ pos;
			text = jjml_tokens_to_cpp_string(vocab, tokens, size, removeSpecial,
					unparseSpecial);
		}

		jbyteArray res = env->NewByteArray(text.size());
		env->SetByteArrayRegion(res, 0, text.size(),
				reinterpret_cast<jbyte*>(text.data()));
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doDeTokenizeAsUtf8Bytes(
		JNIEnv *env, jclass, jlong pointer, jobject tokensBuf, jint pos,
		jint size, jboolean removeSpecial, jboolean unparseSpecial) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		void *tokens_arr = env->GetDirectBufferAddress(tokensBuf);
		if (tokens_arr == NULL)
			throw std::invalid_argument("Output is not a direct buffer");
		llama_token *tokens = static_cast<llama_token*>(tokens_arr) + pos;

		std::string text = jjml_tokens_to_cpp_string(vocab, tokens, size,
				removeSpecial, unparseSpecial);

		jbyteArray res = env->NewByteArray(text.size());
		env->SetByteArrayRegion(res, 0, text.size(),
				reinterpret_cast<jbyte*>(text.data()));
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppVocabulary_doDeTokenizeAsUtf8(
		JNIEnv *env, jclass, jlong pointer, jobject tokensBuf, jint pos,
		jint size, jobject u8Buf, jint offset, jint length,
		jboolean removeSpecial, jboolean unparseSpecial) {
	jint n_chars = 0;
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(pointer);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		// input
		void *tokens_arr = env->GetDirectBufferAddress(tokensBuf);
		if (tokens_arr == NULL)
			throw std::invalid_argument("Output is not a direct buffer");
		llama_token *tokens = static_cast<llama_token*>(tokens_arr) + pos;

		// output
		void *u8_arr = env->GetDirectBufferAddress(u8Buf);
		if (u8_arr == NULL)
			throw std::invalid_argument("Input is not a direct buffer");
		assert(env->GetDirectBufferCapacity(u8Buf) >= offset + length);
		char *u8_chars = static_cast<char*>(u8_arr) + offset;

		n_chars = llama_detokenize(vocab, tokens, size, u8_chars, length,
				removeSpecial, unparseSpecial);

//		if (n_chars < 0)
//			throw std::range_error(
//					"Output buffer capacity " + std::to_string(length)
//							+ " is too small for " + std::to_string(-n_chars)
//							+ " characters - " + __func__);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
	return n_chars;
}
