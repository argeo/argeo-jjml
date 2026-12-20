#include <cassert>
#include <stdexcept>
#include <string>

#include <llama.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_llm_LlamaCppBackend.h" // IWYU pragma: keep
#include "org_argeo_jjml_llm_LlamaCppContext.h" // IWYU pragma: keep

#include "org_argeo_jjml_llm_.h"

/*
 * STATE
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetStateSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return static_cast<jlong>(llama_state_get_size(ctx));
		//return llama_get_state_size(ctx);// deprecated
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetStateDataAsBytes(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		size_t size = llama_state_get_size(ctx);
		jbyteArray res = env->NewByteArray(size);
		argeo::jni::critical_array dst(env, res, 0);
		size_t n_bytes = llama_state_get_data(ctx, dst.as<uint8_t>(), size);
		// TODO check n_bytes
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetStateData(
		JNIEnv *env, jobject obj, jobject buf, jint offset) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);

		size_t size = llama_state_get_size(ctx);
		void *dst = env->GetDirectBufferAddress(buf);
		if (dst == NULL)
			throw std::invalid_argument("Input is not a direct buffer");
		assert(env->GetDirectBufferCapacity(buf) >= offset + size);

		size_t n_bytes = llama_state_get_data(ctx,
				static_cast<uint8_t*>(dst) + offset, size);

		return n_bytes;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doSetStateDataBytes(
		JNIEnv *env, jobject obj, jbyteArray arr, jint offset, jint length) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		argeo::jni::critical_array src(env, arr, JNI_ABORT);
		size_t n_bytes = llama_state_set_data(ctx,
				src.as<const uint8_t>() + offset, length);
		// TODO check n_bytes
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doSetStateData(
		JNIEnv *env, jobject obj, jobject buf, jint offset, jint length) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);

		void *src = env->GetDirectBufferAddress(buf);
		if (src == NULL)
			throw std::invalid_argument("Input is not a direct buffer");

		size_t n_bytes = llama_state_set_data(ctx,
				static_cast<uint8_t*>(src) + offset, length);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doSaveStateFile(
		JNIEnv *env, jobject obj, jbyteArray path, jobject buf, jint offset,
		jint length) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		std::string p = argeo::jni::to_string(env, path);

		void *tokens_arr = env->GetDirectBufferAddress(buf);
		if (tokens_arr == NULL)
			throw std::invalid_argument("Input is not a direct buffer");
		assert(env->GetDirectBufferCapacity(buf) >= offset + length);

		auto *tokens = static_cast<const llama_token*>(tokens_arr) + offset;
		llama_state_save_file(ctx, p.c_str(), tokens, length);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doLoadStateFile(
		JNIEnv *env, jobject obj, jbyteArray path, jobject buf, jint offset) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		std::string p = argeo::jni::to_string(env, path);

		void *tokens_arr = env->GetDirectBufferAddress(buf);
		if (tokens_arr == NULL)
			throw std::invalid_argument("Input is not a direct buffer");

		size_t capacity = env->GetDirectBufferCapacity(buf) - offset;
		auto *tokens = static_cast<llama_token*>(tokens_arr) + offset;
		size_t n_token_count = 0;
		llama_state_load_file(ctx, p.c_str(), tokens, capacity, &n_token_count);
		return n_token_count;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

/*
 * PARAMETERS
 */
static jint get_int_param(JNIEnv *env, jclass clss, jobject params,
		const char *name) {
	if (env->ExceptionCheck())
		return 0;
	jmethodID mid = env->GetMethodID(clss, name, "()I");
	if (mid == nullptr)
		return 0;
	jint val = env->CallIntMethod(params, mid);
	if (env->ExceptionCheck())
		return 0;
	return val;
}

static jboolean get_boolean_param(JNIEnv *env, jclass clss, jobject params,
		const char *name) {
	if (env->ExceptionCheck())
		return JNI_FALSE;
	jmethodID mid = env->GetMethodID(clss, name, "()Z");
	if (mid == nullptr)
		return JNI_FALSE;
	jboolean val = env->CallBooleanMethod(params, mid);
	if (env->ExceptionCheck())
		return JNI_FALSE;
	return val;
}

/** @brief Get context parameters from Java to native.*/
static void get_context_params(JNIEnv *env, jobject params,
		llama_context_params *ctx_params) {
	jclass clss = env->FindClass(JCLASS_CONTEXT_PARAMS.c_str());
	if (clss == nullptr)
		return;

	// integers
	ctx_params->n_ctx = get_int_param(env, clss, params, "n_ctx");
	ctx_params->n_batch = get_int_param(env, clss, params, "n_batch");
	ctx_params->n_ubatch = get_int_param(env, clss, params, "n_ubatch");
	ctx_params->n_seq_max = get_int_param(env, clss, params, "n_seq_max");
	ctx_params->n_threads = get_int_param(env, clss, params, "n_threads");
	ctx_params->n_threads_batch = get_int_param(env, clss, params,
			"n_threads_batch");

	// enums
	jint pooling_type = get_int_param(env, clss, params, "pooling_type");
	jint type_k = get_int_param(env, clss, params, "type_k");
	jint type_v = get_int_param(env, clss, params, "type_v");

	// booleans
	ctx_params->embeddings = get_boolean_param(env, clss, params, "embeddings");
	ctx_params->offload_kqv = get_boolean_param(env, clss, params,
			"offload_kqv");
	ctx_params->kv_unified = get_boolean_param(env, clss, params, "kv_unified");

	env->DeleteLocalRef(clss);
	if (env->ExceptionCheck())
		return;

	switch (pooling_type) {
	case LLAMA_POOLING_TYPE_UNSPECIFIED:
		ctx_params->pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
		break;
	case LLAMA_POOLING_TYPE_NONE:
		ctx_params->pooling_type = LLAMA_POOLING_TYPE_NONE;
		break;
	case LLAMA_POOLING_TYPE_MEAN:
		ctx_params->pooling_type = LLAMA_POOLING_TYPE_MEAN;
		break;
	case LLAMA_POOLING_TYPE_CLS:
		ctx_params->pooling_type = LLAMA_POOLING_TYPE_CLS;
		break;
	case LLAMA_POOLING_TYPE_LAST:
		ctx_params->pooling_type = LLAMA_POOLING_TYPE_LAST;
		break;
	default:
		assert(!"Invalid pooling type value");
		break;
	}

	// TODO support more types
	switch (type_k) {
	case GGML_TYPE_F16:
		ctx_params->type_k = GGML_TYPE_F16;
		break;
	case GGML_TYPE_Q4_0:
		ctx_params->type_k = GGML_TYPE_Q4_0;
		break;
	case GGML_TYPE_Q8_0:
		ctx_params->type_k = GGML_TYPE_Q8_0;
		break;
	default:
		assert(!"Unsupported type_k type value");
		break;
	}

	switch (type_v) {
	case GGML_TYPE_F16:
		ctx_params->type_v = GGML_TYPE_F16;
		break;
	case GGML_TYPE_Q4_0:
		ctx_params->type_v = GGML_TYPE_Q4_0;
		break;
	case GGML_TYPE_Q8_0:
		ctx_params->type_v = GGML_TYPE_Q8_0;
		break;
	default:
		assert(!"Unsupported type_v type value");
		break;
	}
}

JNIEXPORT jobject JNICALL Java_org_argeo_jjml_llm_LlamaCppBackend_newContextParams(
		JNIEnv *env, jclass) {
	try {
		llama_context_params ctx_params = llama_context_default_params();
		jobject res = env->NewObject(
				argeo::jni::find_jclass(env, JCLASS_CONTEXT_PARAMS), //
				ContextParams__init, //
				ctx_params.n_ctx, //
				ctx_params.n_batch, //
				ctx_params.n_ubatch, //
				ctx_params.n_seq_max, //
				ctx_params.n_threads, //
				ctx_params.n_threads_batch, //
				ctx_params.rope_scaling_type, //
				ctx_params.pooling_type, //
				ctx_params.attention_type, //
				ctx_params.rope_freq_base, //
				ctx_params.rope_freq_scale, //
				ctx_params.yarn_ext_factor, //
				ctx_params.yarn_attn_factor, //
				ctx_params.yarn_beta_fast, //
				ctx_params.yarn_beta_slow, //
				ctx_params.yarn_orig_ctx, //
				-1.0f, //
				ctx_params.type_k, //
				ctx_params.type_v, //
				ctx_params.embeddings, //
				ctx_params.offload_kqv, //
				false, //
				ctx_params.no_perf, //
				ctx_params.op_offload, //
				ctx_params.swa_full, //
				ctx_params.kv_unified //
				);
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

/*
 * LIFECYCLE
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doInit(
		JNIEnv *env, jclass, jobject modelObj, jobject contextParams) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, modelObj);

		llama_context_params ctx_params = llama_context_default_params();
		get_context_params(env, contextParams, &ctx_params);
		assert(ctx_params.n_threads >= 1);
		assert(ctx_params.n_threads_batch >= 1);

		llama_context *ctx = llama_init_from_model(model, ctx_params);
		if (ctx == nullptr)
			throw std::runtime_error("Failed to create llama.cpp context");

		return reinterpret_cast<jlong>(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doAttachThreadpool(
		JNIEnv *env, jobject obj, jlong threadpoolPointer,
		jlong threadpoolBatchPointer) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		auto *tp = argeo::jni::as_pointer<ggml_threadpool*>(threadpoolPointer);
		auto *tp_batch = argeo::jni::as_pointer<ggml_threadpool*>(
				threadpoolBatchPointer);
		llama_attach_threadpool(ctx, tp, tp_batch);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);

		llama_detach_threadpool(ctx);
		llama_free(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

/*
 * ACCESSORS
 */
JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetPoolingType(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_pooling_type(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetContextSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_ctx(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetBatchSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_batch(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetPhysicalBatchSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_ubatch(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetMaxSequenceCount(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_seq_max(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetThreadCount(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_threads(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppContext_doGetBatchThreadCount(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(env, obj);
		return llama_n_threads_batch(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}
