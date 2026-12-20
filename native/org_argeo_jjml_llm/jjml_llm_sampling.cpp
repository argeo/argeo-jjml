#include <llama.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_llm_LlamaCppNativeSampler.h" // IWYU pragma: keep
#include "org_argeo_jjml_llm_LlamaCppSamplerChain.h" // IWYU pragma: keep
#include "org_argeo_jjml_llm_LlamaCppSamplers.h" // IWYU pragma: keep

#include "org_argeo_jjml_llm_.h"

/*
 * STANDARD SAMPLERS
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitGreedy(
		JNIEnv *env, jclass) {
	try {
		llama_sampler *smpl = llama_sampler_init_greedy();
		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitPenalties(
		JNIEnv *env, jclass, jint n_vocab, jint penalty_last_n,
		jfloat penalty_repeat, jfloat penalty_freq, jfloat penalty_present,
		jboolean penalize_nl, jboolean ignore_eos) {
	try {
		llama_sampler *smpl = llama_sampler_init_penalties(n_vocab,
				penalty_last_n, penalty_repeat, penalty_freq, penalty_present);
		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitTopK(
		JNIEnv *env, jclass, jint top_k) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_top_k(top_k));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitTopP(
		JNIEnv *env, jclass, jfloat top_p, jlong min_keep) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_top_p(top_p, min_keep));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitMinP(
		JNIEnv *env, jclass, jfloat min_p, jlong min_keep) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_min_p(min_p, min_keep));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitTypicalP(
		JNIEnv *env, jclass, jfloat typ_p, jlong min_keep) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_typical(typ_p,
				min_keep));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitTempExt(
		JNIEnv *env, jclass, jfloat temp, jfloat dynatemp_ext,
		jfloat dynatemp_exponent) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_temp_ext(temp,
				dynatemp_ext, dynatemp_exponent));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitTemp(
		JNIEnv *env, jclass, jfloat temp) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_temp(temp));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitDist__(
		JNIEnv *env, jclass) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_dist(
				LLAMA_DEFAULT_SEED));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitDist__I(
		JNIEnv *env, jclass, jint seed) {
	try {
		return reinterpret_cast<jlong>(llama_sampler_init_dist(seed));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitGrammar(
		JNIEnv *env, jclass, jobject modelObj, jbyteArray grammarStr,
		jbyteArray rootStr) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, modelObj);
		const llama_vocab *vocab = llama_model_get_vocab(model);

		std::string u8_grammar = argeo::jni::to_string(env, grammarStr);
		std::string u8_root = argeo::jni::to_string(env, rootStr);

		llama_sampler *smpl = llama_sampler_init_grammar(vocab, //
				u8_grammar.c_str(), u8_root.c_str());

		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

/*
 * JAVA SAMPLER
 */
struct jjml_llm_sampler_java {
	const jobject obj; //
	const jmethodID applyMethod; //
	const jmethodID acceptMethod; //
	const jmethodID resetMethod; //
	const char *name; //
	JavaVM *jvm; //
};

void jjml_llm_sampler_java_apply(struct llama_sampler *smpl,
		llama_token_data_array *cur_p) {
	const auto *ctx = static_cast<jjml_llm_sampler_java*>(smpl->ctx);
	JNIEnv *env;
	argeo::jni::load_thread_jnienv(ctx->jvm, &env);
	if (env->ExceptionCheck())
		return;

	jobject buf = env->NewDirectByteBuffer(cur_p->data,
			cur_p->size * sizeof(llama_token_data));
	if (buf == nullptr) {
		if (cur_p->selected < 0 && cur_p->size > 0)
			cur_p->selected = 0;
		return;
	}
	jlong selected = env->CallLongMethod(ctx->obj, ctx->applyMethod, buf,
			cur_p->size, cur_p->selected, cur_p->sorted);

	env->DeleteLocalRef(buf);

	if (env->ExceptionCheck()) {
		if (cur_p->selected < 0 && cur_p->size > 0)
			cur_p->selected = 0;
		return;
	}
	if (selected >= 0)
		cur_p->selected = static_cast<int64_t>(selected);
}

void jjml_llm_sampler_java_accept(struct llama_sampler *smpl,
		llama_token token) {
	const auto *ctx = static_cast<jjml_llm_sampler_java*>(smpl->ctx);
	JNIEnv *env;
	argeo::jni::load_thread_jnienv(ctx->jvm, &env);
	if (env->ExceptionCheck())
		return;

	env->CallVoidMethod(ctx->obj, ctx->acceptMethod, token);
}

void jjml_llm_sampler_java_reset(struct llama_sampler *smpl) {
	const auto *ctx = static_cast<jjml_llm_sampler_java*>(smpl->ctx);
	JNIEnv *env;
	argeo::jni::load_thread_jnienv(ctx->jvm, &env);
	if (env->ExceptionCheck())
		return;

	env->CallVoidMethod(ctx->obj, ctx->resetMethod);
}

void jjml_llm_sampler_java_free(struct llama_sampler *smpl) {
	const auto *ctx = static_cast<jjml_llm_sampler_java*>(smpl->ctx);
	JNIEnv *env;
	argeo::jni::load_thread_jnienv(ctx->jvm, &env);

	// TODO call a close method on the Java object?
	env->DeleteGlobalRef(ctx->obj);
	delete ctx;
}

static const char* jjml_llm_sampler_java_name(
		const struct llama_sampler *smpl) {
	const auto *ctx = static_cast<jjml_llm_sampler_java*>(smpl->ctx);
	return ctx->name;
}

static struct llama_sampler_i jjml_llm_sampler_java_i = {
/* .name   = */jjml_llm_sampler_java_name,
/* .accept = */jjml_llm_sampler_java_accept,
/* .apply  = */jjml_llm_sampler_java_apply,
/* .reset  = */jjml_llm_sampler_java_reset,
/* .clone  = */nullptr,
/* .free   = */jjml_llm_sampler_java_free, };

struct llama_sampler* jjml_llm_sampler_init_java(JNIEnv *env, jobject obj) {
	jjml_llm_sampler_java *ctx = new jjml_llm_sampler_java { env->NewGlobalRef(
			obj), //
	LlamaCppJavaSampler__apply, //
			LlamaCppJavaSampler__accept, //
			LlamaCppJavaSampler__reset, //
			"java" //
			};
	env->GetJavaVM(&ctx->jvm);
	return new llama_sampler {
	/* .iface = */&jjml_llm_sampler_java_i,
	/* .ctx   = */ctx, //
	};
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplers_doInitJavaSampler(
		JNIEnv *env, jclass, jobject javaSamplerObj) {
	try {
		return reinterpret_cast<jlong>(jjml_llm_sampler_init_java(env,
				javaSamplerObj));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

/*
 * SAMPLER CHAIN
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplerChain_doInit(
		JNIEnv *env, jclass) {
	try {
		auto sparams = llama_sampler_chain_default_params();
		llama_sampler *smpl = llama_sampler_chain_init(sparams);
		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplerChain_doAddSampler(
		JNIEnv *env, jobject obj, jobject child) {
	try {
		auto *chain = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		auto *smpl = argeo::jni::as_pointer<llama_sampler*>(env, child);
		llama_sampler_chain_add(chain, smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplerChain_doRemoveSampler(
		JNIEnv *env, jobject obj, jint index) {
	try {
		auto *chain = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		auto *smpl = llama_sampler_chain_remove(chain, index);
		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplerChain_doGetSampler(
		JNIEnv *env, jobject obj, jint index) {
	try {
		auto *chain = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		auto *smpl = llama_sampler_chain_get(chain, index);
		return reinterpret_cast<jlong>(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppSamplerChain_doGetSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *chain = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		return llama_sampler_chain_n(chain);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

/*
 * GENERIC SAMPLER
 */
JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppNativeSampler_doReset(
		JNIEnv *env, jobject obj) {
	try {
		auto *smpl = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		llama_sampler_reset(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppNativeSampler_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *smpl = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		llama_sampler_free(smpl);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppNativeSampler_doClone(
		JNIEnv *env, jobject obj) {
	try {
		auto *smpl = argeo::jni::as_pointer<llama_sampler*>(env, obj);
		auto *cloned = llama_sampler_clone(smpl);
		return reinterpret_cast<jlong>(cloned);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}
