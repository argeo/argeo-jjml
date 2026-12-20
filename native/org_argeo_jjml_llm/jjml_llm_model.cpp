#include <stddef.h>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <llama.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_llm_LlamaCppModel.h" // IWYU pragma: keep
#include "org_argeo_jjml_llm_LlamaCppBackend.h" // IWYU pragma: keep

#include "org_argeo_jjml_llm_.h"

// CONSTANTS
static const size_t META_BUFFER_SIZE = 1024;

/*
 * PARAMETERS
 */
/** @brief Get model parameters from Java to native.*/
static void get_model_params(JNIEnv *env, jobject params,
		llama_model_params *mparams) {
	jclass clss = env->FindClass(JCLASS_MODEL_PARAMS.c_str());
	if (clss == nullptr)
		return;
	jmethodID nGpuLayersMid = env->GetMethodID(clss, "n_gpu_layers", "()I");
	if (nGpuLayersMid == nullptr) {
		env->DeleteLocalRef(clss);
		return;
	}
	mparams->n_gpu_layers = env->CallIntMethod(params, nGpuLayersMid);
	if (env->ExceptionCheck()) {
		env->DeleteLocalRef(clss);
		return;
	}
	jmethodID vocabOnlyMid = env->GetMethodID(clss, "vocab_only", "()Z");
	env->DeleteLocalRef(clss);
	if (vocabOnlyMid == nullptr)
		return;
	mparams->vocab_only = env->CallBooleanMethod(params, vocabOnlyMid);
	if (env->ExceptionCheck())
		return;
}

JNIEXPORT jobject JNICALL Java_org_argeo_jjml_llm_LlamaCppBackend_newModelParams(
		JNIEnv *env, jclass) {
	try {
		llama_model_params mparams = llama_model_default_params();

		jobject res = env->NewObject(
				argeo::jni::find_jclass(env, JCLASS_MODEL_PARAMS), //
				ModelParams__init, //
				mparams.n_gpu_layers, //
				mparams.vocab_only, //
				false, //
				false //
				);
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

/*
 * LIFECYCLE
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doInit(
		JNIEnv *env, jclass, jbyteArray localPath, jobject modelParams,
		jobject progressCallback) {
	// progress callback
	argeo::jni::java_callback progress_data = { };
	try {
		std::string path_model = argeo::jni::to_string(env, localPath);

		llama_model_params mparams = llama_model_default_params();
		get_model_params(env, modelParams, &mparams);

		if (progressCallback != nullptr) {
			progress_data.callback = env->NewGlobalRef(progressCallback);
			progress_data.method = DoublePredicate__test;
			env->GetJavaVM(&progress_data.jvm);
			mparams.progress_callback_user_data = &progress_data;

			mparams.progress_callback = [](float progress,
					void *user_data) -> bool {
				return argeo::jni::exec_boolean_callback(
						static_cast<argeo::jni::java_callback*>(user_data),
						static_cast<jdouble>(progress));
			};
		}

		ggml_backend_load_all();
		llama_model *model = llama_model_load_from_file(path_model.c_str(),
				mparams);
		if (!model)
			throw std::runtime_error("Cannot load model");

		// free callback global reference
		if (progress_data.callback != nullptr)
			env->DeleteGlobalRef(progress_data.callback);

		return (jlong) model;
	} catch (...) {
		// Clean up local JNI resources before throwing to Java
		if (progress_data.callback != nullptr)
			env->DeleteGlobalRef(progress_data.callback);
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		llama_model_free(model);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

/*
 * ACCESSORS
 */
JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetVocabularySize(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		const llama_vocab *vocab = llama_model_get_vocab(model);
		return llama_vocab_n_tokens(vocab);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetContextTrainingSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return llama_model_n_ctx_train(model);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetEmbeddingSize(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return llama_model_n_embd(model);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetLayerCount(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return llama_model_n_layer(model);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

/** Gather metadata keys or values. */
static jobjectArray jjml_lama_get_meta(JNIEnv *env, llama_model *model,
		std::function<int32_t(int32_t, char*, size_t)> supplier) {
	try {
		int32_t meta_count = llama_model_meta_count(model);

		// Cache FindClass before the loop for speed and stability
		jclass byte_array_class = env->FindClass("[B");
		jobjectArray res = env->NewObjectArray(meta_count, byte_array_class,
				nullptr);

		for (int32_t i = 0; i < meta_count; i++) {
			jbyteArray str = nullptr;
			try {
				char buf[META_BUFFER_SIZE];
				int32_t length = supplier(i, buf, META_BUFFER_SIZE);
				if (length == -1)
					throw std::runtime_error(
							"Cannot read model metadata " + std::to_string(i));

				std::string u8_res;
				if (length >= META_BUFFER_SIZE) {
					// Allocate buffer size + 1 to account for the null terminator
					size_t allocation_size = (size_t) length + 1;

					std::vector<char> big_buf(allocation_size);
					int32_t read_bytes = supplier(i, big_buf.data(),
							allocation_size);
					u8_res = std::string(big_buf.data(), read_bytes);
				} else {
					u8_res = std::string(buf, length);
				}

				str = env->NewByteArray(u8_res.length());
				env->SetByteArrayRegion(str, 0, u8_res.length(),
						(jbyte*) u8_res.c_str());
				env->SetObjectArrayElement(res, i, str);
			} catch (std::exception &ex) {
				// ignore
				std::cerr << "Cannot read metadata " << i << ": " << ex.what()
						<< ". Ignoring it." << std::endl;
			}

			// Clean up local reference to prevent JNI reference table overflow
			if (str != nullptr) {
				env->DeleteLocalRef(str);
			}
		}
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jobjectArray JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetMetadataKeys(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return jjml_lama_get_meta(env, model,
				[model](int32_t i, char *buf, size_t buf_size) {
					return llama_model_meta_key_by_index(model, i, buf,
							buf_size);
				});
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jobjectArray JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetMetadataValues(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return jjml_lama_get_meta(env, model,
				[model](int32_t i, char *buf, size_t buf_size) {
					return llama_model_meta_val_str_by_index(model, i, buf,
							buf_size);
				});
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetDescription(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		char buf[META_BUFFER_SIZE];
		int32_t length = llama_model_desc(model, buf, META_BUFFER_SIZE);
		if (length == -1)
			throw std::runtime_error("Cannot read model description ");
		std::string u8_res;
		if (length >= static_cast<int32_t>(META_BUFFER_SIZE)) {
			std::vector<char> big_buf(static_cast<size_t>(length) + 1);
			length = llama_model_desc(model, big_buf.data(), big_buf.size());
			u8_res = std::string(big_buf.data(), length);
		} else {
			u8_res = std::string(buf, length);
		}
		jbyteArray res = env->NewByteArray(u8_res.length());
		env->SetByteArrayRegion(res, 0, u8_res.length(),
				(jbyte*) u8_res.c_str());
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetModelSize(
		JNIEnv *env, jobject obj) {
	try {
		static_assert(sizeof(jlong) >= sizeof(uint64_t));
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		return llama_model_size(model);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jint JNICALL Java_org_argeo_jjml_llm_LlamaCppModel_doGetEndOfGenerationToken(
		JNIEnv *env, jobject obj) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, obj);
		const llama_vocab *vocab = llama_model_get_vocab(model);
		llama_token eot = llama_vocab_eot(vocab);
		return eot == -1 ? llama_vocab_eos(vocab) : eot;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}
