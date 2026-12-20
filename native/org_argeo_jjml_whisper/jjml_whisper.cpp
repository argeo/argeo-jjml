#include <stdexcept>
#include <string>

#include <argeo/jni/argeo_jni.h>

#include <whisper.h>

#include "org_argeo_jjml_whisper_WhisperCppContext.h" // IWYU pragma: keep
#include "org_argeo_jjml_whisper_WhisperCppProcessor.h" // IWYU pragma: keep

/*
 * PROCESSOR
 */
JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_whisper_WhisperCppProcessor_doFull(
		JNIEnv *env, jclass, jlong contextPointer, jobject inputBuf,
		jint offset, jint length) {
	try {
		auto *ctx = argeo::jni::as_pointer<whisper_context*>(contextPointer);
		float *pcmf32 = static_cast<float*>(env->GetDirectBufferAddress(
				inputBuf));
		if (pcmf32 == nullptr)
			throw std::invalid_argument("Direct audio buffer address is null");

		whisper_full_params wparams = whisper_full_default_params(
				WHISPER_SAMPLING_GREEDY);
		wparams.single_segment = true;
		wparams.translate = false;

		int res_code = whisper_full(ctx, wparams, pcmf32 + offset, length);
		if (res_code != 0)
			throw std::runtime_error(
					"Failed to process audio with whisper (code "
							+ std::to_string(res_code) + ")");

		std::string full_text;
		const int n_segments = whisper_full_n_segments(ctx);
		for (int i = 0; i < n_segments; ++i) {
			const char *text = whisper_full_get_segment_text(ctx, i);
			if (text != nullptr)
				full_text.append(text);
		}

		jbyteArray res = env->NewByteArray(full_text.length());
		if (res == nullptr)
			return nullptr;

		if (!full_text.empty())
			env->SetByteArrayRegion(res, 0, full_text.length(),
					reinterpret_cast<const jbyte*>(full_text.data()));

		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}
/*
 * CONTEXT
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_whisper_WhisperCppContext_doInit(
		JNIEnv *env, jclass, jbyteArray path, jboolean useGpu,
		jboolean flashAttention) {
	try {
		struct whisper_context_params cparams =
				whisper_context_default_params();

		cparams.use_gpu = useGpu;
		cparams.flash_attn = flashAttention;

		std::string model_path = argeo::jni::to_string(env, path);

		struct whisper_context *ctx = whisper_init_from_file_with_params(
				model_path.c_str(), cparams);
		if (ctx == nullptr)
			throw std::runtime_error(
					"Failed to initialize whisper context from " + model_path);

		return reinterpret_cast<jlong>(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_whisper_WhisperCppContext_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *ctx = argeo::jni::as_pointer<whisper_context*>(env, obj);
		whisper_free(ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}
