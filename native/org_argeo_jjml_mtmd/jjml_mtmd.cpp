#include <stdexcept>
#include <string>
#include <vector>

#include <argeo/jni/argeo_jni.h>

#include <mtmd.h>

#include "org_argeo_jjml_mtmd_MtmdBackend.h" // IWYU pragma: keep
#include "org_argeo_jjml_mtmd_MtmdContext.h" // IWYU pragma: keep
#include "org_argeo_jjml_mtmd_MtmdProcessor.h" // IWYU pragma: keep
#include "org_argeo_jjml_mtmd_MtmdBitmap.h" // IWYU pragma: keep
#include "org_argeo_jjml_mtmd_MtmdImageBitmap.h" // IWYU pragma: keep

#include "jjml_llm.h"
#include "jjml_mtmd.h"

/*
 * PROCESSOR
 */
JNIEXPORT jintArray JNICALL Java_org_argeo_jjml_mtmd_MtmdProcessor_doSingleTurn(
		JNIEnv *env, jclass, jlong contextPointer, jlong samplerChainPointer,
		jlong mtmdContextPointer, jbyteArray promptStr,
		jobjectArray bitmapsArr) {
	try {
		auto *ctx = argeo::jni::as_pointer<llama_context*>(contextPointer);
		const llama_model *model = llama_get_model(ctx);
		const llama_vocab *vocab = llama_model_get_vocab(model);
		auto *smpl = argeo::jni::as_pointer<llama_sampler*>(
				samplerChainPointer);
		auto *mtmd_ctx = argeo::jni::as_pointer<mtmd_context*>(
				mtmdContextPointer);

		std::string prompt = argeo::jni::to_string(env, promptStr);

		mtmd_input_text text;
		text.text = prompt.c_str();
		text.text_len = prompt.length();
		text.add_special = true;
		text.parse_special = true;

		size_t n_bitmaps = env->GetArrayLength(bitmapsArr);
		std::vector<const mtmd_bitmap*> bitmaps(n_bitmaps);
		for (size_t i = 0; i < n_bitmaps; i++) {
			jobject bitmapObj = env->GetObjectArrayElement(bitmapsArr, i);
			mtmd_bitmap *bitmap = argeo::jni::as_pointer<mtmd_bitmap*>(env,
					bitmapObj);
			env->DeleteLocalRef(bitmapObj);
			if (env->ExceptionCheck())
				return nullptr;
			bitmaps[i] = bitmap;
		}

		// Tokenize
		mtmd::input_chunks_ptr input_chunks(mtmd_input_chunks_init());
		int tokenize_res = mtmd_tokenize(mtmd_ctx, input_chunks.get(), &text,
				bitmaps.data(), n_bitmaps);
		if (tokenize_res == 1)
			throw std::invalid_argument(
					"Number of bitmaps does not match number of markers in prompt");
		if (tokenize_res != 0)
			throw std::runtime_error(
					"Failed to tokenize MTMD input (code "
							+ std::to_string(tokenize_res) + ")");

		// Evaluate
		// FIXME deal with position properly
		llama_pos n_past = 0;
		// FIXME get n_batch from parameters
		int32_t n_batch = 256;

		llama_pos new_n_past = 0;
		int32_t eval_res = jjml_mtmd_eval_chunks(mtmd_ctx, ctx,
				input_chunks.get(), n_past, 0, n_batch, true, &new_n_past);
		if (eval_res != 0)
			throw std::runtime_error(
					"Failed to evaluate MTMD chunks (code "
							+ std::to_string(eval_res) + ")");

		n_past = new_n_past;

		// Generate response
		jjml_batch_guard batch_guard(1, 0, 1);
		llama_batch &batch = batch_guard.batch;
		int n_predict = 1000; // FIXME
		std::vector<llama_token> generated_tokens;
		for (int i = 0; i < n_predict; i++) {
			llama_token token_id = llama_sampler_sample(smpl, ctx, -1);
			if (env->ExceptionCheck())
				return nullptr;
			generated_tokens.push_back(token_id);

			if (llama_vocab_is_eog(vocab, token_id))
				break;

			jjml_mtmd_batch_clear(batch);
			jjml_mtmd_batch_add(batch, token_id, n_past++, { 0 }, true);
			int32_t decode_res = llama_decode(ctx, batch);
			if (decode_res != 0)
				throw std::runtime_error(
						"Failed to decode token (code "
								+ std::to_string(decode_res) + ")");
		}

		jintArray res = env->NewIntArray(generated_tokens.size());
		if (res == nullptr)
			return nullptr;

		if (!generated_tokens.empty())
			env->SetIntArrayRegion(res, 0, generated_tokens.size(),
					reinterpret_cast<const jint*>(generated_tokens.data()));

		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

/*
 * CONTEXT
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_mtmd_MtmdContext_doInit(JNIEnv *env,
		jclass, jobject modelObj, jbyteArray path, jboolean useGpu,
		jint threads) {
	try {
		auto *model = argeo::jni::as_pointer<llama_model*>(env, modelObj);

		std::string mmproj_path = argeo::jni::to_string(env, path);
		mtmd_context_params mparams = mtmd_context_params_default();
		mparams.use_gpu = useGpu;
		mparams.print_timings = true;
		mparams.n_threads = threads;
		mtmd_context *mtmd_ctx = mtmd_init_from_file(mmproj_path.c_str(), model,
				mparams);
		if (mtmd_ctx == nullptr)
			throw std::runtime_error(
					"Failed to initialize MTMD context from " + mmproj_path);

		return reinterpret_cast<jlong>(mtmd_ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_mtmd_MtmdContext_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *mtmd_ctx = argeo::jni::as_pointer<mtmd_context*>(env, obj);
		mtmd_free(mtmd_ctx);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

/*
 * BITMAP
 */
JNIEXPORT jlong JNICALL Java_org_argeo_jjml_mtmd_MtmdImageBitmap_doInit(
		JNIEnv *env, jclass, jobject inputBuf, jint width, jint height) {
	try {
		const unsigned char *data =
				static_cast<const unsigned char*>(env->GetDirectBufferAddress(
						inputBuf));
		mtmd_bitmap *bitmap = mtmd_bitmap_init(width, height, data);
		return (jlong) bitmap;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_mtmd_MtmdImageBitmap_doInitFromBytes(
		JNIEnv *env, jclass, jbyteArray bytes, jint offset, jint width,
		jint height) {
	try {
		argeo::jni::critical_array arr(env, bytes, JNI_ABORT);
		const unsigned char *data = arr.as<const unsigned char>() + offset;
		mtmd_bitmap *bitmap = mtmd_bitmap_init(width, height, data);

		return (jlong) bitmap;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_mtmd_MtmdBitmap_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *bitmap = argeo::jni::as_pointer<mtmd_bitmap*>(env, obj);
		mtmd_bitmap_free(bitmap);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}

/*
 * BACKEND
 */
JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_mtmd_MtmdBackend_doGetDefaultMarker(
		JNIEnv *env, jclass) {
	try {
		// TODO Factorize
		const char *text = mtmd_default_marker();
		std::string str(text);
		jbyteArray res = env->NewByteArray(str.length());
		if (!str.empty())
			env->SetByteArrayRegion(res, 0, str.length(),
					reinterpret_cast<const jbyte*>(str.data()));
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}
