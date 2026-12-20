#include <cassert>
#include <cstring>
#include <string>

#include <ggml-backend.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_ggml_GgmlBackend.h" // IWYU pragma: keep

JNIEXPORT jboolean JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doIsDynamicLoadingEnabled(
		JNIEnv*, jclass) {
#ifdef GGML_BACKEND_DL
	return JNI_TRUE;
#else
	return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doLoadBackend(
		JNIEnv *env, jclass, jbyteArray path) {
#ifdef GGML_BACKEND_DL
	try {
		std::string p = argeo::jni::to_string(env, path);
		return reinterpret_cast<jlong>(ggml_backend_load(p.c_str()));
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
#else
	env->ThrowNew(UnsupportedOperationException(env),
			"Dynamic GGML backend loading is not enabled");
	return 0;
#endif
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doLoadAllBackends(
		JNIEnv *env, jclass, jbyteArray basePath) {
#ifdef GGML_BACKEND_DL
	try {
		if (basePath == nullptr) {
			ggml_backend_load_all();
			return;
		}

		std::string search_path = argeo::jni::to_string(env, basePath);
		ggml_backend_load_all_from_path(search_path.c_str());
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
#else
	env->ThrowNew(UnsupportedOperationException(env),
			"Dynamic GGML backend loading is not enabled");
#endif
}

JNIEXPORT jlongArray JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doGetRegisteredBackends(
		JNIEnv *env, jclass) {
	try {
		size_t count = ggml_backend_reg_count();
		jlongArray res = env->NewLongArray(static_cast<jsize>(count));
		if (res == nullptr || count == 0)
			return res;

		argeo::jni::array_elements dst(env, res, 0);
		for (size_t i = 0; i < count; ++i)
			dst[static_cast<jsize>(i)] = reinterpret_cast<jlong>(
					ggml_backend_reg_get(i));

		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}

JNIEXPORT jbyteArray JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doGetBackendName(
		JNIEnv *env, jclass, jlong backendPointer) {
	try {
		ggml_backend_reg_t reg = argeo::jni::as_pointer<ggml_backend_reg_t>(
				backendPointer);
		assert(reg != nullptr);

		const char *name = ggml_backend_reg_name(reg);
		if (name == nullptr)
			return nullptr;

		jsize len = static_cast<jsize>(std::strlen(name));
		jbyteArray res = env->NewByteArray(len);
		if (res == nullptr || len == 0)
			return res;

		env->SetByteArrayRegion(res, 0, len,
				reinterpret_cast<const jbyte*>(name));
		return res;
	} catch (...) {
		return argeo::jni::throw_to_java(env);
	}
}
