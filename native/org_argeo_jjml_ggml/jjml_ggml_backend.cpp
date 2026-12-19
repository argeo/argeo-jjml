#include <string>

#ifdef GGML_BACKEND_DL
#include <ggml-backend.h>
#endif

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_ggml_GgmlBackend.h" // IWYU pragma: keep

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doLoadBackend(
		JNIEnv *env, jclass, jbyteArray path) {
	std::string p = argeo::jni::to_string(env, path);
#ifdef GGML_BACKEND_DL
	return reinterpret_cast<jlong>(ggml_backend_load(p.c_str()));
#else
	env->ThrowNew(UnsupportedOperationException(env),
			"Dynamic GGML backend loading is not enabled");
	return 0;
#endif
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_ggml_GgmlBackend_doLoadAllBackends(
		JNIEnv *env, jclass, jbyteArray basePath) {
	std::string search_path = argeo::jni::to_string(env, basePath);
#ifdef GGML_BACKEND_DL
	ggml_backend_load_all_from_path(search_path.c_str());
#else
	env->ThrowNew(UnsupportedOperationException(env),
			"Dynamic GGML backend loading is not enabled");
#endif
}
