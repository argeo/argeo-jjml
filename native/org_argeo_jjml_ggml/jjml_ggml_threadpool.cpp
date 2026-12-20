#include <cassert>
#include <stdexcept>

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <argeo/jni/argeo_jni.h>

#include "org_argeo_jjml_ggml_GgmlThreadPool.h" // IWYU pragma: keep

static ggml_backend_reg_t jjml_ggml_cpu_reg() {
	ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(
			GGML_BACKEND_DEVICE_TYPE_CPU);
	if (cpu_dev == nullptr)
		return nullptr;

	return ggml_backend_dev_backend_reg(cpu_dev);
}

JNIEXPORT jboolean JNICALL Java_org_argeo_jjml_ggml_GgmlThreadPool_doIsSupported(
		JNIEnv *env, jclass) {
	try {
		ggml_backend_reg_t reg = jjml_ggml_cpu_reg();
		if (reg == nullptr)
			return JNI_FALSE;

		void *new_fn = ggml_backend_reg_get_proc_address(reg,
				"ggml_threadpool_new");
		void *free_fn = ggml_backend_reg_get_proc_address(reg,
				"ggml_threadpool_free");
		return (new_fn != nullptr && free_fn != nullptr) ?
				JNI_TRUE : JNI_FALSE;
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return JNI_FALSE;
	}
}

JNIEXPORT jlong JNICALL Java_org_argeo_jjml_ggml_GgmlThreadPool_doInit(
		JNIEnv *env, jclass, jint nThreads, jboolean paused) {
	try {
		assert(nThreads >= 1);

		ggml_backend_reg_t reg = jjml_ggml_cpu_reg();
		if (reg == nullptr)
			throw std::runtime_error("GGML CPU backend is not available");
		auto *ggml_threadpool_new_fn =
				(decltype(ggml_threadpool_new)*) ggml_backend_reg_get_proc_address(
						reg, "ggml_threadpool_new");
		if (ggml_threadpool_new_fn == nullptr)
			throw std::runtime_error(
					"ggml_threadpool_new is not supported by CPU backend");

		ggml_threadpool_params tpp = ggml_threadpool_params_default(nThreads);
		tpp.paused = paused == JNI_TRUE;
		ggml_threadpool *tp = ggml_threadpool_new_fn(&tpp);
		if (tp == nullptr)
			throw std::runtime_error("Failed to create GGML thread pool");

		return reinterpret_cast<jlong>(tp);
	} catch (...) {
		argeo::jni::throw_to_java(env);
		return 0;
	}
}

JNIEXPORT void JNICALL Java_org_argeo_jjml_ggml_GgmlThreadPool_doDestroy(
		JNIEnv *env, jobject obj) {
	try {
		auto *tp = argeo::jni::as_pointer<ggml_threadpool*>(env, obj);
		ggml_backend_reg_t reg = jjml_ggml_cpu_reg();
		if (tp == nullptr || reg == nullptr)
			return;

		auto *ggml_threadpool_free_fn =
				(decltype(ggml_threadpool_free)*) ggml_backend_reg_get_proc_address(
						reg, "ggml_threadpool_free");
		if (ggml_threadpool_free_fn != nullptr)
			ggml_threadpool_free_fn(tp);
	} catch (...) {
		argeo::jni::throw_to_java(env);
	}
}
