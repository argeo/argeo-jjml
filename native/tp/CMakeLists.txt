#
# BUILD THIRD PARTY FROM SUBMODULES
#

if(GGML_BACKEND_DL)
	set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
endif()

if(${A2_INSTALL_MODE} STREQUAL "a2")
	set(TARGET_NATIVE_OUTPUT_GGML ${A2_OUTPUT}/lib/${TARGET_NATIVE_CATEGORY_PREFIX}/org.argeo.tp.ggml)
else()
	set(TARGET_NATIVE_OUTPUT_GGML ${CMAKE_BINARY_DIR})
endif()

# All CPU variants backends take the default output directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
if(MINGW OR MSVC)
	set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
endif()

if(NOT EXISTS "${GGML_LIBRARY}")
	## multiple backends libraries
	if(NOT DEFINED GGML_BACKEND_DL AND NOT DEFINED GGML_NATIVE AND NOT DEFINED GGML_CPU_ALL_VARIANTS)
		set(GGML_BACKEND_DL ON)
		set(GGML_CPU_ALL_VARIANTS ON)
		set(GGML_NATIVE OFF)
		set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
		message(STATUS "Enabling GGML_BACKEND_DL with all CPU variants by default")
	endif()

	# build locally
	if(JJML_FORCE_BUILD_LLAMA_GGML)
		add_subdirectory(llama.cpp/ggml)
	else() # default
		add_subdirectory(ggml)
	endif()
	if(NOT TARGET ggml::ggml)
		add_library(ggml::ggml ALIAS ggml)
	endif()
	if(NOT TARGET ggml::ggml-base)
		add_library(ggml::ggml-base ALIAS ggml-base)
	endif()
	message(STATUS "Build ggml locally from submodule native/tp/ggml")
endif()

if(NOT EXISTS "${llama_LIBRARY}")
	set(LLAMA_BUILD_MTMD ON)
	add_subdirectory(llama.cpp) # build locally

	foreach(_target IN ITEMS llama mtmd llama-common)
		if(TARGET ${_target})
			set_target_properties(${_target} PROPERTIES
				RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
				LIBRARY_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
			)
		endif()
	endforeach()
	foreach(_tool IN ITEMS llama-completion llama-bench llama-mtmd-cli llama-quantize)
		if(TARGET ${_tool})
			set_target_properties(${_tool} PROPERTIES
				RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
			)
		endif()
	endforeach()
	message(STATUS "Build llama.cpp locally from submodule native/tp/llama.cpp")
endif()

if(NOT EXISTS "${whisper_LIBRARY}")
	add_subdirectory(whisper.cpp) # build locally

	set_target_properties(whisper PROPERTIES
		RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
		LIBRARY_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
	)
	if(TARGET whisper-cli)
		set_target_properties(whisper-cli PROPERTIES
			RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>
		)
	endif()
	message(STATUS "Build whisper.cpp locally from submodule native/tp/whisper.cpp")
endif()

# Propagate third-party versions from built targets
if(NOT GGML_VERSION AND TARGET ggml)
	get_target_property(GGML_VERSION ggml VERSION)
	set(GGML_VERSION "${GGML_VERSION}" PARENT_SCOPE)
endif()
if(NOT LLAMA_VERSION AND TARGET llama)
	get_target_property(LLAMA_VERSION llama VERSION)
	set(LLAMA_VERSION "${LLAMA_VERSION}" PARENT_SCOPE)
endif()
if(NOT WHISPER_VERSION AND TARGET whisper)
	get_target_property(WHISPER_VERSION whisper VERSION)
	set(WHISPER_VERSION "${WHISPER_VERSION}" PARENT_SCOPE)
endif()

