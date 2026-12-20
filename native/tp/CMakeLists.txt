#
# BUILD THIRD PARTY FROM SUBMODULES
#

if(GGML_BACKEND_DL)
set(BUILD_SHARED_LIBS ON)
endif()

set(TARGET_NATIVE_OUTPUT_GGML ${A2_OUTPUT}/lib/${TARGET_NATIVE_CATEGORY_PREFIX}/org.argeo.tp.ggml)
set(TARGET_NATIVE_OUTPUT_LLAMA ${TARGET_NATIVE_OUTPUT_GGML})

# All CPU variants backends take the default output directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)

if(MINGW)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
elseif(MSVC)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_GGML}>)
else()
endif()

if(NOT EXISTS ${GGML_LIBRARY})
	## multiple backends libraries
	if(NOT DEFINED GGML_BACKEND_DL AND NOT DEFINED GGML_NATIVE AND NOT DEFINED GGML_CPU_ALL_VARIANTS)
		set(GGML_BACKEND_DL ON)
		set(GGML_CPU_ALL_VARIANTS ON)
		set(GGML_NATIVE OFF)
		set(BUILD_SHARED_LIBS ON)
		message(STATUS "Enabling GGML_BACKEND_DL with all CPU variants by default")
	endif()

	# build locally
	if(JJML_FORCE_BUILD_LLAMA_GGML)
	add_subdirectory(llama.cpp/ggml)
	else() # default
	add_subdirectory(ggml)
	endif()
	message(STATUS "Build ggml locally from submodule native/tp/ggml") 
endif()


if(NOT EXISTS "${llama_LIBRARY}")
	set(LLAMA_STANDALONE ON)
	if(NOT LLAMA_BUILD_TOOLS)
		set(LLAMA_BUILD_COMMON ON)
		set(LLAMA_BUILD_TOOLS ON)
	endif()
	
	add_subdirectory(llama.cpp) # build locally
	
	if(MINGW)
		set_target_properties(llama PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_LLAMA})
		if(LLAMA_BUILD_TOOLS)
			set_target_properties(mtmd PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_LLAMA})
			if(TARGET llama-common)
				set_target_properties(llama-common PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_LLAMA})
			endif()
		endif()
	elseif(MSVC)
		set_target_properties(llama PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
		if(LLAMA_BUILD_TOOLS)
			set_target_properties(mtmd PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
			if(TARGET llama-common)
				set_target_properties(llama-common PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
			endif()
		endif()
	else()
		set_target_properties(llama PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_LLAMA})
		if(LLAMA_BUILD_TOOLS)
			set_target_properties(mtmd PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_LLAMA})
			if(TARGET llama-common)
				set_target_properties(llama-common PROPERTIES LIBRARY_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
			endif()
		endif()
	endif()
	if(LLAMA_BUILD_TOOLS)
		set_target_properties(llama-completion PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
		set_target_properties(llama-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
		set_target_properties(llama-mtmd-cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
		set_target_properties(llama-quantize PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_LLAMA}>)
	endif()
	message(STATUS "Build llama.cpp locally from submodule native/tp/llama.cpp") 
endif()

set(TARGET_NATIVE_OUTPUT_WHISPER ${TARGET_NATIVE_OUTPUT_GGML})
if(NOT EXISTS "${whisper_LIBRARY}")

	add_subdirectory(whisper.cpp) # build locally
	
	if(MINGW)
		set_target_properties(whisper PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_WHISPER})
	elseif(MSVC)
		set_target_properties(whisper PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_WHISPER}>)
	else()
		set_target_properties(whisper PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${TARGET_NATIVE_OUTPUT_WHISPER})
	endif()
	if(WHISPER_BUILD_EXAMPLES)
		set_target_properties(whisper-cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${TARGET_NATIVE_OUTPUT_WHISPER}>)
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

