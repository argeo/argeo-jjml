#
# OPTIONS
#
option(JJML_FORCE_BUILD_TP "Force build of reference third-party submodules even if they are available on the system")
option(JJML_DO_NOT_BUILD_TP "Fail if third-party libraries are not found, instead of building them from the reference submodules")
option(JJML_JDK_TP "Use third-party environment provided by a ggml-instrumented JDK (useful for Windows)")

#
# THIRD PARTY DETECTION
#
#set(CMAKE_FIND_DEBUG_MODE ON)

if(NOT JJML_FORCE_BUILD_TP)

if(JJML_JDK_TP) # Use environment provided by a ggml-instrumented JDK
	set(CMAKE_LIBRARY_PATH ${JAVA_HOME}/bin ${JAVA_HOME}/lib)
	include_directories(${JAVA_HOME}/include SYSTEM)
endif()

# look for llama.cpp via CMake configs (preferred)
find_package(ggml QUIET)
find_package(llama QUIET)
find_package(whisper QUIET)

if(whisper_FOUND)
	message(STATUS "Found whisper packages: ${whisper_LIBRARY} ${GGML_LIBRARY} ${GGML_BASE_LIBRARY}")
endif()

if(llama_FOUND)
	find_library(mtmd_LIBRARY mtmd HINTS ${LLAMA_LIB_DIR})
	if(mtmd_LIBRARY AND NOT TARGET mtmd)
		add_library(mtmd UNKNOWN IMPORTED)
		set_target_properties(mtmd
			PROPERTIES
				INTERFACE_INCLUDE_DIRECTORIES "${LLAMA_INCLUDE_DIR}"
				INTERFACE_LINK_LIBRARIES "ggml::ggml;ggml::ggml-base;llama"
				IMPORTED_LINK_INTERFACE_LANGUAGES "CXX"
				IMPORTED_LOCATION "${mtmd_LIBRARY}"
				POSITION_INDEPENDENT_CODE ON)
	endif()
	message(STATUS "Found llama.cpp and ggml packages: ${llama_LIBRARY} ${mtmd_LIBRARY} ${GGML_LIBRARY} ${GGML_BASE_LIBRARY}")
endif()

endif() # JJML_FORCE_BUILD_TP

if(EXISTS "${GGML_LIBRARY}" AND EXISTS "${llama_LIBRARY}" AND EXISTS "${mtmd_LIBRARY}" AND EXISTS "${whisper_LIBRARY}")
	message(STATUS "Build will only use system libraries.")
else()
	if(NOT JJML_DO_NOT_BUILD_TP)
		# Build reference third-party components if needed
		add_subdirectory(tp)
	else()
		message(FATAL_ERROR "Not all system libraries were found and build of third-party components is disabled.")
	endif()
endif()

message(STATUS "GGML_VERSION=${GGML_VERSION} LLAMA_VERSION=${LLAMA_VERSION} WHISPER_VERSION=${WHISPER_VERSION}")
file(WRITE "${CMAKE_BINARY_DIR}/versions.mk"
	"GGML_VERSION=${GGML_VERSION}\n"
	"LLAMA_VERSION=${LLAMA_VERSION}\n"
	"WHISPER_VERSION=${WHISPER_VERSION}\n"
)

#
# JJML NATIVE BUILD
#
if(GGML_BACKEND_DL)
	message(STATUS "Build JNI libraries with support for dynamic ggml backends") 
endif()

# Force ISO C++
if (MSVC)
add_compile_options(/permissive-)
else()
add_compile_options(-pedantic-errors)
endif()

# JNI shared libraries
add_subdirectory(org_argeo_jjml_ggml)
add_subdirectory(org_argeo_jjml_llm)

add_subdirectory(org_argeo_jjml_mtmd)

add_subdirectory(org_argeo_jjml_whisper)

                     