#!/usr/bin/env bash
# Systematic build & test matrix across install modes (default vs a2)
# and third-party dependency setups (system packages vs local native/tp/).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
A2_BUILD_DIR="$(cd "$REPO_DIR/.." && pwd -P)/output/argeo-jjml"
A2_OUTPUT_DIR="$(cd "$REPO_DIR/.." && pwd -P)/output/a2"
DEFAULT_BUILD_DIR="$REPO_DIR/build"
ARCH="$(uname -m)"

JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/default-java}"
GGML_VULKAN="${GGML_VULKAN:-ON}"
LLM_MODELS="${LLM_MODELS:-ggml-org/Qwen3.5-4B-GGUF:Q8_0 ggml-org/Ministral-3-3B-Reasoning-2512-GGUF:Q8_0}"
WHISPER_MODEL="${WHISPER_MODEL:-}"

ALL_COMBOS=(
	default-sys
	a2-sys
	a2-tp-dl
	a2-tp-standalone
	a2-tp-native
	default-tp
)

CTESTS_ONLY=0
SELECTED=()

usage() {
	cat <<EOF
Usage: $(basename "$0") [OPTIONS] [COMBO...]

Run systematic CMake build and test combinations.

Options:
  --ctests-only   Run only offline CTests (skip Whisper/LLM/MTMD model tests)
  --list          List available combination names and exit
  -h, --help      Show this help

Environment variables:
  JAVA_HOME       JDK path (default: /usr/lib/jvm/default-java)
  GGML_VULKAN     Enable Vulkan for local TP builds (default: ON)
  LLM_MODELS      Space-separated HF model specs for LLM & MTMD tests
  WHISPER_MODEL   Optional whisper model path (empty = default)

Combinations:
  ${ALL_COMBOS[*]}
EOF
}

while [ $# -gt 0 ]; do
	case "$1" in
		--ctests-only) CTESTS_ONLY=1 ;;
		--list) printf '%s\n' "${ALL_COMBOS[@]}"; exit 0 ;;
		-h|--help) usage; exit 0 ;;
		-*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
		*) SELECTED+=("$1") ;;
	esac
	shift
done

if [ ${#SELECTED[@]} -eq 0 ]; then
	SELECTED=("${ALL_COMBOS[@]}")
fi

sdk_mk_mtime() {
	if [ -f "$REPO_DIR/sdk.mk" ]; then
		stat -c %Y "$REPO_DIR/sdk.mk"
	else
		echo "missing"
	fi
}

run_java_test() {
	local mode="$1"
	local build_dir="$2"
	shift 2

	local lib_path mod_path
	if [ "$mode" = "a2" ]; then
		lib_path="$A2_OUTPUT_DIR/lib/${ARCH}-linux-gnu"
		mod_path="$A2_OUTPUT_DIR/lib/org.argeo.jjml:$build_dir"
	else
		lib_path="$build_dir"
		mod_path="$build_dir"
	fi

	(cd "$REPO_DIR/sdk" && LD_LIBRARY_PATH="$lib_path" \
		"$JAVA_HOME/bin/java" -ea -Xcheck:jni \
		-Djava.util.logging.config.file=logging-tests.properties \
		-Djava.library.path="$lib_path" \
		--module-path "$mod_path" \
		"$@")
}

run_suites() {
	local mode="$1"
	local build_dir="$2"

	ctest --test-dir "$build_dir" --output-on-failure

	if [ "$CTESTS_ONLY" -eq 1 ]; then
		return 0
	fi

	if [ -n "$WHISPER_MODEL" ]; then
		run_java_test "$mode" "$build_dir" --module argeo.jjml.sdk/tests.whisper.AllWhisperTests "$WHISPER_MODEL"
	else
		run_java_test "$mode" "$build_dir" --module argeo.jjml.sdk/tests.whisper.AllWhisperTests
	fi

	for model in $LLM_MODELS; do
		run_java_test "$mode" "$build_dir" --module argeo.jjml.sdk/tests.llm.AllLlmTests "$model"
		run_java_test "$mode" "$build_dir" --module argeo.jjml.sdk/tests.mtmd.AllMtmdTests "$model"
	done
}

run_combo() {
	local combo="$1"
	local t_before t_after

	case "$combo" in
		default-sys)
			rm -rf "$DEFAULT_BUILD_DIR"
			t_before="$(sdk_mk_mtime)"
			cmake -S "$REPO_DIR" -B "$DEFAULT_BUILD_DIR" \
				-DJAVA_HOME="$JAVA_HOME" \
				-DJJML_DO_NOT_BUILD_TP=ON
			t_after="$(sdk_mk_mtime)"
			[ "$t_before" = "$t_after" ] || { echo "ERROR: default mode modified sdk.mk" >&2; return 1; }
			cmake --build "$DEFAULT_BUILD_DIR" -j "$(nproc)"
			run_suites default "$DEFAULT_BUILD_DIR"
			rm -rf "$DEFAULT_BUILD_DIR"
			;;
		a2-sys)
			(cd "$REPO_DIR" && make -f tooling.mk clean-local all JAVA_HOME="$JAVA_HOME")
			run_suites a2 "$A2_BUILD_DIR"
			;;
		a2-tp-dl)
			(cd "$REPO_DIR" && make -f tooling.mk clean-local rebuild-force-tp \
				JAVA_HOME="$JAVA_HOME" GGML_VULKAN="$GGML_VULKAN")
			run_suites a2 "$A2_BUILD_DIR"
			;;
		a2-tp-standalone)
			(cd "$REPO_DIR" && make -f tooling.mk clean-local rebuild-force-tp \
				JAVA_HOME="$JAVA_HOME" GGML_VULKAN="$GGML_VULKAN" LLAMA_BUILD_TOOLS=OFF)
			run_suites a2 "$A2_BUILD_DIR"
			;;
		a2-tp-native)
			(cd "$REPO_DIR" && make -f tooling.mk clean-local rebuild-force-tp \
				JAVA_HOME="$JAVA_HOME" GGML_VULKAN="$GGML_VULKAN" GGML_NATIVE=ON)
			run_suites a2 "$A2_BUILD_DIR"
			;;
		default-tp)
			rm -rf "$DEFAULT_BUILD_DIR"
			t_before="$(sdk_mk_mtime)"
			cmake -S "$REPO_DIR" -B "$DEFAULT_BUILD_DIR" \
				-DJAVA_HOME="$JAVA_HOME" \
				-DCMAKE_BUILD_TYPE=Release \
				-DJJML_FORCE_BUILD_TP=ON \
				-DGGML_VULKAN="$GGML_VULKAN"
			t_after="$(sdk_mk_mtime)"
			[ "$t_before" = "$t_after" ] || { echo "ERROR: default mode modified sdk.mk" >&2; return 1; }
			cmake --build "$DEFAULT_BUILD_DIR" -j "$(nproc)"
			run_suites default "$DEFAULT_BUILD_DIR"
			rm -rf "$DEFAULT_BUILD_DIR"
			;;
		*)
			echo "Unknown combination: $combo" >&2
			return 2
			;;
	esac
}

RESULTS=()
FAILED=0

for combo in "${SELECTED[@]}"; do
	echo "================================================================"
	echo "COMBO: $combo"
	echo "================================================================"
	start_ts=$(date +%s)
	if run_combo "$combo"; then
		elapsed=$(( $(date +%s) - start_ts ))
		RESULTS+=("$(printf '%-18s PASS  (%ds)' "$combo" "$elapsed")")
	else
		elapsed=$(( $(date +%s) - start_ts ))
		RESULTS+=("$(printf '%-18s FAIL  (%ds)' "$combo" "$elapsed")")
		FAILED=1
	fi
done

echo ""
echo "======================== MATRIX SUMMARY ========================"
printf '%s\n' "${RESULTS[@]}"
echo "================================================================"

exit "$FAILED"
