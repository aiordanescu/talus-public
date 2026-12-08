#!/bin/bash
# Runs INSIDE ubuntu:24.04 (compile only; no GPU devices). /w = the work dir (README.md), /rocm = TheRock 7.14.1
# (read-only). Called by run-build.sh on a Strix Halo box and by .github/workflows/strix-halo-image.yml in CI.
# The `strix` integration branch (qwen4-35b-a3b + kva19's vision, PR nsbradley88/talus-public#7) in /w/strix.
# usage: bic-strix.sh <part: check|test|kernels|kernels1|rust|vision|all>   (kernels = Flash-Next, TALUS_QWEN4EXP_SHAPE=0)
set -euo pipefail
PART=${1:-all}; JOBS=${JOBS:-8}
# llama.cpp pins (the CI workflow reads these two lines)
LLAMA_PIN=3cf03257f219afbe7334045ff7c6a06ac68c627d          # /w/llama.cpp: the engine's ggml pin
LLAMA_VISION_PIN=a4e5552dbbb8128d5a3335b7dafba40a45a24eac   # /w/llama.cpp-vision: the encoder's
# GGML_CPU: more CMake flags for the kernel library's ggml-cpu part. Empty = -march=native, right when the build machine
# is the Strix Halo; CI passes -DSTRATA_GGML_MARCH=<the Strix Halo's -march=native expansion> (see the workflow).
GGML_CPU=${GGML_CPU:-}
export DEBIAN_FRONTEND=noninteractive HOME=/w/home CARGO_HOME=/w/cargo RUSTUP_HOME=/w/rustup
mkdir -p $HOME
apt-get update -qq && apt-get install -y -qq build-essential cmake ninja-build git python3 curl ca-certificates file pkg-config >/dev/null
git config --global --add safe.directory '*'
[ "$(git -C /w/llama.cpp rev-parse HEAD)" = $LLAMA_PIN ] || { echo "llama.cpp not at the pin"; exit 2; }
export PATH=/w/cargo/bin:$PATH
cd /w/strix
case "$PART" in check|test|rust|all)
  # A fresh work dir (CI) has no Rust yet: rustup into /w/cargo; rust/rust-toolchain.toml picks the toolchain.
  command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --no-modify-path --profile minimal --default-toolchain none ;;
esac
if [ "$PART" = check ]; then ( cd rust && cargo check --locked -j $JOBS -p talus-server --tests ); fi
if [ "$PART" = test ]; then ( cd rust && cargo test --locked --no-fail-fast -j $JOBS -p talus-server 2>&1 | grep -E "^test |test result|panicked|Running|Traceback|Error|error" | grep -v " ok$" | head -150 ); fi
if [ "$PART" = kernels ] || [ "$PART" = all ]; then
  echo "== strix kernels shape 0 (-j $JOBS)"
  ROCM_SDK=/rocm BUILD=build-s0 TARGETS=talus_kernels JOBS=$JOBS STALE_CHECK=0 \
    CMAKE_EXTRA="-DSTRATA_GGML_DIR=/w/llama.cpp -DTALUS_QWEN4EXP_SHAPE=0 $GGML_CPU" ./build.sh
  ls -la build-s0/libtalus_kernels.so
fi
if [ "$PART" = kernels1 ] || [ "$PART" = all ]; then
  echo "== strix kernels shape 1 (Qwen4-35B-A3B, -j $JOBS)"
  ROCM_SDK=/rocm BUILD=build-s1 TARGETS=talus_kernels JOBS=$JOBS STALE_CHECK=0 \
    CMAKE_EXTRA="-DSTRATA_GGML_DIR=/w/llama.cpp -DTALUS_QWEN4EXP_SHAPE=1 $GGML_CPU" ./build.sh
  ls -la build-s1/libtalus_kernels.so
fi
if [ "$PART" = rust ] || [ "$PART" = all ]; then
  echo "== strix rust (-j $JOBS)"
  ( cd rust && cargo build --release --locked -j $JOBS -p talus-cli -p talus-server )
  ls -la rust/target/release/talus-server rust/target/release/talus-cli
fi
if [ "$PART" = vision ] || [ "$PART" = all ]; then
  echo "== strix vision encoder (portable AVX2, CPU, -j $JOBS)"
  # The encoder builds against a newer llama.cpp than the engine's pin: the pin refuses Qwen4-35B-A3B's vocab
  # (pre-tokenizer "qwen4"). One encoder for both models (both projectors are qwen3vl_merger).
  [ "$(git -C /w/llama.cpp-vision rev-parse HEAD)" = $LLAMA_VISION_PIN ] || { echo "llama.cpp-vision not at its pin"; exit 2; }
  rm -rf build-vision
  cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/w/llama.cpp-vision >/dev/null
  cmake --build build-vision --target strata-vision -j $JOBS
  ls -la build-vision/bin/strata-vision
fi
echo "BUILD_DONE strix $PART"
