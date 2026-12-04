#!/bin/bash
# Assemble $WORK/strix-image from the finished strix build and build talus-strix:0.1.9-strix-<sha> (local).
# One image for both models: lib/s0 = Flash-Next kernels (shape 0), lib/s1 = Qwen4-35B-A3B kernels (shape 1).
# Dockerfile + entrypoint.sh: this directory (copied into the context below).
set -euo pipefail
W=${WORK:-$HOME/talus-looped}; ROCM=${ROCM:-$HOME/strata-looped/rocm/install}; B=$W/strix; C=$W/strix-image
rm -f $C/lib/libtalus_kernels.so
mkdir -p $C/bin $C/lib/s0 $C/lib/s1 $C/data
cp $B/rust/target/release/talus-server $B/rust/target/release/talus-cli $B/build-vision/bin/strata-vision $C/bin/
cp $B/build-s0/libtalus_kernels.so $C/lib/s0/
cp $B/build-s1/libtalus_kernels.so $C/lib/s1/
cp $B/data/*.bin $C/data/
cp "$(dirname "$0")/Dockerfile" "$(dirname "$0")/entrypoint.sh" $C/; chmod +x $C/entrypoint.sh
SHA=$(git -C $B rev-parse --short=7 HEAD)
cd $C && docker buildx build --build-context rocm=$ROCM --build-arg TALUS_COMMIT=$SHA \
  -t talus-strix:0.1.9-strix-$SHA --load . >/dev/null
docker images --format "{{.Repository}}:{{.Tag}} {{.Size}}" | grep "talus-strix:0.1.9-strix-$SHA"
