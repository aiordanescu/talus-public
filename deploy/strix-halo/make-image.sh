#!/bin/bash
# Assemble $WORK/strix-image from the finished strix build and build $IMAGE:<version>-strix-<sha> (local).
# One image for both models: lib/s0 = Flash-Next kernels (shape 0), lib/s1 = Qwen4-35B-A3B kernels (shape 1).
# Dockerfile + entrypoint.sh: this directory (copied into the context below). <version> = rust/Cargo.toml's.
#   WORK  work dir (README.md)            ROCM  TheRock 7.14.1 gfx1151 install (only lib/ and share/doc are used)
#   IMAGE image name, default talus-strix (CI: ghcr.io/aiordanescu/talus-strix)
set -euo pipefail
W=${WORK:-$HOME/talus-looped}; ROCM=${ROCM:-$HOME/strata-looped/rocm/install}; B=$W/strix; C=$W/strix-image
IMAGE=${IMAGE:-talus-strix}
rm -f $C/lib/libtalus_kernels.so
mkdir -p $C/bin $C/lib/s0 $C/lib/s1 $C/data $C/licenses
cp $B/rust/target/release/talus-server $B/rust/target/release/talus-cli $B/build-vision/bin/strata-vision $C/bin/
chmod +x $C/bin/*
cp $B/build-s0/libtalus_kernels.so $C/lib/s0/
cp $B/build-s1/libtalus_kernels.so $C/lib/s1/
cp $B/data/*.bin $C/data/
cp $B/LICENSE $B/THIRD_PARTY_NOTICES.md $C/licenses/
cp "$(dirname "$0")/Dockerfile" "$(dirname "$0")/entrypoint.sh" $C/; chmod +x $C/entrypoint.sh
SHA=$(git -C $B rev-parse --short=7 HEAD)
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' $B/rust/Cargo.toml | head -1)
TAG=$IMAGE:$VERSION-strix-$SHA
cd $C && docker buildx build --build-context rocm=$ROCM --build-arg TALUS_COMMIT=$SHA --build-arg TALUS_VERSION=$VERSION -t $TAG --load . >/dev/null
docker images --format "{{.Repository}}:{{.Tag}} {{.Size}}" | grep -F "$TAG"
