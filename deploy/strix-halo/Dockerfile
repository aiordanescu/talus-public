# talus-strix: the `strix` branch of aiordanescu/talus-public (loop adapter + Qwen4-35B-A3B + kva19's vision) for
# gfx1151 (Strix Halo), one image for both models. Context assembled by make-image.sh:
#   bin/ talus-server talus-cli strata-vision; data/; entrypoint.sh (MODEL=flash-next|qwen4 picks the run config);
#   lib/s0/libtalus_kernels.so (Flash-Next, TALUS_QWEN4EXP_SHAPE=0), lib/s1/libtalus_kernels.so (Qwen4, shape 1);
#   licenses/ (LICENSE, THIRD_PARTY_NOTICES.md);
#   ROCm (TheRock 7.14.1 gfx1151) from the named build context "rocm": its lib/ and its license texts (share/doc).
# Published by .github/workflows/strix-halo-image.yml as ghcr.io/aiordanescu/talus-strix.
FROM ubuntu:24.04
# curl: only for vision fetch_urls (http(s) image URLs, VISION_FETCH_URLS=1)
# libatomic1 libnuma1 libltdl7: ROCm's profiler and test libraries link them (not Talus), so every library resolves
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates \
      libatomic1 libnuma1 libltdl7 >/dev/null \
    && rm -rf /var/lib/apt/lists/*
COPY --from=rocm lib /opt/rocm/lib
COPY --from=rocm share/doc /opt/rocm/share/doc
COPY licenses/ /opt/talus/licenses/
COPY bin/ /opt/talus/bin/
COPY lib/ /opt/talus/lib/
COPY data/ /opt/talus/data/
COPY entrypoint.sh /opt/talus/entrypoint.sh
ARG TALUS_COMMIT=unknown
ARG TALUS_VERSION=unknown
LABEL org.opencontainers.image.title="talus-strix" \
      org.opencontainers.image.description="Talus inference engine for AMD Strix Halo (gfx1151): Qwen3.8-Flash-Next and Qwen4-35B-A3B with MTP, loop adapters and vision. No model weights inside." \
      org.opencontainers.image.source="https://github.com/aiordanescu/talus-public" \
      org.opencontainers.image.url="https://github.com/aiordanescu/talus-public/tree/strix/deploy/strix-halo" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${TALUS_VERSION}-strix-${TALUS_COMMIT}" \
      org.opencontainers.image.revision="${TALUS_COMMIT}"
ENV TALUS_COMMIT=${TALUS_COMMIT}
EXPOSE 8081
ENTRYPOINT ["/opt/talus/entrypoint.sh"]
