# Strix Halo all-features image (`strix` branch)

One Docker image for gfx1151 (Strix Halo, 128 GB) that serves either model with every feature of this branch:

| `MODEL` | model | features |
|---|---|---|
| `flash-next` | Qwen3.8-Flash-Next UD-IQ4_XS | loop adapter (T=2, docs/LOOPED.md), MTP + English draft vocab, vision, 262144 ctx |
| `qwen4` | Qwen4-35B-A3B UD-IQ4_XS (unfused, docs/QWEN4_35B_A3B.md) | loop adapter (Titus's, T=3, docs/LOOPED.md#qwen4-35b-a3b), MTP + draft vocab, int8 KV, vision, 262144 ctx |

Vision is kva19's strata-vision encoder + GENI path (nsbradley88/talus-public#7, docs/VISION.md).

New to this image? [docs/guides/qwen4-fast-then-deeper.md](../../docs/guides/qwen4-fast-then-deeper.md) walks through it step by step:
the Qwen4-35B-A3B files, a first stock run with a speed measurement, then the looped adapter.

## Work dir layout (`WORK`, default `~/talus-looped`)

```
$WORK/strix            checkout of this branch (aiordanescu/talus-public `strix`)
$WORK/llama.cpp        ggml-org/llama.cpp at 3cf03257f219afbe7334045ff7c6a06ac68c627d (the engine's ggml pin)
$WORK/llama.cpp-vision ggml-org/llama.cpp at a4e5552dbbb8128d5a3335b7dafba40a45a24eac (encoder; knows the qwen4 pre-tokenizer)
```

`ROCM` (default `~/strata-looped/rocm/install`) is a TheRock 7.14.1 gfx1151 install; only its `lib/` goes into the image.

## Pull the prebuilt image

CI builds this image from every change to the `strix` branch and publishes it on GitHub's container registry, no login
needed (`.github/workflows/strix-halo-image.yml`, no GPU involved; about 10 GB, no model weights inside):

| tag | what |
|---|---|
| `ghcr.io/aiordanescu/talus-strix:strix` | the newest build of the `strix` branch |
| `ghcr.io/aiordanescu/talus-strix:0.1.9-strix-<sha7>` | one commit's build, never moved (`<sha7>` = the commit) |

Qwen4-35B-A3B looped T=3 with Titus's adapter (the model files as described under [Run](#run)):

```
docker pull ghcr.io/aiordanescu/talus-strix:strix
docker run -d --name talus --device /dev/kfd --device /dev/dri \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) --ipc host --ulimit memlock=-1:-1 \
  -v /path/to/qwen4-35b-a3b:/models:ro -v /path/to/looped-qwen4/titus:/adapter:ro \
  -e MODEL=qwen4 -e LOOP_PASSES=3 -e LOOP_ADAPTER=/adapter/ckpt_best_alesha_v3.safetensors \
  -p 127.0.0.1:8081:8081 ghcr.io/aiordanescu/talus-strix:strix
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

`LOOP_PASSES=off` (the Qwen4 default) serves stock Qwen4-35B-A3B without `/adapter`; `MODEL=flash-next` serves
Flash-Next (mounts under [Run](#run)).`--group-add` takes the host's group ids of the GPU devices
(the image has no `render` group by name). A manual run of the workflow (Actions, `strix-halo-image`, Run workflow) rebuilds it.

## Build

```
./run-build.sh all        # compile in a memory-capped ubuntu:24.04 container: kernels shape 0 + shape 1, Rust, encoder
./make-image.sh           # assemble the context and build talus-strix:0.1.9-strix-<sha>
```

The CI workflow runs the same two steps: `bic-strix.sh` for `kernels`, `kernels1`, `rust` + `vision` in three
parallel jobs, then `make-image.sh` with `ROCM` = TheRock 7.14.1 for gfx1151 from AMD's public tarball
(`therock-dist-linux-gfx1151-7.14.1.tar.gz`, pinned by SHA-256 in the workflow). The one difference from a build on the box
itself: ggml's CPU code in the kernel library is built with `STRATA_GGML_MARCH` set to what `-march=native`
expands to on a Strix Halo (`GGML_CPU` in the workflow), not for whatever runner CI gets.

`run-build.sh` parts: `kernels` (Flash-Next, `TALUS_QWEN4EXP_SHAPE=0`), `kernels1` (Qwen4, shape 1), `rust`, `vision`, `all`.

## Run

The entrypoint writes the run config from the environment (`entrypoint.sh` lists every variable): `MODEL`,
`LOOP_PASSES` / `LOOP_ADAPTER` / optional `LOOP_CD_OMEGA` (either model; `LOOP_PASSES` defaults to 2 for
Flash-Next and `off` for Qwen4), optional `LOOP_PROMPT_SPLIT` (`on`: Loop4-HC's Prompt-Split), `MAX_CONTEXT`, `SPEC`,
`VISION`, `VISION_MMPROJ`, optional `REASONING_EFFORT`, `EXTRA_ARGS` and `SLOT_SAVE_PATH` (a directory for slot
save / restore). Mount the model files read-only: for Flash-Next the GGUF + `mmproj-BF16.gguf` on
`/models`, the Talus pack + MTP on `/talus`, the loop adapter on `/adapter`; for Qwen4 a directory with `talus/`
(unfused GGUF, pack, MTP runtime, expert profile) and `mmproj-BF16.gguf` on `/models`, and the adapter directory
on `/adapter` (Titus's: `LOOP_ADAPTER=/adapter/ckpt_best_alesha_v3.safetensors`, `LOOP_PASSES=3`; Loop4-HC v3.0's,
from its own mount: `LOOP_ADAPTER=/adapter-loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors`, `LOOP_PASSES=3`,
optional `LOOP_PROMPT_SPLIT=on`, docs/LOOPED.md#loop4-hc-v30). Devices `/dev/kfd` and
`/dev/dri`, groups video/render, `ipc: host`, memlock unlimited. Keyless talus-server refuses Host headers that
aren't an IP or localhost, so put a reverse proxy in front that rewrites Host to `127.0.0.1` if clients use a hostname.

Measured on a Strix Halo: Flash-Next looped T=2 ~52 code / ~38 prose tok/s, ~96 GiB used; Qwen4-35B-A3B ~97 code /
~73 prose tok/s stock, ~55 / ~43 looped T=3 (Titus's adapter), ~50 GiB used by the server.

## Notices and licenses

What the image contains and under which terms (checked 2026-12-07):

- **Talus** (`/opt/talus/bin`, `/opt/talus/lib`): MIT, this repository's `LICENSE`; the code it derives from (Strata,
  ggml / llama.cpp, the Rust crates) is listed in `THIRD_PARTY_NOTICES.md`. Both files are in `/opt/talus/licenses`.
- **Vision encoder** (`strata-vision`, `tools/vision`, and the GENI path): kva19's work, contributed to this MIT
  repository through nsbradley88/talus-public#7 (from kva19's MIT fork, no other license stated), statically linked
  with llama.cpp (MIT) at the `llama.cpp-vision` pin.
- **`/opt/talus/data/*.bin`**: `draft_vocab.bin` / `draft_vocab_en.bin` (token-id lists for the MTP drafter) and
  `expert-profile.bin` (the expert-usage profile behind the expert cache), shipped in upstream Talus's MIT
  repository since its first release. No model weights are in the image.
- **ROCm** (`/opt/rocm/lib`): AMD's TheRock 7.14.1 gfx1151 release, unmodified, from AMD's public tarball. Its
  components are open source (mostly MIT, plus Apache-2.0, NCSA and BSD; the bundled system libraries in
  `rocm_sysdeps` include LGPL ones such as elfutils, numactl, libnl and util-linux's libblkid / libmount). Every
  license text AMD ships is in `/opt/rocm/share/doc` (`NOTICES.txt` and one directory per component); the sources are
  [ROCm/TheRock](https://github.com/ROCm/TheRock) and the component repositories it names.
- **Base image**: Ubuntu 24.04 packages, under their own licenses (`/usr/share/doc/*/copyright`).

No model weights or adapters are included: mount your own and follow their licenses.
