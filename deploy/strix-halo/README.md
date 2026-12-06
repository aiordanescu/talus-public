# Strix Halo all-features image (`strix` branch)

One Docker image for gfx1151 (Strix Halo, 128 GB) that serves either model with every feature of this branch:

| `MODEL` | model | features |
|---|---|---|
| `flash-next` | Qwen3.8-Flash-Next UD-IQ4_XS | loop adapter (T=2, docs/LOOPED.md), MTP + English draft vocab, vision, 262144 ctx |
| `qwen4` | Qwen4-35B-A3B UD-IQ4_XS (unfused, docs/QWEN4_35B_A3B.md) | loop adapter (Titus's, T=3, docs/LOOPED.md#qwen4-35b-a3b), MTP + draft vocab, int8 KV, vision, 262144 ctx |

Vision is kva19's strata-vision encoder + GENI path (nsbradley88/talus-public#7, docs/VISION.md).

## Work dir layout (`WORK`, default `~/talus-looped`)

```
$WORK/strix            checkout of this branch (aiordanescu/talus-public `strix`)
$WORK/llama.cpp        ggml-org/llama.cpp at 3cf03257f219afbe7334045ff7c6a06ac68c627d (the engine's ggml pin)
$WORK/llama.cpp-vision ggml-org/llama.cpp at a4e5552dbbb8128d5a3335b7dafba40a45a24eac (encoder; knows the qwen4 pre-tokenizer)
```

`ROCM` (default `~/strata-looped/rocm/install`) is a TheRock 7.14.1 gfx1151 install; only its `lib/` goes into the image.

## Build

```
./run-build.sh all        # compile in a memory-capped ubuntu:24.04 container: kernels shape 0 + shape 1, Rust, encoder
./make-image.sh           # assemble the context and build talus-strix:0.1.9-strix-<sha>
```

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
