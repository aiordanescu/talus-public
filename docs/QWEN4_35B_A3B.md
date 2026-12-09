# Qwen4-35B-A3B (experimental)

Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Apache-2.0, released 2026-12-03) is Qwen3.8-Flash-Next's architecture at a
smaller shape: the same GDN / QSA layers, hyper-connections, PLE n-gram table and MTP head, with n_embd 2048,
40 layers (ten blocks of 3 GDN + 1 QSA), 32 GDN value heads, 16 query heads (GQA 8), 256 experts of width 512 (top-8 plus
the shared expert) and hc low rank 256. Its GGUFs say `general.architecture = qwen4exp`, so it runs on the
`qwen4exp` engine. Upstream Strata calls this shape `q4_lite` (Strata PR #7774, a CUDA port; several of the details
below were cross-checked against it).

Status: text and images (unsloth's `mmproj-BF16.gguf` with strata-vision, see [VISION.md](VISION.md)), C++ data
plane, gfx1151 only measured. Not a release model: it has not been through the quality gates in
[METHODOLOGY.md](METHODOLOGY.md).

## One build, one shape

The kernels fix the model's dimensions at compile time (`include/strata/arch/qwen4exp_caps.hpp`), so a library runs
one shape. Build the 35B-A3B library with:

```
CMAKE_EXTRA="-DTALUS_QWEN4EXP_SHAPE=1" BUILD=build-s1 ./build.sh
```

`TALUS_QWEN4EXP_SHAPE=0` (the default) is Qwen3.8-Flash-Next, unchanged. Point `TALUS_KERNELS_LIB` at the shape-1
library to serve this model; a model of the other shape is refused at load. `talus-server` and `talus-cli` are the
same binaries for both: with a shape-1 library the Rust host runs the C++ data plane (the pure-Rust one is sized for
Flash-Next).

## Files

1. Weights: Unsloth's `UD-IQ4_XS` from `unsloth/Qwen4-35B-A3B-GGUF` (both files of `UD-IQ4_XS/`; the second holds the
   PLE table). Experts are IQ4_XS (gate/up) and Q4_K (down).
2. Talus's layout: llama.cpp's newer converter merges four pairs of tensors (`attn_qkv_gate`, `ssm_beta_alpha`,
   `hc_{attn,ffn}_down_inject`) and keeps the MTP block in the file (`block_count` 41, `nextn_predict_layers` 1).
   `tools/qwen4_unfuse.py` splits the pairs back (a byte copy) and writes the 40-layer trunk as one file:

   ```
   python tools/qwen4_unfuse.py --gguf UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
       --out Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf
   ```
3. Pack: `python tools/iq_pack.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf --out pack --compat-bf16`
4. MTP runtime, from the MTP GGUF sidecar: `python tools/mtp_qwen4_rt.py --gguf <sidecar> --out mtp/rt`. Use a sidecar
   of Qwen's 2026-12-07 MTP head (`Qwen/Qwen4-35B-A3B` `e45bb9529f2e`, main weights unchanged), preferably the BF16
   one: `mtp-Qwen4-35B-A3B-BF16.gguf` from `ggml-org/Qwen4-35B-A3B-GGUF` at `a13293c9b6e0` (SHA-256 `1897fef7...`).
   Its Q8_0 file there, and Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from `252c8a4e6592` on (the same tensors byte
   for byte), hold the same head but with the hyper-connection weights rounded to Q8_0, which the drafter keeps in BF16.
   Sidecars made before 2026-12-07 (ggml-org's `Qwen4-35B-A3B-GGUF-old`) hold the first head. Measured on gfx1151 with
   the 2026-12-07 head: see [Speed](#mtp-head-2026-12-07).
5. Expert profile: every expert fits the cache, so any ranking of all 40 x 256 (layer, expert) pairs works; verify
   windows need one. A profile ranking them in index order is the `STRP` header
   (`1, 40, 256, 10240, 10240`), the pairs, then the 40 x 256 int32 rank table (`include/strata/core/expert_cache.hpp`).

## Arguments

```
--pack pack --native Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf
--expert-cache 10240 --expert-profile <profile> --prefill auto:16384 --max-context 65536 --kv int8
--spec 5 --spec-min-p 0.5 --mtp mtp/rt --mtp-window 8192 --mtp-draft-vocab <prefix>/data/draft_vocab_en.bin
```

with Flash-Next's shipped environment (`STRATA_PF_FUSED=1 ...`, see [MODELS.md](MODELS.md)). The tokenizer is the
pack's (`<pack>/tokenizer`); the vocabulary is Flash-Next's, `tokenizer.ggml.pre` is `qwen4` (qwen35's split rule with
llama.cpp's `ignore_merges`), and the reasoning and tool tags are written USER_DEFINED as in Flash-Next's GGUF.

The chat template is the model's own. Its `reasoning_effort` accepts `xhigh`, `high`, `low` and `off` (not `medium`).

## MTP head (2026-12-07)

Qwen replaced the model's MTP layer on 2026-12-07 (`Qwen/Qwen4-35B-A3B` `e45bb9529f2e`; `c93e56b88723` only dates the
README). Same engine (`talus-strix:0.1.9-strix-c1967a9`), same files except `mtp/rt`, on one 128 GB Strix Halo box,
2026-12-08: 512-token greedy code and prose answers, thinking off, 3 runs after a warm-up, medians (decode tok/s,
drafts kept / drafted an answer):

| Run | MTP head | code | prose | code drafts | prose drafts |
|---|---|---:|---:|---:|---:|
| stock | first | 98.0 | 72.9 | 310 / 423 | 183 / 292 |
| | 2026-12-07 | **124.1** | 73.5 | 378 / 504 | 222 / 514 |
| Titus T=3 | first | 54.8 | 42.7 | 293 / 445 | 184 / 285 |
| | 2026-12-07 | **66.7** | 42.2 | 358 / 538 | 219 / 548 |
| Loop4-HC Uniform T=3 | first | 52.4 | 37.6 | 304 / 436 | 154 / 242 |
| | 2026-12-07 | **65.2** | 37.7 | 368 / 520 | 198 / 515 |

Every answer (these two, a short one and one after a 675-token prompt) has the same text with either head: drafts only
propose. The first head's runtime is from ggml-org's `Qwen4-35B-A3B-GGUF-old` Q8_0 sidecar, the new one's from
ggml-org's BF16 sidecar at `a13293c9b6e0` (see Files). Code gains 22-27 %; on prose the new head is right more often
but guesses much more under the same `--spec 5` and cost rule, and comes out level.
