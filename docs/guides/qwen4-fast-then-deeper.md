# Qwen4 on Strix Halo with Talus: fast first, then deeper

Run Qwen4-35B-A3B on one AMD Strix Halo machine with the prebuilt Talus image from this fork. First you serve the
stock model and measure how fast it writes. Then you restart it with a looped (recurrent-depth) adapter that runs part
of the model three times per token, and compare the answers and the speed.

| | |
|---|---|
| Time | about 45 minutes, most of it downloads |
| Level | advanced |
| OS | Linux |
| Hardware | AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB |

Everything here is experimental. On 2026-12-08, Act 1 and Act 2 were run end to end from this guide's text on one
128 GB Ryzen AI Max+ 395 machine with the published image `ghcr.io/aiordanescu/talus-strix:0.1.9-strix-d029141`.
The outputs and numbers below are from those runs, except the speeds and draft counts: on 2026-12-09 we moved
the guide to Qwen's updated MTP head (step 1), which writes the same answers faster, and re-measured them with the
same requests on the same machine (image `talus-strix:0.1.9-strix-c1967a9`, the engine code of `d029141`; three
runs, medians). Not tested: the [variations](#variations) on this build (their
speeds are from earlier builds), Podman, a machine with the default GPU memory limit, the one-time preparation in
step 2 on a fresh machine (it was re-run on the test machine's downloads and reproduced the tested files), and the
`--group-add` lines on a machine whose GPU device nodes are not open to every user.

## What you'll learn

- How to prepare the Qwen4-35B-A3B files Talus reads, from public Hugging Face downloads.
- How to start the Talus server in Docker with access to the GPU.
- How to read the decode speed of an answer from the server's response.
- Why code comes out faster than prose (speculative decoding).
- What a looped adapter is, how to turn one on, and what it costs and gives.
- How to point an OpenAI-compatible client or coding agent at the server.

## Contents

- [Prerequisites](#prerequisites)
- [Step 1: Download the model files](#step-1-download-the-model-files)
- [Step 2: Prepare the files for Talus](#step-2-prepare-the-files-for-talus)
- [Step 3: Pull the image](#step-3-pull-the-image)
- [Act 1, speed: stock Qwen4](#act-1-speed-stock-qwen4)
- [Act 2, depth: the looped adapter](#act-2-depth-the-looped-adapter)
- [Use it from a client or coding agent](#use-it-from-a-client-or-coding-agent)
- [Troubleshooting](#troubleshooting)
- [Next steps](#next-steps)
- [Credits](#credits)

## Prerequisites

**Hardware.** A Strix Halo machine (Ryzen AI Max+ 395, Radeon 8060S, gfx1151) with 128 GB of memory. The server
uses about 47 GiB with the stock model and about 51 GiB with the looped adapter at 3 passes
([LOOPED.md](../LOOPED.md#what-has-been-checked-qwen4)). Run one model at a time: stop any other inference server
that holds GPU memory before you start this one.

**Linux, driver and GPU memory.** Any current Linux with the `amdgpu` driver. The test machine ran Fedora 44, kernel
7.3.6, Docker 29.10.1, with these kernel parameters, which let the GPU use most of the 128 GB:

```
iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

Upstream Talus documents its own set (`ttm.pages_limit=31457280 ttm.page_pool_size=31457280 ...`) in
[MODELS.md, System setup](../MODELS.md#system-setup). We have not tested this guide on a machine with the default
GPU memory limit. These are boot settings: check them against your distribution's documentation first.

**Container runtime.** Docker. The image may run under Podman too, but we have not tested that.

**GPU device access.** The container needs `/dev/kfd` and `/dev/dri`, and the group ids that own them. Check that
both exist:

```bash
ls -ln /dev/kfd /dev/dri/renderD128
```

```
crw-rw-rw-. 1 0 105 226, 128 Dec  3 20:39 /dev/dri/renderD128
crw-rw-rw-. 1 0 105 234,   0 Dec  3 20:39 /dev/kfd
```

The fourth column is the group id (105 here; yours may differ). The `docker run` commands below read it with
`stat`.

**Tools.** `git`, `curl`, `jq`, Python 3 with `venv`, and the Hugging Face CLI (`hf`, from `pip install -U
huggingface_hub`). No Hugging Face account or token is needed: every file is public.

**Disk.** About 80 GB:

| What | Size |
|---|---|
| Unsloth's `UD-IQ4_XS` GGUF (two files) | 32 GB |
| The Talus copy of it, written in step 2 | 31 GB |
| The image | 10 GB |
| MTP sidecar, vision projector, Talus pack and MTP runtime | 6 GB |
| Titus's adapter | 0.1 GB |

**Model files.** All from Hugging Face, each pinned to the revision we tested. The repositories have moved on since,
and some file names now point at newer files, so use the revisions shown.

| File | Repository | Revision | License |
|---|---|---|---|
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (weights) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `85a51187d937d87d799be9a10fa30732ee31432c` | Apache-2.0 |
| `mmproj-BF16.gguf` (vision projector) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | same | Apache-2.0 |
| `mtp-Qwen4-35B-A3B-BF16.gguf` (MTP drafter head, Qwen's 2026-12-07 update) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` | Apache-2.0 |
| `ckpt_best_alesha_v3.safetensors` + `ckpt_best_alesha_v3.json` (Titus's looped adapter) | [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | `7b08957d6bf36562a825e3c248285c37f6c361b6` | MIT |

**The MTP head.** Qwen updated the model's MTP (multi-token prediction) layer on 2026-12-07
([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `e45bb9529f2e`; the main weights are unchanged).
ggml-org's file above is that head: its `.src_sha` names the commit, and its weights match Qwen's. Sidecars made
before 2026-12-07 (ggml-org's `Qwen4-35B-A3B-GGUF-old`, for one) hold the first head, which drafts less well. Take
the BF16 file: in the newer Q8_0 one, llama.cpp's converter also rounds the hyper-connection weights to Q8_0, which
the drafter keeps in BF16. Step 2 rounds the projections to Q8_0 itself, to the same bytes as the Q8_0 file.

The English draft vocabulary and the other small data files the drafter needs are already in the image
(`/opt/talus/data`).

## Step 1: Download the model files

Pick a directory for the models and keep it in a variable. Every later command uses it.

```bash
export MODELS=/path/to/models
mkdir -p $MODELS/qwen4-35b-a3b $MODELS/looped-qwen4/titus

hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  mmproj-BF16.gguf \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c --local-dir $MODELS/qwen4-35b-a3b

hf download ggml-org/Qwen4-35B-A3B-GGUF mtp-Qwen4-35B-A3B-BF16.gguf \
  --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --local-dir $MODELS/qwen4-35b-a3b

hf download sliderforthewin/Looped-Qwen4-35B-A3B \
  ckpt_best_alesha_v3.safetensors ckpt_best_alesha_v3.json \
  --revision 7b08957d6bf36562a825e3c248285c37f6c361b6 --local-dir $MODELS/looped-qwen4/titus
```

A download that stops resumes when you run the same command again.

**Check.** The SHA-256 sums must match the ones we tested with:

```bash
cd $MODELS && sha256sum qwen4-35b-a3b/UD-IQ4_XS/*.gguf qwen4-35b-a3b/mmproj-BF16.gguf \
  qwen4-35b-a3b/mtp-Qwen4-35B-A3B-BF16.gguf looped-qwen4/titus/ckpt_best_alesha_v3.*
```

```
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c  qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e  qwen4-35b-a3b/mmproj-BF16.gguf
1897fef74c257e268b30741b90b53437ffeaaab75fc1b25edfb3aebbf67520b9  qwen4-35b-a3b/mtp-Qwen4-35B-A3B-BF16.gguf
c5c8f6f8e7a11d5189907bad32c18eab99f6aa59c918f5f86c9235837a5f1d1f  looped-qwen4/titus/ckpt_best_alesha_v3.json
cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494  looped-qwen4/titus/ckpt_best_alesha_v3.safetensors
```

## Step 2: Prepare the files for Talus

Talus does not read Unsloth's GGUF as it is. Four one-time steps write the files it reads into
`$MODELS/qwen4-35b-a3b/talus/` ([QWEN4_35B_A3B.md, Files](../QWEN4_35B_A3B.md#files) explains each one). They run on
the CPU, use no GPU, and change no values except where noted.

1. **Unfuse.** llama.cpp's newer converter merges four pairs of tensors and keeps the MTP block in the file. Talus
   reads them split, so `qwen4_unfuse.py` splits them back (a byte copy) and writes the 40-layer trunk as one file.
2. **Pack.** `iq_pack.py` writes the tokenizer and the tensors Talus converts to its own form.
3. **MTP runtime.** `mtp_qwen4_rt.py` turns the MTP sidecar into the drafter's runtime directory.
4. **Expert profile.** Every expert of this model fits in the expert cache, so the profile only has to rank all 40 x
   256 (layer, expert) pairs. A short script writes them in index order.

Get the tools from this fork, and llama.cpp's `gguf-py` at the commit the engine is built against:

```bash
mkdir -p /path/to/work && cd /path/to/work
git clone -b strix https://github.com/aiordanescu/talus-public.git
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 3cf03257f219afbe7334045ff7c6a06ac68c627d

python3 -m venv .venv && . .venv/bin/activate
pip install numpy regex pyyaml sentencepiece tqdm requests
export STRATA_GGUF_PY=$PWD/llama.cpp/gguf-py
T=$PWD/talus-public/tools
```

Save this as `make_profile.py`:

```python
import struct
L, E = 40, 256
n = L * E
with open("expert-profile.bin", "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, L, E, n, n))
    for layer in range(L):
        for expert in range(E):
            f.write(struct.pack("<2H", layer, expert))
    f.write(struct.pack(f"<{n}i", *range(n)))
```

Run the four steps:

```bash
M=$MODELS/qwen4-35b-a3b
mkdir -p $M/talus && cd $M/talus
python $T/qwen4_unfuse.py --gguf $M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf
python $T/iq_pack.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf --out pack --compat-bf16
python $T/mtp_qwen4_rt.py --gguf $M/mtp-Qwen4-35B-A3B-BF16.gguf --out mtp/rt
python /path/to/work/make_profile.py
```

`qwen4_unfuse.py` reads both shards itself; you only name the first. The whole step took under a minute on the test
machine. Expected output (abridged):

```
Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf: 1022 tensors (140 merged tensors split, 30 MTP tensors dropped), block_count 40, 29.28 GiB
tokenizer/: vocab 248320, merges 247587, pre qwen4, specials {'tokenizer.ggml.eos_token_id': 248046, 'tokenizer.ggml.padding_token_id': 248044}
index.txt: 901 tensors, 252 served natively, 0 in extra.bin, arena 0.75 GiB
conversions.json: 382 tensors converted to the engine's form (80 exact, 302 rounded; max |err| 0.0156)
compat-bf16: 302 tensors, 0.65 GiB; expert and PLE table bytes unchanged
```

`mtp_qwen4_rt.py` then lists the tensors it writes. When it is done, the model directory looks like this:

```
$MODELS/qwen4-35b-a3b/
  mmproj-BF16.gguf
  mtp-Qwen4-35B-A3B-BF16.gguf
  UD-IQ4_XS/                                 the download (the server does not read it)
  talus/
    Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf
    pack/                                    compat-bf16.json conversions.json dense.bin index.txt native_experts.txt tokenizer/
    mtp/rt/                                  dense.bin dense.txt experts.bin
    expert-profile.bin
```

The server reads only `talus/` and `mmproj-BF16.gguf` (see `deploy/strix-halo/entrypoint.sh`). The paths are fixed:
keep these names.

## Step 3: Pull the image

The image is public on GitHub's container registry. No login is needed. It holds the Talus server, the kernel
libraries for gfx1151, AMD's ROCm runtime (TheRock 7.14.1) and the vision encoder, and no model weights.

```bash
docker pull ghcr.io/aiordanescu/talus-strix:0.1.9-strix-d029141
```

This is about 1.6 GB to download and 10 GB on disk. The tag is the build we tested. `:strix` is always the newest
build of the branch; [deploy/strix-halo](../../deploy/strix-halo/README.md#pull-the-prebuilt-image) describes both.

## Act 1, speed: stock Qwen4

### Start the server

`LOOP_PASSES=off` serves the stock model.

```bash
docker run -d --name talus --network host --restart no \
  --device /dev/kfd --device /dev/dri \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) \
  --ipc host --ulimit memlock=-1:-1 \
  -v $MODELS/qwen4-35b-a3b:/models:ro \
  -e MODEL=qwen4 -e HOST=127.0.0.1 -e PORT=8081 -e LOOP_PASSES=off \
  ghcr.io/aiordanescu/talus-strix:0.1.9-strix-d029141
```

What the settings do:

- `--device` and `--group-add`: give the container the GPU.
- `--ipc host --ulimit memlock=-1:-1`: shared memory and locked memory the engine needs.
- `HOST=127.0.0.1`: the server listens on this machine only. It has no API key in this setup, so do not expose it
  to your network.
- The other defaults of the image apply: 262,144 tokens of context, MTP drafting on (`SPEC=on`), image input on
  (`VISION=on`). `entrypoint.sh` lists every variable.

Wait until it is ready:

```bash
until curl -sf http://127.0.0.1:8081/health >/dev/null; do sleep 5; done; echo ready
```

On the test machine it was ready about 10 s after the start, with the files already in the page cache. A first
start from disk takes longer. The log shows the run config and the load (the speed in the `loaded` line depends on
whether the files were cached):

```bash
docker logs talus 2>&1 | grep -E "entrypoint:|loaded|VRAM free"
```

```
entrypoint: talus d029141, model qwen4, loop passes off, max context 262144, spec on, vision on
talus generate: 132 MiB of weights loaded from /models/talus/pack in 0.1 s (412 canonical tensors skipped: served natively)
talus mtp: draft layer loaded, 583 MiB of VRAM (experts 216, dense 66), files read in 0.14 s (1998 MiB/s)
talus generate: loaded 16.25 GiB at 7.31 GiB/s
talus serve: 77947 MiB of VRAM free with everything loaded
strata-vision: model files loaded in 0.6 s
```

### Send a request and measure the speed

The server speaks the OpenAI chat API. Every response carries a `timings` object. `timings.predicted_per_second` is
the decode speed: generated tokens per second, not counting the time spent reading the prompt.
`predicted_n` is the number of generated tokens, `draft_n` how many tokens the drafters proposed and
`draft_n_accepted` how many of them the model kept.

This helper sends one question with greedy decoding (temperature 0, reasoning off, at most 512 tokens), the settings
of our test, and prints the answer and its speed:

```bash
ask() {
  curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
    -d "$(jq -n --arg p "$1" '{messages: [{role: "user", content: $p}],
                                max_tokens: 512, temperature: 0, reasoning_effort: "off"}')" |
  jq -r '.choices[0].message.content,
         "--- decode \(.timings.predicted_per_second) tok/s, \(.timings.predicted_n) tokens, \(.timings.draft_n_accepted) of \(.timings.draft_n) drafts kept"'
}
```

A short reasoning question (the expected answers in this guide are the model's text as returned, with long lines
wrapped):

```bash
ask "Name three prime numbers greater than 100 and explain in one sentence how you checked each."
```

```
Three prime numbers greater than 100 are **101**, **103**, and **107**. To verify each, I checked that none of
them is divisible by any prime number less than or equal to their square root (roughly 10), meaning I tested
divisibility by 2, 3, 5, and 7 — and none divided evenly, confirming each is prime.
--- decode 99.1 tok/s, 86 tokens, 57 of 92 drafts kept
```

Now code, then prose:

```bash
ask "Write a Python module that implements an LRU cache class with get, put and delete, with type hints, docstrings and a short usage example."
ask "Write a three-paragraph essay about how lighthouses changed coastal life in the nineteenth century."
```

What we measured on the test machine (medians of three runs):

| Prompt | Decode tok/s | Tokens | Drafts kept |
|---|---:|---:|---:|
| reasoning question | 99.1 | 86 | 57 of 92 |
| code (LRU cache) | 124.1 | 512 | 378 of 504 |
| prose (lighthouse essay) | 73.5 | 500 | 222 of 514 |

With the first MTP head (the sidecars made before 2026-12-07) the same three ran at 90.8, 97.3 and 73.0 tok/s, with 48
of 67, 310 of 426 and 183 of 292 drafts kept: the new head is about 27 % faster on code and the same on prose, where
it is right more often but also guesses much more.

Greedy decoding gives the same answer text and the same token count on every run of the same build. The draft counts
are not exact: they can vary a little from run to run (at 3 passes the reasoning question kept 168 of 229, 169 of 224
and 169 of 225 drafts in three runs), and the speed with them, by a percent or two. Your speeds will also vary with the machine, its power limit and what else
runs on it.

### Why code is faster than prose

Talus does not run the full model once per token. Two drafters guess the next few tokens cheaply: the model's own
MTP (multi-token prediction) head, and a suffix drafter that copies a continuation when the last tokens already
appeared earlier in the context. The full model then checks up to 5 guesses in one pass and keeps the ones it would
have written itself, so the output is exactly what plain decoding would give. Code is predictable: names, brackets
and indentation repeat, so more guesses are kept (about 75 % above) and each pass of the full model yields more
tokens. Prose is less predictable (about 43 % kept), so it gains less. [MODELS.md](../MODELS.md) describes the
drafting settings.

## Act 2, depth: the looped adapter

### What a looped adapter is

A normal model runs each layer once per token. A looped (recurrent-depth) model runs a block of its middle layers
several times per token, feeding the output of one pass into the next, so it can spend more compute on each token
without more weights. The adapters here are small trained add-ons for the stock Qwen4-35B-A3B. Titus's adapter
repeats layers 12 to 27 (16 of the 40 layers) and adds a "workspace entry" before each extra pass and four
cross-pass mixers that blend the earlier passes back in. It is 104 MB next to the 31 GB model. `LOOP_PASSES` sets how
many times the block runs: 3 means two extra passes. [LOOPED.md](../LOOPED.md#qwen4-35b-a3b) has the design.

What to expect, before you try it:

- **Speed.** At 3 passes, about half the stock speed. Each token runs 72 layers instead of 40, and drafting still
  works (the model checks the drafts with the loop on, so the output stays exact).
- **Quality.** Real gains on some tasks and none on others. On this fork, single runs:
  LiveCodeBench v6 (Titus's 60 problems) 34/60 stock and 38/60 at 3 passes; AIME 2025 27/30 stock and 26/30 at 3
  passes. One sample per problem, so a difference of a few problems is within noise
  ([LOOPED.md](../LOOPED.md#what-has-been-checked-qwen4) has the protocol). For the adapter authors' own evaluations,
  see their cards: [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B),
  [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B),
  [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B).
- **Memory.** About 4 GiB more than stock at 3 passes: each extra pass keeps its own attention and recurrent state.

### Restart with Titus's adapter at 3 passes

```bash
docker rm -f talus
docker run -d --name talus --network host --restart no \
  --device /dev/kfd --device /dev/dri \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g /dev/dri/renderD128) \
  --ipc host --ulimit memlock=-1:-1 \
  -v $MODELS/qwen4-35b-a3b:/models:ro -v $MODELS/looped-qwen4/titus:/adapter:ro \
  -e MODEL=qwen4 -e HOST=127.0.0.1 -e PORT=8081 \
  -e LOOP_PASSES=3 -e LOOP_ADAPTER=/adapter/ckpt_best_alesha_v3.safetensors \
  ghcr.io/aiordanescu/talus-strix:0.1.9-strix-d029141
until curl -sf http://127.0.0.1:8081/health >/dev/null; do sleep 5; done; echo ready
docker logs talus 2>&1 | grep "loop adapter"
```

The adapter's sidecar (`ckpt_best_alesha_v3.json`, beside it) is read too. The load line:

```
talus generate: loop adapter (experimental, docs/LOOPED.md): T=3 (trained 3) core=[12,28) coda=8 mixers=4 hooks=0 (342 all-zero LoRAs skipped) t_max=3 v3 s_hat=rms_match delta_rms=1 cd_omega=0.000 cd_ref=first cd_rms=per_stream vheads=tiled; 64.6 MiB on device; 730 tensors read, 0 DFlash bridge tensors ignored, 0 unread; sidecar /adapter/ckpt_best_alesha_v3.json
```

`T=3` and `0 unread` are the parts to check: three passes, and every tensor of the adapter used.

### Compare

Define `ask` again if this is a new shell, then send the same question:

```bash
ask "Name three prime numbers greater than 100 and explain in one sentence how you checked each."
```

```
## Three Primes Greater Than 100

1. **101** — It is not divisible by any prime up to its square root (≈10.05), namely 2, 3, 5, or 7.
2. **103** — It is not divisible by any prime up to its square root (≈10.15), namely 2, 3, 5, or 7.
3. **107** — It is not divisible by any prime up to its square root (≈10.34), namely 2, 3, 5, or 7.

**How the check works:** To verify a number *n* is prime, you only need to test divisibility by all prime numbers
less than or equal to √*n*. Since √107 ≈ 10.3, we only need to check 2, 3, 5, and 7 — and none of them divide evenly
into any of these three numbers, confirming they are prime.
--- decode 72.5 tok/s, 226 tokens, 169 of 224 drafts kept
```

Both answers are correct. The looped one checks each number on its own, with its square root, and explains the rule,
in 226 tokens instead of 86. It does not follow "one sentence" as closely. One question shows a difference in
behavior, not that one is better. The code and prose prompts:

| Prompt | Stock tok/s | 3 passes tok/s |
|---|---:|---:|
| reasoning question | 99.1 | 72.5 |
| code (LRU cache) | 124.1 | 66.7 |
| prose (lighthouse essay) | 73.5 | 42.2 |

All three runs of both acts gave the same answers and token counts; only some draft counts at 3 passes differed. With
the first MTP head, 3 passes ran at 60.8 / 54.5 / 42.8 tok/s.

### Variations

Change only the environment and the adapter mount. Speeds are decode tok/s for code / prose, measured the same way on
the same machine: stock, Titus at 3 passes and Loop4-HC Uniform with the 2026-12-07 MTP head (this guide's runs), the
other rows from [LOOPED.md](../LOOPED.md#qwen4-35b-a3b) with the first head and earlier builds:

| Run | Settings | Code / prose tok/s |
|---|---|---|
| stock | `LOOP_PASSES=off` | 124.1 / 73.5 |
| Titus, 2 passes | `LOOP_PASSES=2`, same adapter | 69.9 / 50.9 |
| Titus, 3 passes | `LOOP_PASSES=3` | 66.7 / 42.2 |
| xupremix, 2 passes | [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B) `ckpt_final.safetensors` + `.json` (revision `563e1c1`) on `/adapter`, `LOOP_ADAPTER=/adapter/ckpt_final.safetensors`, `LOOP_PASSES=2` | 68.0 / 49.0 |
| Loop4-HC v3.0, 3 passes | [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) `loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors` + `.json` (revision `4799cbc`) on `/adapter-loop4hc`, `LOOP_ADAPTER=/adapter-loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors`, `LOOP_PASSES=3` | 65.2 / 37.7 |
| Loop4-HC v3.0, Prompt-Split | the same, plus `LOOP_PROMPT_SPLIT=on` (the prompt runs at stock depth, generated tokens at 3 passes) | 52.1 / 38.2 |

Notes from LOOPED.md: xupremix's adapter at 2 passes thinks about four times as long on GSM8K problems, so an answer
takes about six times longer than stock. Loop4-HC uses about 55 GiB. `SPEC=off` turns drafting off, which shows what
drafting is worth: Titus at 3 passes drops to about 32 tok/s on both code and prose.

## Use it from a client or coding agent

Any OpenAI-compatible client works with these settings:

- base URL `http://127.0.0.1:8081/v1`
- API key: any value (the server has no key in this setup)
- model: `Qwen4-35B-A3B` (what `/v1/models` reports; the server serves one model and accepts any name)

```bash
curl -s http://127.0.0.1:8081/v1/models | jq -r '.data[].id'
```

For example, the [pi](https://github.com/badlogic/pi-mono) coding agent, in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "talus": {
      "baseUrl": "http://127.0.0.1:8081/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsStore": false,
        "supportsUsageInStreaming": true,
        "supportsStrictMode": false,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "Qwen4-35B-A3B",
          "name": "Qwen4-35B-A3B (Talus)",
          "reasoning": true,
          "input": ["text"],
          "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
          "contextWindow": 262144,
          "maxTokens": 32768,
          "thinkingLevelMap": {"minimal": "low", "medium": "high"}
        }
      ]
    }
  }
}
```

Two server rules to know:

- The server refuses Host headers that are not an IP address or `localhost`. Use `127.0.0.1` in the URL. If clients
  on other machines must use a hostname, put a reverse proxy in front that rewrites Host to `127.0.0.1`, and an API
  key or other access control with it.
- Qwen4's chat template accepts `reasoning_effort` `xhigh`, `high`, `low` and `off`. This fork maps any other value
  to the nearest one it accepts (`medium` becomes `high`).

## Troubleshooting

- **`entrypoint: set MODEL=flash-next or MODEL=qwen4`**: `-e MODEL=qwen4` is missing.
- **`entrypoint: LOOP_ADAPTER /adapter/... not found`**: the adapter directory is not mounted on `/adapter`, or the
  file name differs. Without `LOOP_ADAPTER`, the image looks for `/adapter/ckpt_final.safetensors` (the Flash-Next
  name), so set it for Titus's adapter.
- **`entrypoint: VISION_MMPROJ /models/mmproj-BF16.gguf not found (VISION=off for text only)`**: `mmproj-BF16.gguf`
  is not at the top of the directory mounted on `/models`. Download it, or set `-e VISION=off`.
- **The container exits right after the start, or the engine cannot open the GGUF, pack or MTP files**: the mount
  must be the directory that holds `talus/`, with the names from step 2
  (`talus/Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf`, `talus/pack`, `talus/mtp/rt`, `talus/expert-profile.bin`). Read
  `docker logs talus` for the path it tried.
- **The engine finds no GPU**: `/dev/kfd` or `/dev/dri` is not passed in, or the container lacks the devices'
  groups. Keep both `--device` flags and both `--group-add $(stat ...)` flags. The image has no `render` group by
  name, so `--group-add render` does not work; use the numeric ids.
- **The adapter is refused at load**: the loader checks the adapter against the model and names what does not match.
  Use the pinned revisions above. Titus's repository now also holds a newer adapter under the same file name at its
  top level, which this guide did not test.
- **Out of memory, or a very slow start**: another inference server is holding GPU memory. Stop it before you start
  this one. Two large models at once can freeze the machine. Check the kernel parameters in
  [Prerequisites](#prerequisites).
- **A client gets an error for its hostname**: see the Host header rule in
  [Use it](#use-it-from-a-client-or-coding-agent).
- **A download stopped**: run the same `hf download` command again; it resumes.

## Next steps

- Images: send an `image_url` part (a base64 `data:` URL) in a chat message. [VISION.md](../VISION.md) describes the
  image path.
- Qwen3.8-Flash-Next with its loop adapter, from the same image: `MODEL=flash-next`
  ([deploy/strix-halo](../../deploy/strix-halo/README.md#run)).
- Build the image yourself: [deploy/strix-halo, Build](../../deploy/strix-halo/README.md#build).
- Run it as a service: the same settings go into a Compose file. Use `restart: on-failure:3`, so that a bad setting
  does not restart forever.
- How the loop runs in the engine, and every check behind it: [LOOPED.md](../LOOPED.md).
- Upstream Talus, its installer and its released models: [nsbradley88/talus-public](https://github.com/nsbradley88/talus-public).

## Credits

- **[nsbradley88](https://github.com/nsbradley88/talus-public)**: Talus, the engine.
- **[Niko1221](https://github.com/Niko1221/Strata)**: Strata, which Talus is built on.
- **[alesha-pro](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp)**: the original looped-adapter port
  to Strata that this fork's loop is based on.
- **[Jason Titus](https://github.com/jasontitus/loopedqwen-next)**: the looped architecture and the default Qwen4
  adapter ([sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)).
- **[xupremix](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B)** and
  **[0xBakeer](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**: the other two Qwen4 adapters.
- **[kva19](https://github.com/nsbradley88/talus-public/pull/7)**: image input (strata-vision and the GENI path).
- Qwen for Qwen4-35B-A3B, Unsloth and ggml-org for the GGUF files, AMD for ROCm (TheRock).
