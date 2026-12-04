# Image input for Qwen3.8-Flash-Next and Qwen4-35B-A3B (strata-vision + GENI)

This is the `strix` branch of aiordanescu/talus-public: `qwen4-35b-a3b` (the loop adapter of `looped-qwen` plus
Qwen4-35B-A3B) with image input merged in. Both models take images: their projectors are both `qwen3vl_merger`
(unsloth's `mmproj-BF16.gguf`), and the GENI path reads its width, M-RoPE sections (11/11/10/0) and `<|image_pad|>` id
(248056) from the model, so the same engine code serves Flash-Next (n_embd 2560) and Qwen4-35B-A3B (2048).

## Credit

The image path is **kva19's work**: [nsbradley88/talus-public#7](https://github.com/nsbradley88/talus-public/pull/7)
("Vision support for Qwen3.8-Flash-Next (GENI + strata-vision)") and its follow-up on kva19's fork,
`kva19/vision-v014` (`fe6f17e`, the port to the v0.1.4 request parser). Both are merged here as kva19's commits:
- `vision.rs`: the encoder subprocess and its content-hash cache;
- the `GENI` line with `img_keys`;
- the `"vision"` config block;
- `tools/vision/strata_vision.cpp`.

The test suite is kva19's too ([gist](https://gist.github.com/kva19/fb19ac75ce9d1dd259583145cac59449)).

The fixes on top (commit "vision: v0.1.9 build and the #7 review fixes") follow the list the Talus maintainer posted
in that PR's review. kva19 is credited as a co-author of that commit. Upstream Talus plans its own opt-in Flash-Next
preview of this design. This branch is not that release.

## How it works

1. The frontend (`openai_to_messages`, `/v1/chat/completions` only) turns each image part into one marker character,
   U+10FFFD.
2. Before rendering, the server decodes every image and hands it to `strata-vision`:
   - it decodes base64 `data:` URLs;
   - it fetches http(s) URLs only when `vision.fetch_urls` is on.

   `strata-vision` is llama.cpp's mtmd with the model's mmproj, running on the CPU. It is resident: `ENC <img> <out>`
   answers `OK <n> <nx> <ny>` and writes an SVE1 embeddings file.
3. The rendered prompt is split at the markers:
   - each text piece is tokenized exactly as on the text path, so control tokens a user typed stay plain text;
   - picture k's `<|vision_start|>`, `<|image_pad|>` × n_k and `<|vision_end|>` ids go in between, at token level.
4. The engine gets `GENI <max_new> img_keys=<k1>,<k2> <combined.sve> <ids>`. It needs `--vision`, which talus-server
   adds when the config has a `"vision"` block. The engine:
   - places the rows at the pad tokens;
   - gives them their 2-D M-RoPE positions;
   - keys its conversation cache on `img_keys`, a 64-bit FNV-1a hash of the image bytes. So a repeated picture is a
     prefix hit even though the encoder is not bit-reproducible.

   With the loop adapter loaded, the picture rows enter at the embedding layer and the looped schedule runs on top
   unchanged.

Every image that cannot be used gets a 400, never an answer without the picture. That covers:
- bad base64;
- any URL scheme other than `data:` and http(s);
- http(s) URLs while `fetch_urls` is off;
- a fetch failure;
- an encoder `ERR`, such as a format stb_image does not read (WebP and others);
- a marker count that does not match the image count.

`/v1/messages` (Anthropic) and `/v1/responses` keep their 400 for image parts.

## Config

```json
"vision": {
  "exe": "/opt/talus/bin/strata-vision",
  "mmproj": "/models/mmproj-BF16.gguf",
  "model": "/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
  "flash_attn": "on",
  "fetch_urls": false,
  "threads": 16, "max_tokens": 1024, "min_tokens": 0
}
```

For Qwen4-35B-A3B, `mmproj` is its own projector and `model` its GGUF (`Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf`).
Only `exe`, `mmproj` and `model` are required; `model` is opened vocab-only. `flash_attn` is always passed, and
defaults to `on`. Left to itself, strata-vision turns flash attention off on AVX-512 builds, and the encoder then
needs 12-18 GB instead of ~1.7 GiB.

The encoder starts in the background when the server starts. `/health`, `/v1/models` and `/props` report image input
when the block is present.

## Build (gfx1151 box, ROCm 7.14.1)

The encoder builds against a newer llama.cpp than the engine's pin: `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`
(master, 2026-12-04). The pin (`3cf03257f219afbe7334045ff7c6a06ac68c627d`, the tree `-DSTRATA_GGML_DIR` takes) refuses
Qwen4-35B-A3B's vocabulary (`unknown pre-tokenizer type: 'qwen4'`), and the encoder opens the model's GGUF vocab-only.
`strata_vision.cpp` builds unchanged against it, and one encoder serves both models: on Flash-Next's projector its
embeddings match the pin's build (cosine 0.99997 on a test picture). It builds portable by default (AVX2 baseline,
static, CPU only):

```
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=<llama.cpp at a4e5552>
cmake --build build-vision --target strata-vision      # -> build-vision/bin/strata-vision
```

The engine and server build as usual (`./build.sh`, `cargo build --release -p talus-cli -p talus-server`). The
Flash-Next kernels are shape 0 (`-DTALUS_QWEN4EXP_SHAPE=0`, the default).

## Limits

- Only images, on `/v1/chat/completions`: no video frames, no Anthropic image blocks, no Responses `input_image`.
- With `--vision`, the engine serves every request, text ones included, from its C++ serve loop. The Rust serve
  loop takes images only with `TALUS_FN_RUST_VISION=1`, which is upstream's opt-in. The loop adapter already keeps
  the Rust P2-P5 hooks off, but text requests should still be re-checked on a vision build. The GPU test does that.
- Formats are whatever stb_image reads: JPEG, PNG, BMP, GIF, TGA, PSD, HDR and PNM. Strata's server converts WebP
  first; talus-server does not.
