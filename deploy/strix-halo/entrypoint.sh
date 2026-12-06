#!/bin/bash
# talus-strix entrypoint: writes the talus-server run config from the environment, then runs the server.
# One image serves either model; the stack file picks it with MODEL and sets every other value literally.
#   MODEL          flash-next | qwen4                                    (required)
#   MAX_CONTEXT    tokens                                                default 262144
#   SPEC           on (MTP + draft vocab) | off (plain decode)           default on
#   VISION         on (image input: strata-vision on the CPU + the engine's --vision) | off   default on
#   VISION_MMPROJ  the projector GGUF                                    default /models/mmproj-BF16.gguf
#   VISION_MODEL  GGUF the encoder opens vocab-only (default: the engine's GGUF)
#   VISION_THREADS encoder CPU threads                                   default strata-vision's
#   VISION_FETCH_URLS "1": fetch http(s) image URLs too (else 400)       default 0
#   MODEL_NAME     the name /v1/models reports (requests may send any)   default Qwen3.8-Flash-Next | Qwen4-35B-A3B
#   REASONING_EFFORT default effort when a request sends none            default talus-server's
#   EXTRA_ARGS     more engine flags, appended (space-separated)
#   HOST / PORT    listen address                                        default 0.0.0.0 / 8081
# The loop adapter (docs/LOOPED.md; mount it on /adapter), either model:
#   LOOP_PASSES    1..8, or off (stock)       default 2 for flash-next, off for qwen4 (1 = the reference's T=1 control)
#   LOOP_ADAPTER   adapter .safetensors (its sibling .json is read too)  default /adapter/ckpt_final.safetensors
#   LOOP_CD_OMEGA  LoopCD-Hidden weight                                  default the checkpoint's loop_cd_omega
#   SLOT_SAVE_PATH  a directory for slot SAVE / RESTORE (POST /slots/0?action=save {"filename": ...}); unset = off
#   LOOP_PROMPT_SPLIT on|off  Loop4-HC v3.0 only: prompt at stock depth, generation at T   default off (Uniform)
# Loop4-HC v3.0 (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B): LOOP_ADAPTER=/adapter/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors
# Flash-Next mounts /models = qwen3.8-flash-next, /talus = Talus pack + MTP.
# Qwen4 mounts /models = /opt/llm-models/qwen4-35b-a3b: talus/ = unfused GGUF, pack, MTP, profile; mmproj-BF16.gguf.
set -euo pipefail
MODEL=${MODEL:?entrypoint: set MODEL=flash-next or MODEL=qwen4}
MAX_CONTEXT=${MAX_CONTEXT:-262144}
SPEC=${SPEC:-on}
VISION=${VISION:-on}
VISION_MMPROJ=${VISION_MMPROJ:-/models/mmproj-BF16.gguf}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8081}
T=/opt/talus
args=(); env_extra=""
case "$MODEL" in
  flash-next)
    MODEL_NAME=${MODEL_NAME:-Qwen3.8-Flash-Next}
    LOOP_PASSES=${LOOP_PASSES:-2}
    GGUF=/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
    PACK=/talus/pack; MTP=/talus/mtp/rt; KLIB=$T/lib/s0/libtalus_kernels.so
    # Talus's shipped Flash-Next args (talus-setup's run config)
    args=(--pack $PACK --native $GGUF
          --expert-profile $T/data/expert-profile.bin --expert-cache 24576 --resident-budget-gib 55 --prefill auto:16384)
    mtp_extra=(--mtp-q4 head)
    ;;
  qwen4)
    MODEL_NAME=${MODEL_NAME:-Qwen4-35B-A3B}
    LOOP_PASSES=${LOOP_PASSES:-off}
    GGUF=/models/talus/Qwen4-35B-A3B-UD-IQ4_XS-talus.gguf
    PACK=/models/talus/pack; MTP=/models/talus/mtp/rt; KLIB=$T/lib/s1/libtalus_kernels.so
    # docs/QWEN4_35B_A3B.md args (the q4.json run config)
    args=(--pack $PACK --native $GGUF
          --expert-cache 10240 --expert-profile /models/talus/expert-profile.bin --prefill auto:16384)
    mtp_extra=()
    ;;
  *) echo "entrypoint: MODEL=$MODEL: use flash-next or qwen4" >&2; exit 2 ;;
esac
LOOP_ADAPTER=${LOOP_ADAPTER:-/adapter/ckpt_final.safetensors}
args+=(--max-context "$MAX_CONTEXT" --kv int8)
if [ "$SPEC" = off ]; then
  args+=(--spec 2 --suffix-draft 0); env_extra=', "TALUS_COPY": "0"'
else
  args+=(--spec 5 --spec-min-p 0.5 --mtp $MTP --mtp-window 8192 --mtp-draft-vocab $T/data/draft_vocab_en.bin ${mtp_extra[@]+"${mtp_extra[@]}"})
fi
if [ "$LOOP_PASSES" != off ]; then
  [ -f "$LOOP_ADAPTER" ] || { echo "entrypoint: LOOP_ADAPTER $LOOP_ADAPTER not found" >&2; exit 2; }
  args+=(--loop-adapter "$LOOP_ADAPTER" --loop-passes "$LOOP_PASSES")
  if [ -n "${LOOP_CD_OMEGA:-}" ]; then args+=(--loop-cd-omega "$LOOP_CD_OMEGA"); fi
  if [ -n "${LOOP_PROMPT_SPLIT:-}" ]; then args+=(--loop-prompt-split "$LOOP_PROMPT_SPLIT"); fi
fi
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && args+=($EXTRA_ARGS)
args+=(--serve)   # talus-server adds --vision before --serve when the config has a "vision" block
q() { local s=${1//\\/\\\\}; printf '"%s"' "${s//\"/\\\"}"; }
ja=""; for a in "${args[@]}"; do ja+="${ja:+, }$(q "$a")"; done
effort=""; [ -n "${REASONING_EFFORT:-}" ] && effort="\"reasoning_effort\": $(q "$REASONING_EFFORT"),"
vision=""
if [ "$VISION" = on ]; then
  [ -f "$VISION_MMPROJ" ] || { echo "entrypoint: VISION_MMPROJ $VISION_MMPROJ not found (VISION=off for text only)" >&2; exit 2; }
  vt=""; [ -n "${VISION_THREADS:-}" ] && vt=", \"threads\": $VISION_THREADS"
  fu=false; [ "${VISION_FETCH_URLS:-0}" = 1 ] && fu=true
  vision="\"vision\": {\"exe\": \"$T/bin/strata-vision\", \"mmproj\": $(q "$VISION_MMPROJ"), \"model\": $(q "${VISION_MODEL:-$GGUF}"),
            \"flash_attn\": \"on\", \"fetch_urls\": $fu$vt},"
fi
cat > /tmp/talus.json <<JSON
{
 "exe": "$T/bin/talus-cli",
 "args": [$ja],
 "cwd": "$T",
 "tokenizer": "$PACK/tokenizer",
 "model_name": $(q "$MODEL_NAME"),
 "stop_tokens": ["<|im_end|>"],
 "lib_dirs": ["$T/lib", "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib", "/opt/rocm/lib/llvm/lib"],
 "host": $(q "$HOST"), "port": $PORT, "backend": "hip", "open_browser": false, $effort $vision
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
 "env": {"STRATA_PF_FUSED": "1", "STRATA_PF_GEMM": "1", "STRATA_HC_UPMIX": "1", "STRATA_PA_FAST": "1",
         "STRATA_HIP_WMMA": "1", "STRATA_SELECT_WMMA": "1", "STRATA_HC_Q8": "1", "STRATA_PF_SWITCH_MIN_T": "0",
         "STRATA_PREFILL_STREAM_MIN": "128", "TALUS_KERNELS_LIB": "$KLIB"$env_extra}
}
JSON
echo "entrypoint: talus $TALUS_COMMIT, model $MODEL, loop passes $LOOP_PASSES${LOOP_PROMPT_SPLIT:+ prompt-split $LOOP_PROMPT_SPLIT}, max context $MAX_CONTEXT, spec $SPEC, vision $VISION" >&2
cat /tmp/talus.json >&2
srv=(--config /tmp/talus.json --host "$HOST" --port "$PORT")
# SLOT_SAVE_PATH: a directory for POST /slots/0?action=save|restore (session files; off when unset)
if [ -n "${SLOT_SAVE_PATH:-}" ]; then srv+=(--slot-save-path "$SLOT_SAVE_PATH"); fi
exec $T/bin/talus-server "${srv[@]}"
