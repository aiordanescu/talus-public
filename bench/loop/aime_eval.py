#!/usr/bin/env python3
"""AIME 2025 (MathArena/aime_2025, 30 problems, integer answers 0-999) against a talus-server (stdlib only).

    python3 aime_eval.py --url http://127.0.0.1:8081 --label tt3 --out aime25/tt3.jsonl

One arm per server start (Talus sets the loop passes at start, not per request): run it once against the looped
server and once against the stock one, same seeds (2000 + problem index + 100 * sample). Thinking on at the server's
default effort, the model card's thinking sampling (temperature 1.0, top_p 0.95, top_k 20), max_tokens 24576.
Graded on the last integer after "ANSWER:" (else \\boxed{}, else the last integer). Resumable: rows already in the
output are skipped. Same prompt, seeds and grading as ryzenpc/strata-qwen4/bench/aime.py.
"""
import argparse, json, pathlib, re, statistics, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8081")
ap.add_argument("--label", required=True)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=24576)
ap.add_argument("--problems", default=str(pathlib.Path(__file__).with_name("aime25.jsonl")))
ap.add_argument("--out", required=True)
a = ap.parse_args()

PROMPT = ("Solve the following competition math problem. The answer is an integer from 0 to 999. Reason it through, "
          "then give the final answer on the last line in the form 'ANSWER: <integer>'.\n\n{q}")


def num(s):
    s = (s or "").replace(",", "")
    m = re.findall(r"ANSWER:\s*\**\s*(-?\d+)", s) or re.findall(r"\\boxed\{(-?\d+)\}", s) or re.findall(r"-?\d+", s)
    return int(m[-1]) if m else None


rows = [json.loads(l) for l in open(a.problems)]
outp = pathlib.Path(a.out)
outp.parent.mkdir(parents=True, exist_ok=True)
done = set()
if outp.exists():
    for line in outp.read_text().splitlines():
        r = json.loads(line)
        done.add((r["i"], r["sample"]))
with outp.open("a") as f:
    for s in range(a.samples):
        for i, r in enumerate(rows):
            if (i, s) in done:
                continue
            body = {"messages": [{"role": "user", "content": PROMPT.format(q=r["problem"])}],
                    "max_tokens": a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                    "seed": 2000 + i + 100 * s}
            req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=7200) as resp:
                    d = json.load(resp)
            except Exception as e:  # leave the row out so a rerun retries it
                print(a.label, i, s, "ERROR", repr(e), flush=True)
                time.sleep(20)
                continue
            el = time.time() - t0
            content = d["choices"][0]["message"].get("content") or ""
            u, tm = d.get("usage", {}), d.get("timings", {})
            pred = num(content)
            rec = {"label": a.label, "i": i, "sample": s, "gold": int(r["answer"]), "pred": pred,
                   "ok": pred == int(r["answer"]), "finish": d["choices"][0].get("finish_reason"),
                   "completion_tokens": u.get("completion_tokens"),
                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "tok_s": tm.get("predicted_per_second"), "elapsed_s": round(el, 1), "content_tail": content[-160:]}
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(a.label, i, s, pred, rec["gold"], rec["ok"], rec["completion_tokens"], rec["tok_s"], flush=True)

rs = [json.loads(l) for l in outp.read_text().splitlines()]
print("SUMMARY " + json.dumps({
    "label": a.label, "n": len(rs), "correct": sum(r["ok"] for r in rs),
    "acc": round(100 * sum(r["ok"] for r in rs) / max(len(rs), 1), 1),
    "capped": sum(r["finish"] == "length" for r in rs),
    "mean_tokens": round(statistics.mean(r["completion_tokens"] or 0 for r in rs)) if rs else 0,
    "mean_tok_s": round(statistics.mean([r["tok_s"] for r in rs if r["tok_s"]] or [0]), 1),
    "total_s": round(sum(r["elapsed_s"] for r in rs))}))
