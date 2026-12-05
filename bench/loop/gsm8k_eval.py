#!/usr/bin/env python3
"""GSM8K-20 reasoning check against an OpenAI-compatible talus-server (stock vs looped Qwen4-35B-A3B).

    python3 gsm8k_eval.py --url http://localhost:8081 --label stock --samples 2 --max-tokens 8192 --out stock.jsonl

Server-default sampling (talus-strix: temperature 1.0, top_p 0.95, top_k 20) and reasoning effort, one request at a
time. Grades the last number after "Answer:" (else the last number in the reply) against GSM8K's gold answer.
"""
import argparse, json, re, time, urllib.request, pathlib, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8081")
ap.add_argument("--label", required=True)
ap.add_argument("--samples", type=int, default=2)
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--problems", default=str(pathlib.Path(__file__).with_name("gsm8k20.json")))
ap.add_argument("--out", required=True)
a = ap.parse_args()

probs = json.load(open(a.problems))
PROMPT = "Solve this problem. Give the final answer on the last line as 'Answer: <number>'.\n\n{q}"


def num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"Answer:\s*\**\s*(-?\d+(?:\.\d+)?)", s)
    if not m:
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m[-1])
    return str(int(v)) if v == int(v) else str(v)


done = set()
outp = pathlib.Path(a.out)
if outp.exists():
    for line in outp.read_text().splitlines():
        r = json.loads(line)
        done.add((r["id"], r["sample"]))
with outp.open("a") as f:
    for s in range(a.samples):
        for p in probs:
            if (p["id"], s) in done:
                continue
            body = {"messages": [{"role": "user", "content": PROMPT.format(q=p["question"])}], "max_tokens": a.max_tokens}
            req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.load(r)
            el = time.time() - t0
            m = d["choices"][0]["message"]
            content = m.get("content") or ""
            tm = d.get("timings", {})
            pred = num(content)
            rec = {"label": a.label, "id": p["id"], "sample": s, "gold": p["gold"], "pred": pred,
                   "correct": pred == p["gold"], "finish": d["choices"][0].get("finish_reason"),
                   "completion_tokens": d["usage"]["completion_tokens"],
                   "reasoning_tokens": d["usage"].get("completion_tokens_details", {}).get("reasoning_tokens"),
                   "tok_s": tm.get("predicted_per_second"), "elapsed_s": round(el, 1), "content_tail": content[-200:]}
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(a.label, p["id"], s, rec["pred"], p["gold"], rec["correct"], rec["completion_tokens"], rec["tok_s"], flush=True)

rs = [json.loads(l) for l in outp.read_text().splitlines()]
print(json.dumps({"label": a.label, "n": len(rs), "correct": sum(r["correct"] for r in rs),
                  "acc": round(100 * sum(r["correct"] for r in rs) / len(rs), 1),
                  "mean_tokens": round(statistics.mean(r["completion_tokens"] for r in rs)),
                  "capped": sum(r["finish"] == "length" for r in rs),
                  "mean_tok_s": round(statistics.mean(r["tok_s"] for r in rs if r["tok_s"]), 1)}))
