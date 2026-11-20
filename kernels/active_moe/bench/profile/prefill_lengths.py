"""Whole-model prefill tokens/s against prompt length, for any OpenAI-compatible server (Strata, llama.cpp).

Prefill speed is the prompt's token count (usage.prompt_tokens, from the server) divided by the time to the first
content token of a 1-token completion. Every run starts with a new random id line, so no prefix cache is reused.
The prompt length is set without a tokenizer: the server counts tokens for two short prompts, the token count is a
linear function of the number of repeated paragraphs, and the remainder is filled with words. The exact count the
server reports is what is kept, so a target that is off by a few tokens shows in the output.

Usage: python prefill_lengths.py URL LABEL OUT.json [--lengths 256,1024,2397,8000] [--runs 5 ...]
  --runs N         timed runs per length (one warm-up before them unless --no-warmup)
  --runs-for L:N   per-length run count, e.g. 8000:3 (repeatable)
  --no-warmup      skip the warm-up (used for a traced request after a warm-up)
  --lengths-only   print the calibration and the prompts' token counts, no timed runs
  --fixed-plan K,W reuse the paragraph and word counts of an earlier run (no calibration requests, so a traced run
                   holds only its own request)
"""
import argparse
import json
import os
import statistics
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import bench_server  # noqa: E402  (run(), model_id(), PARAGRAPH: the same client as the decode and prefill bench)

FILLER = " and"  # one token per repeat


def make_prompt(k, tail_words=0):
    tail = FILLER * tail_words
    return (f"Run id {uuid.uuid4().hex}.\n\n" + bench_server.PARAGRAPH * k + tail +
            "\nSummarize the text above in one sentence.")


def prompt_tokens(url, model, prompt):
    r = bench_server.run(url, model, prompt, 1)
    if r[2] is None:
        raise SystemExit(f"error: {url} omitted usage.prompt_tokens; prefill speed cannot be computed")
    return r


def plan(url, model, target):
    """Pick (paragraphs, words) for a prompt of about `target` tokens, from two small calibration prompts."""
    p1 = prompt_tokens(url, model, make_prompt(1))[2]
    p33 = prompt_tokens(url, model, make_prompt(33))[2]
    per_para = (p33 - p1) / 32.0
    base = p1 - per_para            # tokens outside the paragraphs (template, id line, question)
    k = max(0, int((target - base) // per_para))
    rest = target - (base + per_para * k)
    words = max(0, int(round(rest / 1.0)))  # FILLER is about one token per word; the server count is kept
    words = min(words, 200)
    return k, words, per_para, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("label")
    ap.add_argument("out")
    ap.add_argument("--lengths", default="256,1024,2397,8000")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--runs-for", action="append", default=[])
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--lengths-only", action="store_true")
    ap.add_argument("--fixed-plan", default="", help="K,W from an earlier run: skip the calibration requests")
    a = ap.parse_args()
    per_len = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.runs_for}
    model = bench_server.model_id(a.url)
    targets = [int(x) for x in a.lengths.split(",")]
    res = {"engine": a.label, "model": model, "lengths": {}}
    for t in targets:
        if a.fixed_plan:
            k, words = (int(x) for x in a.fixed_plan.split(","))
            per_para, base = 0.0, 0.0
        else:
            k, words, per_para, base = plan(a.url, model, t)
        print(f"target {t}: {k} paragraphs (+{words} words), {per_para:.1f} tokens per paragraph, base {base:.0f}",
              file=sys.stderr)
        if a.lengths_only:
            p = prompt_tokens(a.url, model, make_prompt(k, words))
            print(f"  prompt_tokens {p[2]}", file=sys.stderr)
            continue
        n = per_len.get(t, a.runs)
        if not a.no_warmup:
            prompt_tokens(a.url, model, make_prompt(k, words))
        runs = []
        for _ in range(n):
            ttft, _, pt, _ = prompt_tokens(a.url, model, make_prompt(k, words))
            runs.append({"prompt_tokens": pt, "ttft_s": ttft, "prefill_tok_s": pt / ttft})
            print(f"  {t}: prompt_tokens {pt} ttft {ttft:.3f} s -> {pt / ttft:.1f} tok/s", file=sys.stderr)
        tps = [r["prefill_tok_s"] for r in runs]
        res["lengths"][str(t)] = {
            "prompt_tokens": sorted({r["prompt_tokens"] for r in runs}),
            "runs": runs,
            "prefill_tok_s_median": round(statistics.median(tps), 2),
            "prefill_tok_s_min": round(min(tps), 2),
            "prefill_tok_s_max": round(max(tps), 2),
        }
        print(json.dumps({k2: v for k2, v in res["lengths"][str(t)].items() if k2 != "runs"}), file=sys.stderr)
    if not a.lengths_only:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps({"engine": a.label, **{k2: {"tok_s": v["prefill_tok_s_median"],
                                                     "prompt_tokens": v["prompt_tokens"]}
                                                  for k2, v in res["lengths"].items()}}))


if __name__ == "__main__":
    main()
