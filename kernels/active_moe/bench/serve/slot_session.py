"""paired.py / managed.py bench script for the slot-policy sweep (issues #94 and #99): one engine start, then

    slot_session.py URL NAME [chat]  --out FILE   the 6-turn chat_probe, 2 rounds (round 2 shows warm-up), then the fast-protocol decode bench
    slot_session.py URL NAME curve --out FILE   cold server: prompt A, prompt B, prompt A again, N tokens each, tok/s per 64-token window

Adds vram_free_mib (before the requests) and the engine's own counters (hit_pct, slot_replacements: cumulative over the whole
session) read the way quality/slot_point.py does, which stops the front end with SIGINT to get the report line.
STRATA_PRESERVE_THINKING=1 should be set for the chat mode (prefix reuse, as serve.sh does).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quality"))
import slot_point as sp  # noqa: E402

PROMPTS = {
    "A": "Write a long, detailed essay about the history of the Roman Empire, from the republic to the fall of the west.",
    "B": "Write a complete Python program that scrapes a web page, parses the links, stores them in SQLite, and has unit tests. Explain each part.",
}
WINDOW = 64


def stream(url, model, text, n):
    body = json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": n,
                       "messages": [{"role": "user", "content": text}],
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    stamps = []
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                for c in json.loads(line[6:]).get("choices", []):
                    if c.get("delta", {}).get("content"):
                        stamps.append(time.perf_counter())
    wins = [round(WINDOW / (stamps[i + WINDOW] - stamps[i]), 1) for i in range(0, len(stamps) - WINDOW, WINDOW)]
    tot = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 2 else 0.0
    return {"chunks": len(stamps), "tok_s": round(tot, 2), "windows": wins}


def main(argv):
    url, name = argv[0], argv[1]
    mode = argv[2] if argv[2] in ("chat", "curve") else "chat"   # paired.py passes flags instead of a mode: chat
    out = argv[argv.index("--out") + 1]
    port = int(url.rsplit(":", 1)[1])
    res = {"name": name, "mode": mode, "vram_free_mib": sp.free_mib()}
    n = int(os.environ.get("CURVE_TOKENS", "512"))
    if mode == "chat":
        env = dict(os.environ, PROBE_URL=url, PROBE_OUT=out + ".chat")
        subprocess.run([sys.executable, str(HERE / "chat_probe.py"), "2"], env=env, check=True, stdout=subprocess.DEVNULL)
        res["chat"] = json.load(open(out + ".chat"))
        subprocess.run([sys.executable, str(HERE.parent / "bench_server.py"), url, name, "--runs", "1", "--no-warmup",
                        "--decode-only", "--out", out + ".bench"], check=True, stdout=subprocess.DEVNULL)
        res["bench"] = json.load(open(out + ".bench"))
        # paired.py reads decode_tok_s: tokens per second over the 300-token replies of round 1 (r2: the second round)
        for r in (1, 2):
            t = [x for x in res["chat"] if x["round"] == r and x["reply_tokens"] >= 100]
            res["decode_tok_s" if r == 1 else "decode_tok_s_r2"] = round(
                sum(x["reply_tokens"] for x in t) / sum((x["reply_tokens"] - 1) / x["tok_s"] for x in t), 2)
        res["protocol"] = "chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1"
    else:
        with urllib.request.urlopen(url + "/v1/models") as r:
            model = json.load(r)["data"][0]["id"]
        res["curve"] = {f"{i}{k}": stream(url, model, PROMPTS[k], n) for i, k in enumerate("ABA")}
    res.update(sp.counters(port))
    json.dump(res, open(out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
