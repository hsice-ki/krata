"""Quality run against one server: python run_quality.py URL OUT.json [--no-prompts] [--no-questions]

Prompts (prompts.json): greedy, thinking off, 256 tokens. (The q36 engine returns no logprobs and the server has no
echo, so there is no log-probability score; the token ids are not returned either: compare.py works on words.)
Questions (questions.json): greedy, thinking off, 32 tokens, graded by string match (see grade).
Both go through the decode path of the engine (a prompt of a few dozen tokens, then token-by-token decode).
Run it under bench/managed.py once per engine setting, then compare with compare_quality.py.
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUFFIX = "\n\nAnswer with only the final answer, no explanation."


def chat(url, model, text, max_tokens):
    body = {"model": model, "stream": False, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def grade(answer, expected):
    """True when an expected string occurs in the answer (lower case, thousands commas removed, not inside a longer number)."""
    a = re.sub(r"(?<=\d),(?=\d{3})", "", answer.lower())
    return any(re.search(r"(?<![\d.])" + re.escape(e.lower().replace(",", "")) + r"(?![\d])", a) for e in expected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("out")
    p.add_argument("--no-prompts", action="store_true")
    p.add_argument("--no-questions", action="store_true")
    n = p.parse_args()
    with urllib.request.urlopen(n.url + "/v1/models") as r:
        model = json.load(r)["data"][0]["id"]
    res = {"prompts": [], "questions": []}
    if not n.no_prompts:
        for e in json.load(open(HERE / "prompts.json")):
            o = chat(n.url, model, e["prompt"], 256)
            res["prompts"].append({"id": e["id"], "kind": e["kind"], "text": o["choices"][0]["message"]["content"],
                                   "completion_tokens": o["usage"]["completion_tokens"]})
    if not n.no_questions:
        for e in json.load(open(HERE / "questions.json")):
            o = chat(n.url, model, e["question"] + SUFFIX, 32)
            a = o["choices"][0]["message"]["content"]
            res["questions"].append({"id": e["id"], "answer": a, "ok": grade(a, e["expected"])})
        res["correct"] = sum(q["ok"] for q in res["questions"])
    Path(n.out).write_text(json.dumps(res, indent=1))
    print("prompts", len(res["prompts"]), "correct", res.get("correct"))


if __name__ == "__main__":
    sys.exit(main())
