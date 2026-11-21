"""Compare quality runs: python compare.py REF.json OTHER.json [OTHER2.json ...]

Per prompt: the first differing character and word, and the word match fraction with the divergence ignored
(difflib.SequenceMatcher ratio on the word lists: 2 * matches / (len(a) + len(b)), 1.0 = same words in the same
order). Then the accuracy of every file (questions.json graded by run_quality.grade) and the questions it got wrong.
"""
import difflib
import json
import sys
from pathlib import Path


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def main(ref_path, *others):
    ref = json.load(open(ref_path))
    qs = json.load(open(Path(__file__).with_name("questions.json")))
    for path in others:
        cur = json.load(open(path))
        print(f"\n## {path} against {ref_path}\n")
        print("| prompt | tokens ref | tokens cur | first diff (char) | first diff (word) | word match |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r, c in zip(ref["prompts"], cur["prompts"]):
            wr, wc = r["text"].split(), c["text"].split()
            fd, fw = first_diff(r["text"], c["text"]), first_diff(wr, wc)
            ratio = difflib.SequenceMatcher(None, wr, wc, autojunk=False).ratio()
            same = "identical" if fd is None else fd
            print(f"| {r['kind']} | {r['completion_tokens']} | {c['completion_tokens']} | {same} | "
                  f"{'identical' if fw is None else fw} | {ratio:.3f} |")
    print("\n## accuracy\n")
    for path in (ref_path, *others):
        d = json.load(open(path))
        bad = [q for q in d["questions"] if not q["ok"]]
        print(f"{path}: {d.get('correct')}/{len(d['questions'])}")
        for q in bad:
            print(f"  wrong: {qs[q['id']]['question']} -> {q['answer']!r} (expected {qs[q['id']]['expected']})")
    if others:
        r = [q["answer"] for q in ref["questions"]]
        for path in others:
            cur = json.load(open(path))
            print(f"{path}: {sum(a != q['answer'] for a, q in zip(r, cur['questions']))} of {len(r)} answers differ in text from the reference")


if __name__ == "__main__":
    main(*sys.argv[1:])
