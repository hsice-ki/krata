"""Benchmark with the greedy text: bench_server.py, and the md5 of the greedy completion in its JSON.

paired.py calls it through --bench-script with the same arguments as bench_server.py:

    python bench/bench_greedy.py URL LABEL [flags] --out FILE

It runs vram/greedy.py (256 greedy tokens of the decode prompt) and writes that text to FILE.greedy.txt, then runs
bench_server.py with the same arguments, and adds "greedy_md5" and "greedy_chars" to FILE. Exit code: bench_server's.
"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    out = argv[argv.index("--out") + 1]
    greedy = subprocess.run([sys.executable, os.path.join(HERE, "vram", "greedy.py"), argv[0]],
                            capture_output=True, text=True, timeout=600)
    if greedy.returncode != 0:
        return greedy.returncode
    with open(out + ".greedy.txt", "w", encoding="utf-8") as f:
        f.write(greedy.stdout)
    bench = subprocess.run([sys.executable, os.path.join(HERE, "bench_server.py"), *argv])
    if bench.returncode == 0 and os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            res = json.load(f)
        res["greedy_md5"] = hashlib.md5(greedy.stdout.encode("utf-8")).hexdigest()
        res["greedy_chars"] = len(greedy.stdout)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return bench.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
