"""paired.py --bench-script: the greedy md5 of a fixed long prompt, then bench_server.py. usage: same as bench_server.py

The prompt length is --prefill-tokens (default 2400). The md5 of the 64-token completion goes into the JSON as
"prefill_greedy_md5" (strata/layer-major/run/greedy_prefill.py must sit next to bench_server.py's folder, see BUILD.md).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "..", "..", "bench")
LM = os.path.join(HERE, "..", "..", "layer-major", "run", "greedy_prefill.py")


def main(argv):
    out = argv[argv.index("--out") + 1]
    n = argv[argv.index("--prefill-tokens") + 1] if "--prefill-tokens" in argv else "2400"
    env = dict(os.environ, PYTHONPATH=BENCH)
    g = subprocess.run([sys.executable, LM, argv[0], n], capture_output=True, text=True, timeout=900, env=env)
    if g.returncode != 0:
        sys.stderr.write(g.stderr)
        return g.returncode
    b = subprocess.run([sys.executable, os.path.join(BENCH, "bench_server.py"), *argv])
    if b.returncode == 0 and os.path.exists(out):
        res = json.load(open(out, encoding="utf-8"))
        res["prefill_greedy_md5"] = g.stderr.split("md5 ")[1].split()[0]
        res["prefill_greedy_info"] = g.stderr.strip()
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    return b.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
