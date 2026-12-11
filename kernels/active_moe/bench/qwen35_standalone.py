"""Time the standalone runner with the workload of bench/sglang_qwen35.sh: one sequence, random token ids.

  python3 bench/qwen35_standalone.py MODEL_DIR OUTPUT.json

Prefill is the time to the first token for 512, 2048 and 8192 prompt tokens. Decode is 511 greedy tokens after a
128-token prompt. There is no server, so no HTTP, tokenizer or scheduler time is included.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen35_runner import Qwen35Runner  # noqa: E402

RUNS, GAP, PROMPTS, DECODE_PROMPTS = 5, 10, 16, 8


def prompt(length, seed):
    return torch.randint(1000, 200000, (length,), generator=torch.Generator().manual_seed(seed))


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def main(model_dir, output):
    runner = Qwen35Runner(model_dir)
    for length in (512, 2048, 8192, 128):  # warm the kernels and the allocator
        runner.reset()
        runner.prefill(prompt(length, 0))
    for _ in range(32):
        runner.decode(1000)
    results = {}
    for length in (512, 2048, 8192):
        values = []
        for run in range(1, RUNS + 1):
            time.sleep(GAP)
            seconds = []
            for n in range(PROMPTS):
                runner.reset()
                ids = prompt(length, 1000 * run + n)
                seconds.append(timed(lambda ids=ids: int(runner.prefill(ids).argmax()))[1])
            values.append({"ttft_ms": 1e3 * statistics.mean(seconds), "input_tok_s": length * PROMPTS / sum(seconds)})
        results[f"prefill_{length}"] = values
        print(length, values, flush=True)
    values = []
    for run in range(1, RUNS + 1):
        time.sleep(GAP)
        total = 0.0
        for n in range(DECODE_PROMPTS):
            runner.reset()
            token = int(runner.prefill(prompt(128, 1000 * run + n)).argmax())

            def decode(token=token):
                for _ in range(511):
                    # reading the token waits for the kernel, as a server must before the next step
                    token = int(runner.decode(token)[0])

            total += timed(decode)[1]
        count = 511 * DECODE_PROMPTS
        values.append({"ms_per_token": 1e3 * total / count, "tok_s": count / total})
    results["decode"] = values
    print("decode", values, flush=True)
    Path(output).write_text(json.dumps(results, indent=1))
    for name, rows in results.items():
        for key in rows[0]:
            data = [r[key] for r in rows]
            print(f"{name} {key}: median {statistics.median(data):.2f} [{min(data):.2f}, {max(data):.2f}]")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
