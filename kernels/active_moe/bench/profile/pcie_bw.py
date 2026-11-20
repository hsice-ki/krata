"""Host-to-device and device-to-host bandwidth of the RTX 3050's PCIe link, for 2 MB and 64 MB copies.

Pinned and pageable host memory. Each size: 5 warm-up copies, then 50 timed copies with CUDA events.
Reports median, min and max (GB/s, and ms per copy). A background thread samples the link generation and
width with nvidia-smi while the copies run, so the link state under load is recorded too.

Usage (on the host, GPU 0 only):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python pcie_bw.py > pcie_bw.json
"""
import json
import statistics
import subprocess
import threading
import time

import torch

SIZES_MB = [2, 64]
WARMUP, RUNS = 5, 50


def sample_link(stop, samples):
    while not stop.is_set():
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,"
             "clocks.sm,clocks.mem", "--format=csv,noheader,nounits"],
            capture_output=True, text=True).stdout.strip()
        samples.append(out)
        time.sleep(0.05)


def time_copies(dst, src, n):
    """Timed copies. Returns the per-copy times in ms."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(n):
        start.record()
        dst.copy_(src, non_blocking=False)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def summarize(times, nbytes):
    gbs = [nbytes / (t * 1e-3) / 1e9 for t in times]
    return {
        "ms_median": round(statistics.median(times), 4),
        "ms_min": round(min(times), 4),
        "ms_max": round(max(times), 4),
        "gb_s_median": round(statistics.median(gbs), 3),
        "gb_s_min": round(min(gbs), 3),
        "gb_s_max": round(max(gbs), 3),
    }


def main():
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    stop, samples = threading.Event(), []
    sampler = threading.Thread(target=sample_link, args=(stop, samples), daemon=True)
    idle = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,"
                           "pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    result = {"gpu": name, "link_before_test": idle, "runs": RUNS, "warmup": WARMUP, "results": []}
    sampler.start()
    for mb in SIZES_MB:
        nbytes = mb * 1024 * 1024
        n = nbytes // 4
        dev_buf = torch.empty(n, dtype=torch.float32, device=dev)
        for pinned in (True, False):
            host = torch.empty(n, dtype=torch.float32, pin_memory=pinned)
            host.normal_()
            dev_buf.normal_()
            for direction in ("host_to_device", "device_to_host"):
                if direction == "host_to_device":
                    dst, src = dev_buf, host
                else:
                    dst, src = host, dev_buf
                time_copies(dst, src, WARMUP)
                times = time_copies(dst, src, RUNS)
                row = {"size_mb": mb, "host_memory": "pinned" if pinned else "pageable",
                       "direction": direction}
                row.update(summarize(times, nbytes))
                result["results"].append(row)
                print(json.dumps(row), flush=True)
            del host
    stop.set()
    sampler.join(timeout=5)
    gens = sorted(set(samples))
    result["link_samples_during_copies"] = gens
    result["link_before_test"] = idle
    print(json.dumps({"link_samples_during_copies": gens}), flush=True)
    with open("pcie_bw.json", "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
