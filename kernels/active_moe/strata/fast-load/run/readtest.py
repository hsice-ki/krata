"""Cold-read throughput of the GGUF: evict it (fadvise DONTNEED), then read it all with N threads. usage: readtest.py N CHUNK_MB"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

P = os.path.expanduser("~/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
n, chunk = int(sys.argv[1]), int(sys.argv[2]) << 20
fd = os.open(P, os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
size = os.fstat(fd).st_size
offs = list(range(0, size, chunk))


def work(off):
    b = bytearray(min(chunk, size - off))
    return os.preadv(fd, [b], off)


t0 = time.time()
with ThreadPoolExecutor(n) as ex:
    tot = sum(ex.map(work, offs))
dt = time.time() - t0
print(f"threads {n} chunk_mb {chunk >> 20}: read {tot / 2**30:.2f} GiB in {dt:.1f} s = {tot / 2**30 / dt:.2f} GiB/s")
