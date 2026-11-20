"""Theoretical and measured DRAM bandwidth of the current GPU."""
import ctypes, glob, json, os, time, torch

lib = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_runtime", "lib", "libcudart.so*"))[0]
rt = ctypes.CDLL(lib)
def attr(a):
    v = ctypes.c_int()
    assert rt.cudaDeviceGetAttribute(ctypes.byref(v), a, torch.cuda.current_device()) == 0
    return v.value
clock_khz, bus_bits = attr(36), attr(37)  # cudaDevAttrMemoryClockRate, cudaDevAttrGlobalMemoryBusWidth
peak = 2 * clock_khz * 1e3 * bus_bits / 8 / 1e9  # DDR: two transfers per clock

a = torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda"); b = torch.empty_like(a)
for _ in range(5): b.copy_(a)
torch.cuda.synchronize(); t = time.perf_counter(); n = 50
for _ in range(n): b.copy_(a)
torch.cuda.synchronize()
copy = 2 * a.numel() * n / (time.perf_counter() - t) / 1e9  # read + write
print(json.dumps({"device": torch.cuda.get_device_name(), "mem_clock_mhz": clock_khz / 1e3, "bus_bits": bus_bits,
                  "peak_gb_s": round(peak, 1), "copy_gb_s": round(copy, 1), "copy_pct_of_peak": round(100 * copy / peak, 1)}))
