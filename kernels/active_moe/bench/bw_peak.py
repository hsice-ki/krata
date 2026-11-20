"""Theoretical and measured DRAM bandwidth of the current GPU."""
import json, time, torch


def memory_attrs(dev):
    """Returns (memory clock in kHz, memory bus width in bits) for CUDA device `dev`."""
    p = torch.cuda.get_device_properties(dev)
    clock, bus = getattr(p, "memory_clock_rate", None), getattr(p, "memory_bus_width", None)
    if clock is None or bus is None:
        clock, bus = _attrs_cuda_python(dev)
    if not clock or not bus:
        raise RuntimeError("cannot read memory clock and bus width: need torch with "
                           "memory_clock_rate/memory_bus_width (torch 2.11+) or the cuda-python package")
    return clock, bus


def _attrs_cuda_python(dev):
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        return None, None

    def attr(a):
        err, value = cudart.cudaDeviceGetAttribute(a, dev)
        if int(err) != 0:
            raise RuntimeError(f"cudaDeviceGetAttribute failed with error {int(err)}")
        return int(value)

    return (attr(cudart.cudaDeviceAttr.cudaDevAttrMemoryClockRate),
            attr(cudart.cudaDeviceAttr.cudaDevAttrGlobalMemoryBusWidth))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible; set CUDA_VISIBLE_DEVICES")
    dev = torch.cuda.current_device()
    clock_khz, bus_bits = memory_attrs(dev)
    peak = 2 * clock_khz * 1e3 * bus_bits / 8 / 1e9  # DDR: two transfers per clock

    a = torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda"); b = torch.empty_like(a)
    for _ in range(5): b.copy_(a)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 50
    for _ in range(n): b.copy_(a)
    torch.cuda.synchronize()
    copy = 2 * a.numel() * n / (time.perf_counter() - t) / 1e9  # read + write
    print(json.dumps({"device": torch.cuda.get_device_name(dev), "mem_clock_mhz": clock_khz / 1e3,
                      "bus_bits": bus_bits, "peak_gb_s": round(peak, 1), "copy_gb_s": round(copy, 1),
                      "copy_pct_of_peak": round(100 * copy / peak, 1)}))


if __name__ == "__main__":
    main()
