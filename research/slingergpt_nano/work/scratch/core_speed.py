"""(5 Dec, owner: "run a test here on a single E core") nano_engine's processor speed check (check FILE --cpu: a short
chat, then a ~1,450-piece chat, 200 reply pieces each) with the whole program held to N cores of one kind.
E = the small efficiency cores, P = the big performance cores (Windows' own label, EfficiencyClass: 0 = E on a
hybrid chip). One maths thread per core.

    work/envs/torch214/Scripts/python.exe -P work/scratch/core_speed.py MODEL_NVFP4.pt E 1 [maths8]"""
import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path


def cores():
    """{logical processor: efficiency class} from GetSystemCpuSetInformation (32-byte entries)."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    n = wintypes.ULONG(0)
    k.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = ctypes.create_string_buffer(n.value)
    assert k.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0), ctypes.get_last_error()
    raw, out, i = buf.raw, {}, 0
    while i < n.value:
        size = int.from_bytes(raw[i:i + 4], "little")
        out[raw[i + 14]] = raw[i + 18]   # LogicalProcessorIndex, EfficiencyClass
        i += size
    return out


def pin(kind, count):
    """Hold this program to `count` cores of one kind (E or P) with one maths thread each; call before importing torch."""
    c = cores()
    pick = sorted(p for p, e in c.items() if (e == 0) == (kind == "E"))[-count:]   # the last ones: core 0 takes interrupts
    assert len(pick) == count, f"only {len(pick)} {kind} cores"
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    assert k.SetProcessAffinityMask(k.GetCurrentProcess(), sum(1 << p for p in pick)), ctypes.get_last_error()
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(count)
    import torch
    torch.set_num_threads(count)
    torch.set_num_interop_threads(1)
    print(f"E cores {sorted(p for p, e in c.items() if e == 0)}, P cores {sorted(p for p, e in c.items() if e)}; "
          f"running on {kind} core(s) {pick} with {torch.get_num_threads()} maths thread(s)", flush=True)


if __name__ == "__main__":
    model, kind, count = sys.argv[1], sys.argv[2].upper(), int(sys.argv[3])
    pin(kind, count)
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "research" / "nano")]
    import time
    import nano_engine
    if "maths8" in sys.argv[4:]:   # the 8-bit maths option (nano_engine.eight; needs onnxruntime)
        nano_engine.Nano.__init__.__defaults__ = (None, 1, True)
    t0 = time.time()
    nano_engine.check(model, cpu=True)
    print(f"processor time used {time.process_time():.1f} s over {time.time() - t0:.1f} s of the check "
          f"(about equal = one core busy)", flush=True)
