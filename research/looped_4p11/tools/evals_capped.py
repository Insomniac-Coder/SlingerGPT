"""Runs research/492m/test50m/evals.py with the per-process GPU memory cap research/lab.py sets (free memory - 0.5 GB),
without importing lab.py itself (lab.py also switches TF32 on, which A's and B's scoring did not have)."""
import runpy
import sys
import torch
_free, _total = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction(max(0.1, (_free - 0.5 * 2**30) / _total))
sys.argv = ["evals.py"] + sys.argv[1:]
runpy.run_path("research/492m/test50m/evals.py", run_name="__main__")
