"""Runs research/492m/test50m/evals2.py (the new tests, 27 Nov) with the GPU memory cap evals_capped.py uses
(free memory - 0.5 GB)."""
import runpy
import sys
import torch
_free, _total = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction(max(0.1, (_free - 0.5 * 2**30) / _total))
sys.argv = ["evals2.py"] + sys.argv[1:]
runpy.run_path("research/492m/test50m/evals2.py", run_name="__main__")
