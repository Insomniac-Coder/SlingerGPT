"""(5 Dec) The big chat test (research/nano/chat_suite_nano.py) through the chat page's own code on the processor,
32-bit or (maths8) 8-bit maths. LINK is a hard link to the model with its own name, so each run keeps its own log.

    /c/Python314/python.exe -P work/scratch/q8/suite_cpu.py work/scratch/q8/nano_cpu8.pt maths8"""
import os
import runpy
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # (an empty value would unset it on Windows)
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "research" / "nano"), str(ROOT / "research"), str(ROOT)]
maths8 = "maths8" in sys.argv
sys.argv = [sys.argv[0], "run", sys.argv[1]]
import nano_engine  # noqa: E402
if maths8:
    nano_engine.Nano.__init__.__defaults__ = (None, 1, True)
runpy.run_path(str(ROOT / "research" / "nano" / "chat_suite_nano.py"), run_name="__main__")
