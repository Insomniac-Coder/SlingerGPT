"""work/exp/time_update.py, with plans built as training builds them (Engram included): python -P time_engram.py PLAN CHUNKS SHARES N"""
import runpy
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build  # noqa: E402,F401  (patches common.build)
m = harness_build.build
sys.argv = ["time_update.py"] + sys.argv[1:]
runpy.run_path(r"D:\Code_secondary\llm-demo\work\exp\time_update.py", run_name="__main__")
