"""GPU: how many compiled versions of each function the cloud benchmark needs over all 7 segments of the 500M
schedule, against its limit of 10 (research/492m/bench_cloud.py sets torch.compile's recompile limit to 10 and stops
with an error if a function would need more).

The model is the 500M configuration (research/492m/bench_500m.json: 22 layers, local layers looking back 1,024,
5 global layers, sink, experts, exact copies, Engram, 16,384 word pieces) made narrow (128 wide), so that the same
functions are compiled for the same shapes of text. One process stands for one of the 8 GPUs; windows per update
and per pass are in the real proportions (4 passes of the real run are 2 here).

    python -P test_bench_versions_gpu.py
"""
import json
import sys
import tempfile
from pathlib import Path

import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch.nn.attention import flex_attention

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)
from common import base, loopslot5  # noqa: E402

sys.path.insert(0, str(common.ROOT / "research" / "492m"))
import bench_cloud  # noqa: E402


def main():
    cfg = json.loads((common.ROOT / "research" / "492m" / "bench_500m.json").read_text())[0]["config"]
    cfg.update(width=128, heads=2, kv_heads=1, ffn=352, engram_slots=4093)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "narrow.json").write_text(json.dumps([{"name": "narrow", "config": cfg}]))
        sys.argv = ["bench_cloud.py", "--config", str(Path(tmp) / "narrow.json"), "--pieces-per-update", "65536", "--chunk-pieces", "32768",
                    "--updates", "1", "--warmup", "0", "--out", str(Path(tmp) / "out.json")]
        bench_cloud.main()
        rows = json.loads((Path(tmp) / "out.json").read_text())["segments"]
    assert len(rows) == 7 and all(r["passes_per_update"] == 2 for r in rows)
    limit = torch._dynamo.config.recompile_limit
    versions = {"the forward pass (Model.features)": len(_debug_get_cache_entry_list(loopslot5.Model.features.__code__)),
                "the mask builder (create_block_mask)": len(_debug_get_cache_entry_list(flex_attention.create_block_mask.__code__)),
                "head + loss (head_loss; not used above 8,192 word pieces)": len(_debug_get_cache_entry_list(base.Model.head_loss.__code__))}
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    print(f"compiled versions over the 7 segments (limit {limit}): " + "; ".join(f"{k}: {v}" for k, v in versions.items())
          + f"; compiled programs in all: {graphs}")
    # 7 of the forward pass: one per segment. 6 of the mask builder, not 8: look-back 1,024 and whole window at 1,024,
    # the same two again once the length changes (PyTorch then compiles them for any length, so 2,048 and 4,096
    # share them), and the two document masks at 16,384.
    assert limit == 10 and versions["the forward pass (Model.features)"] == 7 and versions["the mask builder (create_block_mask)"] == 6
    assert graphs == 13   # nothing else was compiled (a cut in the forward pass would show up here as extra programs)
    print("benchmark's compiled versions OK")


if __name__ == "__main__":
    main()
