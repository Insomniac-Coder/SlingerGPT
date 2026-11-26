"""CPU, 2 processes (gloo): the cloud benchmark research/492m/bench_cloud.py end to end on its multi-GPU path, with a
tiny model with run G's options (its first two segments: windows of 1,024 with 1 and 2 loops on). The processes are
started as torchrun starts them (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT), so the script runs here exactly as it
will on the 8-GPU machine, apart from --device cpu. 5 windows per process in chunks of 2: the last chunk of an
update is smaller, so the benchmark's first pass has two chunk sizes to prepare (verifier, 25 Nov).

    python -P test_bench_cpu.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BENCH = common.ROOT / "research" / "492m" / "bench_cloud.py"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = common.plan("G", small=True)
        (Path(tmp) / "tiny.json").write_text(json.dumps([{"name": "tiny", "config": cfg}]))
        args = [sys.executable, "-P", str(BENCH), "--config", str(Path(tmp) / "tiny.json"), "--device", "cpu", "--segments", "1", "2",
                "--pieces-per-update", "10240", "--chunk-pieces", "2048", "--updates", "2", "--warmup", "1", "--out", str(Path(tmp) / "out.json")]
        jobs = [subprocess.Popen(args, env={**os.environ, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1",
                                            "MASTER_PORT": "29561", "CUDA_VISIBLE_DEVICES": "-1"},
                                 stdout=subprocess.PIPE if rank == 0 else subprocess.DEVNULL, text=True) for rank in range(2)]
        out = jobs[0].communicate(timeout=900)[0]
        assert all(j.wait(timeout=900) == 0 for j in jobs), out
        print(out.strip())
        result = json.loads((Path(tmp) / "out.json").read_text())
    rows = result["segments"]
    assert result["processes"] == 2 and [r["loops_on"] for r in rows] == [1, 2] and all(r["windows_per_gpu"] == 5 and r["passes_per_update"] == 3 for r in rows)
    assert all(r["pieces_per_second"] > 0 and r["hours_for_segment"] > 0 for r in rows) and result["hours"] > 0 and result["cost"] > 0
    assert rows[1]["seconds_per_update"] > rows[0]["seconds_per_update"]   # a second loop costs time
    print("cloud benchmark on 2 processes OK")


if __name__ == "__main__":
    main()
