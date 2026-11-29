"""Shows the real weights of one trained LoopPack grid (29 Nov, to explain the row size to the owner): for two rows of
block A's 'o' grid, which values loop 1's weights actually take, and the row's size (RMS over the 4 loops, as
loopslot5 measures it). Read only, CPU.
    python -P work/scratch/tools/show_row_values_cpu.py SAVE_NAME"""
import sys
import torch
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common

save = sys.argv[1]
cfg = {**common.plan(save[4:]), "fp8": False}
m = hb.build(cfg, device="cpu", seed=1)
sd = torch.load(rf"D:\Code_secondary\llm-demo\models\{save}.pt", map_location="cpu", weights_only=False)
sd = sd.get("model", sd) if isinstance(sd, dict) else sd
missing, extra = m.load_state_dict(sd, strict=False)
print(f"loaded {save}: missing {len(missing)}, unexpected {len(extra)}")
with torch.no_grad():
    W = torch.stack([m.weight(0, "o", p) for p in range(m.passes)]).float()        # (4 loops, 476, 476)
    rms = W.pow(2).mean(0).mean(1).sqrt()                                          # each row's size
    for r in (0, 1):
        vals = torch.unique(W[0, r])
        print(f"\nrow {r}: size {rms[r]:.4f} | loop 1 weights in this row take {vals.numel()} different values")
        print("  first 5 weights, loop 1:", [round(x, 4) for x in W[0, r, :5].tolist()])
        print("  the same 5, divided by the row size:", [round(x, 2) for x in (W[0, r, :5] / rms[r]).tolist()])
        print("  all its values divided by the row size:", [round(x, 2) for x in (vals / rms[r]).tolist()])
