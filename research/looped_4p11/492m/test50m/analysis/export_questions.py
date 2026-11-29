"""Exports every model's per-question answers on the new tests (evals2_q/*.npz) to one JSON file that node can read, for
the analysis workflow (27 Nov). Read-only on the models; CPU only; run when the GPU is idle.

    python -P research/492m/test50m/analysis/export_questions.py

-> analysis/pack/questions.json:
   meta: what each question is (the same order for every model)
     facts: [person, kind (0 town, 1 year, 2 job, 3 book), wording (0-3 new, 4 training words), times seen (0 = never)]
     far:   [distance, wording, filler, planted name]
     note:  [person, kind, condition (0 no note, 1 right note, 2 wrong note, 3 gap only, 4 right note + gap,
             5 wrong note + gap), times seen]
   models: {run: {facts: "0101..." right or wrong per question, far: "0101...", note: "0251..." the picked answer
            (0 = the right one, 1 = the wrong note's value, 2-9 = another wrong answer, 9 = any later one)}}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "nls"))
import facts as fx  # noqa: E402

Q = HERE.parent / "evals2_q"
f = fx.Facts(6000, 1000)
SEEN = {0: 0, 1: 2, 2: 3, 4: 7, 16: 27, 30: 50, 100: 166}   # level -> times really seen (about 1.66 x the level)
out = {"meta": None, "models": {}}
for p in sorted(Q.glob("t50_*.npz")):
    q = np.load(p)
    if out["meta"] is None:
        fm, nm = q["facts_meta"], q["note_meta"]
        out["meta"] = {
            "facts": [[int(a), int(b), int(c), SEEN[int(f.level[a])]] for a, b, c in fm],
            "far": q["far_meta"].tolist(),
            "note": [[int(a), int(b), int(c), SEEN[int(f.level[a])]] for a, b, c in nm],
        }
    out["models"][p.stem] = {
        "facts": "".join("1" if x else "0" for x in (q["facts_scores"].argmax(1) == 0)),
        "far": "".join("1" if x else "0" for x in (q["far_scores"].argmax(1) == q["far_meta"][:, 3])),
        "note": "".join(str(min(int(x), 9)) for x in q["note_scores"].argmax(1)),
    }
(HERE / "pack").mkdir(exist_ok=True)
(HERE / "pack" / "questions.json").write_text(json.dumps(out))
print(f"questions.json: {len(out['models'])} models, {len(out['meta']['facts'])} facts, {len(out['meta']['far'])} far-back, "
      f"{len(out['meta']['note'])} note questions each")
