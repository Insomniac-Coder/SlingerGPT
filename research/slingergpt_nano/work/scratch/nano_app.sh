#!/bin/bash
# (4 Dec ~18:10, owner: "also push the fast engine and the model to the app") android/README.md's nano steps for the
# 3,000-step chat copy (models/slingergpt_nano_chat_NVFP4.pt): the phone's step graph, its check, the copy to the phone.
cd /d/Code_secondary/llm-demo
say() { echo "APP $* $(date +%H:%M:%S)"; }
say "export for the phone"
python -P android/export_model.py nano models/slingergpt_nano_chat_NVFP4.pt 2>&1 | grep -v -i warn | tail -5
[ -f android/models/slingergpt_nano/model.onnx ] || { say "STOPPED: export failed"; exit 1; }
say "check against nano's own code"
python -P android/export_model.py nano-check models/slingergpt_nano_chat_NVFP4.pt 2>&1 | grep -v -i warn | tail -12
say "DONE (not copied to the phone yet)"
