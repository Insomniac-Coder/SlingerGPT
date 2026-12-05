#!/bin/bash
# (5 Dec) 8-bit maths quality: the quick checks, then the big chat test 32-bit and 8-bit on the processor, compared.
cd /d/Code_secondary/llm-demo
PY=/c/Python314/python.exe
say() { echo "Q8 $* $(date +%H:%M:%S)"; }
say "quick checks"
CUDA_VISIBLE_DEVICES=-1 $PY -P work/scratch/q8/quality8.py 2>&1 | grep -v -i warn
say "big chat test, 32-bit"
$PY -P work/scratch/q8/suite_cpu.py work/scratch/q8/nano_cpu32.pt 2>&1 | grep -v -i warn | tail -3
say "big chat test, 8-bit"
$PY -P work/scratch/q8/suite_cpu.py work/scratch/q8/nano_cpu8.pt maths8 2>&1 | grep -v -i warn | tail -3
say "compare: 8-bit vs 32-bit"
$PY -P research/nano/chat_suite_nano.py compare nano_cpu8 nano_cpu32 2>&1 | grep -v -i warn
say "DONE"
