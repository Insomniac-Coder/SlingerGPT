#!/bin/bash
# GPU temperature every 5 s to work/scratch/heat.log (for the heat report); never exits on its own.
while true; do echo "$(date +%H:%M:%S) $(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits | head -1)" >> /d/Code_secondary/llm-demo/work/scratch/heat.log; sleep 5; done
