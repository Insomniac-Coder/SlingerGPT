#!/bin/bash
# (4 Dec ~14:50, owner: "if this gets worse at 3000 then the test gets aborted") When the 3,000-step copy's held-out
# error per letter is printed: if it is higher than the 2,500-step copy's (0.52646), stop the 4,000-step run's
# remaining checks (nano_v7.sh and its running check), so nano_v8.sh (pick + big chat test) starts at once.
cd /d/Code_secondary/llm-demo
LOG=work/scratch/nano_v7.log
until x=$(sed -n 's/^slingergpt_nano_chat_v7_3000\.pt: held-out error per letter \([0-9.]*\).*/\1/p' $LOG | tail -1); [ -n "$x" ]; do
  ps -ef | grep -q "[n]ano_v7.sh" || exit 0
  sleep 10
done
if awk -v a="$x" 'BEGIN { exit !(a > 0.52646) }'; then
  echo "V7 ABORTED $(date +%H:%M:%S): 3,000 steps $x is worse than 2,500 steps 0.52646 (owner's rule); the rest skipped" >> $LOG
  ps -ef | grep "[n]ano_v7.sh" | awk '{print $2}' | xargs -r kill
  powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*slingergpt_nano_chat_v7*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
else
  echo "V7 3,000 steps $x is not worse than 2,500 steps 0.52646: carrying on $(date +%H:%M:%S)" >> $LOG
fi
