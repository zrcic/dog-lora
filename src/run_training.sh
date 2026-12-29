#!/bin/zsh
# Usage: src/run_training.sh smoke-test   (or: train)
# Trains with configs/<name>.json, keeps the Mac awake, logs memory every 5 seconds,
# and stops the training if it needs more than LIMIT_GB (so the Mac stays usable).
cd "${0:a:h}/.." || exit 1
NAME=$1; LIMIT_GB=${LIMIT_GB:-30}; LOG=output/$NAME.log; MEM=output/$NAME-memory.csv
mkdir -p output; echo "seconds,training_gb,swap_gb" > $MEM

PYTHONUNBUFFERED=1 .venv/bin/mflux-train --config configs/$NAME.json > $LOG 2>&1 &
PID=$!
caffeinate -i -w $PID &
START=$SECONDS
while kill -0 $PID 2>/dev/null; do
  GB=$(footprint $PID 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:"){v=$(i+1); u=$(i+2)}; print (u=="GB")?v:(u=="MB")?v/1024:0; exit}')
  SWAP=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%.1f", $6/1024}')
  echo "$((SECONDS-START)),${GB:-0},$SWAP" >> $MEM
  if (( ${GB:-0} > LIMIT_GB )); then
    echo "STOPPED: training needs $GB GB, limit is $LIMIT_GB GB" >> $LOG; kill $PID; wait $PID; exit 2
  fi
  sleep 5
done
wait $PID; CODE=$?
echo "exit code $CODE after $((SECONDS-START)) seconds" >> $LOG
exit $CODE
