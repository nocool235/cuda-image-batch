#!/usr/bin/env bash
# Builds imgbatch, fetches the dataset if needed, runs every filter over the
# whole dataset and packages the proof-of-execution artifacts.
#
# Usage: ./run.sh [extra imgbatch options, e.g. --limit 20 --sigma 2.0]
set -euo pipefail

cd "$(dirname "$0")"
INPUT=data/images
FILTERS="grayscale blur sobel edges equalize"
LOGS=logs
PROOF=proof
SAMPLES=8

make
if [ -z "$(ls -A "$INPUT" 2>/dev/null)" ]; then
  ./scripts/get_data.sh
fi

mkdir -p "$LOGS"
nvidia-smi > "$LOGS/nvidia-smi.txt" 2>&1 || echo "nvidia-smi unavailable" \
  > "$LOGS/nvidia-smi.txt"

for filter in $FILTERS; do
  echo
  echo "===== $filter ====="
  ./bin/imgbatch --input "$INPUT" --output "output/$filter" --filter "$filter" \
    --log "$LOGS/timings_$filter.csv" "$@" | tee "$LOGS/run_$filter.log"
done

# Before/after pairs for the first few images, named so the pairing is clear.
rm -rf "$PROOF"
mkdir -p "$PROOF/samples"
for name in $(ls "$INPUT" | sort | head -n "$SAMPLES"); do
  stem="${name%.*}"
  cp "$INPUT/$name" "$PROOF/samples/${stem}_before.${name##*.}"
  for filter in $FILTERS; do
    cp "output/$filter/${stem}_$filter.png" \
      "$PROOF/samples/${stem}_after_$filter.png"
  done
done
cp -r "$LOGS" "$PROOF/logs"
tar -czf proof_of_execution.tar.gz "$PROOF"

echo
echo "Results in output/, logs in $LOGS/, artifacts in proof_of_execution.tar.gz"
