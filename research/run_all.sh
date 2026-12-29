#!/usr/bin/env bash
# Run from genai_project/:   SEEDS=0 bash research/run_all.sh   then   bash research/run_all.sh
# Resumable: finished steps are skipped.
set -eu
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p research_results research_runs
pip freeze > research_results/env.txt
[ -f data/research/gsm8k_test.jsonl ] || python research/make_data.py
FULL="--data data/research/gsm8k_test.jsonl --n 1319"
ev() { out=$1; shift; [ -f research_results/$out.json ] || python research/evaluate.py "$@"; }
for s in $SEEDS; do
  for arm in "full off" "full headwise" "noqk off" "noqk headwise" "full constant"; do
    set -- $arm; name=$1_$2_s$s; run=research_runs/$name
    [ -f $run/train_log.json ] || python research/train.py --lora $1 --gate $2 --seed $s
    ev $name --run $run $FULL
    for c in 4000 8000; do ev ${name}_ctx$c --run $run --context_tokens $c --bsz 4 --sink_lengths 512; done
    ev ${name}_passk --run $run --data data/research/hard40.jsonl --n 40 --samples 64
  done
done
python research/analyze.py
python research/analyze.py --suffix _ctx4000
python research/analyze.py --suffix _ctx8000
