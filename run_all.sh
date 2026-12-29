#!/usr/bin/env bash
# Re-run every experiment from scratch, in two lanes that can run side by side on one GPU.
#   bash run_all.sh A    encoder experiments + baselines
#   bash run_all.sh B    encoder-decoder + decoder (Track F gate sweep)
# Resumable: a finished job leaves logs/done/<name>, and is skipped if you start the script again.
# Dry run (prints the commands, runs nothing):  DRY=1 bash run_all.sh A
set -u
cd "$(dirname "$0")"
mkdir -p logs/done results figures
export PYTHONPATH=.

run() {                       # run <name> <command...>
  local name=$1; shift
  if [ -f "logs/done/$name" ]; then echo "skip   $name"; return; fi
  if [ "${DRY:-0}" = 1 ]; then echo "would run $name: $*"; return; fi
  echo "$(date +%H:%M:%S) start  $name"
  if "$@" > "logs/$name.log" 2>&1; then
    touch "logs/done/$name"; echo "$(date +%H:%M:%S) done   $name"
  else
    echo "$(date +%H:%M:%S) FAILED $name  (see logs/$name.log)"
  fi
}

lane_A() {
  for d in a b f1 f2 f3; do for s in 0 1 2 3 4; do
    run enc_${d}_$s python phase1_transformers/train_encoder_real.py --design $d --seed $s
  done; done
  run baseline_tuned python phase1_transformers/baseline_tuned.py
  for d in a b; do for p in nolead shuffle; do for s in 0 1 2; do
    run enc_${d}_${p}_$s python phase1_transformers/train_encoder_real.py --design $d --perturb $p --seed $s
  done; done; done
}

lane_B() {
  for s in 0 1 2; do
    run encdec_plain_$s python phase1_transformers/train_encdec_v3.py --pointer 0 --reverse 0 --seed $s
    run encdec_ptr_$s   python phase1_transformers/train_encdec_v3.py --pointer 1 --reverse 0 --seed $s
    run encdec_ptrrev_$s python phase1_transformers/train_encdec_v3.py --pointer 1 --reverse 1 --seed $s
  done
  for s in 0 1 2; do for g in none headwise elementwise; do
    run dec_${g}_$s python phase1_transformers/train_decoder_refined.py --gate $g --seed $s
  done; done
}

case "${1:-}" in
  A) lane_A ;;
  B) lane_B ;;
  *) echo "usage: bash run_all.sh A|B"; exit 1 ;;
esac
echo "lane $1 finished"
