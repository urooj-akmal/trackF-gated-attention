#!/usr/bin/env bash
# One command that re-runs the Track F evaluations from the saved artifacts.
#   bash eval_trackF.sh
#   HF_REPO=YOUR_USERNAME/trackF-gated-attention bash eval_trackF.sh     # fetches the adapter from Hugging Face first
# Each step is skipped (not fatal) if its inputs are missing. Dry run: DRY=1 bash eval_trackF.sh
set -u
cd "$(dirname "$0")"; export PYTHONPATH=.
step() { local label=$1; shift; echo; echo "== $label"; if [ "${DRY:-0}" = 1 ]; then echo "   would run: $*"; return; fi; "$@" || echo "   (step failed or skipped)"; }

if [ -n "${HF_REPO:-}" ] && [ ! -d outputs/lora_r16 ] && [ "${DRY:-0}" != 1 ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', local_dir='outputs/hf', allow_patterns=['lora_r16/*'])" \
    && mkdir -p outputs && mv outputs/hf/lora_r16 outputs/lora_r16
fi
[ -d data/phase2 ] || step "build the Phase 2 data" python phase2/build_data.py
step "Phase 2: base model"            python phase2/eval.py --name base
step "Phase 2: LoRA model"            python phase2/eval.py --name lora_1200 --adapter outputs/lora_r16 --max_new 1200
step "Phase 2: paired comparison"     python phase2/compare.py base lora_1200
step "Sinks: Qwen2.5-1.5B and LoRA"   python trackF/qwen_sinks.py --adapter outputs/lora_r16
step "Sinks: small decoders"          python phase1_transformers/sink_diagnostics.py
step "Matched GPT triple: summary"    python trackF/gpt_summary.py
if [ -d "$HOME/ga_models" ] && [ -d "$HOME/tf451" ]; then
  step "Official 1B checkpoints: sinks" env PYTHONPATH="$HOME/tf451" python trackF/official_sinks.py --root "$HOME/ga_models" --pkg "$HOME/gapkg"
fi
echo; echo "finished: see results/ and figures/"
[ -n "${HF_REPO:-}" ] && [ ! -f research_runs/full_headwise_s0/adapter_model.safetensors ] && python -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', local_dir='.', allow_patterns=['research_runs/*'])"
[ -f data/research/gsm8k_test.jsonl ] || step "build extension data" python research/make_data.py
step "Retrofit: LoRA + gate (200 problems)" python research/evaluate.py --run research_runs/full_headwise_s0 --data data/research/gsm8k_test.jsonl --n 200 --out_dir results/retrofit_check
