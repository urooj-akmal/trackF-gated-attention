# Gated Attention for Reasoning (AIXXX GenAI Project, Track F)
Urooj Akmal

Gated attention multiplies each head's output by a sigmoid gate (Qiu et al., NeurIPS 2025). This project reproduces
its effect on attention sinks and tests whether a gate added after pretraining can take over the sink's role.

Model weights: https://huggingface.co/uroojakmal/trackF-gated-attention

## One-command evaluation
```bash
pip install -r requirements.txt
```
```bash
HF_REPO=uroojakmal/trackF-gated-attention bash eval_trackF.sh
```

## Main results
| Experiment | Result |
|---|---|
| Phase 2 accuracy on 150 test problems (base / LoRA / LoRA+GRPO) | 24.7% / 58.0% / 68.0% |
| Released 1B models, first-token mass (none / headwise / elementwise) | 0.373 / 0.044 / 0.008 |
| Same models, GSM8K accuracy on 200 problems, 4-shot | 58.5% / 61.0% / 54.5% |
| Retrofit into Qwen2.5-1.5B, last-number accuracy (no gate / gate) | 65.0% / 64.7% |
| First-token mass, raw (no gate / gate from bias 4 / gate from bias 0) | 0.33 / 0.31 / 0.28 |

The retrofit did not improve accuracy. These results use one seed.

## Layout
| Handout part | Folder |
|---|---|
| Phase 1: transformers from scratch | `phase1_transformers/`, shared attention in `common/` |
| Phase 2: reasoning data, LoRA, evaluation | `phase2/` |
| Phase 3: reproduction and matched GPT study | `trackF/` |
| Phase 3: gate retrofit extension | `research/` |
| Outputs | `results/`, `research_results/`, `research_results_bias0/`, `figures/`, `logs/` |

## Run
Run all commands from the project root.

Phase 1 experiments (resumable):
```bash
bash run_all.sh A
```
```bash
bash run_all.sh B
```
Phase 2 and Track F evaluations from saved artifacts:
```bash
bash eval_trackF.sh
```
Gate retrofit, one seed:
```bash
python research/test_gated_retrofit.py
```
```bash
SEEDS=0 bash research/run_all.sh
```
```bash
python research/nll_r1.py
```
Half-open gate run (bias 0):
```bash
python research/train.py --lora full --gate headwise --init_bias 0 --seed 0 --out_root research_runs_bias0
```
```bash
python research/evaluate.py --run research_runs_bias0/full_headwise_s0 --data data/research/gsm8k_test.jsonl --n 1319 --out_dir research_results_bias0
```

GSM8K on the authors' released 1B checkpoints (first save GSM8K to a file):
```bash
python -c "from datasets import load_dataset; import json; d=load_dataset('openai/gsm8k','main'); json.dump({s:{k:d[s][k][:] for k in ('question','answer')} for s in ('train','test')}, open('gsm8k.json','w'))"
```
```bash
PYTHONPATH=~/tf451 python research/official_eval.py --root ~/ga_models --pkg ~/gapkg --n 200
```

Second stage, GRPO with rule-based rewards (needs `trl==1.14.2`):
```bash
python phase2/grpo.py
```
```bash
python phase2/eval.py --name grpo --adapter outputs/lora_grpo --max_new 1200
```
```bash
python phase2/compare.py lora_1200 grpo
```

## Environment
The retrofit run recorded its package versions in `research_results/env.txt`
(torch 2.6.0+cu124, transformers 5.20.2, peft 0.21.3, datasets 5.2.0), on one RTX 4090.
The official-checkpoint scripts use transformers 4.51 from a separate directory (`PYTHONPATH=~/tf451`).

## Notes
Adapter weights are on Hugging Face, not in this repository.
The sink scripts for the released 1B checkpoints need the authors' code (https://github.com/qiuzh20/gated_attention)
and their checkpoints in `~/ga_models`; those steps are skipped if the folders are absent.
Extension results are from seed 0.
