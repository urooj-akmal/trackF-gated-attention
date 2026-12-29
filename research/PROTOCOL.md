# Track F research protocol: can a late-added gate take over from the attention sink?

## 1. Research question
Gated Attention was introduced for pretraining from scratch. The handout asks us to retrofit it into a
pretrained reasoning model. The gate multiplies each head's output *after* softmax, so it does not change
the attention weights directly.

**Property.** With the layer's Q and K frozen, the first layer's attention matrix
A = softmax(QK^T/sqrt(d)) does not depend on the gate parameters, because neither its inputs nor its weights
involve the gate. Deeper layers can change only because their hidden states change.
(Checked numerically in `test_gated_retrofit.py`.)

So a retrofit may lower what a sink head *contributes* without lowering where it *looks*. We measure both:
raw sink mass (softmax weight on token 0) and effective sink mass (raw times gate).

## 2. Hypotheses and decision rules (fixed before running)
| | Hypothesis | Supported only if |
|---|---|---|
| H1 | Added gates reduce effective sink mass more than raw sink mass | effective < raw in every gated seed, and raw changes less than effective vs the ungated arm |
| H2 | Raw sinks move only if Q/K can adapt | raw-mass change is larger in full_headwise than in noqk_headwise, in every seed |
| H3 | The gate improves reasoning | 95% interval of the paired NLL difference lies below 0 AND lenient accuracy does not fall |
| H4 | Any benefit needs input dependence | full_headwise beats full_constant, interval excluding 0 |
| H5 | The gate helps more with long input | accuracy difference grows from 0 to 4,000 to 8,000 context tokens |
| H6 | The gate reduces repetition | rep4 difference interval below 0 |

A null result is reported as "no detectable effect at this sample size", never as "no effect".
Primary metric: NLL of the reference solution (continuous, paired). Accuracy and pass@k are secondary.
Several comparisons are made, so treat a single interval that barely excludes 0 as weak.

## 3. Arms (3 seeds each)
| arm | LoRA on | gate | role |
|---|---|---|---|
| full_off | q,k,v,o,MLP | none | your Phase 2 recipe |
| full_headwise | q,k,v,o,MLP | input-dependent | main retrofit |
| noqk_off | v,o,MLP | none | frozen Q/K baseline |
| noqk_headwise | v,o,MLP | input-dependent | frozen Q/K retrofit |
| full_constant | q,k,v,o,MLP | one constant per head | control |

Gate: 516,432 extra parameters; 28 x 12 x 1536 = 516,096 multiply-adds per token for the gate scores,
well under 0.1% of the model's per-token work. Measured speed is in `tokens_per_second`.
The sigmoid gate starts at 0.982 (bias 4), so it can only attenuate. `--form scaled` (2*sigmoid) starts at
exactly 1 but is a departure from the paper; use it only as a labelled ablation.

## 4. Run order (from genai_project/, after copying this folder to genai_project/research/)
1. `python research/test_gated_retrofit.py`
2. `SEEDS=0 bash research/run_all.sh`  (first pass; read the timings and check nothing is broken)
3. `bash research/run_all.sh`
4. `PYTHONPATH=~/tf451 python research/official_eval.py --root ~/ga_models --pkg ~/gapkg`
5. `python research/analyze.py`
6. `python research/errors.py research_results/full_off_s0.json research_results/full_headwise_s0.json`

Verified here: the gate module tests, and train/evaluate/analyze on a tiny random model.
Not run here: anything on Qwen2.5 weights, `make_data.py`, `official_eval.py`.

## 5. Handout requirements against current state
| Requirement (marks) | Now | Closed by |
|---|---|---|
| P1: 3 variants, masks, curves (15) | done in code | show 3 sanity checks per variant in paper/viva |
| P2.1: 300-800 traces with think/answer (5) | 600 verified | show samples |
| P2.2: LoRA, r, alpha, targets, curves, adapter (10) | done; choices unjustified | justify r/targets; ship adapter |
| P2.3: base vs adapted (10) | done | - |
| P3.1: taxonomy (5 axes), objective, verifier, limitations (20) | partial slides | section 6 |
| P3.2: official repo on GSM8K-type benchmark, small open models (10) | sinks only | official_eval.py |
| P3.3: modify code, hypothesis, pass@1/pass@k, tokens or FLOPs, CoT errors (20) | missing | arms above, errors.py |
| Paper: IEEE 2-column, 6-8 pages; taxonomy, math, P1 and P3 curves, ablation tables, errors (10) | partial | section 7 |
| Bonus GRPO (+4) | missing | optional, not planned here |
| Bonus k = 1,4,16,64 on 30-50 hard problems (+4) | done for base/LoRA | rerun per arm |
| Bonus public repo, pinned deps, one-command eval, HF weights, plots (+4) | partial | README, requirements, upload |

Folder names in the handout: phase1_transformers/, phase2_reasoning_synthesis/, phase3_peft_adaptation/.
Phase 3.2 names Qwen2.5 or Llama for reproduction, but the official repo ships Qwen3-style gated code and 1B
checkpoints. Say so, and ask your instructor whether running those checkpoints satisfies 3.2.

## 6. Anchor paper notes (for the 3.1 talk)
- Head output: O'_h = O_h * sigmoid(X W_g); Y = concat(O'_h) W_O. Objective: ordinary next-token cross-entropy.
  No reward or verifier exists; say "not applicable" for those taxonomy axes.
- Official code: gate scores come from a widened q_proj, one per head (headwise) or per feature.
- Abstract: 30+ variants, 15B MoE and 1.7B dense models, 3.5T tokens; a head-specific gate after SDPA improves
  results, stability, tolerance of large learning rates and scaling. Attributed to (1) non-linearity on the
  low-rank softmax-attention map and (2) input-dependent sparsity.
- Authors' supplement, gate position (figure does not say which model):

| gate on | none | SDPA output | value | key | query | dense |
|---|---|---|---|---|---|---|
| avg PPL (lower is better) | 6.026 | 5.761 | 5.820 | 6.016 | 5.981 | 6.017 |
| MMLU | 58.79 | 60.82 | 59.17 | 59.18 | 58.74 | 59.41 |

- Supplement training logs (3T-token runs): mean LM loss over the last 5% of logged points, baseline 1.9841,
  gated 1.9719 (computed here from 3T-baseline.pt and 3T-gate.pt).
- Limitations to state: needs large-scale pretraining to verify; our read is that the evidence is for training
  from scratch and does not show that a retrofit works. Read the paper's own discussion before presenting;
  only its abstract and code supplement were available when these notes were written.

Related work to read and cite (found by search; abstracts only, so verify before relying on them):
Gu et al., "When Attention Sink Emerges in Language Models" (ICLR 2025);
Yu et al., "Attention Calibration Technique" (ICML 2024);
Wang, "Abstention and Noise Filtering: Two Missing Primitives of Softmax Attention" (arXiv 2026).
Novelty is NOT established: arXiv could not be searched directly. Do not write "first" in the paper.

## 7. Paper structure (6-8 pages)
1 Introduction with RQs from section 2 | 2 Related work | 3 Taxonomy table | 4 Method: gate equations,
the frozen-Q/K property, architecture diagram | 5 Reproduction: released checkpoints (sinks, GSM8K) |
6 Retrofit experiment: five arms, table of NLL/accuracy/pass@k/tokens/speed, sink plot raw vs effective,
long-input plot | 7 Error analysis with examples | 8 Limitations | 9 Conclusion.
Move Phase 1 and the small-model studies to one compact section.

Limitations that will remain: long *input* (distractors) is not long generated chain-of-thought; GSM8K only,
no MATH-500; one base model; 600 training traces.

## 8. Viva questions to rehearse
1. Why can't the gate change layer-0 attention weights here? (section 1)
2. Why initialise the bias at 4, and what does that cost? (starts near identity; small gradient, so higher gate LR)
3. Why a constant-gate control? (separates rescaling a head from token-dependent abstention)
4. What is the difference between your gate and Qwen's `gate_proj`? (MLP gating vs attention output gate)
5. Raw sink unchanged but accuracy up: is the model sink-free? (no; report effective and raw separately)
6. Why NLL as the primary metric? (paired, continuous, more sensitive than 150 yes/no outcomes)
