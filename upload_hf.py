"""Upload the LoRA adapter and the matched-triple GPT checkpoints to Hugging Face (bonus 3).
   export HF_TOKEN=hf_xxx            # a write token from huggingface.co/settings/tokens
   python upload_hf.py --repo YOUR_USERNAME/trackF-gated-attention"""
import os, glob, argparse, tempfile
from huggingface_hub import HfApi
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); args = ap.parse_args()
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(args.repo, exist_ok=True)
card = """# Track F: gated attention, LoRA adapter and matched GPT checkpoints

Course project, AIXXX Generative AI (GIK Institute). Code: see the project repository.

## lora_r16/
LoRA adapter for Qwen2.5-1.5B (rank 16, alpha 32, dropout 0.05; q, k, v, o, gate, up, down projections; 18,464,768 trainable parameters),
trained for 3 epochs on 600 GSM8K traces from a DeepSeek-R1 distillation set, filtered to those whose final answer matches GSM8K's gold answer.
On 150 held-out GSM8K test problems: strict answer-tag accuracy 24.7% (base) to 58.0% (adapter); last-number accuracy 62.0% to 58.0% (not significantly different).

## gpt_*.pt
Three 51M-parameter GPTs (no gate, headwise gate, elementwise gate; bf16 weights), identical otherwise, trained from scratch on WikiText-103 for 150M tokens.
Validation loss 3.573 / 3.541 / 3.532; first-token attention 2.1x / 0.7x / 0.7x the uniform level. One seed each.
Architecture and training code: trackF/train_gpt_gate.py.
"""
with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "README.md"), "w").write(card)
    api.upload_file(path_or_fileobj=os.path.join(d, "README.md"), path_in_repo="README.md", repo_id=args.repo)
if os.path.isdir("outputs/lora_r16"):
    api.upload_folder(folder_path="outputs/lora_r16", path_in_repo="lora_r16", repo_id=args.repo, ignore_patterns=["*.png"])
    print("uploaded the adapter")
for f in sorted(glob.glob("results/gpt_*.pt")):
    api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=args.repo); print("uploaded", f)
print("done: https://huggingface.co/" + args.repo)
