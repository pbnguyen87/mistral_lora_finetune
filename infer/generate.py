"""Generate text with the trained LM; you choose whether the LoRA adapter is merged at load time.

    # unmerged (default): y = W·x + B·(A·x), exactly the computation training did; a few % slower
    python infer/generate.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \\
        --new-rows runs/stage2/final/new_rows.safetensors --prompt "Hà Nội là"
    # merged once after loading: plain-model speed; W + B·A is rounded to bf16 (see eval_bpb.py --merge)
    python infer/generate.py ... --merge

Without --adapter it runs any checkpoint as is (e.g. the stage-1 export, or a base model).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from eval_bpb import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--new-rows", default=None)
    ap.add_argument("--merge", action="store_true", help="merge the adapter into the weights after loading (default: unmerged)")
    ap.add_argument("--prompt", nargs="+", required=True, help="one or more prompts")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(a.model, a.tokenizer, a.adapter, a.new_rows, device, merge=a.merge)
    for prompt in a.prompt:
        x = tok(prompt, return_tensors="pt").to(device)  # adds <s>, as in training
        sample = a.temperature > 0
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=sample,
                                 temperature=a.temperature if sample else None, top_p=a.top_p if sample else None,
                                 pad_token_id=tok.eos_token_id)
        print(f"\n### {prompt}\n{tok.decode(out[0][x['input_ids'].shape[1]:], skip_special_tokens=True)}", flush=True)


if __name__ == "__main__":
    main()
