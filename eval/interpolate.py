"""Interpolation between the base model and the tuned model (PLAN.md §4 item 4): a forgetting repair.

For each alpha the evaluated model is (1 - alpha) * base + alpha * tuned on every shared weight; the new
embedding/head rows (absent from the base) are kept from the tuned model. Reports bits-per-byte per language
for each alpha and optionally saves the best alpha by a weighted objective.

Adapter mode (default for this repo, nothing is merged):
    python eval/interpolate.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \\
        --new-rows runs/stage2/final/new_rows.safetensors --alphas 0.5 0.7 0.85 1.0 --save-best runs/stage2_interp
  Stage 1 trains only the new rows, so every other weight of the stage-1 checkpoint is base Mistral's, and
  (1 - alpha) * W + alpha * (W + B·A) = W + alpha * B·A: the interpolation is the LoRA update scaled by alpha.
  One model + adapter on the GPU (~15 GB for 7B), no base model needed, exact. --save-best writes an
  adapter whose lora_B is multiplied by alpha, plus new_rows.safetensors: load it like any stage-2 adapter.

Merged-checkpoint mode (for a full checkpoint, e.g. from export_hf.py --adapter):
    python eval/interpolate.py --base mistralai/Mistral-7B-v0.1 --tuned checkpoints/mistral-7b-vi-merged \\
        --alphas 0.5 0.7 0.85 1.0 --save-best checkpoints/mistral-7b-vi-interp
  ONE copy on the GPU (~15-17 GB for 7B); base and tuned weights stay in CPU RAM (~29 GB in bf16). The mix
  is computed one tensor at a time in fp32 on the GPU, so it is rounded to bf16 only once.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf_common import ROOT  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_bpb import evaluate, load_model  # noqa: E402


def sweep(a, model, tok, apply, device):
    weights = {k: float(v) for k, v in (kv.split(":") for kv in a.objective.split(","))}
    results, best = [], None
    for alpha in a.alphas:
        apply(alpha)
        res = evaluate(model, tok, Path(a.heldout_dir), a.langs, a.max_docs, a.seq_len, device)
        score = sum(weights.get(l, 0) * (r["bpb"] if r else 0) for l, r in res.items())
        results.append({"alpha": alpha, "score": round(score, 4), **{l: (r["bpb"] if r else None) for l, r in res.items()}})
        print(f"alpha {alpha:.2f}  objective {score:.4f}  " + "  ".join(f"{l} {r['bpb']:.4f}" for l, r in res.items() if r), flush=True)
        if best is None or score < best[0]:
            best = (score, alpha)
    print("\nbest alpha:", best[1], "objective", round(best[0], 4))
    return best[1], results


def adapter_mode(a, torch, device) -> None:
    from peft.tuners.lora import LoraLayer

    tok, model = load_model(a.model, a.tokenizer, a.adapter, a.new_rows, device)
    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    if not layers:
        sys.exit(f"[interp] no LoRA layers in {a.adapter}")
    scaling0 = [dict(m.scaling) for m in layers]

    def apply(alpha: float) -> None:  # W·x + alpha * scaling * B·(A·x)
        for m, s0 in zip(layers, scaling0):
            for name, s in s0.items():
                m.scaling[name] = s * alpha

    best_alpha, results = sweep(a, model, tok, apply, device)
    apply(1.0)
    if a.save_best:
        out = Path(a.save_best); out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():  # bake alpha into lora_B (fp32), save, restore
            b_weights = [m.lora_B[name].weight for m in layers for name in m.lora_B]
            originals = [w.clone() for w in b_weights]  # B is out x r: ~half the adapter, small
            for w in b_weights:
                w.mul_(best_alpha)
            model.save_pretrained(str(out))
            for w, w0 in zip(b_weights, originals):
                w.copy_(w0)
        if a.new_rows:
            shutil.copy(a.new_rows, out / "new_rows.safetensors")
        (out / "interpolation.json").write_text(json.dumps({"mode": "adapter", "alpha": best_alpha, "model": a.model,
                                                            "adapter": a.adapter, "results": results}, indent=2))
        print("saved", out, "(adapter with lora_B x alpha" + (", + new_rows.safetensors)" if a.new_rows else ")"))


def merged_mode(a, torch, device) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.tuned, token=False)
    base_sd = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype, token=False).state_dict()  # CPU
    model = AutoModelForCausalLM.from_pretrained(a.tuned, torch_dtype=dtype, token=False)
    tuned_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}  # CPU: original tuned weights
    model.to(device).eval()
    live = model.state_dict()  # GPU tensors sharing storage with the model's parameters

    @torch.no_grad()
    def apply(alpha: float) -> None:
        """Write (1 - alpha) * base + alpha * tuned into the evaluated model, tensor by tensor. Rows of the
        extended vocabulary that the base lacks, and tensors the base does not have, stay as tuned."""
        for k, dst in live.items():
            t = tuned_sd[k]
            b = base_sd.get(k)
            if b is None or b.dim() != t.dim() or b.shape[1:] != t.shape[1:] or b.shape[0] > t.shape[0]:
                dst.copy_(t)
                continue
            n = b.shape[0]
            tg = t.to(device, torch.float32, copy=True)  # copy=True: never write into tuned_sd (no-op .to on CPU fp32)
            tg[:n] = torch.lerp(b.to(device, torch.float32), tg[:n], alpha)  # = (1 - alpha) * b + alpha * t
            dst.copy_(tg)
            del tg

    best_alpha, results = sweep(a, model, tok, apply, device)
    if a.save_best:
        apply(best_alpha)  # recomputed rather than kept: no extra copy of the weights
        model.save_pretrained(a.save_best, safe_serialization=True, max_shard_size="5GB"); tok.save_pretrained(a.save_best)
        Path(a.save_best, "interpolation.json").write_text(json.dumps({"mode": "merged", "alpha": best_alpha, "results": results}, indent=2))
        print("saved", a.save_best)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="adapter mode: the checkpoint the adapter was trained on (stage-1 export)")
    ap.add_argument("--adapter", default=None, help="adapter mode: stage-2 LoRA adapter dir")
    ap.add_argument("--new-rows", default=None, help="adapter mode: stage-2 new_rows.safetensors")
    ap.add_argument("--base", default=None, help="merged mode: base model")
    ap.add_argument("--tuned", default=None, help="merged mode: full merged checkpoint with the extended vocab")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.5, 0.7, 0.85, 1.0])
    ap.add_argument("--langs", nargs="+", default=["vi", "en", "fr", "de", "es", "it"])
    ap.add_argument("--heldout-dir", default=str(ROOT / "data" / "heldout"))
    ap.add_argument("--max-docs", type=int, default=100)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--objective", default="vi:1.0,en:1.0,fr:0.25,de:0.25,es:0.25,it:0.25", help="weights for a BPB sum to minimise")
    ap.add_argument("--save-best", default=None)
    a = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.adapter and a.model:
        adapter_mode(a, torch, device)
    elif a.base and a.tuned:
        merged_mode(a, torch, device)
    else:
        ap.error("give --model + --adapter (+ --new-rows), or --base + --tuned")


if __name__ == "__main__":
    main()
