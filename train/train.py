"""Continual pretraining of the vocabulary-extended Mistral (PLAN.md §3).

  --stage 1  new embedding + lm_head rows only; everything else frozen (gradient hook masks old rows).
  --stage 2  LoRA on the attention/MLP projections + the same new rows.

Data: streamed from Hugging Face (or local files) by data/stream.py, tokenised and packed on the fly,
mixed by the `weight` of each source in mix.yaml; nothing is stored on disk. The held-out documents fixed by
data/prepare_heldout.py are removed from the stream.
Eval: bits-per-byte per language on data/heldout/<lang>.jsonl every `eval_steps` (forgetting guard).
Saves: `new_rows.safetensors` (embed + head rows >= first_new_id) and, for stage 2, the LoRA adapter.
Both are small; the full model is reassembled by export/export_hf.py.

    python train/train.py --config train/configs/stage1.yaml
    python train/train.py --config train/configs/stage2.yaml --override training.max_steps=2000

Open-ended runs (`training.scheduler: open`, e.g. configs/stage2_open.yaml): linear warmup over
`warmup_steps`, then a constant LR for as long as you like. Watch <output_dir>/bpb_log.jsonl and stop by
creating a file in <output_dir>:
    touch <output_dir>/STOP          # linear LR cooldown to 0, then save final/ (recommended)
    echo 3000 > <output_dir>/STOP    # same, with an explicit cooldown length in steps
    touch <output_dir>/STOP_NOW      # stop at the next step without cooldown, save final/
Default cooldown: `cooldown_fraction` of the steps done so far (at least `cooldown_min_steps`), as in
warmup-stable-decay schedules. With `resume: true` the run restarts from the newest full checkpoint
(optimizer, scheduler, cooldown state, stream position in data_state.pt) after a crash or a machine shutdown:
just rerun the same command. On resume the shuffle buffers are refilled, so ~shuffle_buffer documents per
source are skipped, none repeated.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.stream import build_train_stream  # noqa: E402
from mlf_common import ROOT, bits_per_byte, iter_jsonl, load_yaml  # noqa: E402


# --------------------------------------------------------------------------- data
def make_collate(bos_id: int | None):
    """labels = input_ids, except that a document's <s> is never a target (as in mistral-finetune, whose
    targets are shifted inside each document, so the EOS -> next BOS step is not trained)."""
    import torch

    def collate(features):
        ids = torch.stack([f["input_ids"] for f in features]).long()
        labels = ids.clone()
        if bos_id is not None:
            labels[ids == bos_id] = -100
        return {"input_ids": ids, "labels": labels}

    return collate


# --------------------------------------------------------------------------- model
def set_trainable(model, stage: int, first_new: int, lora_cfg: dict | None):
    import torch

    lora_cfg = lora_cfg or {}

    base = model
    if stage == 2:
        from peft import LoraConfig, get_peft_model

        lc = LoraConfig(r=int(lora_cfg.get("r", 64)), lora_alpha=int(lora_cfg.get("alpha", 128)),
                        lora_dropout=float(lora_cfg.get("dropout", 0.05)), bias="none", task_type="CAUSAL_LM",
                        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])))
        model = get_peft_model(model, lc)
        base = model.get_base_model()
    else:
        for p in model.parameters():
            p.requires_grad = False

    # Trainable rows live in fp32 even when the frozen body is bf16: bf16 parameters updated directly by AdamW
    # lose small updates (bf16 keeps ~3 significant digits). PEFT already keeps LoRA weights in fp32.
    if base.get_input_embeddings().weight.dtype != torch.float32:
        base.get_input_embeddings().float()
        if base.get_output_embeddings().weight.data_ptr() != base.get_input_embeddings().weight.data_ptr():
            base.get_output_embeddings().float()
    emb_w = base.get_input_embeddings().weight
    head_w = base.get_output_embeddings().weight
    emb_w.requires_grad = True

    def mask_old(grad):
        g = grad.clone(); g[:first_new] = 0; return g

    emb_w.register_hook(mask_old)
    if head_w.data_ptr() != emb_w.data_ptr():
        head_w.requires_grad = True
        head_w.register_hook(mask_old)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_eff = n_train - (first_new * emb_w.shape[1]) * (1 if head_w.data_ptr() == emb_w.data_ptr() else 2)
    print(f"[model] stage {stage}: trainable tensors {n_train:,} params; effective after old-row mask: {n_eff:,}")
    return model, base


# --------------------------------------------------------------------------- eval
class BPBEvaluator:
    def __init__(self, heldout_dir: Path, tok, langs, max_docs: int, seq_len: int):
        self.sets = {}
        for lang in langs:
            p = heldout_dir / f"{lang}.jsonl"
            if not p.exists():
                continue
            texts = [r["text"] for _, r in zip(range(max_docs), iter_jsonl(p))]
            if texts:
                self.sets[lang] = texts
        self.tok, self.seq_len = tok, seq_len

    def run(self, model, device) -> dict:
        import torch

        model.eval(); out = {}
        with torch.no_grad():
            for lang, texts in self.sets.items():
                nats, nbytes = 0.0, 0
                for t in texts:
                    ids = self.tok(t, add_special_tokens=False, truncation=True, max_length=self.seq_len - 1)["input_ids"]
                    if self.tok.bos_token_id is not None:  # <s> + text, as in training; BOS itself is not scored
                        ids = [self.tok.bos_token_id] + ids
                    if len(ids) < 2:
                        continue
                    x = torch.tensor([ids], device=device)
                    loss = model(input_ids=x, labels=x).loss.item()  # mean nats/token over len-1 predictions
                    nats += loss * (len(ids) - 1)
                    nbytes += len(self.tok.decode(ids[1:]).encode("utf-8"))
                out[lang] = round(bits_per_byte(nats, max(nbytes, 1)), 4)
        model.train()
        return out


# --------------------------------------------------------------------------- saving
def save_new_rows(base, first_new: int, out_dir: Path):
    from safetensors.torch import save_file

    emb = base.get_input_embeddings().weight.detach()[first_new:].cpu().contiguous()
    head = base.get_output_embeddings().weight.detach()[first_new:].cpu().contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"embed_new": emb, "head_new": head}, str(out_dir / "new_rows.safetensors"), metadata={"first_new_id": str(first_new)})


def load_new_rows(base, first_new: int, ck_dir: Path) -> None:
    import torch
    from safetensors.torch import load_file

    t = load_file(str(ck_dir / "new_rows.safetensors"))
    with torch.no_grad():
        base.get_input_embeddings().weight[first_new:].copy_(t["embed_new"])
        if base.get_output_embeddings().weight.data_ptr() != base.get_input_embeddings().weight.data_ptr():
            base.get_output_embeddings().weight[first_new:].copy_(t["head_new"])


def save_snapshot(model, base, stage: int, first_new: int, ck: Path) -> None:
    save_new_rows(base, first_new, ck)
    if stage == 2:
        model.save_pretrained(str(ck))  # adapter only


# --------------------------------------------------------------------------- open-ended LR schedule
class OpenSchedule:
    """Warmup, then constant until a STOP file asks for a linear cooldown to 0. The cooldown state lives in
    <output_dir>/cooldown.json so a resumed run continues it."""

    def __init__(self, out_dir: Path, warmup_steps: int, fraction: float, min_steps: int):
        # plain str/int/float/dict only: LambdaLR saves this object's __dict__ inside the scheduler checkpoint
        self.path = str(out_dir / "cooldown.json")
        self.warmup, self.fraction, self.min_steps = max(1, warmup_steps), fraction, min_steps
        p = Path(self.path)
        self.state = json.loads(p.read_text()) if p.exists() else {"start": None, "steps": None}

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / self.warmup
        if self.state["start"] is None:
            return 1.0
        return max(0.0, 1.0 - (step - self.state["start"]) / self.state["steps"])

    def begin(self, step: int, requested: int | None) -> int:
        n = requested if requested and requested > 0 else max(self.min_steps, int(step * self.fraction))
        self.state = {"start": step, "steps": n}
        Path(self.path).write_text(json.dumps(self.state))
        return n

    def done(self, step: int) -> bool:
        return self.state["start"] is not None and step >= self.state["start"] + self.state["steps"]


# --------------------------------------------------------------------------- main
def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        d = cfg
        for part in k.split(".")[:-1]:
            d = d.setdefault(part, {})
        try:
            v = json.loads(v)
        except Exception:
            pass
        d[k.split(".")[-1]] = v
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", help="dotted.key=value (JSON values ok)")
    a = ap.parse_args()
    cfg = apply_overrides(load_yaml(a.config), a.override)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    t = cfg["training"]; stage = int(cfg["stage"]); first_new = int(cfg["first_new_id"])
    out_dir = (ROOT / t["output_dir"]).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    open_run = t.get("scheduler") == "open"
    resume = bool(t.get("resume", False))
    hf_dir = out_dir / "hf_trainer"
    resume_ck = None
    if resume and hf_dir.exists():
        cks = sorted(hf_dir.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
        cks = [d for d in cks if (d / "new_rows.safetensors").exists() and (d / "trainer_state.json").exists()]
        resume_ck = cks[-1] if cks else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and t.get("bf16", True)) else torch.float32

    tok = AutoTokenizer.from_pretrained(cfg["model_path"], token=False)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_path"], torch_dtype=dtype, token=False,
                                                 attn_implementation=t.get("attn_implementation", None))
    if t.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.enable_input_require_grads()  # as in Chinese-LLaMA / Unsloth: checkpointed segments need inputs that require grad
    model, base = set_trainable(model, stage, first_new, cfg.get("lora"))
    if resume_ck is not None:
        load_new_rows(base, first_new, resume_ck)  # the Trainer restores adapter + optimizer; the rows are ours
        print(f"[resume] from {resume_ck}", flush=True)
    sched = OpenSchedule(out_dir, int(t.get("warmup_steps", 300)), float(t.get("cooldown_fraction", 0.1)),
                         int(t.get("cooldown_min_steps", 500))) if open_run else None
    best_path = out_dir / "best" / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    best_lang = t.get("best_metric_lang", "vi")

    mix = load_yaml(ROOT / cfg["data"]["mix"])
    train_ds = build_train_stream(mix, tok, int(t.get("seed", 42)))
    data_state = resume_ck / "data_state.pt" if resume_ck is not None else None
    if data_state is not None and data_state.exists():
        train_ds.load_state_dict(torch.load(data_state, weights_only=False))
        print(f"[resume] stream position from {data_state}", flush=True)
    elif resume_ck is not None:
        data_state = None
        print("[resume] no data_state.pt: the Trainer re-reads the stream up to the checkpoint (slow)", flush=True)
    evaluator = BPBEvaluator((ROOT / mix.get("heldout_dir", "data/heldout")).resolve(), tok, cfg["data"].get("eval_langs", ["vi", "en"]),
                             int(cfg["data"].get("eval_docs_per_lang", 50)), int(mix.get("seq_len", 4096)))
    log_path = out_dir / "bpb_log.jsonl"

    class EvalAndSave(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            # reference numbers before any update; runs here (not before Trainer init) so the model is already on device
            if evaluator.sets and state.global_step == 0 and resume_ck is None:
                res = evaluator.run(model, model.device); res.update({"step": 0, "time": time.time()})
                print(f"[eval] step 0: {res}", flush=True)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(res) + "\n")

        def on_step_end(self, args, state, control, model=None, **kw):
            nonlocal best
            step = state.global_step
            if step % int(t.get("eval_steps", 200)) == 0 and evaluator.sets:
                res = evaluator.run(model, model.device)
                res.update({"step": step, "time": time.time(), "lr": trainer.lr_scheduler.get_last_lr()[0]})
                print(f"[eval] step {step}: {res}", flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                if open_run and best_lang in res and (best is None or res[best_lang] < best[best_lang]):
                    best = {best_lang: res[best_lang], "step": step, "eval": res}
                    save_snapshot(model, base, stage, first_new, out_dir / "best")
                    best_path.write_text(json.dumps(best, indent=2))
                    print(f"[best] {best_lang} {res[best_lang]} at step {step} -> {out_dir / 'best'}", flush=True)
            if step % int(t.get("save_steps", 500)) == 0 and step > 0:
                ck = out_dir / f"step_{step:07d}"
                save_snapshot(model, base, stage, first_new, ck)
                print(f"[save] {ck}", flush=True)
                keep = int(t.get("keep_snapshots", 0))  # 0 = keep every snapshot
                if keep > 0:
                    for old in sorted(out_dir.glob("step_*"))[:-keep]:
                        shutil.rmtree(old, ignore_errors=True)
            if open_run:
                if (out_dir / "STOP_NOW").exists():
                    print(f"[stop] STOP_NOW at step {step}", flush=True)
                    control.should_training_stop = True
                elif sched.state["start"] is None and (out_dir / "STOP").exists():
                    txt = (out_dir / "STOP").read_text().strip()
                    n = sched.begin(step, int(txt) if txt.isdigit() else None)
                    print(f"[stop] STOP at step {step}: LR cooldown over {n} steps, ends at step {step + n}", flush=True)
                if sched.done(step):
                    print(f"[stop] cooldown finished at step {step}", flush=True)
                    control.should_training_stop = True

        def on_save(self, args, state, control, model=None, **kw):
            # full checkpoint for resume: the Trainer wrote adapter/optimizer/scheduler/rng; add our new rows
            if resume:
                ck = hf_dir / f"checkpoint-{state.global_step}"
                save_new_rows(base, first_new, ck)
                torch.save(train_ds.state_dict(), ck / "data_state.pt")  # position of the stream (main process)

    args = TrainingArguments(
        output_dir=str(hf_dir), per_device_train_batch_size=int(t.get("micro_batch", 1)),
        gradient_accumulation_steps=int(t.get("grad_accum", 16)), learning_rate=float(t["lr"]),
        lr_scheduler_type="constant" if open_run else t.get("scheduler", "cosine"),  # open: replaced below
        warmup_ratio=0.0 if open_run else float(t.get("warmup_ratio", 0.02)),
        # weight_decay default 0: AdamW's decoupled decay hits the whole embedding/head tensors, including the
        # 32,000 Mistral rows whose gradient is masked to 0, so any decay would shrink them
        max_steps=int(t["max_steps"]), weight_decay=float(t.get("weight_decay") or 0.0), adam_beta1=0.9, adam_beta2=0.95,
        max_grad_norm=float(t.get("grad_clip", 1.0)), bf16=(dtype == torch.bfloat16), logging_steps=int(t.get("log_steps", 10)),
        save_strategy="steps" if resume else "no", save_steps=int(t.get("resume_save_steps", t.get("save_steps", 500))),
        save_total_limit=int(t.get("resume_keep", 2)) if resume else None,
        # workers = 0: the stream is read in the main process, so train_ds.state_dict() is the real position
        report_to=t.get("report_to", "none"), dataloader_num_workers=0, ignore_data_skip=data_state is not None,
        seed=int(t.get("seed", 42)), remove_unused_columns=False, gradient_checkpointing=False,
    )

    class OpenTrainer(Trainer):
        def create_scheduler(self, num_training_steps, optimizer=None):
            from torch.optim.lr_scheduler import LambdaLR

            if self.lr_scheduler is None:
                self.lr_scheduler = LambdaLR(optimizer if optimizer is not None else self.optimizer, sched)
            return self.lr_scheduler

    trainer = (OpenTrainer if open_run else Trainer)(model=model, args=args, train_dataset=train_ds, data_collator=make_collate(tok.bos_token_id),
                                                     callbacks=[EvalAndSave()])
    trainer.train(resume_from_checkpoint=str(resume_ck) if resume_ck is not None else None)
    final = out_dir / "final"
    save_new_rows(base, first_new, final)
    if stage == 2:
        model.save_pretrained(str(final))
    (final / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[done] stage {stage} -> {final}")


if __name__ == "__main__":
    main()
