# mistral_lora_finetune

Vietnamese continual pretraining of Mistral-7B v0.1 with LoRA, producing a Vietnamese-extended
embedding table for `Confucius4-TTS/vistral_finetune/` and a Vietnamese LM as a by-product.
Rationale, data mix, recipe and the anti-forgetting controls are in `PLAN.md`.

Status: scripts complete and smoke-tested end to end on CPU with a tiny Mistral-shaped model
(`./smoke_test.sh`). Nothing has been trained at scale. Streaming from Hugging Face (29/12/2026) is smoke-tested with
local files; with the real repos only `prepare_heldout.py` on news has run (on the Mac's slow link).

```
mistral_lora_finetune/
├── PLAN.md
├── requirements.txt                 (local .venv: torch 2.2.2 → transformers 4.46.3, numpy<2)
├── mlf_common.py                    shared helpers
├── data/
│   ├── mix.yaml                     HF sources, weights (70 % vi / 20 % en / 10 % fr-de-es-it), held-out sizes
│   ├── stream.py                    training data streamed from HF: filter, NFC, drop held-out, tokenise, pack on the fly
│   ├── prepare_heldout.py           fix the held-out set once -> data/heldout/<lang>.jsonl (with SHA-1s)
│   └── sample_text.py               small streamed text sample per source, for the tokenizer step
├── tokenizer/
│   ├── extend_tokenizer.py          +N Vietnamese pieces appended to Mistral's SentencePiece model, ids 0..31999 unchanged
│   └── test_tokenizer.py            acceptance: shared ids, EU text identical, tokens/syllable, English spans intact
├── train/
│   ├── init_new_rows.py             resize to the new vocab, init new embed/head rows from Mistral sub-piece means
│   ├── train.py                     --stage 1 (new rows only) / --stage 2 (LoRA + new rows); per-language bits-per-byte eval
│   └── configs/stage1.yaml, stage2.yaml
├── eval/
│   ├── eval_bpb.py                  bits-per-byte per language for any checkpoint (+adapter, +new rows, --merge)
│   ├── drift_vs_base.py             cosine of shared rows vs base, new-row norms
│   └── interpolate.py               forgetting repair: LoRA scaled by alpha (or base/tuned mix), BPB per alpha
├── infer/generate.py               text generation with the trained LM; --merge chooses merged / unmerged adapter
├── export/export_hf.py              init + new_rows -> full HF checkpoint (optional --adapter merges LoRA, bf16 rounding)
└── smoke_test.sh                    whole pipeline on a tiny model, CPU, a few minutes
```

## Setup

```bash
cd mistral_lora_finetune
uv venv --python 3.11 .venv && source .venv/bin/activate
pip install torch            # CUDA build on the GPU box
pip install -r requirements.txt
export HF_TOKEN=...          # needed: private nguyenvanba/vi-news-9m, gated CulturaX / CulturaY
./smoke_test.sh              # optional: verifies the environment in a few minutes
```

## What each step is for

| # | Step | One-line purpose | Output |
|---|---|---|---|
| 1 | `data/prepare_heldout.py` | Fix the documents training never sees (the forgetting guard) | `data/heldout/<lang>.jsonl` |
| 2 | `data/sample_text.py`, `tokenizer/extend_tokenizer.py`, `test_tokenizer.py` | Give Mistral a Vietnamese vocabulary without touching ids 0..31999 | `tokenizer/out/mistral_vi/` |
| 3 | (none: `train.py` streams) | Training data is read from Hugging Face, filtered, tokenised and packed while training | nothing on disk |
| 4 | `train/init_new_rows.py` | Resize Mistral-7B and initialise the new rows | `checkpoints/mistral-7b-vi-init/` |
| 5 | Stage 1: `train/train.py`, `export_hf.py` | Train the new rows only, body frozen | `checkpoints/mistral-7b-vi-stage1/` |
| 6 | Stage 2: `train/train.py`, `export_hf.py` | Continual pretraining: LoRA + new rows on the 70/20/10 mix | adapter `runs/stage2/final/` (kept unmerged) + `checkpoints/mistral-7b-vi-final/` (rows only) |
| 7 | `eval/eval_bpb.py`, `drift_vs_base.py`, `interpolate.py` | Measure the Vietnamese gain, bound the forgetting, repair if needed | `runs/*.json`, optional `-interp/` |
| 8 | `Confucius4-TTS/.../build_hybrid_embedding.py` | Hand the new embedding rows to the TTS model | hybrid T2S checkpoint |

**1. Held-out set.** For each source with `heldout_docs` in `mix.yaml`, the first N documents of its stream
that pass the training filters are written to `data/heldout/<lang>.jsonl` with their SHA-1: 2,000 news
articles for vi (the news dataset is already shuffled across sites), 500 documents each for en/fr/de/es/it.
The set is fixed once (rerunning keeps existing files unless `--force`); training removes those hashes from
its stream and refuses to start without the files.

**2. Tokenizer.** Mistral has no Vietnamese syllable pieces (~2.75 tokens per syllable). A throwaway
SentencePiece model trained on a sample of every Vietnamese register finds frequent pieces; the ones
Mistral lacks are appended after id 31,999, so the 32,000 pretrained rows stay valid and Vietnamese
drops to ~1.1 tokens per syllable. Only pieces with Vietnamese letters are added, and the test proves
that European text and English spans inside Vietnamese tokenize exactly as before, which is what keeps
the replay data and the code-switching cases meaningful.

**3. Streaming data.** Nothing is downloaded beforehand. During training `data/stream.py` reads every source of
`mix.yaml` from Hugging Face (only the slices named there; the rest of the 167-language corpora is never
fetched), shuffles it with a buffer of `shuffle_buffer` documents (and the shard order), NFC-normalises,
drops short, non-text, repetitive or misfiled documents and the held-out ones, tokenizes with the new
vocabulary, writes each document as `<s> text </s>` (as Mistral's own mistral-finetune does for pretraining
text), concatenates and cuts 4,096-token blocks per source (a document's `<s>` is never a training target), then interleaves the sources
by weight. A source that runs out (only Wikipedia can) starts again. The stream's position is saved with
each resume checkpoint. Needs a fast link to Hugging Face: measured 57 MB/s on the a100 against roughly
0.1-0.3 MB/s consumed (estimate); a laptop at 0.2 MB/s spends minutes just filling the shuffle buffers.

**4. Initialise.** Resizes the model to the new vocabulary and starts each new embedding and lm_head
row from the mean of the Mistral rows of its sub-pieces, a vector already in Mistral's space.
Running `eval_bpb.py` here gives the reference bits-per-byte per language before any training.

**5. Stage 1.** Only the new rows receive gradients (old rows are masked), so the new tokens settle
before they can disturb the network. Export merges the rows into a full checkpoint.

**6. Stage 2.** LoRA on attention and MLP projections plus the new rows, trained on 70 % Vietnamese,
20 % English, 10 % fr/de/es/it, with per-language bits-per-byte logged during training as the
forgetting guard. The adapter is kept unmerged (see Notes); the export only writes the new rows into a
full checkpoint, which is all the Confucius4 hand-off needs.

**7. Evaluate.** Vietnamese bits-per-byte should fall well below the step-4 reference while every
replay language rises by at most ~5 %. `drift_vs_base.py` confirms the 32,000 original rows are
bit-identical. `interpolate.py` scales the LoRA update by alpha (= averaging with the base model, since
stage 1 leaves every other weight equal to Mistral's) and picks the alpha that best trades
Vietnamese gain against forgetting, if stage 2 overshot.

**8. Hand-off.** The Confucius4 build keeps its own Mistral rows and takes only the new Vietnamese
rows from this checkpoint, exactly as it would from Vistral.

## Run order (GPU box)

```bash
MIS=../Confucius4-TTS/checkpoints                          # Mistral v0.1 tokenizer lives here

export HF_TOKEN=...                                          # every step below reads Hugging Face

# 1. held-out set, fixed once (2,000 news articles + 500 docs per replay language, a few minutes)
python data/prepare_heldout.py --mix data/mix.yaml

# 2. tokenizer (+8k Vietnamese pieces) and acceptance tests
#    A streamed sample of each Vietnamese register (~100 k docs per source, a few hundred MB in data/tok_sample,
#    delete afterwards): news (own crawl), formal web (CulturaX, CulturaY), reference prose (Wikipedia).
#    --max-sentences caps the total and is split equally across the --corpus files (--seed, default 0).
python data/sample_text.py --mix data/mix.yaml --only news_vi culturax_vi culturay_vi wiki_vi --docs 100000
python tokenizer/extend_tokenizer.py --mistral-tokenizer $MIS \
    --corpus data/tok_sample/news_vi.jsonl.gz data/tok_sample/culturax_vi.jsonl.gz \
             data/tok_sample/culturay_vi.jsonl.gz data/tok_sample/wiki_vi.jsonl.gz \
    --num-new 8000 --max-sentences 2000000 --out tokenizer/out/mistral_vi
python tokenizer/test_tokenizer.py --mistral-tokenizer $MIS --new tokenizer/out/mistral_vi

# 3. no data step: train.py streams, filters, tokenises and packs while it trains

# 4. base model + new rows
python train/init_new_rows.py --base mistralai/Mistral-7B-v0.1 --base-tokenizer $MIS \
    --new-tokenizer tokenizer/out/mistral_vi --out checkpoints/mistral-7b-vi-init
python eval/eval_bpb.py --model checkpoints/mistral-7b-vi-init --out runs/bpb_init.json      # reference numbers

# 5. stage 1: new rows only
python train/train.py --config train/configs/stage1.yaml
python export/export_hf.py --model checkpoints/mistral-7b-vi-init --new-rows runs/stage1/final/new_rows.safetensors \
    --out checkpoints/mistral-7b-vi-stage1

# 6. stage 2: LoRA + new rows
python train/train.py --config train/configs/stage2.yaml
#    The LM = stage-1 checkpoint + runs/stage2/final (adapter, unmerged) + its new_rows.safetensors.
#    The export below writes only the new rows (no --adapter): the embedding table for step 8.
python export/export_hf.py --model checkpoints/mistral-7b-vi-stage1 --new-rows runs/stage2/final/new_rows.safetensors \
    --out checkpoints/mistral-7b-vi-final

# 7. evaluate (adapter unmerged), check forgetting, optionally scale the LoRA down (interpolation with the base)
python eval/eval_bpb.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \
    --new-rows runs/stage2/final/new_rows.safetensors --out runs/bpb_final.json
python eval/eval_bpb.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \
    --new-rows runs/stage2/final/new_rows.safetensors --merge --out runs/bpb_final_merged.json   # what merging costs
python eval/drift_vs_base.py --base mistralai/Mistral-7B-v0.1 --tuned checkpoints/mistral-7b-vi-final --tokenizer checkpoints/mistral-7b-vi-final
python eval/interpolate.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \
    --new-rows runs/stage2/final/new_rows.safetensors --alphas 0.5 0.7 0.85 1.0 --save-best runs/stage2_interp

# use the LM: unmerged by default, add --merge to fold the adapter into the weights at load time
python infer/generate.py --model checkpoints/mistral-7b-vi-stage1 --adapter runs/stage2/final \
    --new-rows runs/stage2/final/new_rows.safetensors --prompt "Hà Nội là"

# 8. hand the table to Confucius4-TTS
cd ../Confucius4-TTS && python vistral_finetune/build_hybrid_embedding.py --vistral-repo ../mistral_lora_finetune/checkpoints/mistral-7b-vi-final
```

## Open-ended run: stop when you decide (`train/configs/stage2_open.yaml`)

Same data as the fixed-length run (`data/mix.yaml`: news 0.58, CulturaX/CulturaY vi 0.05 each, Wikipedia vi 0.02,
en 0.20, fr/de/es/it 0.025 each, the same held-out set). Since nothing is downloaded, there is no separate
mix any more (`mix_open.yaml` was merged into `mix.yaml` on 29/12/2026): the run simply keeps streaming.
Output in `runs/stage2_open`. Stage 2 uses `seed: 43` (stage 1: 42) so it does not start by replaying the blocks
stage 1 trained on.

**Steps per news pass** (estimate until the tokenizer exists): one step = 16 micro-batches x 4,096 tokens =
65,536 tokens. The 9.1 M news articles hold ≈ 8 B tokens (≈ 880 per article), and news is 58 % of every step,
so one pass over the news takes ≈ 8 B / 0.58 ≈ 13.8 B tokens in total ≈ 13.8 B / 65,536 ≈ **210 k steps**
(the other sources stream alongside at their weights). At PLAN's ~95 GPU-hours per 1 B tokens (~22 s/step) that
is ≈ 1,300 GPU-hours, ~55 days on one GPU; stop earlier with STOP if the vi held-out BPB has flattened.
(Earlier versions said ~53 k steps, which assumed a ~4x larger batch.)

```bash
# 1-5. held-out, tokenizer, init, stage 1 exactly as above
# 6. stage 2 without an end; rerun the same command after a shutdown to resume
python train/train.py --config train/configs/stage2_open.yaml
```

- **Watch** `runs/stage2_open/bpb_log.jsonl` (every 100 steps: vi = news held-out BPB, en..it = forgetting
  guard, current lr). `runs/stage2_open/best/` always holds the snapshot with the lowest vi BPB.
- **Stop**: `touch runs/stage2_open/STOP` starts a linear LR cooldown to 0 over 10 % of the steps done
  (at least 500; `echo N > .../STOP` for N steps), then writes `final/`. A constant-LR model is not finished
  until it has cooled down, so prefer `final/` (or a cooldown) over a mid-run snapshot.
  `touch runs/stage2_open/STOP_NOW` stops at the next step without cooldown.
- **Resume**: full checkpoints (adapter, optimizer, scheduler, cooldown state, new rows, stream position in
  `data_state.pt`) every 100 steps in `hf_trainer/`, last 2 kept (~5 GB each). On resume the shuffle buffers
  are refilled, so about `shuffle_buffer` documents per source are skipped (never repeated).
- **Export** as for stage 2 (rows only; the adapter `runs/stage2_open/final` stays unmerged): `export_hf.py --model checkpoints/mistral-7b-vi-stage1 --new-rows runs/stage2_open/final/new_rows.safetensors --out checkpoints/mistral-7b-vi-open`.
- **Disk** (estimate): no training data on disk (streamed; held-out ~20 MB, tokenizer sample a few hundred MB,
  deletable). Base model cache ~15 GB, init + stage-1 exports ~30 GB, run checkpoints ~16 GB: ~60 GB, while the
  a100 had ~57 GB free on 29/12/2026, so delete `checkpoints/mistral-7b-vi-init` after the stage-1 export.

## Cross-check against reference implementations

| Choice | This repo | Chinese-LLaMA-Alpaca(-2) | Unsloth continued pretraining | torchtune Mistral LoRA | Ibrahim et al. 2024 |
|---|---|---|---|---|---|
| Vocabulary extension | append pieces to the SentencePiece proto, score 0, ids unchanged | same method, score 0 | n/a | n/a | n/a |
| New-row init | mean of Mistral sub-piece rows | HF default (random) | n/a | n/a | n/a |
| LoRA targets | q,k,v,o,gate,up,down | same seven | same seven (+ optional embed/head) | q,v,output + MLP + output | n/a |
| Rank / alpha / dropout | 64 / 128 / 0.05 | 64 / 128 / 0.05 | 16 / 16 | 64 / 16 | n/a |
| Embedding training | new rows only (gradient mask), fp32 | full embed_tokens + lm_head via `modules_to_save`, fp32 when quantised | full, at an embedding LR 2-10x lower than LoRA | n/a | n/a |
| LoRA LR | 2e-5 cosine, 2 % warmup | 2e-4 cosine, 5 % warmup | 5e-5 | 2e-5 | higher max LR = more adaptation and more forgetting |
| Replay | 30 % (20 en + 10 fr/de/es/it) | none (Chinese adaptation accepted forgetting) | n/a | n/a | 5 % for weak shift, 25 % for strong (en->de) |
| Sequence packing | `<s> doc </s>` concatenated + cut 4,096 (as mistral-finetune) | concatenate + cut 512 | packed | n/a | n/a |
| Grad checkpointing | on, `enable_input_require_grads` | on, same call | on | on | n/a |

Where this repo differs it is deliberate: only the new rows train and the LoRA LR is low because the goal is to
keep Mistral's existing languages, which the Chinese-LLaMA recipe did not try to do; the 30 % replay follows the
strong-shift setting of Ibrahim et al. PEFT's `trainable_token_indices` is the library form of the same
new-rows-only idea and carries the same FSDP/DeepSpeed caveat.

## Notes

- `train.py` keeps the 32,000 Mistral rows of the embedding and lm_head bit-identical through both stages
  (gradient hook); `eval/drift_vs_base.py` confirms it. Both stage configs keep `weight_decay: 0` because AdamW
  decay is applied to the whole tensor and is not stopped by the gradient mask.
- The trainable embedding/head rows are kept in fp32 even when the frozen body is bf16 (PEFT does the same
  for LoRA weights); bf16 parameters updated directly by AdamW lose small updates.
- The gradient-mask approach assumes whole parameters are visible to the hook: it works with single-GPU, DDP and
  ZeRO-2, not with ZeRO-3 / FSDP parameter sharding. For those, switch the new-row training to PEFT's
  `trainable_token_indices`.
- Resume (`training.resume: true`, on in `stage2_open.yaml`) restores optimizer, scheduler, new rows and the
  stream position; it runs data loading in the main process (`dataloader_num_workers=0`) so the saved
  position is exact, and supports a single GPU only.
- The stage-2 LoRA adapter is kept unmerged throughout this repo: merging writes `W + B·A` into the bf16
  weights, which rounds away updates smaller than half a bf16 step (the adapter itself is fp32). Unmerged,
  `W·x + B·(A·x)` is the computation training did. At load time you choose: `--merge` in `infer/generate.py` and
  `eval/eval_bpb.py` (`load_model(..., merge=True)` in code) folds the adapter into the weights once after loading,
  for plain-model speed at the cost of that bf16 rounding; without it the adapter stays separate (a few % slower,
  +0.7 GB). `eval_bpb.py` with and without `--merge` shows what merging costs. `export_hf.py --adapter` writes a
  merged checkpoint to disk, with the same rounding.
- `eval/interpolate.py`, adapter mode: one model + adapter on the GPU (~15 GB for 7B), no base model. Merged mode
  (`--base --tuned`): one model on the GPU (~15-17 GB) and the base + tuned weights in CPU RAM (~29 GB).
- GPU memory at 4,096 tokens per micro-batch with gradient checkpointing (calculated, not yet measured):
  stage 1 ~23-25 GB, stage 2 ~26-29 GB, so a 40 GB GPU is enough at micro-batch 1. That includes ~5.2 GB for the
  fp32 embedding/head with their gradients and AdamW state: the optimizer keeps state for the whole tensors,
  old rows included; PEFT's `trainable_token_indices` is the alternative if that matters. Breakdown in PLAN.md §3.
  Evaluation and generation ~15-17 GB.
- `tokenizer/extend_tokenizer.py` adds only pieces containing Vietnamese letters, so European text is
  segmented exactly as before. `--allow-ascii-terms` can add loanwords as whole pieces, at the cost of
  changing their segmentation in English.
- Training cost at ~40 % MFU: 1 B tokens ≈ 95 GPU-hours (4 days on one A100); 5 B ≈ 470; 20 B ≈ 1,900.
- Scripts set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` because a stale `~/.cache/huggingface/token` breaks public
  downloads; `HF_TOKEN` in the environment still works for gated datasets.
