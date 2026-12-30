"""Training data streamed straight from Hugging Face (or local files): nothing is stored on disk.

Per source (data/mix.yaml): open as a streaming dataset -> keep the text column -> shuffle (buffer of
documents, shard order too) -> NFC-normalise, drop held-out and low-quality documents -> tokenise each
document as <s> text </s> (BOS + EOS, as mistral-finetune's tokenize_pretrain: encode(bos=True, eos=True)),
concatenate, cut `seq_len` blocks. The sources are then interleaved by `weight`. Every step is a `datasets`
IterableDataset operation, so `state_dict()` records the position and a resumed run continues where it
stopped (only the shuffle buffer is refilled, i.e. ~`shuffle_buffer` documents per source are skipped).

The held-out set is fixed once by data/prepare_heldout.py (data/heldout/<lang>.jsonl, with the SHA-1 of
each document) and removed from the training stream by that hash.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf_common import ROOT, iter_jsonl, read_text_column, vi_letter_ratio  # noqa: E402


# --------------------------------------------------------------------------- per-document helpers
def normalize(text: str | None) -> str:
    return unicodedata.normalize("NFC", text) if text else ""


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def doc_ok(text: str, lang: str, min_chars: int = 200, max_chars: int = 200_000) -> bool:
    """Length bounds, alphabetic ratio, duplicate-line ratio, top-2-gram ratio, Vietnamese diacritic ratio."""
    n = len(text)
    if n < min_chars or n > max_chars:
        return False
    if sum(c.isalpha() for c in text) / n < 0.6:
        return False
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:
        return False
    words = text.split()
    if len(words) >= 20:
        grams = collections.Counter(zip(words, words[1:]))
        if grams.most_common(1)[0][1] / max(len(words) - 1, 1) > 0.1:
            return False
    if lang == "vi" and vi_letter_ratio(text) < 0.08:  # Vietnamese prose has ~15-25 % diacritic letters
        return False
    return True


def filter_args(mix: dict) -> dict:
    f = mix.get("filter", {}) or {}
    return {"min_chars": int(f.get("min_chars", 200)), "max_chars": int(f.get("max_chars", 200_000))}


# --------------------------------------------------------------------------- sources
def _local_gen(files: list[str], text_col: str | None):
    for f in files:
        for t in read_text_column(f, text_col):
            yield {"text": t}


def open_source(src: dict):
    """The raw document stream of one mix source, a single column `text`, in the source's own order."""
    from datasets import Features, IterableDataset, Value, load_dataset

    if "hf" in src:
        h = src["hf"]
        ds = load_dataset(h["path"], h.get("name"), split=h.get("split", "train"), streaming=True,
                          token=os.environ.get("HF_TOKEN") or None)
        field = h.get("text_field", "text")
        ds = ds.select_columns([field])
        return ds.rename_column(field, "text") if field != "text" else ds
    files: list[str] = []
    for pat in src["local"]:
        found = sorted(glob.glob(pat if os.path.isabs(pat) else str((ROOT / pat).resolve())))
        if not found:
            print(f"[data] WARNING {src['name']}: no files match {pat}")
        files += found
    if not files:
        raise FileNotFoundError(f"{src['name']}: no local files")
    return IterableDataset.from_generator(_local_gen, gen_kwargs={"files": files, "text_col": src.get("text_field")},
                                          features=Features({"text": Value("string")}))


# --------------------------------------------------------------------------- held-out
def heldout_path(mix: dict, lang: str) -> Path:
    return (ROOT / mix.get("heldout_dir", "data/heldout")).resolve() / f"{lang}.jsonl"


def heldout_langs(mix: dict) -> list[str]:
    return sorted({s["lang"] for s in mix["sources"] if int(s.get("heldout_docs", 0)) > 0})


def load_heldout_hashes(mix: dict) -> set[str]:
    """SHA-1s of every held-out document. Exits if a language that should have a held-out set has none:
    training without it would train on the documents later used to measure forgetting."""
    missing = [l for l in heldout_langs(mix) if not heldout_path(mix, l).exists()]
    if missing:
        sys.exit(f"[data] no held-out set for {missing} in {heldout_path(mix, missing[0]).parent}: "
                 f"run data/prepare_heldout.py --mix <this mix> first")
    hashes = set()
    for lang in heldout_langs(mix):
        hashes.update(r["sha1"] for r in iter_jsonl(heldout_path(mix, lang)))
    return hashes


# --------------------------------------------------------------------------- training stream
def _block_stream(src: dict, tok, seq_len: int, exclude: set[str], fargs: dict, seed: int, buffer: int, batch_docs: int):
    from datasets import Features, Sequence, Value

    lang, bos, eos = src["lang"], tok.bos_token_id, tok.eos_token_id
    head = [bos] if bos is not None else []
    ds = open_source(src)
    if buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=buffer)

    def to_blocks(batch):
        texts = []
        for t in batch["text"]:
            t = normalize(t)
            if t and doc_ok(t, lang, **fargs) and text_hash(t) not in exclude:
                texts.append(t)
        ids: list[int] = []
        if texts:
            for x in tok(texts, add_special_tokens=False)["input_ids"]:
                ids.extend(head); ids.extend(x); ids.append(eos)
        # the tail shorter than seq_len is dropped (< seq_len tokens per `batch_docs` documents)
        return {"input_ids": [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]}

    return ds.map(to_blocks, batched=True, batch_size=batch_docs, remove_columns=["text"],
                  features=Features({"input_ids": Sequence(Value("int32"))}))


def build_train_stream(mix: dict, tok, seed: int):
    """Interleaved, packed, endless-enough stream of {"input_ids": [seq_len]} blocks, torch-formatted."""
    from datasets import interleave_datasets

    seq_len = int(mix.get("seq_len", 4096))
    buffer = int(mix.get("shuffle_buffer", 10_000))
    batch_docs = int(mix.get("pack_batch_docs", 1000))
    exclude = load_heldout_hashes(mix)
    fargs = filter_args(mix)
    parts, weights = [], []
    for k, src in enumerate(mix["sources"]):
        parts.append(_block_stream(src, tok, seq_len, exclude, fargs, seed + k, buffer, batch_docs))
        weights.append(float(src["weight"]))
    tot = sum(weights); probs = [w / tot for w in weights]
    print("[data] streaming sources:", ", ".join(s["name"] for s in mix["sources"]))
    print("[data] probabilities:", [round(p, 3) for p in probs], f"| held-out docs excluded: {len(exclude):,}")
    ds = parts[0] if len(parts) == 1 else interleave_datasets(parts, probabilities=probs, seed=seed,
                                                                  stopping_strategy="all_exhausted")
    return ds.with_format("torch")


def write_jsonl_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
