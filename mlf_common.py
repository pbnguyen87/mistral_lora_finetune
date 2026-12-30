"""Shared helpers for mistral_lora_finetune (imported by the scripts via sys.path)."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # stale ~/.cache/huggingface/token -> 401 on public repos
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MISTRAL_VOCAB = 32000
VI_LETTERS = "ăâêôơưđàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
_VI_RE = re.compile(f"[{VI_LETTERS}{VI_LETTERS.upper()}]")
_PUNCT_RE = re.compile(r"[.,!?;:()\[\]\"'“”‘’…\-–—/]")


def has_vietnamese_letter(s: str) -> bool:
    return bool(_VI_RE.search(s))


def vi_letter_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return (sum(1 for c in letters if _VI_RE.match(c)) / len(letters)) if letters else 0.0


def syllables(text: str) -> int:
    """Whitespace tokens after stripping punctuation; for Vietnamese each token is one syllable."""
    return len([w for w in _PUNCT_RE.sub(" ", text).split() if w])


def tokens_per_syllable(tok, text: str) -> float:
    return len(tok.encode(text, add_special_tokens=False)) / max(syllables(text), 1)


def bits_per_byte(total_loss_nats: float, n_bytes: int) -> float:
    return total_loss_nats / (n_bytes * math.log(2))


def load_yaml(path: str | os.PathLike) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if p.suffix == ".gz" else open
    n = 0
    with opener(p, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# Preferred text columns, best first. The order matters when a file has several: text_dedup's
# output/news/clean/*.parquet keep the crawler's raw `content` next to the cleaned `text` (NFC, invisible
# characters removed, title + sapo + body), and only `text` is clean.
TEXT_COLUMNS = ("text", "segment_text", "comment", "sentence", "content", "review", "normalized")


def pick_text_column(columns, text_col: str | None = None) -> str | None:
    """`text_col` if given, else the first of TEXT_COLUMNS present (case-insensitive), in TEXT_COLUMNS order."""
    if text_col:
        return text_col
    by_lower = {str(c).lower(): c for c in columns}
    return next((by_lower[c] for c in TEXT_COLUMNS if c in by_lower), None)


def read_text_column(path: str | os.PathLike, text_col: str | None = None) -> Iterator[str]:
    """Yield text from .txt / .jsonl(.gz) / .csv / .tsv / .parquet with an auto-detected text column."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".txt", ".md", ".markdown"):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield line.strip()
    elif suf in (".jsonl", ".gz"):
        for r in iter_jsonl(p):
            col = pick_text_column(r.keys(), text_col)
            if col and r.get(col):
                yield str(r[col])
    elif suf in (".csv", ".tsv", ".parquet"):
        import pandas as pd

        if suf == ".parquet":  # read only the chosen column: the news parquets carry ~15 other fields
            import pyarrow.parquet as pq

            names = pq.read_schema(p).names
            col = pick_text_column(names, text_col) or names[0]
            df = pd.read_parquet(p, columns=[col])
        else:
            df = pd.read_csv(p, sep="\t" if suf == ".tsv" else ",", dtype=str, keep_default_na=False)
            col = pick_text_column(df.columns, text_col) or df.columns[0]
        for v in df[col].astype(str):
            if v.strip():
                yield v
    else:
        raise ValueError(f"unsupported file type: {p}")


def subpiece_ids(old_tok, piece: str, first_new: int) -> list[int]:
    """Ids of the ORIGINAL tokenizer's pieces that compose a new piece.

    Word-initial pieces ("▁tiếng") are encoded as the bare word so the tokenizer's own prefix handling
    yields "▁ti", "ế", "ng". Word-internal pieces ("ình") would otherwise come back as "▁", "ì", "nh":
    the spurious word-boundary row is dropped (or the prefixed first piece is mapped to its unprefixed
    twin), so it is not averaged into every internal row's initialisation.
    """
    initial = piece.startswith("▁")
    ids = old_tok.encode(piece[1:] if initial else piece, add_special_tokens=False)
    if not initial and ids:
        toks = old_tok.convert_ids_to_tokens(ids)
        if toks[0] == "▁":
            ids = ids[1:]
        elif toks[0].startswith("▁"):
            vocab = old_tok.get_vocab()
            twin = toks[0][1:]
            if twin in vocab:
                ids[0] = vocab[twin]
    ids = [i for i in ids if i < first_new]
    return ids or [old_tok.unk_token_id or 0]
