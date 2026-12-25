"""Stream the sources in data/mix.yaml into local jsonl.gz shards: data/raw/<lang>/<source>/shard-NNNNN.jsonl.gz

Each row: {"text": ..., "lang": ..., "source": ...}. HF sources are streamed and stopped at `max_gb`
(uncompressed UTF-8 bytes of text). Local sources are copied whole, or, when they set `max_gb`, as a
uniform random sample of documents up to that size, shuffled (--seed). Resumable: finished
sources are skipped when a `_DONE` marker exists.

    python data/download_corpora.py --mix data/mix.yaml                     # everything
    python data/download_corpora.py --mix data/mix.yaml --only culturax_vi wiki_vi
    python data/download_corpora.py --mix data/mix.yaml --max-gb-override 0.05   # tiny test pull
    python data/download_corpora.py --mix data/mix.yaml --only news_vi           # sample the news where it lives
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf_common import ROOT, load_yaml, read_text_column, write_jsonl  # noqa: E402

SHARD_BYTES = 256 * 1024 * 1024  # uncompressed text per shard


def _shard_writer(out_dir: Path, lang: str, source: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {"idx": len(list(out_dir.glob("shard-*.jsonl.gz"))), "buf": [], "bytes": 0, "total": 0, "docs": 0}

    def flush():
        if state["buf"]:
            write_jsonl(out_dir / f"shard-{state['idx']:05d}.jsonl.gz", state["buf"])
            state["idx"] += 1
            state["buf"] = []
            state["bytes"] = 0

    def add(text: str):
        b = len(text.encode("utf-8"))
        state["buf"].append({"text": text, "lang": lang, "source": source})
        state["bytes"] += b
        state["total"] += b
        state["docs"] += 1
        if state["bytes"] >= SHARD_BYTES:
            flush()

    return add, flush, state


def pull_hf(src: dict, out_dir: Path, max_bytes: int) -> dict:
    from datasets import load_dataset

    h = src["hf"]
    token = os.environ.get("HF_TOKEN") or None
    ds = load_dataset(h["path"], h.get("name"), split=h.get("split", "train"), streaming=True, token=token)
    add, flush, st = _shard_writer(out_dir, src["lang"], src["name"])
    field = h.get("text_field", "text")
    t0 = time.time()
    for i, row in enumerate(ds):
        t = row.get(field)
        if not t:
            continue
        add(t)
        if st["total"] >= max_bytes:
            break
        if i % 20000 == 0 and i:
            print(f"  [{src['name']}] {st['docs']:>9,d} docs  {st['total'] / 1e9:6.2f} GB  {time.time() - t0:6.0f}s", flush=True)
    flush()
    return {"docs": st["docs"], "gb": st["total"] / 1e9}


def _local_files(src: dict) -> list[str]:
    files: list[str] = []
    for pat in src["local"]:
        found = sorted(glob.glob(str((ROOT / pat).resolve()))) if not os.path.isabs(pat) else sorted(glob.glob(pat))
        if not found:
            print(f"  [{src['name']}] WARNING no files match {pat}")
        files += found
    return files


def pull_local(src: dict, out_dir: Path, max_bytes: int | None = None, seed: int = 0, heldout_docs: int = 0) -> dict:
    """Copy a local source. With `max_gb` (max_bytes) only a uniform random sample of documents up to that
    many bytes is kept, written in random order, so neither the sample nor the shards are tied to the file
    order (e.g. one parquet per news site, sorted by name). With `heldout_docs` N, N random documents are
    set aside first, from the same permutation, into heldout.jsonl.gz: they can never be in the training
    shards, and filter_and_pack.py uses them as the language's held-out set. Without either, everything is
    copied in file order, as before."""
    files = _local_files(src)
    if max_bytes is None and not heldout_docs:
        add, flush, st = _shard_writer(out_dir, src["lang"], src["name"])
        for f in files:
            for t in read_text_column(f):
                add(t)
        flush()
        return {"docs": st["docs"], "gb": st["total"] / 1e9}

    import json
    import random
    import shutil

    import numpy as np

    t0 = time.time()
    # pass 1: byte length of every document, in read_text_column order (same order is replayed in pass 2)
    sizes: list[np.ndarray] = []
    for k, f in enumerate(files):
        sizes.append(np.fromiter((len(t.encode("utf-8")) for t in read_text_column(f)), dtype=np.int64))
        print(f"  [{src['name']}] scan {k + 1}/{len(files)} {Path(f).name}: {len(sizes[-1]):,} docs  {time.time() - t0:5.0f}s", flush=True)
    n_docs = int(sum(len(x) for x in sizes)); total = int(sum(int(x.sum()) for x in sizes))
    rng = np.random.default_rng(seed)
    file_of = np.concatenate([np.full(len(x), k, dtype=np.int32) for k, x in enumerate(sizes)])
    row_of = np.concatenate([np.arange(len(x), dtype=np.int64) for x in sizes])
    order = rng.permutation(n_docs)
    n_held = min(int(heldout_docs), n_docs // 10)  # never more than a tenth of the source
    held, rest = order[:n_held], order[n_held:]
    rest_total = int(np.concatenate(sizes)[rest].sum())
    if max_bytes is None or max_bytes >= rest_total:
        take, max_bytes = rest, rest_total
    else:
        cum = np.cumsum(np.concatenate(sizes)[rest])
        take = rest[: int(np.searchsorted(cum, max_bytes, side="left")) + 1]
    print(f"  [{src['name']}] held out {n_held:,} docs; sampling {len(take):,} of {n_docs:,} docs "
          f"({max_bytes / 1e9:.2f} of {total / 1e9:.2f} GB, seed {seed})", flush=True)

    # pass 2: route each chosen document to a random bucket, then shuffle each bucket into one shard
    n_buckets = max(1, -(-max_bytes // SHARD_BYTES))
    tmp = out_dir / "_buckets"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    bucket_of = rng.integers(0, n_buckets, size=len(take))
    chosen: dict[int, dict[int, int]] = {}
    for i, b in zip(take, bucket_of):
        chosen.setdefault(int(file_of[i]), {})[int(row_of[i])] = int(b)
    for i in held:
        chosen.setdefault(int(file_of[i]), {})[int(row_of[i])] = -1
    held_rows: list[dict] = []
    handles = [open(tmp / f"b{j:05d}.jsonl", "w", encoding="utf-8") for j in range(n_buckets)]
    for k, f in enumerate(files):
        want = chosen.get(k)
        if not want:
            continue
        for r, t in enumerate(read_text_column(f)):
            j = want.get(r)
            if j == -1:
                held_rows.append({"text": t, "lang": src["lang"], "source": src["name"]})
            elif j is not None:
                handles[j].write(json.dumps(t, ensure_ascii=False) + "\n")
    for h in handles:
        h.close()
    add, flush, st = _shard_writer(out_dir, src["lang"], src["name"])
    shuf = random.Random(seed)
    for j in range(n_buckets):
        bp = tmp / f"b{j:05d}.jsonl"
        with open(bp, encoding="utf-8") as fh:
            docs = [json.loads(line) for line in fh]
        shuf.shuffle(docs)
        for t in docs:
            add(t)
        flush()
        bp.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    if held_rows:
        random.Random(seed).shuffle(held_rows)
        write_jsonl(out_dir / "heldout.jsonl.gz", held_rows)
    return {"docs": st["docs"], "gb": st["total"] / 1e9, "of_docs": n_docs, "of_gb": total / 1e9, "seed": seed,
            "heldout_docs": len(held_rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default=str(ROOT / "data" / "mix.yaml"))
    ap.add_argument("--only", nargs="*", help="source names to pull")
    ap.add_argument("--max-gb-override", type=float, default=None, help="cap every source at this many GB (testing)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the document sample for local sources with max_gb")
    a = ap.parse_args()
    mix = load_yaml(a.mix)
    raw = (ROOT / mix.get("raw_dir", "data/raw")).resolve()
    for src in mix["sources"]:
        if a.only and src["name"] not in a.only:
            continue
        out_dir = raw / src["lang"] / src["name"]
        if (out_dir / "_DONE").exists():
            print(f"[skip] {src['name']} already done")
            continue
        stale = list(out_dir.glob("shard-*.jsonl.gz")) + list(out_dir.glob("heldout.jsonl.gz"))
        if stale:  # interrupted earlier: streaming restarts at the beginning, so drop partial shards
            for f in stale:
                f.unlink()
            print(f"[pull] {src['name']}: removed {len(stale)} partial shard(s) from an interrupted run")
        print(f"[pull] {src['name']} ({src['lang']})", flush=True)
        try:
            if "hf" in src:
                gb = a.max_gb_override if a.max_gb_override is not None else float(src.get("max_gb", 1))
                r = pull_hf(src, out_dir, int(gb * 1e9))
            else:
                gb = a.max_gb_override if a.max_gb_override is not None else src.get("max_gb")
                r = pull_local(src, out_dir, None if gb is None else int(float(gb) * 1e9), a.seed, int(src.get("heldout_docs", 0)))
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {src['name']}: {type(e).__name__}: {str(e)[:200]}")
            continue
        (out_dir / "_DONE").write_text(f"{r}\n")
        print(f"[done] {src['name']}: {r['docs']:,} docs, {r['gb']:.2f} GB -> {out_dir}")


if __name__ == "__main__":
    main()
