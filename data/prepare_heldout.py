"""Fix the held-out set once: data/heldout/<lang>.jsonl, never trained on (PLAN.md §5).

For every source with `heldout_docs: N` in the mix, the first N documents of its stream (unshuffled, so the
same N every time) that pass the training filters are written with their SHA-1. train.py removes those
hashes from the training stream and evaluates bits-per-byte on these files. Run it before training; rerun
only to change the set (a run that already started keeps the set it excluded).

    python data/prepare_heldout.py --mix data/mix.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.stream import doc_ok, filter_args, heldout_path, normalize, open_source, text_hash, write_jsonl_rows  # noqa: E402
from mlf_common import load_yaml  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default="data/mix.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite existing held-out files")
    a = ap.parse_args()
    mix = load_yaml(a.mix)
    fargs = filter_args(mix)
    by_lang: dict[str, list[dict]] = {}
    for src in mix["sources"]:
        n = int(src.get("heldout_docs", 0))
        if n <= 0:
            continue
        rows, seen = [], 0
        for r in open_source(src):
            seen += 1
            t = normalize(r["text"])
            if t and doc_ok(t, src["lang"], **fargs):
                rows.append({"text": t, "lang": src["lang"], "source": src["name"], "sha1": text_hash(t)})
                if len(rows) >= n:
                    break
        print(f"[heldout] {src['name']}: {len(rows):,} docs (of the first {seen:,} read)", flush=True)
        by_lang.setdefault(src["lang"], []).extend(rows)
    for lang, rows in by_lang.items():
        p = heldout_path(mix, lang)
        if p.exists() and not a.force:
            print(f"[heldout] {p} exists, kept (pass --force to rewrite)")
            continue
        write_jsonl_rows(p, rows)
        print(f"[heldout] {lang}: {len(rows):,} docs -> {p}")


if __name__ == "__main__":
    main()
    # Stopping a stream early leaves its prefetch threads mid-download; a normal exit would wait for them.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
