"""Stream a small text sample per source, for training the tokenizer extension (step 2).

Writes <out>/<source>.jsonl.gz with up to --docs documents per source (shuffled stream, held-out documents
excluded when data/heldout exists), to pass to tokenizer/extend_tokenizer.py --corpus. A few hundred MB;
delete it once the tokenizer is built.

    python data/sample_text.py --mix data/mix.yaml --only news_vi culturax_vi culturay_vi wiki_vi --docs 100000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.stream import heldout_langs, heldout_path, normalize, open_source, text_hash  # noqa: E402
from mlf_common import ROOT, iter_jsonl, load_yaml, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default="data/mix.yaml")
    ap.add_argument("--only", nargs="*", help="source names (default: every vi source)")
    ap.add_argument("--docs", type=int, default=100_000, help="documents per source")
    ap.add_argument("--out", default=str(ROOT / "data" / "tok_sample"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    mix = load_yaml(a.mix)
    exclude = set()
    for lang in heldout_langs(mix):
        if heldout_path(mix, lang).exists():
            exclude.update(r["sha1"] for r in iter_jsonl(heldout_path(mix, lang)))
    for src in mix["sources"]:
        if (a.only and src["name"] not in a.only) or (not a.only and src["lang"] != "vi"):
            continue
        ds = open_source(src).shuffle(seed=a.seed, buffer_size=int(mix.get("shuffle_buffer", 10_000)))

        def rows():
            n = 0
            for r in ds:
                t = normalize(r["text"])
                if t and text_hash(t) not in exclude:
                    yield {"text": t}
                    n += 1
                    if n >= a.docs:
                        return

        out = Path(a.out) / f"{src['name']}.jsonl.gz"
        print(f"[sample] {src['name']}: {write_jsonl(out, rows()):,} docs -> {out}", flush=True)


if __name__ == "__main__":
    main()
    # Stopping a stream early leaves its prefetch threads mid-download; a normal exit would wait for them.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
