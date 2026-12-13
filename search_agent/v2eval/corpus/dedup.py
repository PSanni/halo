"""
Corpus deduplication.

MuSiQue (and most seed corpora) contain the SAME paragraph text under many
different doc_ids — because each question carries its own copy of the
supporting paragraphs. That breaks NDCG scoring: the retriever finds a correct
paragraph, but under a different id than the labeled target, so it scores 0
even though the content is right (a false negative that shows up as
"zero-advantage" in pre-flight).

This module collapses identical texts to a single canonical doc_id and produces
a remap so existing question files can be corrected.

Outputs (under data/{corpus}/):
  docs_raw.jsonl     backup of the original docs.jsonl (written once)
  docs.jsonl         deduplicated docs (canonical ids only)
  id_remap.json      { old_doc_id: canonical_doc_id }   (covers every id)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

DATA_ROOT = pathlib.Path(__file__).parents[1] / "data"

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Whitespace-insensitive key for detecting identical paragraphs."""
    return _WS_RE.sub(" ", text.strip()).lower()


def dedup_corpus(corpus: str, data_root: pathlib.Path = DATA_ROOT) -> dict[str, str]:
    out_dir = data_root / corpus
    docs_path = out_dir / "docs.jsonl"
    raw_path = out_dir / "docs_raw.jsonl"
    remap_path = out_dir / "id_remap.json"

    # read from the raw backup if it exists (idempotent re-runs), else docs.jsonl
    src = raw_path if raw_path.exists() else docs_path
    docs = [json.loads(l) for l in open(src)]

    canonical_by_text: dict[str, str] = {}   # normalized text -> canonical doc_id
    remap: dict[str, str] = {}               # any doc_id -> canonical doc_id
    deduped: list[dict] = []

    for d in docs:
        key = _normalize(d["text"])
        if key in canonical_by_text:
            remap[d["doc_id"]] = canonical_by_text[key]
        else:
            canonical_by_text[key] = d["doc_id"]
            remap[d["doc_id"]] = d["doc_id"]
            deduped.append(d)

    # back up the original once
    if not raw_path.exists():
        with open(raw_path, "w") as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")

    with open(docs_path, "w") as f:
        for d in deduped:
            f.write(json.dumps(d) + "\n")

    with open(remap_path, "w") as f:
        json.dump(remap, f)

    n_dup = len(docs) - len(deduped)
    print(f"Deduplicated {corpus}: {len(docs):,} -> {len(deduped):,} docs "
          f"({n_dup:,} duplicates collapsed, {n_dup/max(len(docs),1):.1%})")
    print(f"  backup:     {raw_path}")
    print(f"  deduped:    {docs_path}")
    print(f"  id remap:   {remap_path}")
    return remap


def remap_question_file(path: pathlib.Path, remap: dict[str, str]) -> None:
    """Rewrite target_docs (and seed_doc) in a question JSONL through the remap."""
    if not path.exists():
        return
    records = [json.loads(l) for l in open(path)]
    changed = 0
    for rec in records:
        if "target_docs" in rec:
            new = []
            seen = set()
            for did in rec["target_docs"]:
                c = remap.get(did, did)
                if c not in seen:      # dedup after remap (two targets may collapse)
                    seen.add(c)
                    new.append(c)
            if new != rec["target_docs"]:
                changed += 1
            rec["target_docs"] = new
            rec["n_hops"] = len(new)
        if "seed_doc" in rec and rec["seed_doc"] in remap:
            rec["seed_doc"] = remap[rec["seed_doc"]]

    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"  remapped {changed}/{len(records)} records in {path.name}")


def _iter_question_files(corpus: str, data_root: pathlib.Path):
    base = data_root / corpus
    yield from base.glob("questions_*.jsonl")
    td = base / "training_data"
    if td.exists():
        # rglob so training_data/synthetic_generated/ is covered too
        yield from td.rglob("*.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="musique")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--remap-questions", action="store_true",
                        help="Also remap target_docs in all question JSONL files")
    args = parser.parse_args()

    data_root = pathlib.Path(args.data_root)
    remap = dedup_corpus(args.corpus, data_root)

    if args.remap_questions:
        print("Remapping question files:")
        for qf in _iter_question_files(args.corpus, data_root):
            remap_question_file(qf, remap)
