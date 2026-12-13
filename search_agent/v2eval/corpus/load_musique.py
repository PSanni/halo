"""
Download MuSiQue (answerable questions only) and emit our corpus format.

Can build ONE corpus from several splits, which is what you want when training
on MuSiQue's real train questions:

  data/{corpus}/docs.jsonl                 — every paragraph from all splits
  data/{corpus}/questions_train.jsonl      — real train questions (for training)
  data/{corpus}/questions_validation.jsonl — held-out questions (for eval)

Both splits' paragraphs must live in the same index: train questions point at
train paragraphs, eval questions at validation paragraphs. If a split's docs are
missing from the index, its questions are unretrievable and score 0.

Usage:
    python corpus/load_musique.py --splits train validation --corpus-name musique_full
"""

from __future__ import annotations

import argparse
import json
import pathlib

from datasets import load_dataset
from tqdm import tqdm

DATA_ROOT = pathlib.Path(__file__).parents[1] / "data"


def load_musique(
    splits: list[str] | str = "validation",
    data_root: pathlib.Path = DATA_ROOT,
    corpus_name: str = "musique",
) -> None:
    if isinstance(splits, str):
        splits = [splits]

    out_dir = data_root / corpus_name
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_path = out_dir / "docs.jsonl"

    seen_docs: dict[str, dict] = {}     # accumulated across ALL splits
    per_split_questions: dict[str, list[dict]] = {}

    for split in splits:
        ds = load_dataset("bdsaglam/musique", split=split)
        ds = ds.filter(lambda x: x["answerable"])   # answerable only

        question_records = []
        for item in tqdm(ds, desc=f"MuSiQue {split}"):
            qid = item["id"]

            target_doc_ids: list[str] = []
            for para in item["paragraphs"]:
                # idx is 0-9 *per question*, so prefix with qid for global uniqueness
                para_idx = para.get("idx", para.get("id", 0))
                doc_id = f"musique_{qid}_p{para_idx}"

                if doc_id not in seen_docs:
                    seen_docs[doc_id] = {
                        "doc_id": doc_id,
                        "text": para["paragraph_text"],
                        "title": para["title"],
                        "corpus": corpus_name,
                    }
                if para.get("is_supporting", False):
                    target_doc_ids.append(doc_id)

            if not target_doc_ids:
                continue

            question_records.append({
                "qid": f"musique_{qid}",
                "corpus": corpus_name,
                "question": item["question"],
                "answer": item["answer"],
                "target_docs": target_doc_ids,
                "n_hops": len(target_doc_ids),
                "split": split,
            })
        per_split_questions[split] = question_records

    # one shared corpus for every split
    with open(docs_path, "w") as f:
        for doc in seen_docs.values():
            f.write(json.dumps(doc) + "\n")
    print(f"\nWrote {len(seen_docs):,} docs to {docs_path}")

    for split, recs in per_split_questions.items():
        qp = out_dir / f"questions_{split}.jsonl"
        with open(qp, "w") as f:
            for q in recs:
                f.write(json.dumps(q) + "\n")
        print(f"Wrote {len(recs):,} questions to {qp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["validation"],
                        choices=["train", "validation"],
                        help="Splits to load into ONE corpus, e.g. --splits train validation")
    parser.add_argument("--corpus-name", default="musique",
                        help="Output dir under data/ (use a new name to avoid clobbering an existing corpus)")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    args = parser.parse_args()
    load_musique(splits=args.splits, data_root=pathlib.Path(args.data_root),
                 corpus_name=args.corpus_name)
