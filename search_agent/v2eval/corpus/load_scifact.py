"""
Load SciFact (BEIR) into our corpus format:
  data/scifact/docs.jsonl                — one abstract per line
  data/scifact/questions_validation.jsonl — claims with target_docs = relevant abstract IDs

SciFact is a clean document-retrieval task (claim -> supporting scientific
abstracts), so it maps directly onto the "return ranked document IDs" setup.
It is small (~5K docs, ~300 test claims), so it's a fast additional eval corpus.

Source: BEIR (https://github.com/beir-cellar/beir), mirrored on HuggingFace as
BeIR/scifact (corpus + queries) and BeIR/scifact-qrels (relevance judgments).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

from datasets import load_dataset
from tqdm import tqdm

CORPUS = "scifact"
DATA_ROOT = pathlib.Path(__file__).parents[1] / "data"


def _first_split(ds_dict):
    """Return the only/first split of a DatasetDict."""
    return ds_dict[list(ds_dict.keys())[0]]


def load_scifact(split: str = "test", data_root: pathlib.Path = DATA_ROOT) -> None:
    out_dir = data_root / CORPUS
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_path = out_dir / "docs.jsonl"
    questions_path = out_dir / "questions_validation.jsonl"  # name the eval scripts default to

    # --- corpus: {_id, title, text} ---
    corpus_ds = _first_split(load_dataset("BeIR/scifact", "corpus"))
    docs: dict[str, dict] = {}
    for row in tqdm(corpus_ds, desc="SciFact corpus"):
        did = f"scifact_{row['_id']}"
        docs[did] = {
            "doc_id": did,
            "text": row.get("text", "") or "",
            "title": row.get("title", "") or "",
            "corpus": CORPUS,
        }

    # --- queries: {_id, text} ---
    queries_ds = _first_split(load_dataset("BeIR/scifact", "queries"))
    query_text: dict[str, str] = {str(row["_id"]): row["text"] for row in queries_ds}

    # --- qrels: {query-id, corpus-id, score} for the requested split ---
    qrels_dd = load_dataset("BeIR/scifact-qrels")
    if split not in qrels_dd:
        split = list(qrels_dd.keys())[0]
    qrels = qrels_dd[split]

    targets: dict[str, list[str]] = defaultdict(list)
    for row in tqdm(qrels, desc=f"SciFact qrels [{split}]"):
        if int(row["score"]) > 0:
            qid = str(row["query-id"])
            targets[qid].append(f"scifact_{row['corpus-id']}")

    question_records = []
    for qid, tgts in targets.items():
        if qid not in query_text or not tgts:
            continue
        question_records.append({
            "qid": f"scifact_{qid}",
            "corpus": CORPUS,
            "question": query_text[qid],
            "answer": None,                 # SciFact has no free-text answer
            "target_docs": tgts,
            "n_hops": len(tgts),
        })

    with open(docs_path, "w") as f:
        for doc in docs.values():
            f.write(json.dumps(doc) + "\n")
    with open(questions_path, "w") as f:
        for q in question_records:
            f.write(json.dumps(q) + "\n")

    print(f"Wrote {len(docs):,} docs to {docs_path}")
    print(f"Wrote {len(question_records):,} questions to {questions_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["test", "train", "dev"])
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    args = parser.parse_args()
    load_scifact(split=args.split, data_root=pathlib.Path(args.data_root))
