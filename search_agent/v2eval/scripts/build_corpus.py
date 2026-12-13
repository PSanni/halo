"""
CLI: download and index a corpus.

Examples:
    # validation-only corpus (the original setup)
    python scripts/build_corpus.py --corpus musique --splits validation

    # train + validation in ONE corpus, written to data/musique_full/
    # (needed to train on MuSiQue's real train questions while evaluating on validation)
    python scripts/build_corpus.py --corpus musique --splits train validation \
        --corpus-name musique_full --gpu

    # SciFact (eval corpus)
    python scripts/build_corpus.py --corpus scifact --splits test --gpu

NOTE: this rewrites docs.jsonl for --corpus-name. If that corpus was already
deduplicated, re-run scripts/dedup_corpus.py afterwards and rebuild the index.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from corpus.load_musique import load_musique
from corpus.load_scifact import load_scifact
from corpus.build_index import build_faiss_index

DATA_ROOT = pathlib.Path(__file__).parents[1] / "data"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and index a corpus.")
    parser.add_argument("--corpus", default="musique", choices=["musique", "scifact"],
                        help="Which dataset to load")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="musique: train validation; scifact: test|train|dev. "
                             "Multiple splits go into ONE corpus.")
    parser.add_argument("--corpus-name", default=None,
                        help="Output dir under data/ (default: same as --corpus). "
                             "Use a new name to avoid clobbering an existing corpus.")
    parser.add_argument("--backend", default="faiss", choices=["faiss", "firn"])
    parser.add_argument("--doc-limit", type=int, default=None, help="Cap number of docs to embed (for testing)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for embedding and FAISS index building")
    parser.add_argument("--skip-index", action="store_true",
                        help="Only download/emit files; build the index later (e.g. after dedup)")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    args = parser.parse_args()

    data_root = pathlib.Path(args.data_root)
    corpus_name = args.corpus_name or args.corpus

    if args.corpus == "musique":
        splits = args.splits or ["validation"]
        print(f"Loading MuSiQue {splits} -> data/{corpus_name}/ ...")
        load_musique(splits=splits, data_root=data_root, corpus_name=corpus_name)
    elif args.corpus == "scifact":
        split = (args.splits or ["test"])[0]
        print(f"Loading SciFact ({split}) -> data/{corpus_name}/ ...")
        load_scifact(split=split, data_root=data_root)

    if args.skip_index:
        print("\nSkipping index build (--skip-index). Next:")
        print(f"  python scripts/dedup_corpus.py --corpus {corpus_name} --remap-questions")
        print(f"  python corpus/build_index.py --corpus {corpus_name} --gpu")
        sys.exit(0)

    print(f"Building {args.backend} index...")
    if args.backend == "faiss":
        build_faiss_index(corpus_name, data_root, doc_limit=args.doc_limit, use_gpu=args.gpu)
    else:
        from corpus.build_index import build_firn_index
        build_firn_index(corpus_name, data_root)

    print("Done.")
