"""Run 3's training set: mostly 3-4-hop questions, with some 2-hop kept so the model does not forget them.

Rows come unchanged from the first training set (same objective and prompt-variant draws), minus every
question runs 1 and 2 already trained on.

    python search_agent/make_hop_mix.py <train.jsonl> <dir with the runs' completions parquets> <out dir>
"""
import json
import pathlib
import random
import sys
from collections import Counter

import pandas as pd

COUNTS = {2: 750, 3: 1350, 4: 900}  # 25 / 45 / 30 %; 914 unused 4-hop questions are the limit

src, completions, out = map(pathlib.Path, sys.argv[1:])
used = {q.strip() for f in completions.rglob("*.parquet") for q in pd.read_parquet(f, columns=["prompt"]).prompt}
rows = [r for r in map(json.loads, open(src)) if r["prompt"].strip() not in used]
rng = random.Random(0)
picked = [r for h, n in COUNTS.items() for r in rng.sample([r for r in rows if r["n_hops"] == h], n)]
rng.shuffle(picked)
out.mkdir(parents=True, exist_ok=True)
with open(out / "train.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in picked)
print(len(used), "used questions excluded;", len(picked), "rows; hops", dict(sorted(Counter(r["n_hops"] for r in picked).items())))
