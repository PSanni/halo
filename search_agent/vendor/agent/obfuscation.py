"""
Per-epoch document ID obfuscation — prevents the model from memorising
question→ID mappings across epochs.

Usage:
    obs = Obfuscator(salt_path)
    obs.new_epoch()          # call once per epoch; writes new salt to disk
    fake_ids = obs.obfuscate(real_ids)
    real_ids = obs.deobfuscate(fake_ids)
"""

from __future__ import annotations

import json
import pathlib
import random
import string
from typing import Sequence


def _random_id(rng: random.Random, length: int = 8) -> str:
    return "".join(rng.choices(string.ascii_lowercase + string.digits, k=length))


class Obfuscator:
    def __init__(self, salt_path: str | pathlib.Path, real_ids: list[str] | None = None) -> None:
        self.salt_path = pathlib.Path(salt_path)
        self._real_to_fake: dict[str, str] = {}
        self._fake_to_real: dict[str, str] = {}

        if self.salt_path.exists():
            self._load()
        elif real_ids is not None:
            self._build(real_ids, seed=42)

    def _build(self, real_ids: list[str], seed: int) -> None:
        rng = random.Random(seed)
        used: set[str] = set()
        mapping: dict[str, str] = {}
        for rid in real_ids:
            while True:
                fid = _random_id(rng)
                if fid not in used:
                    used.add(fid)
                    mapping[rid] = fid
                    break
        self._real_to_fake = mapping
        self._fake_to_real = {v: k for k, v in mapping.items()}
        self._save()

    def _save(self) -> None:
        self.salt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.salt_path, "w") as f:
            json.dump(self._real_to_fake, f)

    def _load(self) -> None:
        with open(self.salt_path) as f:
            self._real_to_fake = json.load(f)
        self._fake_to_real = {v: k for k, v in self._real_to_fake.items()}

    def new_epoch(self, real_ids: list[str], seed: int | None = None) -> None:
        import time
        s = seed if seed is not None else int(time.time() * 1000) % (2**31)
        self._build(real_ids, seed=s)

    def obfuscate(self, real_ids: Sequence[str]) -> list[str]:
        return [self._real_to_fake.get(rid, rid) for rid in real_ids]

    def deobfuscate(self, fake_ids: Sequence[str]) -> list[str]:
        return [self._fake_to_real.get(fid, fid) for fid in fake_ids]

    def obfuscate_one(self, real_id: str) -> str:
        return self._real_to_fake.get(real_id, real_id)

    def deobfuscate_one(self, fake_id: str) -> str:
        return self._fake_to_real.get(fake_id, fake_id)
