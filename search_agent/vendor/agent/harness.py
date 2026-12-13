"""
Retrieval harness v2 (the default), following the SID-2 technical report (§3.5).

Search tools (SID-2 varies which of these exist, across and within corpora):
  - semantic_search(query, limit, snippet_size, filter): dense FAISS search.
  - lexical_search(query, limit, snippet_size, filter): BM25 keyword search.
  With several corpora loaded, each corpus gets its own prefixed tools
  (<corpus>_semantic_search, <corpus>_lexical_search); read and report are shared.
  `search` is an alias for the single-corpus default search tool.

What results look like:
  - Snippets, not prefixes. Each hit shows one window of the document, chosen by
    sliding a fixed-size window over it and scoring each position against the
    query with BM25 over unigrams and bigrams. The model sets limit and
    snippet_size, i.e. how much context it pays for.
  - Character-range references: id#start:end. read("id") returns a whole
    document, read("id#start:end") a range.
  - Never the same text twice: already-seen ranges become [seen: "#120:480"].
  - Per-episode document IDs: fresh random IDs on first appearance, so the
    policy cannot memorise IDs across epochs.
  - Metadata filters (SID-2 "filtered" tasks) on any metadata field, with
    inclusions and exclusions; see agent/filters.py.
  - Several tool calls per turn, one per line; report(...) ends the episode.
  - A turn counter after every tool result, plus SID-2's last-turn instruction.

Scale safety:
  - One turn's tool output is capped (MAX_TURN_CHARS); an optional episode
    context budget (max_context_chars) forces a last turn before overflow.
  - All dense searches of a turn are embedded in one batch, behind a lock (the
    embedder's tokenizer is not thread-safe), so the ART rollout can run tools
    in a worker thread.
  - Episode stats (calls per turn, tool use, filters, seen markers, how the
    episode ended) for wandb and eval traces.

The Harness is shared per process (BM25 indexes, snippet stats, filter cache,
search lock); each rollout gets its own Episode via Harness.new_episode().
"""

from __future__ import annotations

import ast
import math
import random
import re
import string
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from agent.filters import FilterCache, FilterError, metadata_fields
from agent.lexical import BM25Index


DEFAULT_LIMIT = 10
MAX_LIMIT = 20
DEFAULT_SNIPPET = 400          # same size as the v1 excerpt
MIN_SNIPPET, MAX_SNIPPET = 100, 2000
MAX_READ_CHARS = 4000          # longest range a single read returns
MAX_CALLS_PER_TURN = 8
MAX_TURN_CHARS = 12000         # all tool output of one turn (~3k tokens)
LAST_TURN_CONTEXT = 0.85       # force the last turn at this share of max_context_chars
META_CHARS = 60                # longest metadata value shown next to a hit

KINDS = ("semantic", "lexical")
TOOL_SETS = {"both": KINDS, "semantic": ("semantic",), "lexical": ("lexical",)}
DEFAULT_TOOL_MIX = {"both": 0.5, "semantic": 0.25, "lexical": 0.25}

LAST_TURN_MSG = (
    "This is your last turn: you must call report now. "
    "Anything you have found but not reported is lost when this turn ends."
)
# report_only_last_turn (test F): the answer to a last-turn reply without report(...)
LAST_TURN_RETRY_MSG = (
    "[Last turn: search and read are not available. "
    "Call report(...) with the documents you have found.]"
)

_KIND_HELP = {
    "semantic": "meaning-based (embedding) search; good for paraphrases and descriptions",
    "lexical": "keyword (BM25) search; good for exact names, numbers and rare terms",
}


def parse_tool_mix(spec: str | dict | None) -> dict[str, float] | None:
    """'both:0.5,semantic:0.25,lexical:0.25' -> normalised dict (None stays None)."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, str):
        spec = {k.strip(): float(v) for k, v in (p.split(":") for p in spec.split(","))}
    bad = set(spec) - set(TOOL_SETS)
    if bad or not spec or sum(spec.values()) <= 0:
        raise ValueError(f"bad tool mix {spec}; keys must be from {sorted(TOOL_SETS)}")
    total = sum(spec.values())
    return {k: v / total for k, v in spec.items()}


# --------------------------------------------------------------------------
# BM25 snippet selection
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[tuple[str, int, int]]:
    """Lower-cased word tokens with their (start, end) character offsets."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _terms(words: list[str]) -> set[str]:
    """Unigrams plus bigrams ('a b')."""
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}


class SnippetScorer:
    """BM25 over unigrams and bigrams, used to pick the best window in a document.

    Document frequencies come from the whole corpus. All candidate windows have
    the same size, so BM25's length normalisation is a constant and is dropped
    (b = 0); term frequency saturation (k1) is kept.
    """

    def __init__(self, texts: Iterable[str], k1: float = 1.2) -> None:
        df: Counter[str] = Counter()
        n = 0
        for text in texts:
            df.update(_terms([w for w, _, _ in _tokenize(text)]))
            n += 1
        self.n_docs = max(n, 1)
        self.df = df
        self.k1 = k1

    def idf(self, term: str) -> float:
        d = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - d + 0.5) / (d + 0.5))

    def best_window(self, text: str, query: str, size: int) -> tuple[int, int]:
        """(start, end) of the highest-scoring window of about `size` characters."""
        n = len(text)
        if n <= size:
            return 0, n
        toks = _tokenize(text)
        q_terms = _terms([w for w, _, _ in _tokenize(query)])

        # every occurrence of a query term: (start, end, term)
        occ: list[tuple[int, int, str]] = []
        for i, (w, s, e) in enumerate(toks):
            if w in q_terms:
                occ.append((s, e, w))
            if i + 1 < len(toks):
                bg = f"{w} {toks[i + 1][0]}"
                if bg in q_terms:
                    occ.append((s, toks[i + 1][2], bg))
        if not occ:
            return self._snap(toks, 0, size, n)   # no match: the document's opening
        occ.sort()

        # The best window can always be slid right until its left edge meets an
        # occurrence, so only occurrence starts need to be tried.
        best = (-1.0, 0, 0)  # (score, first_match_start, last_match_end)
        for start, _, _ in occ:
            tf: Counter[str] = Counter()
            last_end = start
            for s, e, term in occ:
                if s >= start and e <= start + size:
                    tf[term] += 1
                    last_end = max(last_end, e)
            score = sum(
                self.idf(t) * c * (self.k1 + 1) / (c + self.k1) for t, c in tf.items()
            )
            if score > best[0]:
                best = (score, start, last_end)

        _, first, last = best
        # if the matches fit in the document's opening or ending, show that
        # (so the snippet starts with the subject / ends on the last sentence)
        if last <= size:
            start, end = 0, size
        elif first >= n - size:
            start, end = n - size, n
        else:  # centre the matched span for some context on both sides
            start = max(0, first - (size - (last - first)) // 2)
            end = min(n, start + size)
            start = max(0, end - size)
        return self._snap(toks, start, end, n)

    @staticmethod
    def _snap(toks, start: int, end: int, n: int) -> tuple[int, int]:
        """Move the edges inward to word boundaries so words are not cut."""
        if start > 0:
            for _, s, _ in toks:
                if s >= start:
                    start = s
                    break
        if end < n:
            for _, _, e in reversed(toks):
                if e <= end:
                    end = e
                    break
        return start, max(start, end)


# --------------------------------------------------------------------------
# Seen-range bookkeeping
# --------------------------------------------------------------------------

class _SeenRanges:
    """Merged, sorted [start, end) ranges of one document already shown."""

    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def split(self, start: int, end: int) -> list[tuple[int, int, bool]]:
        """Cut [start, end) into (a, b, already_seen) pieces."""
        pieces, cur = [], start
        for s, e in self.ranges:
            if e <= cur or s >= end:
                continue
            if s > cur:
                pieces.append((cur, s, False))
            pieces.append((max(s, cur), min(e, end), True))
            cur = min(e, end)
        if cur < end:
            pieces.append((cur, end, False))
        return pieces

    def add(self, start: int, end: int) -> None:
        merged = []
        for s, e in sorted(self.ranges + [(start, end)]):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self.ranges = merged




# --------------------------------------------------------------------------
# Tool-call parsing (text protocol, several calls per turn)
# --------------------------------------------------------------------------

# a call must start its own line (optionally after list/quote/code markers), so
# a tool name mentioned mid-sentence in the model's reasoning is not executed
_CALL_START_RE = re.compile(r"^[ \t>*`\-\d.]*([A-Za-z_]\w*)\s*\(", re.M)
_CALL_ANYWHERE_RE = re.compile(r"\b(\w*search|read|report)\s*\(", re.I)
DEFAULT_TOOL_NAMES = {"search", "semantic_search", "lexical_search", "read", "report"}


@dataclass
class ToolCall:
    tool: str      # a tool name of the episode, or "unavailable"
    args: dict


def _is_search(name: str) -> bool:
    return name == "search" or name.endswith("_search")


def _looks_like_tool(name: str) -> bool:
    return "search" in name or name in ("read", "report")


def _matching_paren(text: str, i: int) -> int | None:
    """Index of the ')' closing the '(' just before position i (quote-aware)."""
    depth, quote, j = 1, None, i
    while j < len(text):
        c = text[j]
        if quote:
            if c == "\\":
                j += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return None


def _literal_args(args_str: str) -> tuple[list, dict] | None:
    """Parse 'a, b=1' as Python literals; None if it is not valid Python.
    JSON spellings (true/false/null) are accepted too."""
    try:
        node = _JsonNames().visit(ast.parse(f"f({args_str})", mode="eval")).body
        lit = ast.literal_eval
        return [lit(a) for a in node.args], {k.arg: lit(k.value) for k in node.keywords if k.arg}
    except (SyntaxError, ValueError, TypeError, AttributeError):
        return None


class _JsonNames(ast.NodeTransformer):
    """true/false/null anywhere in the arguments -> True/False/None."""
    _CONSTS = {"true": True, "false": False, "null": None}

    def visit_Name(self, node):
        if node.id in self._CONSTS:
            return ast.copy_location(ast.Constant(self._CONSTS[node.id]), node)
        return node


def normalise_args(tool: str, pos: list, kw: dict) -> dict | None:
    """Positional/keyword args of one call -> the harness's argument dict."""
    if _is_search(tool):
        query = kw.get("query", kw.get("q", pos[0] if pos else None))
        if not isinstance(query, str) or not query.strip():
            return None
        out: dict[str, Any] = {"query": query.strip()}
        for key, aliases, i in (("limit", ("limit", "k"), 1),
                                ("snippet_size", ("snippet_size",), 2),
                                ("filter", ("filter", "filters", "where"), 3)):
            val = next((kw[a] for a in aliases if a in kw), pos[i] if len(pos) > i else None)
            if val is not None:
                out[key] = val
        return out
    if tool == "read":
        ref = kw.get("ref", kw.get("doc_id", kw.get("id", pos[0] if pos else None)))
        return {"ref": str(ref).strip()} if ref else None
    if tool == "report":
        ids = kw.get("ranked_ids", kw.get("ids", pos[0] if pos else None))
        if isinstance(ids, str):
            ids = [ids]
        if len(pos) > 1 and all(isinstance(p, str) for p in pos):
            ids = pos  # report("a", "b")
        return {"ranked_ids": [str(x) for x in (ids or [])]}
    return None


def _parse_one(tool: str, args_str: str) -> dict | None:
    parsed = _literal_args(args_str)
    if parsed is not None:
        return normalise_args(tool, *parsed)
    # loose syntax (e.g. search(query: foo)): reuse the forgiving v1 parser
    from agent.rollout import _parse_tool_call
    v1_name = "search" if _is_search(tool) else tool
    v1 = _parse_tool_call(f"{v1_name}({args_str})")
    if v1 is None:
        return None
    a = v1[1]
    kw = {k: v for k, v in {"query": a.get("query"), "limit": a.get("k"),
                            "ref": a.get("doc_id"), "ranked_ids": a.get("ranked_ids")}.items()
          if v is not None}
    return normalise_args(tool, [], kw)


def parse_tool_calls(text: str, tool_names: set[str] | None = None) -> list[ToolCall]:
    """Every tool call in an assistant message, in order of appearance.
    Names not in tool_names that look like tools become 'unavailable' calls."""
    names = tool_names or DEFAULT_TOOL_NAMES
    calls = []
    for m in _CALL_START_RE.finditer(text):
        name = m.group(1).lower()
        if name not in names:
            if _looks_like_tool(name) and _matching_paren(text, m.end()) is not None:
                calls.append(ToolCall("unavailable", {"name": name}))
            continue
        close = _matching_paren(text, m.end())
        if close is None:
            continue
        args = _parse_one(name, text[m.end():close])
        if args is not None:
            calls.append(ToolCall(name, args))
    if not calls and ('"ranked_ids"' in text or "'ranked_ids'" in text):
        # bare {"ranked_ids": [...]} without report(...), as v1 accepts
        from agent.rollout import _extract_id_list
        ids = _extract_id_list(text)
        if ids:
            calls.append(ToolCall("report", {"ranked_ids": ids}))
    return calls


# --------------------------------------------------------------------------
# Corpora and the shared harness
# --------------------------------------------------------------------------

def _clamp(value, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


Hits = list[tuple[str, float]]
# dense_batch(queries, k, allowed) -> hits per query; allowed[i] is None or the
# real ids query i may return (metadata filter)
DenseBatch = Callable[[list[str], int, list[list[str] | None]], list[Hits]]


class Corpus:
    """One searchable collection: documents (text + metadata) and its indexes."""

    def __init__(self, name: str, docs: list[dict], dense_batch: DenseBatch | None = None,
                 lexical: bool = True) -> None:
        self.name = name
        self.docs = docs                                   # row order
        self.ids = [d["doc_id"] for d in docs]
        self.by_id = {d["doc_id"]: d for d in docs}
        self.dense_batch = dense_batch
        self.fields = metadata_fields(docs)
        self.scorer = SnippetScorer(d["text"] for d in docs)
        self.lexical = BM25Index([d["text"] for d in docs]) if lexical else None
        self.filters = FilterCache()

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(k for k in KINDS
                     if (k == "semantic" and self.dense_batch) or (k == "lexical" and self.lexical))

    @classmethod
    def from_registry(cls, registry, lexical: bool = True) -> "Corpus":
        return cls(registry.corpus, registry.doc_list(), registry.search_ids_batch, lexical)


@dataclass
class SearchReq:
    corpus: str
    kind: str            # semantic | lexical
    query: str
    limit: int
    filter: Any = None


class DenseBatcher:
    """Batches dense searches ACROSS concurrent episodes.

    Rollout threads submit (corpus, query, k, allowed) and block on a future; one
    background thread collects whatever arrives within `window_s` (or up to
    `max_batch` queries), embeds it in one batch per corpus and hands the hits
    back. Batching amortises the embedder and FAISS calls, and since only this
    thread touches the embedder, no lock is needed around its tokenizer.
    """

    def __init__(self, corpora: dict[str, "Corpus"], window_s: float = 0.004,
                 max_batch: int = 256) -> None:
        import queue
        self.corpora = corpora
        self.window_s = window_s
        self.max_batch = max_batch
        self._q: "queue.Queue" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self.n_batches = 0
        self.n_queries = 0

    def _ensure_started(self) -> None:
        if self._thread is None:
            with self._start_lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._loop, name="dense-batcher",
                                                    daemon=True)
                    self._thread.start()

    def search(self, items: list[tuple[str, str, int, list[str] | None]]) -> list[Hits]:
        """items: [(corpus, query, k, allowed)] -> hits per item (blocks)."""
        from concurrent.futures import Future
        self._ensure_started()
        futures = []
        for item in items:
            fut: Future = Future()
            self._q.put((item, fut))
            futures.append(fut)
        return [f.result() for f in futures]

    def _loop(self) -> None:
        import queue
        import time
        while True:
            batch = [self._q.get()]
            deadline = time.monotonic() + self.window_s
            while len(batch) < self.max_batch:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=left))
                except queue.Empty:
                    break
            self._run(batch)

    def _run(self, batch) -> None:
        by_corpus: dict[str, list] = {}
        for (corpus, query, k, allowed), fut in batch:
            by_corpus.setdefault(corpus, []).append((query, k, allowed, fut))
        for corpus, items in by_corpus.items():
            try:
                k = max(it[1] for it in items)
                hits = self.corpora[corpus].dense_batch(
                    [it[0] for it in items], k, [it[2] for it in items])
                for (_, k_i, _, fut), h in zip(items, hits):
                    fut.set_result(h[:k_i])
            except Exception as e:          # never leave a rollout hanging
                for *_, fut in items:
                    if not fut.done():
                        fut.set_exception(e)
        self.n_batches += 1
        self.n_queries += len(batch)


class Harness:
    """Process-wide state shared by all episodes.

    tool_mix: {"both"|"semantic"|"lexical": probability}; each episode samples a
      tool set per corpus from it (SID-2's tool-availability variation). None
      gives every episode all tools.
    max_context_chars: the episode context budget (see Episode), or None.
    """

    def __init__(self, corpora: list[Corpus], tool_mix: dict[str, float] | str | None = None,
                 max_context_chars: int | None = None) -> None:
        if not corpora:
            raise ValueError("Harness needs at least one corpus")
        self.corpora = {c.name: c for c in corpora}
        self.tool_mix = parse_tool_mix(tool_mix)
        self.max_context_chars = max_context_chars
        # all dense searches go through one batcher thread (see DenseBatcher)
        self.batcher = DenseBatcher(self.corpora)
        self._executor = None

    @classmethod
    def from_registry(cls, registry, **kw) -> "Harness":
        return cls([Corpus.from_registry(registry)], **kw)

    @classmethod
    def from_registries(cls, registries, **kw) -> "Harness":
        return cls([Corpus.from_registry(r) for r in registries], **kw)

    @classmethod
    def for_corpora(cls, registry, extra_corpora: Iterable[str] = (), **kw) -> "Harness":
        """The main corpus's registry plus extra corpora (multi-corpus tools;
        with single-corpus questions they act as distractor collections)."""
        from agent.tools import ToolRegistry
        regs = [registry] + [
            ToolRegistry(corpus=name, data_root=registry.data_root, obfuscator=registry.obfuscator)
            for name in extra_corpora if name and name != registry.corpus]
        harness = cls.from_registries(regs, **kw)
        tools = "mix" if harness.tool_mix and len(harness.tool_mix) > 1 else (
            next(iter(harness.tool_mix)) if harness.tool_mix else "both")
        print(f"Harness v2: corpora={list(harness.corpora)} tools={tools}"
              + (f" {harness.tool_mix}" if tools == "mix" else ""))
        return harness

    @property
    def multi(self) -> bool:
        return len(self.corpora) > 1

    def search_many(self, reqs: list[SearchReq]) -> list[Hits | str]:
        """Run searches; a filter error comes back as a message string.
        Dense searches are grouped per corpus into one embedding batch."""
        out: list[Hits | str] = [[] for _ in reqs]
        dense: dict[str, list[tuple[int, list[str] | None]]] = {}
        for i, r in enumerate(reqs):
            c = self.corpora[r.corpus]
            mask = None
            if r.filter is not None:
                try:
                    mask = c.filters.mask(r.filter, c.docs, c.fields)
                except FilterError as e:
                    out[i] = f"[filter error: {e}]"
                    continue
                if not mask.any():
                    out[i] = "[no documents match this filter]"
                    continue
            if r.kind == "lexical":
                out[i] = [(c.ids[row], s) for row, s in c.lexical.search(r.query, r.limit, mask)]
            else:
                allowed = None if mask is None else [c.ids[j] for j in np.flatnonzero(mask)]
                dense.setdefault(r.corpus, []).append((i, allowed))
        flat = [(i, name, allowed) for name, items in dense.items() for i, allowed in items]
        if flat:
            hits = self.batcher.search(
                [(name, reqs[i].query, reqs[i].limit, allowed) for i, name, allowed in flat])
            for (i, _, _), h in zip(flat, hits):
                out[i] = h
        return out

    @property
    def executor(self):
        """Thread pool for running Episode.step off the event loop. Wider than
        asyncio's default (min(32, cpus + 4)) so that hundreds of in-flight
        rollouts can all wait on the batcher at once and land in one batch."""
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(max_workers=512, thread_name_prefix="harness")
        return self._executor

    # a reply cut off by the token limit with no complete call normally ends the
    # episode with an empty report; True tells the model and lets it try again
    retry_truncated: bool = False
    # test F: on the announced last turn, search and read are not run; a reply
    # without report(...) gets one retry (LAST_TURN_RETRY_MSG) that does not count
    # as a turn. The model still picks the ids itself: no report is filled in.
    report_only_last_turn: bool = False

    # v2 prompt (train_v2.md section 6): add the report-every-document rule to the system prompt
    report_line: bool = False

    def new_episode(self, max_turns: int = 10, seed: int | None = None,
                    tools: str | None = None, prompt_variant: str | None = None) -> "Episode":
        """tools: 'both' | 'semantic' | 'lexical' for every corpus, 'mix' to sample
        from tool_mix (DEFAULT_TOOL_MIX if unset), or None: tool_mix if set, else both.
        prompt_variant: a PROMPT_VARIANTS id such as 'T1W0O1E2', or None for the fixed
        prompt (EVAL_PROMPT_VARIANT; with report_line off that is R1's prompt, byte for byte)."""
        if prompt_variant is not None:
            _parse_variant(prompt_variant)
        rng = random.Random(seed)
        mix = self.tool_mix
        if tools == "mix":
            mix = mix or DEFAULT_TOOL_MIX
        elif tools is not None:
            if tools not in TOOL_SETS:
                raise ValueError(f"tools must be one of {sorted(TOOL_SETS)} or 'mix'")
            mix = {tools: 1.0}
        available = {}
        for name, c in self.corpora.items():
            choice = "both" if mix is None else rng.choices(list(mix), weights=list(mix.values()))[0]
            kinds = tuple(k for k in TOOL_SETS[choice] if k in c.kinds) or c.kinds
            available[name] = kinds
        return Episode(self, max_turns=max_turns, rng=rng, available=available,
                       max_context_chars=self.max_context_chars, prompt_variant=prompt_variant)


# --------------------------------------------------------------------------
# Episode
# --------------------------------------------------------------------------

@dataclass
class Episode:
    harness: Harness
    max_turns: int = 10
    rng: random.Random = field(default_factory=random.Random)
    available: dict[str, tuple[str, ...]] = field(default_factory=dict)  # corpus -> kinds
    max_context_chars: int | None = None
    prompt_variant: str | None = None  # PROMPT_VARIANTS id; None = EVAL_PROMPT_VARIANT

    turn: int = 0                      # assistant turns taken so far
    done: bool = False
    ended_by: str = "turns"            # report | no_call | context | turns
    reported_ids_fake: list[str] = field(default_factory=list)
    tool_log: list[dict] = field(default_factory=list)
    context_chars: int = 0             # assistant text + tool output so far
    _turn_budget: int = MAX_TURN_CHARS
    _last_turn_announced: bool = False
    _last_turn_retried: bool = False   # report_only_last_turn: retry already used
    _counts: Counter = field(default_factory=Counter)
    _real_to_ep: dict[tuple[str, str], str] = field(default_factory=dict)
    _ep_to_real: dict[str, tuple[str, str]] = field(default_factory=dict)
    _seen: dict[tuple[str, str], _SeenRanges] = field(default_factory=dict)
    _corpora_used: set = field(default_factory=set)
    turn_retrieval: list = field(default_factory=list)   # per turn: any search call (latency model)

    def __post_init__(self) -> None:
        if not self.available:
            self.available = {n: c.kinds for n, c in self.harness.corpora.items()}
        # tool name -> (kind, corpus)
        self.search_tools: dict[str, tuple[str, str]] = {}
        for corpus, kinds in self.available.items():
            for kind in kinds:
                name = f"{corpus}_{kind}_search" if self.harness.multi else f"{kind}_search"
                self.search_tools[name] = (kind, corpus)
        if not self.harness.multi:
            first = next(iter(self.search_tools))        # semantic first when present
            self.search_tools["search"] = self.search_tools[first]
        self.tool_names = set(self.search_tools) | {"read", "report"}

    # ---- ids ----
    def _ep_id(self, key: tuple[str, str]) -> str:
        if key not in self._real_to_ep:
            while True:
                eid = "".join(self.rng.choices(string.ascii_lowercase + string.digits, k=6))
                if eid not in self._ep_to_real:
                    break
            self._real_to_ep[key] = eid
            self._ep_to_real[eid] = key
        return self._real_to_ep[key]

    def to_real(self, ep_ids: Iterable[str]) -> list[str]:
        """Episode ids -> real ids (unknown ids are kept, so they score as misses)."""
        return [self._ep_to_real[e][1] if e in self._ep_to_real else e for e in ep_ids]

    # ---- rendering ----
    def _render(self, key: tuple[str, str], text: str, start: int, end: int) -> str:
        seen = self._seen.setdefault(key, _SeenRanges())
        parts = []
        for a, b, was_seen in seen.split(start, end):
            if was_seen:
                parts.append(f'[seen: "#{a}:{b}"]')
                self._counts["seen_markers"] += 1
            else:
                parts.append(text[a:b])
                self._counts["new_chars"] += b - a
        seen.add(start, end)
        return " ".join(p.strip() for p in parts if p.strip())

    def _meta(self, corpus: str, doc: dict) -> str:
        """'(title: X) ' so the model knows the values it can filter on."""
        fields = self.harness.corpora[corpus].fields
        vals = [f"{f}: {str(doc[f])[:META_CHARS]}" for f in fields if doc.get(f) not in (None, "")]
        return f"({'; '.join(vals)}) " if vals else ""

    def _spend(self, out: str) -> str:
        self._turn_budget -= len(out)
        return out

    # ---- tools ----
    def default_search_tool(self) -> str:
        return "search" if "search" in self.search_tools else next(iter(self.search_tools))

    def search(self, query: str, limit=DEFAULT_LIMIT, snippet_size=DEFAULT_SNIPPET,
               filter=None, tool: str | None = None, hits: Hits | str | None = None) -> str:
        tool = tool or self.default_search_tool()
        kind, corpus = self.search_tools[tool]
        limit = _clamp(limit, 1, MAX_LIMIT, DEFAULT_LIMIT)
        size = _clamp(snippet_size, MIN_SNIPPET, MAX_SNIPPET, DEFAULT_SNIPPET)
        if hits is None:
            hits = self.harness.search_many([SearchReq(corpus, kind, query, limit, filter)])[0]
        self._counts["search"] += 1
        self._counts[kind] += 1
        self._counts["filtered"] += filter is not None
        self._corpora_used.add(corpus)
        log = {"tool": tool, "args": {"query": query, "limit": limit, "snippet_size": size},
               "result_ids": []}
        if filter is not None:
            log["args"]["filter"] = filter
        self.tool_log.append(log)
        if isinstance(hits, str):                   # filter error / empty filter
            self._counts["filter_errors"] += hits.startswith("[filter error")
            return self._spend(hits)

        c = self.harness.corpora[corpus]
        lines, hidden = [], 0
        for real_id, _ in hits[:limit]:
            doc = c.by_id.get(real_id)
            if doc is None:
                continue
            text = doc["text"]
            s, e = c.scorer.best_window(text, query, size)
            # reserve room for this snippet plus its label and the truncation note
            if self._turn_budget - sum(len(x) + 1 for x in lines) < (e - s) + 200:
                hidden += 1      # out of output budget; don't mark it as seen
                continue
            key = (corpus, real_id)
            eid = self._ep_id(key)
            log["result_ids"].append(eid)
            lines.append(f"[{eid}#{s}:{e}] {self._meta(corpus, doc)}{self._render(key, text, s, e)}")
        if hidden:
            self._counts["budget_truncations"] += 1
            lines.append(f"[{hidden} more results not shown: output limit for this turn "
                         f"reached; use a smaller limit or snippet_size]")
        return self._spend("\n".join(lines) if lines else "[no results]")

    def read(self, ref: str) -> str:
        self._counts["read"] += 1
        eid, _, rng = ref.strip().strip("[]\"'").partition("#")
        eid = eid.strip()
        key = self._ep_to_real.get(eid)
        doc = self.harness.corpora[key[0]].by_id.get(key[1]) if key else None
        self.tool_log.append({"tool": "read", "args": {"ref": ref}, "result_ids": [eid]})
        if doc is None:
            self._counts["unknown_ids"] += 1
            return self._spend(f"[unknown document id: {eid}; use ids shown in results]")
        text = doc["text"]
        start, end = 0, len(text)
        if rng:
            m = re.fullmatch(r"\s*(\d+)\s*[:\-]\s*(\d+)\s*", rng)
            if not m:
                return self._spend(f'[bad range "{rng}"; use read("{eid}#start:end")]')
            start, end = int(m.group(1)), int(m.group(2))
        start, end = max(0, min(start, len(text))), max(0, min(end, len(text)))
        if end <= start:
            return self._spend(f"[empty range; document {eid} has {len(text)} characters]")
        cap = min(MAX_READ_CHARS, max(self._turn_budget - 200, 0))
        note = ""
        if end - start > cap:
            if cap <= 0:
                self._counts["budget_truncations"] += 1
                return self._spend("[not shown: output limit for this turn reached]")
            note = f'\n[truncated; read("{eid}#{start + cap}:{end}") for more]'
            end = start + cap
        return self._spend(f"[{eid}#{start}:{end}] {self._meta(key[0], doc)}"
                           f"{self._render(key, text, start, end)}{note}")

    def report(self, ranked_ids: list[str]) -> None:
        ids = []
        for x in ranked_ids:
            eid = str(x).strip().strip("[]\"'").split("#")[0].strip()
            if eid and eid not in ids:
                ids.append(eid)
        self.reported_ids_fake = ids
        self._counts["reported_unknown"] += sum(e not in self._ep_to_real for e in ids)
        self.finish("report")
        self.tool_log.append({"tool": "report", "args": {"ranked_ids": ids}, "result_ids": ids})

    def unavailable(self, name: str) -> str:
        self._counts["unavailable_calls"] += 1
        self.tool_log.append({"tool": name, "args": {}, "result_ids": [], "unavailable": True})
        listed = ", ".join(sorted(self.tool_names - {"search"}))
        return self._spend(f"[tool {name} is not available in this session; "
                           f"available tools: {listed}]")

    def finish(self, reason: str) -> None:
        if not self.done:
            self.done, self.ended_by = True, reason

    def call_from_json(self, name: str, args: dict) -> ToolCall:
        """Native function calling: (tool name, JSON args) -> ToolCall."""
        if name not in self.tool_names:
            return ToolCall("unavailable", {"name": name})
        norm = normalise_args(name, [], args or {})
        if norm is None:
            return ToolCall("invalid", {"name": name})
        return ToolCall(name, norm)

    # ---- prompt and schemas ----
    @property
    def system_prompt(self) -> str:
        return build_system_prompt(self)

    def tool_schemas(self) -> list[dict]:
        """OpenAI function-calling schemas for this episode's tools."""
        schemas = []
        for name, (kind, corpus) in self.search_tools.items():
            if name == "search":
                continue
            fields = self.harness.corpora[corpus].fields
            where = f" in corpus {corpus}" if self.harness.multi else ""
            props: dict[str, Any] = {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": DEFAULT_LIMIT},
                "snippet_size": {"type": "integer", "default": DEFAULT_SNIPPET},
            }
            if fields:
                props["filter"] = {"type": "object", "description":
                                   f"metadata filter on {', '.join(fields)}; see system prompt"}
            schemas.append({"type": "function", "function": {
                "name": name,
                "description": f"{_KIND_HELP[kind]}{where}. Returns snippets labelled [id#start:end].",
                "parameters": {"type": "object", "properties": props, "required": ["query"]}}})
        schemas.append({"type": "function", "function": {
            "name": "read",
            "description": 'read("id") returns the whole document; read("id#start:end") a range.',
            "parameters": {"type": "object", "properties": {"ref": {"type": "string"}},
                           "required": ["ref"]}}})
        schemas.append({"type": "function", "function": {
            "name": "report",
            "description": "Submit the final ranked list of document ids. Ends the episode.",
            "parameters": {"type": "object", "properties": {
                "ranked_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ranked_ids"]}}})
        return schemas

    # ---- turn handling ----
    @property
    def turns_left(self) -> int:
        return self.max_turns - self.turn

    def _context_full(self) -> bool:
        return (self.max_context_chars is not None
                and self.context_chars >= LAST_TURN_CONTEXT * self.max_context_chars)

    def footer(self) -> str:
        msg = f"[{self.turns_left} of {self.max_turns} turns left]"
        if self.turns_left == 1 or self._context_full():
            self._last_turn_announced = True
            msg = f"{msg}\n{LAST_TURN_MSG}"
        return msg

    def run_calls(self, calls: list[ToolCall]) -> list[str]:
        """Execute one turn's calls in order; stops at report. One result per call run.
        All searches of the turn (before any report) are fetched in one batch first."""
        last_turn = self._last_turn_announced
        self.turn += 1
        self._turn_budget = MAX_TURN_CHARS
        calls = calls[:MAX_CALLS_PER_TURN + 1]

        todo = []
        for c in calls[:MAX_CALLS_PER_TURN]:
            if c.tool == "report":
                break
            if c.tool in self.search_tools:
                kind, corpus = self.search_tools[c.tool]
                todo.append((c, SearchReq(corpus, kind, c.args["query"],
                                          _clamp(c.args.get("limit"), 1, MAX_LIMIT, DEFAULT_LIMIT),
                                          c.args.get("filter"))))
        self.turn_retrieval.append(bool(todo))
        fetched = self.harness.search_many([r for _, r in todo])
        prefetched = {id(c): h for (c, _), h in zip(todo, fetched)}

        results = []
        for i, call in enumerate(calls):
            if i >= MAX_CALLS_PER_TURN:
                results.append(f"[skipped: at most {MAX_CALLS_PER_TURN} calls per turn]")
                break
            a = call.args
            if call.tool in self.search_tools:
                out = self.search(a["query"], a.get("limit", DEFAULT_LIMIT),
                                  a.get("snippet_size", DEFAULT_SNIPPET), a.get("filter"),
                                  tool=call.tool, hits=prefetched.get(id(call)))
            elif call.tool == "read":
                out = self.read(a["ref"])
            elif call.tool == "report":
                self.report(a.get("ranked_ids", []))
                out = "ok"
            elif call.tool == "unavailable":
                out = self.unavailable(a["name"])
            else:
                self._counts["malformed_calls"] += 1
                out = self._spend(f"[invalid arguments for {a.get('name', call.tool)}]")
            results.append(out)
            if self.done:
                break
        self.context_chars += sum(len(r) for r in results)

        if not self.done:
            if last_turn and self.turns_left > 0:
                self.finish("context")   # was told this was the last turn
            elif self.turns_left <= 0:
                self.finish("turns")
        return results

    def step(self, assistant_text: str, truncated: bool = False) -> str | None:
        """Text protocol: run every call in the message. Returns the tool-result
        message for the next turn, or None when the episode is over."""
        self.context_chars += len(assistant_text)
        calls = parse_tool_calls(assistant_text, self.tool_names)
        if self.harness.report_only_last_turn and self._last_turn_announced:
            reports = [c for c in calls if c.tool == "report"][:1]
            if not reports:
                if not self._last_turn_retried:
                    self._last_turn_retried = True
                    self._counts["last_turn_retries"] += 1
                    self.context_chars += len(LAST_TURN_RETRY_MSG)
                    return LAST_TURN_RETRY_MSG
                self.turn += 1
                self.turn_retrieval.append(False)
                self.finish("context" if self.turns_left > 0 else "turns")
                return None
            calls = reports   # search and read are not run on the last turn
        if not calls:
            self.turn += 1
            self.turn_retrieval.append(False)
            if (truncated and self.harness.retry_truncated and self.turns_left > 0
                    and not self._last_turn_announced):
                self._counts["truncated_retries"] += 1
                out = ("[Your reply was cut off at the length limit before any complete tool call. "
                       "Reason briefly, then write the call on its own line, e.g.\n"
                       f'{self.default_search_tool()}("your query")]\n\n{self.footer()}')
                self.context_chars += len(out)
                return out
            # looks like a malformed call: say so and let the model retry
            if (_CALL_ANYWHERE_RE.search(assistant_text) and self.turns_left > 0
                    and not self._last_turn_announced):
                self._counts["malformed_turns"] += 1
                example = self.default_search_tool()
                out = (f"[no valid tool call found. Write each call on its own line, e.g.\n"
                       f'{example}("your query")\nreport(["id1", "id2"])]\n\n{self.footer()}')
                self.context_chars += len(out)
                return out
            self.finish("no_call")   # a plain answer: treated as an empty report
            return None
        results = self.run_calls(calls)
        if self.done:
            return None
        blocks = [f"### {_show_call(c)}\n{r}" for c, r in zip(calls, results)]
        out = "\n\n".join(blocks) + "\n\n" + self.footer()
        self.context_chars += len(out) - sum(len(r) for r in results)
        return out

    @property
    def n_tool_calls(self) -> int:
        return len(self.tool_log)

    def seen_real_ids(self) -> set[str]:
        """Real ids of every document shown in this episode (search hits and reads;
        hits hidden by the output budget never got an id, so they don't count)."""
        return {real for _, real in self._real_to_ep}

    def target_stats(self, targets: set[str]) -> dict[str, float]:
        """Split missed targets into "never found" and "found but not reported":

          target_seen       share of targets shown in some tool result
          target_reported   share of targets in the report (= recall)
          target_dropped    share of targets shown but not reported
          target_never_seen share of targets never shown (1 - target_seen)
        """
        if not targets:
            return {}
        seen = self.seen_real_ids() & targets
        reported = set(self.to_real(self.reported_ids_fake)) & targets
        n = len(targets)
        return {
            "target_seen": len(seen) / n,
            "target_reported": len(reported) / n,
            "target_dropped": len(seen - reported) / n,
            "target_never_seen": 1 - len(seen) / n,
        }

    def stats(self) -> dict[str, float]:
        """Numeric per-episode stats, for wandb metrics and eval traces."""
        c = self._counts
        kinds = [k for ks in self.available.values() for k in ks]
        n_corpora = max(len(self.available), 1)
        return {
            "n_turns": self.turn,
            "n_tool_calls": self.n_tool_calls,
            "n_search": c["search"],
            "n_semantic": c["semantic"],
            "n_lexical": c["lexical"],
            "n_filtered": c["filtered"],
            "n_read": c["read"],
            "calls_per_turn": self.n_tool_calls / max(self.turn, 1),
            "corpora_searched": len(self._corpora_used),
            "has_semantic": kinds.count("semantic") / n_corpora,
            "has_lexical": kinds.count("lexical") / n_corpora,
            "context_chars": self.context_chars,
            "new_chars": c["new_chars"],
            "seen_markers": c["seen_markers"],
            "budget_truncations": c["budget_truncations"],
            "filter_errors": c["filter_errors"],
            "unavailable_calls": c["unavailable_calls"],
            "unknown_ids": c["unknown_ids"],
            "reported_unknown": c["reported_unknown"],
            "malformed_turns": c["malformed_turns"] + c["malformed_calls"],
            "truncated_retries": c["truncated_retries"],
            "last_turn_retries": c["last_turn_retries"],
            "last_turn_saved": float(self._last_turn_retried and self.ended_by == "report"),
            "reported": float(self.ended_by == "report"),
            "ended_by_turns": float(self.ended_by == "turns"),
            "ended_by_context": float(self.ended_by == "context"),
            "ended_by_no_call": float(self.ended_by == "no_call"),
        }


def _show_call(call: ToolCall) -> str:
    a = call.args
    if call.tool == "unavailable":
        return f"{a['name']}(...)"
    if _is_search(call.tool):
        f = f", filter={a['filter']!r}" if a.get("filter") is not None else ""
        return f"{call.tool}({a['query']!r}{f})"
    if call.tool == "read":
        return f"read({a['ref']!r})"
    return f"{call.tool}()"


# --------------------------------------------------------------------------
# System prompt (built per episode: it lists only the tools this episode has)
# --------------------------------------------------------------------------

# Prompt variants (train_v2.md section 6; CHART: many system prompts, so tool habits do not
# hang on one wording). An id 'T<t>W<w>O<o>E<e>' picks the task sentence, the rule wording,
# the rule order and the example calls. Tool lists, id rules, the objective line, turn
# counter and last-turn messages never vary. T0W0O0E0 without the report line is R1's prompt.

_TASKS = (
    "You are an agentic retrieval assistant. Your job is to find the documents "
    "that answer a given question and return them as a ranked list.",
    "You are an agentic retrieval assistant. Your job is to search a document collection and "
    "return, as a ranked list, the documents that support the answer to a question.",
    "You are an agentic retrieval assistant. Given a question, your job is to retrieve the "
    "documents that together answer it and report them as a ranked list.",
)
_EXAMPLES = (
    ('("first sub-question")', '("second sub-question", limit=5)'),
    ('("first sub-question")', '("second sub-question")'),
    ('("first sub-question", limit=10)', '("second sub-question", limit=20)', '("third sub-question")'),
)
# rule wordings: W0 is R1's text (plus the report rule), W1 says the same in other words
_WORDINGS = (
    {
        "memory": ["- Do NOT answer from memory. You MUST retrieve documents."],
        "ids": ["- Use only ids shown in tool results (the part before '#')."],
        "seen": ['- Text you have already seen is replaced by a marker like [seen: "#120:480"].'],
        "multi": ("- You may make several tool calls in one turn: write each call on its own line, e.g.",
                  "  All calls in a turn run together and count as a single turn."),
        "turns": ["- You have a limited number of turns; each tool result shows how many are left."],
        "think": ["- Think step by step about what information each hop requires."],
        "report": ["- A multi-hop question needs one document per hop. Report every document you used, "
                   "including the ones for intermediate hops (for example, the document that told you "
                   "which person or place to search for next), not only the one with the final answer."],
        "finish": ["- Always finish with report(...). If you are running low on turns, or more searching is not "
                   "finding anything new, report the documents you have found so far instead of searching again."],
    },
    {
        "memory": ["- Never rely on your own knowledge: every document you report must come from a tool result."],
        "ids": ["- Only use document ids that appeared in tool results (the part before the '#')."],
        "seen": ['- Passages you have already been shown come back as a marker such as [seen: "#120:480"].'],
        "multi": ("- One reply can hold several tool calls, each on its own line, for example:",
                  "  Calls in the same reply run together and use up only one turn."),
        "turns": ["- Your turns are limited; every tool result tells you how many remain."],
        "think": ["- Before searching, work out which pieces of information each hop of the question needs."],
        "report": ["- Include the document for each hop of the chain in your report, not just the one that "
                   "holds the final answer: documents for intermediate hops (for example, the one that named "
                   "the person or place you searched for next) count as relevant."],
        "finish": ["- Always end with report(...). When you are short of turns, or new searches stop turning up "
                   "new documents, report what you have found so far rather than searching again."],
    },
)
_RULE_ORDER = ("memory", "ids", "seen", "multi", "turns", "think", "report")
_N_ORDERS = 2      # O0 = the order above; O1 = one fixed shuffle ("finish" is always last)

PROMPT_VARIANTS = tuple(f"T{t}W{w}O{o}E{e}" for t in range(len(_TASKS)) for w in range(len(_WORDINGS))
                        for o in range(_N_ORDERS) for e in range(len(_EXAMPLES)))
EVAL_PROMPT_VARIANT = "T0W0O0E0"
_VARIANT_RE = re.compile(r"T(\d)W(\d)O(\d)E(\d)")


def _parse_variant(variant: str) -> tuple[int, int, int, int]:
    m = _VARIANT_RE.fullmatch(variant or "")
    if not m or variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; expected one of PROMPT_VARIANTS")
    return tuple(int(x) for x in m.groups())


def draw_prompt_variant(rng: random.Random) -> str:
    return rng.choice(PROMPT_VARIANTS)


def _rules(w: int, o: int, e: int, tool: str, report_line: bool) -> list[str]:
    words = _WORDINGS[w]
    names = [n for n in _RULE_ORDER if report_line or n != "report"]
    if o == 1:
        random.Random(f"rule-order-{len(names)}").shuffle(names)
    out: list[str] = []
    for n in names:
        if n == "multi":
            intro, outro = words["multi"]
            out.append(intro)
            out += [f"    {tool}{args}" for args in _EXAMPLES[e]]
            out.append(outro)
        else:
            out += words[n]
    return out + words["finish"]


def build_system_prompt(ep: Episode) -> str:
    h = ep.harness
    t, w, o, e = _parse_variant(ep.prompt_variant or EVAL_PROMPT_VARIANT)
    lines = [_TASKS[t], ""]
    if h.multi:
        lines.append("Corpora:")
        for name in ep.available:
            c = h.corpora[name]
            fields = ", ".join(f"{f} ({t})" for f, t in c.fields.items()) or "none"
            lines.append(f"  {name}: {len(c.docs):,} documents; filterable fields: {fields}")
        lines.append("")

    lines.append("Tools:")
    for name, (kind, corpus) in ep.search_tools.items():
        if name == "search":
            continue
        where = f" over {corpus}" if h.multi else ""
        lines += [f"  {name}(query: str, limit: int = 10, snippet_size: int = 400, filter: dict = None)",
                  f"    -> {_KIND_HELP[kind]}{where}. Up to `limit` documents, each shown as ONE",
                  "       snippet of about `snippet_size` characters, labelled [id#start:end]."]
    lines += [
        "  read(ref: str)",
        '    -> read("id") returns the whole document; read("id#start:end") returns that range.',
        "  report(ranked_ids: list[str])",
        "    -> FINAL ACTION. Pass document ids ordered from most to least relevant. Ends the session.",
        "",
    ]

    fields = {f: t for c in (h.corpora[n] for n in ep.available) for f, t in c.fields.items()}
    if fields:
        example = next(iter(fields))
        lines += [
            "Filters (optional, on search tools):",
            f'  filter={{"{example}": "word"}} keeps documents whose {example} contains "word".',
            '  Per field use {"eq": v}, {"ne": v}, {"contains": s}, {"not_contains": s}, '
            '{"in": [...]}, {"not_in": [...]}, and for numbers {"gte": n}, {"lte": n}, {"gt": n}, {"lt": n}.',
            "  Several fields are combined with AND.",
        ]
        if not h.multi:
            lines.append("  Filterable fields: " + ", ".join(f"{f} ({t})" for f, t in fields.items()))
        lines.append("")

    tool = ep.default_search_tool() if not h.multi else next(iter(ep.search_tools))
    lines += ["Rules:"] + _rules(w, o, e, tool, getattr(h, "report_line", False))
    return "\n".join(lines) + "\n"
