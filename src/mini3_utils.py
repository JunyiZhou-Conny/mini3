"""Utility functions: dataset loading, answer normalisation, metrics, plots."""
from __future__ import annotations

import json
import os
import random
import re
import string
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOT_DIR = PROJECT_ROOT / "plots"
HF_CACHE = PROJECT_ROOT / "hf_cache"

for _p in (OUTPUT_DIR, PLOT_DIR, HF_CACHE):
    _p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE / "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE / "transformers"))

DATASET_NAME = "lmms-lab/textvqa"
DEFAULT_SEED = 1125


def _set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_textvqa_split(split: str = "validation"):
    from datasets import load_dataset

    return load_dataset(DATASET_NAME, split=split, cache_dir=str(HF_CACHE / "datasets"))


def get_subset_indices(
    n_total: int,
    n_take: int,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    rng = random.Random(seed)
    indices = list(range(n_total))
    rng.shuffle(indices)
    return indices[: min(n_take, n_total)]


def cache_subset_indices(
    name: str,
    n_total: int,
    n_take: int,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    cache_path = OUTPUT_DIR / f"subset_{name}.json"
    if cache_path.exists():
        with open(cache_path) as fh:
            payload = json.load(fh)
        return payload["indices"]
    indices = get_subset_indices(n_total, n_take, seed=seed)
    with open(cache_path, "w") as fh:
        json.dump(
            {"name": name, "n_total": n_total, "n_take": len(indices), "seed": seed,
             "indices": indices},
            fh,
        )
    return indices


# Answer normalisation mirroring the official TextVQA / VQA evaluator.


_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "couldn'tve": "couldn't've", "didnt": "didn't",
    "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
    "havent": "haven't", "hes": "he's", "im": "i'm", "isnt": "isn't",
    "its": "it's", "lets": "let's", "maam": "ma'am", "shouldnt": "shouldn't",
    "thats": "that's", "theres": "there's", "theyre": "they're",
    "wasnt": "wasn't", "werent": "weren't", "whats": "what's",
    "wont": "won't", "wouldnt": "wouldn't", "youll": "you'll", "youre": "you're",
}
_ARTICLES = {"a", "an", "the"}
_PUNCT_RE = re.compile(rf"[{re.escape(string.punctuation)}]")
_WS_RE = re.compile(r"\s+")
_NUMBER_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    s = text.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    tokens = []
    for t in s.split():
        t = _CONTRACTIONS.get(t, t)
        if t in _ARTICLES:
            continue
        t = _NUMBER_MAP.get(t, t)
        tokens.append(t)
    return " ".join(tokens).strip()


def textvqa_accuracy(prediction: str, gt_answers: Sequence[str]) -> float:
    if not gt_answers:
        return 0.0
    p = normalize_answer(prediction)
    gt_norm = [normalize_answer(a) for a in gt_answers]
    matches = sum(1 for a in gt_norm if a == p)
    return min(matches / 3.0, 1.0)


def exact_match_any(prediction: str, gt_answers: Sequence[str]) -> int:
    p = normalize_answer(prediction)
    return int(any(normalize_answer(a) == p for a in gt_answers))


def _ensure_nltk_data() -> None:
    import nltk

    for resource in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
        try:
            nltk.data.find(f"corpora/{resource}" if resource.startswith("wordnet") or resource.startswith("omw") else f"tokenizers/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass


def compute_text_metrics(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
) -> dict:
    import sacrebleu
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score

    _ensure_nltk_data()

    n = len(predictions)
    if n == 0:
        return {"bleu1": 0.0, "bleu4": 0.0, "meteor": 0.0, "rougeL": 0.0}

    preds_norm = [normalize_answer(p) for p in predictions]
    refs_norm = [[normalize_answer(r) for r in refs] for refs in references]

    max_refs = max(len(r) for r in refs_norm)
    refs_padded = [
        [r[i] if i < len(r) else r[-1] for r in refs_norm]
        for i in range(max_refs)
    ]
    bleu1 = sacrebleu.corpus_bleu(
        preds_norm, refs_padded,
        smooth_method="exp",
        force=True,
        lowercase=False,
        tokenize="none",
        use_effective_order=True,
    ).precisions[0] / 100.0
    bleu4 = sacrebleu.corpus_bleu(
        preds_norm, refs_padded,
        smooth_method="exp",
        force=True,
        lowercase=False,
        tokenize="none",
        use_effective_order=True,
    ).score / 100.0

    meteor_scores = []
    for p, refs in zip(preds_norm, refs_norm):
        try:
            ms = meteor_score([r.split() for r in refs], p.split())
        except Exception:
            ms = 0.0
        meteor_scores.append(ms)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = []
    for p, refs in zip(preds_norm, refs_norm):
        best = 0.0
        for r in refs:
            try:
                f = scorer.score(r, p)["rougeL"].fmeasure
            except Exception:
                f = 0.0
            if f > best:
                best = f
        rouge_scores.append(best)

    return {
        "bleu1": float(bleu1),
        "bleu4": float(bleu4),
        "meteor": float(np.mean(meteor_scores)),
        "rougeL": float(np.mean(rouge_scores)),
    }


# Keyword-based question categorisation (rough heuristic, used for per-category
# accuracy breakdowns in the report).
_QTYPE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("what time", ("what time", "what is the time")),
    ("number/digits", ("how many", "what number", "what is the number",
                        "what is the price", "how much")),
    ("brand/name", ("what brand", "what is the brand", "what name",
                     "what is the name", "who made", "manufacturer")),
    ("color", ("what color", "what colour")),
    ("which", ("which",)),
    ("where", ("where",)),
    ("yes/no", ("is this", "is the", "are the", "are these",
                 "does the", "do you")),
    ("read text", ("what does", "what word", "what letter",
                   "what is written", "what text")),
]


def categorise_question(q: str) -> str:
    q_lower = q.lower().strip()
    for label, kws in _QTYPE_KEYWORDS:
        if any(kw in q_lower for kw in kws):
            return label
    return "other"


def save_bar(values: dict, title: str, ylabel: str, out: Path,
             xlabel: str = "", color: str | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    keys = list(values.keys())
    vals = [values[k] for k in keys]
    ax.bar(keys, vals, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def write_json(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=lambda o: float(o)
                  if isinstance(o, np.floating) else int(o)
                  if isinstance(o, np.integer) else str(o))


__all__ = [
    "PROJECT_ROOT", "DATA_DIR", "OUTPUT_DIR", "PLOT_DIR", "HF_CACHE",
    "DATASET_NAME", "DEFAULT_SEED",
    "load_textvqa_split", "get_subset_indices", "cache_subset_indices",
    "normalize_answer", "textvqa_accuracy", "exact_match_any",
    "compute_text_metrics", "categorise_question",
    "save_bar", "write_json",
]
