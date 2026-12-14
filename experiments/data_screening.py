import hashlib
import re

import numpy as np

import json
import os
from collections import defaultdict

from experiments.prepare_datasets import read_raw_split
from pathlib import Path

from datasets import load_dataset

from experiments.evaluate.italian_benchmarks import load_task_configs

WORD_RE = re.compile(r"\w+", re.UNICODE)
SHINGLE_WORDS = 5
NUM_PERM = 128
PRIME = (1 << 31) - 1  # keeps a * x + b below 2**63

_rng = np.random.default_rng(1337)
_A = _rng.integers(1, PRIME, NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, PRIME, NUM_PERM, dtype=np.uint64)


def shingles(text: str) -> set[str]:
    """Return lowercase word 5-grams; short texts become one shingle."""
    words = WORD_RE.findall(text.lower())
    if len(words) <= SHINGLE_WORDS:
        return {" ".join(words)} if words else set()
    return {
        " ".join(words[i:i + SHINGLE_WORDS])
        for i in range(len(words) - SHINGLE_WORDS + 1)
    }


def minhash_signature(text: str) -> np.ndarray | None:
    """Compute a 128-value MinHash signature, or None for empty text."""
    items = shingles(text)
    if not items:
        return None
    x = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(),
                "little",
            ) % PRIME
            for s in items
        ),
        dtype=np.uint64,
        count=len(items),
    )
    hashed = (_A[:, None] * x[None, :] + _B[:, None]) % PRIME
    return hashed.min(axis=1)


def estimated_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of equal MinHash values, an estimate of Jaccard similarity."""
    return float(np.mean(a == b))

BANDS = 16
ROWS = NUM_PERM // BANDS  # 8 rows per band: candidates from about 0.7 Jaccard
THRESHOLD = 0.8


def _band_keys(signature: np.ndarray):
    """Yield one hashable key per LSH band."""
    for band in range(BANDS):
        rows = signature[band * ROWS:(band + 1) * ROWS]
        yield band, rows.tobytes()


def build_heldout_index(paths: dict[str, Path]):
    """Index MinHash signatures of held-out documents by LSH band."""
    signatures, index = {}, defaultdict(list)
    for split, path in paths.items():
        for record in read_raw_split(path):
            signature = minhash_signature(record["text"])
            if signature is None:
                continue
            key = (split, record["document_index"])
            signatures[key] = signature
            for band_key in _band_keys(signature):
                index[band_key].append(key)
    return signatures, index


def find_near_duplicates(train_path: Path, signatures, index) -> dict:
    """Compare every training document with the indexed held-out documents."""
    matches, checked = [], 0
    for record in read_raw_split(train_path):
        checked += 1
        signature = minhash_signature(record["text"])
        if signature is None:
            continue
        candidates = {k for b in _band_keys(signature) for k in index.get(b, ())}
        for key in candidates:
            score = estimated_jaccard(signature, signatures[key])
            if score >= THRESHOLD:
                matches.append({
                    "train_document_index": record["document_index"],
                    "train_text_sha256": record["text_sha256"],
                    "heldout_split": key[0],
                    "heldout_document_index": key[1],
                    "estimated_jaccard": score,
                })
    return {
        "method": "minhash_lsh_word5",
        "num_perm": NUM_PERM, "bands": BANDS, "rows": ROWS,
        "threshold": THRESHOLD, "seed": 1337,
        "train_documents_checked": checked,
        "heldout_documents_indexed": len(signatures),
        "matches": matches,
    }

NGRAM_WORDS = 13


def word_ngram_hashes(text: str, n: int = NGRAM_WORDS) -> set[int]:
    """Return 64-bit hashes of lowercase word n-grams."""
    words = WORD_RE.findall(text.lower())
    return {
        int.from_bytes(
            hashlib.blake2b(" ".join(words[i:i + n]).encode("utf-8"),
                            digest_size=8).digest(),
            "little",
        )
        for i in range(len(words) - n + 1)
    }


def _benchmark_items(config: dict):
    """Yield evaluated prompts and prompt+choice texts of one IT task."""
    split = config.get("test_split") or config["validation_split"]
    dataset = load_dataset(config["dataset_path"], config.get("dataset_name"),
                           split=split, **config["dataset_kwargs"])
    if config.get("process_docs") is not None:
        dataset = config["process_docs"](dataset)
    for doc in dataset:
        if config["dataset_path"] == "evalitahf/faq":
            import ast
            from lm_eval.utils import apply_template
            prompt = apply_template(config["doc_to_text"], doc)
            choices = config["doc_to_choice"]
            if isinstance(choices, str):
                choices = ast.literal_eval(apply_template(choices, doc))
            yield prompt
            for choice in choices:
                yield prompt + " " + choice
            continue
        if "query" in doc:
            prompt, choices = doc["query"], doc["choices"]
        else:
            prompt, choices = doc["question"], doc["choices"]["text"]
        yield prompt
        for choice in choices:
            yield prompt + " " + choice


def build_benchmark_index() -> tuple[dict[int, set[str]], dict]:
    """Map n-gram hashes to the Italian tasks that contain them."""
    index, stats = defaultdict(set), {}
    for config in load_task_configs():
        texts = too_short = 0
        for text in _benchmark_items(config):
            hashes = word_ngram_hashes(text)
            texts += 1
            too_short += not hashes
            for value in hashes:
                index[value].add(config["task"])
        stats[config["task"]] = {"texts": texts, "shorter_than_ngram": too_short}
    return index, stats


def find_benchmark_overlap(train_path: Path, index, stats) -> dict:
    """Report training documents sharing at least one n-gram with a benchmark."""
    matches, checked = [], 0
    for record in read_raw_split(train_path):
        checked += 1
        tasks = set()
        for value in word_ngram_hashes(record["text"]):
            tasks |= index.get(value, set())
        if tasks:
            matches.append({
                "train_document_index": record["document_index"],
                "train_text_sha256": record["text_sha256"],
                "tasks": sorted(tasks),
            })
    return {
        "method": "word_13gram_blake2b64",
        "ngram_words": NGRAM_WORDS,
        "benchmarks": stats,
        "train_documents_checked": checked,
        "matches": matches,
    }

class TrainScreener:
    """Drop training documents that leak held-out or benchmark text."""

    def __init__(
        self,
        heldout_paths: dict[str, Path],
        use_benchmarks: bool,
        base_dir: Path,
    ):
        # Store held-out paths relative to the manifest's directory so the
        # report stays valid after moving the corpus to another machine.
        self.heldout_paths = {
            k: Path(os.path.relpath(v, base_dir)).as_posix()
            for k, v in heldout_paths.items()
        }
        self.signatures, self.index = build_heldout_index(heldout_paths)
        self.benchmark_index, self.benchmark_stats = (
            build_benchmark_index() if use_benchmarks else ({}, {})
        )
        self.checked = 0
        self.excluded = []

    def _reasons(self, text: str) -> list[dict]:
        reasons = []
        signature = minhash_signature(text)
        if signature is not None:
            keys = {k for b in _band_keys(signature) for k in self.index.get(b, ())}
            for key in keys:
                score = estimated_jaccard(signature, self.signatures[key])
                if score >= THRESHOLD:
                    reasons.append({
                        "type": "near_duplicate",
                        "heldout_split": key[0],
                        "heldout_document_index": key[1],
                        "estimated_jaccard": score,
                    })
        if self.benchmark_index:
            tasks = set()
            for value in word_ngram_hashes(text):
                tasks |= self.benchmark_index.get(value, set())
            if tasks:
                reasons.append({"type": "benchmark_ngram", "tasks": sorted(tasks)})
        return reasons

    def filter(self, documents):
        """Yield accepted documents and record every excluded one."""
        for document in documents:
            self.checked += 1
            reasons = self._reasons(document["text"])
            if reasons:
                self.excluded.append({
                    "document_index": document["document_index"],
                    "text_sha256": document["text_sha256"],
                    "reasons": reasons,
                })
                continue
            yield document

    def report(self) -> dict:
        """Return the filtering manifest for this training split."""
        return {
            "status": "passed",
            "path_base": "directory containing this manifest",
            "heldout_files": self.heldout_paths,
            "near_duplicate": {
                "method": "minhash_lsh_word5", "num_perm": NUM_PERM,
                "bands": BANDS, "rows": ROWS, "threshold": THRESHOLD,
                "seed": 1337, "heldout_documents_indexed": len(self.signatures),
            },
            "benchmark": {
                "enabled": bool(self.benchmark_index),
                "method": "word_13gram_blake2b64",
                "ngram_words": NGRAM_WORDS,
                "tasks": self.benchmark_stats,
            },
            "train_documents_checked": self.checked,
            "train_documents_excluded": len(self.excluded),
            "excluded": self.excluded,
        }