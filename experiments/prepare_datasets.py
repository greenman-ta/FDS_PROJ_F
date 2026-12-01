from pathlib import Path
from types import SimpleNamespace

import gzip
import json

from experiments.prepare_italian_data import ENCODE_BATCH_SIZE
from prepare_data import _batched_texts
from tokenizer_utils import BOS_TOKEN

from experiments.prepare_italian_data import (
    SEED,
    SHUFFLE_BUFFER,
    load_italian_stream,
)
from prepare_data import l2_stream

from contextlib import closing

from prepare_data import pack_stream_across_targets
from validation_reference import (
    VALIDATION_TOKENS,
    verify_validation_reference,
)

from prepare_data import pack_single, sha256_file

from importlib.metadata import version
from os.path import relpath

from validation_reference import verify_tokenizer_reference

from shutil import copyfile
from tokenizer_utils import load_fixed_nanochat_tokenizer
from experiments import prepare_italian_data as italian_data

import argparse

import hashlib

import sqlite3
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER_PATH = (
    REPO_ROOT / "baselines/validation/tokenizer.json"
)

EN_DATASET_ID = "openbmb/Ultra-FineWeb"
EN_DATASET_REVISION = "02c85641e3d19a854be2e09139c25adaa9518063"
EN_DATASET_SPLIT = "en"
EN_TEXT_FIELD = "content"


def load_english_stream():
    """Build the English L2 stream using the original reader."""
    args = SimpleNamespace(
        l2_dataset=EN_DATASET_ID,
        l2_split=EN_DATASET_SPLIT,
        l2_text_field=EN_TEXT_FIELD,
        shuffle_buffer=SHUFFLE_BUFFER,
    )

    return l2_stream(
        args,
        seed=SEED + 1,
        revision=EN_DATASET_REVISION,
    )

def iter_reference_documents(dataset, text_field, reference_tokenizer):
    """Yield complete documents with reference-token counts."""
    if reference_tokenizer.token_to_id(BOS_TOKEN) is None:
        raise ValueError(f"Missing document delimiter: {BOS_TOKEN}")

    document_index = 0

    for texts in _batched_texts(
        dataset,
        text_field=text_field,
        batch_size=ENCODE_BATCH_SIZE,
    ):
        encodings = reference_tokenizer.encode_batch(
            texts,
            add_special_tokens=False,
        )

        for text, encoding in zip(texts, encodings, strict=True):
            text_bytes = text.encode("utf-8")
            yield {
                "document_index": document_index,
                "text": text,
                "reference_tokens": len(encoding.ids) + 1,
                "characters": len(text),
                "utf8_bytes": len(text_bytes),
                "roundtrip_ok": reference_tokenizer.decode(
                    encoding.ids,
                    skip_special_tokens=False,
                ) == text,
                "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
            }
            document_index += 1


def write_raw_split(documents, output_path: Path, target_tokens: int):
    """Save whole documents until the reference-token target is reached."""
    if target_tokens <= 0:
        raise ValueError("The token target must be positive.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    document_count = 0
    reference_tokens = 0
    characters = 0
    utf8_bytes = 0
    max_document_tokens = 0
    roundtrip_documents = 0

    # Reserve one extra token for next-token target construction.
    required_tokens = target_tokens + 1

    with gzip.open(output_path, "xt", encoding="utf-8") as output:
        for document in documents:
            output.write(
                json.dumps(document, ensure_ascii=False) + "\n"
            )

            document_count += 1
            reference_tokens += document["reference_tokens"]
            characters += document["characters"]
            utf8_bytes += document["utf8_bytes"]
            max_document_tokens = max(
                max_document_tokens,
                document["reference_tokens"] - 1,
            )
            roundtrip_documents += int(document["roundtrip_ok"])

            if reference_tokens >= required_tokens:
                # Exclude the BOS added before each document.
                text_tokens = reference_tokens - document_count

                return {
                    "documents": document_count,
                    "requested_tokens": target_tokens,
                    "reference_tokens": reference_tokens,
                    "text_statistics": {
                        "scope": "whole_raw_documents",
                        "characters": characters,
                        "utf8_bytes": utf8_bytes,
                        "text_tokens": text_tokens,
                        "tokens_per_character": text_tokens / characters,
                        "tokens_per_byte": text_tokens / utf8_bytes,
                        "mean_document_tokens": text_tokens / document_count,
                        "max_document_tokens": max_document_tokens,
                        "coverage_definition": "fraction of raw documents reconstructed exactly",
                        "roundtrip_documents": roundtrip_documents,
                        "roundtrip_document_fraction": roundtrip_documents / document_count,
                    },

                }

    raise RuntimeError(
        f"Dataset ended early: collected {reference_tokens:,} "
        f"reference tokens, required {required_tokens:,}."
    )

def write_raw_splits(
    documents,
    output_dir: Path,
    budgets: dict[str, int],
):
    """Save the requested splits sequentially from one document iterator."""
    if not budgets or any(tokens <= 0 for tokens in budgets.values()):
        raise ValueError("Split token budgets must be nonempty and positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    # Reuse one iterator so each split continues after the previous one.
    documents = iter(documents)
    counts = {}

    for split_name, target_tokens in budgets.items():
        counts[split_name] = write_raw_split(
            documents=documents,
            output_path=output_dir / f"{split_name}.jsonl.gz",
            target_tokens=target_tokens,
        )

    return counts

def read_raw_split(path: Path):
    """Yield documents from a locally saved compressed split."""
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def reserve_english_reference(documents, output_dir: Path, tokenizer):
    """Reserve full reference documents and verify their packed prefix."""
    reference_path = REPO_ROOT / "baselines/validation/val_l2.bin"
    reference_sha256 = verify_validation_reference(reference_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_path = output_dir / "reference.jsonl.gz"

    # write_raw_split adds the extra next-token label itself.
    raw_counts = write_raw_split(
        documents=documents,
        output_path=raw_path,
        target_tokens=VALIDATION_TOKENS - 1,
    )

    with closing(read_raw_split(raw_path)) as reserved_documents:
        packed_counts = pack_stream_across_targets(
            ds=reserved_documents,
            tok=tokenizer,
            text_field="text",
            targets=[
                (output_dir / "val_l2.bin", VALIDATION_TOKENS),
            ],
            encode_batch_size=ENCODE_BATCH_SIZE,
            description="English frozen reference check",
            validation_reference=reference_path,
            validation_sha256=reference_sha256,
        )

    return {
        "raw": raw_counts,
        "packed": packed_counts,
        "sha256": reference_sha256,
    }

def pack_raw_splits(
    raw_dir: Path,
    output_dir: Path,
    tokenizer,
    split_counts: dict,
    language: str,
):
    """Pack saved splits with the original tokenizer and packing helper."""
    if language not in {"it", "en"}:
        raise ValueError("Language must be 'it' or 'en'.")

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    if language == "it":
        split_files = {
            "dev": "val_it.bin",
            "test": "test_it.bin",
            "train": "train_it.bin",
        }
    else:
        split_files = {
            "train": "train_en.bin",
        }

    if set(split_counts) != set(split_files):
        raise ValueError("Prepared splits do not match the language configuration.")
    budgets = {
        split: split_counts[split]["requested_tokens"]
        for split in split_files
    }

    for split, budget in budgets.items():
        if budget <= 0:
            raise ValueError("All split token budgets must be positive.")
        if not (raw_dir / f"{split}.jsonl.gz").is_file():
            raise FileNotFoundError(raw_dir / f"{split}.jsonl.gz")

    output_dir.mkdir(parents=True, exist_ok=False)
    files = {}
    file_sha256 = {}

    for split, filename in split_files.items():
        output_path = output_dir / filename

        with closing(read_raw_split(raw_dir / f"{split}.jsonl.gz")) as documents:
            files[filename] = pack_single(
                ds=documents,
                tok=tokenizer,
                text_field="text",
                path=output_path,
                target_tokens=budgets[split] + 1,
                encode_batch_size=ENCODE_BATCH_SIZE,
                description=f"{language.upper()} {split}",
            )

        file_sha256[filename] = sha256_file(output_path)

    return {
        "split_files": split_files,
        "files": files,
        "file_sha256": file_sha256,
    }

def write_dataset_metadata(
    output_dir: Path,
    raw_dir: Path,
    source: dict,
    split_counts: dict,
    packed: dict,
    tokenizer,
    frozen_reference: dict | None = None,
):
    """Record provenance and counts after successful data preparation."""
    output_dir = Path(output_dir)
    raw_dir = Path(raw_dir)

    tokenizer_sha256 = verify_tokenizer_reference(
        output_dir / "tokenizer.json"
    )

    metadata = {
        "dataset": source,
        "seed": SEED,
        "shuffle": {
            "seed": SEED + 1,
            "buffer_size": SHUFFLE_BUFFER,
            "max_buffer_input_shards": 10,
        },
        "tokenizer": {
            "local_file": "tokenizer.json",
            "sha256": tokenizer_sha256,
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "packing": {
            "dtype": "uint16",
            "encode_batch_size": ENCODE_BATCH_SIZE,
            "document_delimiter": BOS_TOKEN,
            "split_order": list(packed["split_files"]),
            "split_documents_across_output_files": False,
            "extra_next_token_label": True,
            "boundary_policy": "whole documents in raw; binary capped at quota + 1",
        },
        "requested_tokens": {
            split: counts["requested_tokens"]
            for split, counts in split_counts.items()
        },
        "raw": {
            "directory": relpath(raw_dir, output_dir),
            "splits": split_counts,
            "file_sha256": {
                f"{split}.jsonl.gz": sha256_file(
                    raw_dir / f"{split}.jsonl.gz"
                )
                for split in split_counts
            },
        },
        "split_files": packed["split_files"],
        "files": packed["files"],
        "file_sha256": packed["file_sha256"],
        "packages": {
            name: version(name)
            for name in (
                "datasets", "numpy", "tokenizers",
                "huggingface-hub", "pyarrow", "fsspec",
            )
        },
    }

    if frozen_reference is not None:
        metadata["english_frozen_reference"] = frozen_reference

    with (output_dir / "metadata.json").open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")

    return metadata

def prepare_language(
    language: str,
    output_dir: Path,
    source: dict,
    stream_factory,
    *,
    train_tokens: int,
    dev_tokens: int | None = None,
    test_tokens: int | None = None,
):
    """Prepare Italian splits or English replay with the fixed tokenizer."""
    if language not in {"it", "en"}:
        raise ValueError("Language must be 'it' or 'en'.")

    if language == "it":
        if dev_tokens is None or test_tokens is None:
            raise ValueError("Italian preparation requires dev and test budgets.")

        budgets = {
            "dev": dev_tokens,
            "test": test_tokens,
            "train": train_tokens,
        }
    else:
        if dev_tokens is not None or test_tokens is not None:
            raise ValueError("English replay preparation accepts only train_tokens.")

        budgets = {"train": train_tokens}

    if any(tokens <= 0 for tokens in budgets.values()):
        raise ValueError("All requested token budgets must be positive.")

    text_field = source["text_field"]

    # Check local references before accessing remote data.
    verify_tokenizer_reference(DEFAULT_TOKENIZER_PATH)
    if language == "en":
        verify_validation_reference(
            REPO_ROOT / "baselines/validation/val_l2.bin"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    tokenizer, tokenizer_path = load_fixed_nanochat_tokenizer(
        output_dir,
        local_json=DEFAULT_TOKENIZER_PATH,
    )

    raw_dir = output_dir / "raw"
    token_dir = output_dir / "tokens"
    frozen_reference = None

    with closing(iter(stream_factory())) as rows:
        with closing(
            iter_reference_documents(rows, text_field, tokenizer)
        ) as documents:
            if language == "en":
                reference_dir = output_dir / "reference"
                frozen_reference = reserve_english_reference(
                    documents,
                    reference_dir,
                    tokenizer,
                )
                frozen_reference["directory"] = relpath(
                    reference_dir, token_dir
                )


            from experiments.data_screening import TrainScreener

            if language == "it":
                heldout = {"dev": dev_tokens, "test": test_tokens}
                split_counts = write_raw_splits(documents, raw_dir, budgets=heldout)
                screener = TrainScreener(
                    {s: raw_dir / f"{s}.jsonl.gz" for s in heldout},
                    use_benchmarks=True,
                    base_dir=output_dir,
                )
            else:
                split_counts = {}
                screener = TrainScreener(
                    {"reference": output_dir / "reference" / "reference.jsonl.gz"},
                    use_benchmarks=False,
                    base_dir=output_dir,
                )

            split_counts["train"] = write_raw_split(
                documents=screener.filter(documents),
                output_path=raw_dir / "train.jsonl.gz",
                target_tokens=train_tokens,
            )

            with (output_dir / "screening.json").open("x", encoding="utf-8") as out:
                json.dump(screener.report(), out, indent=2, allow_nan=False)
                out.write("\n")

        raw_files = {}

    if language == "en":
        raw_files["reference"] = (
            output_dir / "reference" / "reference.jsonl.gz"
        )

    raw_files.update({
        split: raw_dir / f"{split}.jsonl.gz"
        for split in split_counts
    })

    overlap = check_exact_overlap(raw_files)
    report_path = output_dir / "exact_overlap.json"

    with report_path.open("x", encoding="utf-8") as output:
        json.dump(overlap, output, indent=2, allow_nan=False)
        output.write("\n")

    if overlap["status"] != "passed":
        raise ValueError(
            f"Exact overlap detected between splits. See {report_path}"
        )

    packed = pack_raw_splits(
        raw_dir=raw_dir,
        output_dir=token_dir,
        tokenizer=tokenizer,
        split_counts=split_counts,
        language=language,
    )

    copyfile(tokenizer_path, token_dir / "tokenizer.json")

    return write_dataset_metadata(
        output_dir=token_dir,
        raw_dir=raw_dir,
        source=source,
        split_counts=split_counts,
        packed=packed,
        tokenizer=tokenizer,
        frozen_reference=frozen_reference,
    )

def prepare_datasets(
    output_dir: Path,
    *,
    train_it_tokens: int,
    train_en_tokens: int,
    dev_it_tokens: int,
    test_it_tokens: int,
):
    """Prepare Italian train/dev/test and English replay in separate folders."""
    budgets = (
        train_it_tokens,
        train_en_tokens,
        dev_it_tokens,
        test_it_tokens,
    )
    if any(tokens <= 0 for tokens in budgets):
        raise ValueError("All requested token budgets must be positive.")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    # Check and reserve the English reference before preparing Italian data.
    english = prepare_language(
        language="en",
        output_dir=output_dir / "en",
        source={
            "id": EN_DATASET_ID,
            "revision": EN_DATASET_REVISION,
            "source_split": EN_DATASET_SPLIT,
            "text_field": EN_TEXT_FIELD,
            "component": "L2",
        },
        stream_factory=load_english_stream,
        train_tokens=train_en_tokens,
    )

    italian = prepare_language(
        language="it",
        output_dir=output_dir / "it",
        source={
            "id": italian_data.DATASET_ID,
            "config": italian_data.DATASET_CONFIG,
            "revision": italian_data.DATASET_REVISION,
            "source_split": "train",
            "text_field": italian_data.TEXT_FIELD,
        },
        stream_factory=load_italian_stream,
        train_tokens=train_it_tokens,
        dev_tokens=dev_it_tokens,
        test_tokens=test_it_tokens,
    )

    check_bilingual_overlap(output_dir)

    return {
        "it": italian,
        "en": english,
    }

def check_exact_overlap(raw_files: dict[str, Path]) -> dict:
    """Check exact text overlap across splits using a temporary disk index."""
    report = {
        "method": "exact_utf8_sha256",
        "status": "running",
        "scan_complete": False,
        "documents_checked": {},
        "within_split_repeats": {},
        "first_overlap": None,
    }

    with TemporaryDirectory(prefix="miniple_overlap_") as temporary:
        database_path = Path(temporary) / "seen.sqlite"

        with closing(sqlite3.connect(database_path)) as index:
            index.execute(
                "CREATE TABLE seen ("
                "digest TEXT PRIMARY KEY, "
                "split TEXT NOT NULL, "
                "document_index INTEGER NOT NULL"
                ") WITHOUT ROWID"
            )

            for split, path in raw_files.items():
                report["documents_checked"][split] = 0
                report["within_split_repeats"][split] = 0

                with closing(read_raw_split(path)) as documents:
                    for document in documents:
                        digest = document["text_sha256"]
                        report["documents_checked"][split] += 1

                        previous = index.execute(
                            "SELECT split, document_index FROM seen "
                            "WHERE digest = ?",
                            (digest,),
                        ).fetchone()

                        if previous is None:
                            index.execute(
                                "INSERT INTO seen VALUES (?, ?, ?)",
                                (digest, split, document["document_index"]),
                            )
                        elif previous[0] == split:
                            report["within_split_repeats"][split] += 1
                        else:
                            report["status"] = "failed"
                            report["first_overlap"] = {
                                "text_sha256": digest,
                                "first_split": previous[0],
                                "first_document_index": previous[1],
                                "second_split": split,
                                "second_document_index": document["document_index"],
                            }
                            return report

                index.commit()

    report["status"] = "passed"
    report["scan_complete"] = True
    return report

def check_bilingual_overlap(output_dir: Path) -> dict:
    """Check training data against held-out documents across languages."""
    output_dir = Path(output_dir)

    checks = {
        "english_train_vs_italian_holdouts": {
            "dev_it": output_dir / "it/raw/dev.jsonl.gz",
            "test_it": output_dir / "it/raw/test.jsonl.gz",
            "train_en": output_dir / "en/raw/train.jsonl.gz",
        },
        "italian_train_vs_english_reference": {
            "reference_en": output_dir / "en/reference/reference.jsonl.gz",
            "train_it": output_dir / "it/raw/train.jsonl.gz",
        },
    }

    report = {
        "status": "passed",
        "checks_planned": list(checks),
        "checks": {},
    }

    for name, raw_files in checks.items():
        result = check_exact_overlap(raw_files)
        report["checks"][name] = result

        if result["status"] != "passed":
            report["status"] = "failed"
            break

    report_path = output_dir / "cross_language_overlap.json"
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")

    if report["status"] != "passed":
        raise ValueError(
            f"Cross-language exact overlap detected. See {report_path}"
        )

    return report

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Italian train/dev/test and English replay."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-it-tokens", type=int, required=True)
    parser.add_argument("--train-en-tokens", type=int, required=True)
    parser.add_argument("--dev-it-tokens", type=int, required=True)
    parser.add_argument("--test-it-tokens", type=int, required=True)
    args = parser.parse_args()

    budgets = {
        "train_it_tokens": args.train_it_tokens,
        "train_en_tokens": args.train_en_tokens,
        "dev_it_tokens": args.dev_it_tokens,
        "test_it_tokens": args.test_it_tokens,
    }

    if any(tokens <= 0 for tokens in budgets.values()):
        parser.error("All token budgets must be positive.")

    output_dir = args.out_dir.expanduser().resolve()

    print(f"Output directory: {output_dir}")
    print(f"Tokenizer: {DEFAULT_TOKENIZER_PATH}")
    print(f"Shuffle seed: {SEED + 1}")
    print(json.dumps(budgets, indent=2), flush=True)

    results = prepare_datasets(
        output_dir=output_dir,
        **budgets,
    )

    summary = {
        language: {
            "split_files": metadata["split_files"],
            "files": metadata["files"],
        }
        for language, metadata in results.items()
    }

    print("Preparation completed.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()