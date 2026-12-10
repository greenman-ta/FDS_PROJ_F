import math
import statistics
from tokenizer_utils import BOS_TOKEN
import hashlib
import argparse
import csv
import json
from pathlib import Path
from experiments.prepare_datasets import read_raw_split

def percentile(values, percentile_value):
    if not values:
        raise ValueError("Cannot calculate percentile of empty data.")

    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * percentile_value / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(sorted_values[lower])

    weight = position - lower

    return (
        sorted_values[lower] * (1 - weight)
        + sorted_values[upper] * weight
    )


def inspect_byte_fallback(tokenizer):
    import json

    configuration = json.loads(tokenizer.to_str())
    model = configuration.get("model", {})

    if model.get("type") == "BPE" and model.get("byte_fallback") is False:
        return {
            "share": None,
            "status": "not_applicable",
            "reason": "BPE byte_fallback=False; ByteLevel is not explicit fallback.",
        }

    raise ValueError(
        "Unsupported or unverified tokenizer byte-fallback configuration."
    )

def calculate_tokenizer_stats(documents, tokenizer):
    if tokenizer.token_to_id(BOS_TOKEN) is None:
        raise ValueError("Tokenizer is missing BOS token.")
    byte_fallback = inspect_byte_fallback(tokenizer)

    document_lengths = []
    total_documents = 0
    total_characters = 0
    total_bytes = 0
    total_tokens = 0
    total_words = 0
    total_word_tokens = 0
    roundtrip_failures = 0

    word_splits = {
        "one_token": 0,
        "two_tokens": 0,
        "three_or_more_tokens": 0,
    }

    for document in documents:
        text = document["text"]

        if not isinstance(text, str):
            raise ValueError("Document text must be a string.")

        encoding = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        token_count = len(encoding.ids)
        characters = len(text)
        utf8_bytes = len(text.encode("utf-8"))

        if "reference_tokens" in document:
            if (
                type(document["reference_tokens"]) is not int
                or document["reference_tokens"] != token_count + 1
            ):
                raise ValueError("Reference token count mismatch.")

        if "characters" in document:
            if (
                type(document["characters"]) is not int
                or document["characters"] != characters
            ):
                raise ValueError("Character count mismatch.")

        if "utf8_bytes" in document:
            if (
                type(document["utf8_bytes"]) is not int
                or document["utf8_bytes"] != utf8_bytes
            ):
                raise ValueError("UTF-8 byte count mismatch.")

        if "text_sha256" in document:
            actual_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if document["text_sha256"] != actual_hash:
                raise ValueError("Document SHA256 mismatch.")

        if "roundtrip_ok" in document:
            if type(document["roundtrip_ok"]) is not bool:
                raise ValueError("Invalid roundtrip metadata.")

            actual_roundtrip = (
                tokenizer.decode(
                    encoding.ids,
                    skip_special_tokens=False,
                ) == text
            )

            if document["roundtrip_ok"] != actual_roundtrip:
                raise ValueError("Roundtrip metadata mismatch.")

        total_documents += 1
        total_characters += characters
        total_bytes += utf8_bytes
        total_tokens += token_count

        document_lengths.append(token_count)

        if tokenizer.decode(
            encoding.ids,
            skip_special_tokens=False,
        ) != text:
            roundtrip_failures += 1

        for word in text.split():
            word_token_count = len(
                tokenizer.encode(
                    word,
                    add_special_tokens=False,
                ).ids
            )

            total_words += 1
            total_word_tokens += word_token_count

            if word_token_count == 1:
                word_splits["one_token"] += 1
            elif word_token_count == 2:
                word_splits["two_tokens"] += 1
            else:
                word_splits["three_or_more_tokens"] += 1

    if total_documents == 0:
        raise ValueError("No documents provided.")

    if total_characters == 0 or total_bytes == 0:
        raise ValueError("Cannot analyze empty text corpus.")

    fraction_over_context = sum(
        length > 2048 for length in document_lengths
    ) / total_documents

    return {
        "documents": total_documents,
        "characters": total_characters,
        "utf8_bytes": total_bytes,
        "tokens": total_tokens,
        "tokens_per_character": total_tokens / total_characters,
        "tokens_per_byte": total_tokens / total_bytes,
        "characters_per_token": total_characters / total_tokens,
        "document_length_tokens": {
            "mean": statistics.mean(document_lengths),
            "median": statistics.median(document_lengths),
            "p90": percentile(document_lengths, 90),
            "p99": percentile(document_lengths, 99),
            "max": max(document_lengths),
        },
        "fraction_documents_over_2048": fraction_over_context,
        "word_fertility": (
            total_word_tokens / total_words
            if total_words else None
        ),
        "word_splits": {
            key: value / total_words if total_words else None
            for key, value in word_splits.items()
        },
        "words": total_words,
        "roundtrip_failures": roundtrip_failures,
        "byte_fallback_token_share": byte_fallback["share"],
        "byte_fallback_status": byte_fallback["status"],
        "byte_fallback_reason": byte_fallback["reason"],
    }

def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def build_tokenizer_provenance(raw_path, tokenizer_path, source_role):
    if source_role not in {"it_dev", "en_reference"}:
        raise ValueError(f"Unknown source role: {source_role}")

    raw_path = Path(raw_path).resolve()
    tokenizer_path = Path(tokenizer_path).resolve()

    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

    return {
        "source_role": source_role,
        "raw_path": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "sampling": {
            "method": "all_documents_in_saved_raw_split",
            "document_limit": None,
        },
    }

def validate_raw_metadata_layout(metadata_path, raw_path, source_role):
    metadata_path = Path(metadata_path).resolve()
    raw_path = Path(raw_path).resolve()

    if source_role == "it_dev":
        expected_raw = (
            metadata_path.parent.parent
            / "raw"
            / "dev.jsonl.gz"
        )
    elif source_role == "en_reference":
        expected_raw = (
            metadata_path.parent.parent
            / "reference"
            / "reference.jsonl.gz"
        )
    else:
        raise ValueError(f"Unknown source role: {source_role}")

    if metadata_path.name != "metadata.json":
        raise ValueError("Expected metadata.json file.")

    if metadata_path.parent.name != "tokens":
        raise ValueError("Metadata must belong to tokens/.")

    if raw_path != expected_raw.resolve():
        raise ValueError(
            f"Raw split path does not match metadata layout: {raw_path}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

def load_dataset_provenance(metadata_path, raw_path, source_role, tokenizer_path=None):
    metadata_path = Path(metadata_path)
    raw_path = Path(raw_path)

    if source_role not in {"it_dev", "en_reference"}:
        raise ValueError(f"Unknown source role: {source_role}")

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_name = (
        "dev.jsonl.gz"
        if source_role == "it_dev"
        else "reference.jsonl.gz"
    )

    if raw_path.name != expected_name:
        raise ValueError(
            f"Wrong raw split for {source_role}: {raw_path.name}"
        )

    actual_hash = sha256_file(raw_path)

    if source_role == "it_dev":
        recorded_hash = (
            metadata.get("raw", {})
            .get("file_sha256", {})
            .get("dev.jsonl.gz")
        )

        if recorded_hash is None:
            raise ValueError("Missing raw split SHA256 in metadata.")

        if recorded_hash != actual_hash:
            raise ValueError("Raw split SHA256 mismatch.")

        hash_verification = "verified_against_metadata"

    else:
        # The frozen English binary hash is NOT the raw JSONL hash.
        recorded_hash = None
        hash_verification = "computed_only_not_independently_verified"

    tokenizer_verification = "not_checked"
    if tokenizer_path is not None:
        recorded_tokenizer_hash = metadata.get(
            "tokenizer", {}
        ).get("sha256")

        if not recorded_tokenizer_hash:
            raise ValueError(
                "Missing tokenizer SHA256 in dataset metadata."
            )

        actual_tokenizer_hash = sha256_file(tokenizer_path)

        if recorded_tokenizer_hash != actual_tokenizer_hash:
            raise ValueError(
                "Tokenizer SHA256 mismatch with dataset metadata."
            )

        tokenizer_verification = "verified_against_metadata"

    return {
        "dataset": metadata["dataset"],
        "seed": metadata["seed"],
        "shuffle": metadata["shuffle"],
        "raw_sha256": actual_hash,
        "metadata_path": str(metadata_path.resolve()),
        "metadata_sha256": sha256_file(metadata_path),
        "hash_verification": hash_verification,
        "tokenizer_verification": tokenizer_verification,
    }

def analyze_raw_split(raw_path, tokenizer):
    raw_path = Path(raw_path)

    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    return calculate_tokenizer_stats(
        read_raw_split(raw_path),
        tokenizer,
    )


def export_tokenizer_stats(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "tokenizer_stats.json"
    csv_path = output_dir / "tokenizer_stats.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")

    rows = []

    for language, stats in results.items():
        row = {
            "language": language,
            "documents": stats["documents"],
            "characters": stats["characters"],
            "utf8_bytes": stats["utf8_bytes"],
            "tokens": stats["tokens"],
            "tokens_per_character": stats["tokens_per_character"],
            "tokens_per_byte": stats["tokens_per_byte"],
            "characters_per_token": stats["characters_per_token"],
            "mean_document_tokens": stats["document_length_tokens"]["mean"],
            "median_document_tokens": stats["document_length_tokens"]["median"],
            "p90_document_tokens": stats["document_length_tokens"]["p90"],
            "p99_document_tokens": stats["document_length_tokens"]["p99"],
            "max_document_tokens": stats["document_length_tokens"]["max"],
            "fraction_documents_over_2048": stats["fraction_documents_over_2048"],
            "word_fertility": stats["word_fertility"],
            "words": stats["words"],
            "one_token_fraction": stats["word_splits"]["one_token"],
            "two_tokens_fraction": stats["word_splits"]["two_tokens"],
            "three_plus_tokens_fraction": stats["word_splits"]["three_or_more_tokens"],
            "roundtrip_failures": stats["roundtrip_failures"],
            "byte_fallback_token_share": stats["byte_fallback_token_share"],
            "byte_fallback_status": stats["byte_fallback_status"],
            "byte_fallback_reason": stats["byte_fallback_reason"],
        }
        rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def export_tokenizer_provenance(provenance, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tokenizer_provenance.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(provenance, file, indent=2, allow_nan=False)
        file.write("\n")

    return output_path


def main():
    from tokenizers import Tokenizer
    from validation_reference import verify_tokenizer_reference

    parser = argparse.ArgumentParser(
        description="Analyze fixed-tokenizer segmentation on raw held-out documents."
    )
    parser.add_argument("--it-dev", type=Path, required=True)
    parser.add_argument("--en-reference", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("baselines/validation/tokenizer.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--it-metadata", type=Path, required=True)
    parser.add_argument("--en-metadata", type=Path, required=True)
    args = parser.parse_args()

    validate_raw_metadata_layout(
        args.it_metadata,
        args.it_dev,
        "it_dev",
    )

    validate_raw_metadata_layout(
        args.en_metadata,
        args.en_reference,
        "en_reference",
    )

    verify_tokenizer_reference(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    results = {
        "it_dev": analyze_raw_split(args.it_dev, tokenizer),
        "en_reference": analyze_raw_split(args.en_reference, tokenizer),
    }

    provenance = {
        "it_dev": build_tokenizer_provenance(
            args.it_dev,
            args.tokenizer,
            "it_dev",
        ),
        "en_reference": build_tokenizer_provenance(
            args.en_reference,
            args.tokenizer,
            "en_reference",
        ),
    }
    provenance["it_dev"]["dataset_provenance"] = (
        load_dataset_provenance(
            args.it_metadata,
            args.it_dev,
            "it_dev",
            tokenizer_path=args.tokenizer,
        )
    )
    provenance["en_reference"]["dataset_provenance"] = (
        load_dataset_provenance(
            args.en_metadata,
            args.en_reference,
            "en_reference",
            tokenizer_path=args.tokenizer,
        )
    )

    json_path, csv_path = export_tokenizer_stats(
        results,
        args.output,
    )
    provenance_path = export_tokenizer_provenance(
        provenance,
        args.output,
    )

    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Provenance: {provenance_path}")


if __name__ == "__main__":
    main()
