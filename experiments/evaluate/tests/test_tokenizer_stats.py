import math
import pytest
from tokenizers import Tokenizer
from experiments.evaluate.analysis.tokenizer_stats import (
    calculate_tokenizer_stats,
    percentile,
)
import hashlib
import csv
import gzip
import json
from experiments.evaluate.analysis.tokenizer_stats import (
    analyze_raw_split,
    export_tokenizer_stats,
)
from experiments.evaluate.analysis.tokenizer_stats import (
    sha256_file,
    build_tokenizer_provenance,
)
from experiments.evaluate.analysis.tokenizer_stats import (
    export_tokenizer_provenance,
)
from experiments.evaluate.analysis.tokenizer_stats import (
    load_dataset_provenance,
)

from experiments.evaluate.analysis.tokenizer_stats import (
    inspect_byte_fallback,
)

from experiments.evaluate.analysis.tokenizer_stats import (
    validate_raw_metadata_layout,
)

@pytest.fixture
def tokenizer():
    return Tokenizer.from_file(
        "baselines/validation/tokenizer.json"
    )

def test_percentile():
    values = [10, 20, 30, 40, 50]

    assert percentile(values, 0) == 10
    assert percentile(values, 50) == 30
    assert percentile(values, 90) == pytest.approx(46)
    assert percentile(values, 100) == 50

def test_tokenizer_stats_basic(tokenizer):
    documents = [
        {"text": "Hello world!"},
        {"text": "Ciao mondo!"},
        {"text": "È una giornata bellissima 🌍"},
    ]

    result = calculate_tokenizer_stats(documents, tokenizer)

    assert result["documents"] == 3
    assert result["characters"] == sum(
        len(document["text"]) for document in documents
    )
    assert result["utf8_bytes"] == sum(
        len(document["text"].encode("utf-8"))
        for document in documents
    )

    expected_tokens = sum(
        len(
            tokenizer.encode(
                document["text"],
                add_special_tokens=False,
            ).ids
        )
        for document in documents
    )

    assert result["tokens"] == expected_tokens
    assert result["tokens_per_character"] == pytest.approx(
        expected_tokens / result["characters"]
    )
    assert result["characters_per_token"] == pytest.approx(
        result["characters"] / expected_tokens
    )

    assert result["roundtrip_failures"] == 0
    assert result["fraction_documents_over_2048"] == 0

    assert result["word_fertility"] > 0
    assert sum(result["word_splits"].values()) == pytest.approx(1)


def test_rejects_empty_documents(tokenizer):
    with pytest.raises(ValueError, match="No documents"):
        calculate_tokenizer_stats([], tokenizer)


def test_rejects_empty_corpus(tokenizer):
    with pytest.raises(ValueError, match="empty text corpus"):
        calculate_tokenizer_stats(
            [{"text": ""}],
            tokenizer,
        )


def test_rejects_non_string_text(tokenizer):
    with pytest.raises(ValueError, match="string"):
        calculate_tokenizer_stats(
            [{"text": 123}],
            tokenizer,
        )


def test_percentile_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        percentile([], 90)


def test_accepts_valid_document_metadata(tokenizer):
    text = "Una giornata bellissima 🌍"
    token_count = len(
        tokenizer.encode(text, add_special_tokens=False).ids
    )

    document = {
        "text": text,
        "reference_tokens": token_count + 1,
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "text_sha256": hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest(),
        "roundtrip_ok": True,
    }

    result = calculate_tokenizer_stats([document], tokenizer)

    assert result["documents"] == 1
    assert result["roundtrip_failures"] == 0


@pytest.mark.parametrize(
    "field,invalid_value,expected_error",
    [
        ("reference_tokens", -1, "Reference token count"),
        ("characters", -1, "Character count"),
        ("utf8_bytes", -1, "UTF-8 byte count"),
        ("text_sha256", "incorrect", "Document SHA256"),
        ("roundtrip_ok", False, "Roundtrip metadata"),
    ],
)
def test_rejects_incorrect_document_metadata(
    tokenizer, field, invalid_value, expected_error
):
    text = "Hello world"
    token_count = len(
        tokenizer.encode(text, add_special_tokens=False).ids
    )

    document = {
        "text": text,
        "reference_tokens": token_count + 1,
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "text_sha256": hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest(),
        "roundtrip_ok": True,
    }

    document[field] = invalid_value

    with pytest.raises(ValueError, match=expected_error):
        calculate_tokenizer_stats([document], tokenizer)


def test_analyze_raw_split(tmp_path, tokenizer):
    raw_path = tmp_path / "dev.jsonl.gz"

    texts = [
        "Hello world!",
        "Ciao mondo!",
        "Questa è una frase italiana.",
    ]

    with gzip.open(raw_path, "wt", encoding="utf-8") as file:
        for index, text in enumerate(texts):
            token_count = len(
                tokenizer.encode(
                    text, add_special_tokens=False
                ).ids
            )

            document = {
                "document_index": index,
                "text": text,
                "reference_tokens": token_count + 1,
                "characters": len(text),
                "utf8_bytes": len(text.encode("utf-8")),
                "roundtrip_ok": True,
                "text_sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
            }

            file.write(json.dumps(document) + "\n")

    result = analyze_raw_split(raw_path, tokenizer)

    assert result["documents"] == 3
    assert result["roundtrip_failures"] == 0
    assert result["tokens"] > 0
    assert result["words"] > 0


def test_export_tokenizer_stats(tmp_path, tokenizer):
    results = {
        "it_dev": calculate_tokenizer_stats(
            [{"text": "Buongiorno a tutti!"}],
            tokenizer,
        ),
        "en_reference": calculate_tokenizer_stats(
            [{"text": "Good morning everyone!"}],
            tokenizer,
        ),
    }

    json_path, csv_path = export_tokenizer_stats(
        results, tmp_path / "output"
    )

    assert json_path.is_file()
    assert csv_path.is_file()

    with json_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert saved["it_dev"]["documents"] == 1
    assert saved["en_reference"]["documents"] == 1

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert {row["language"] for row in rows} == {
        "it_dev", "en_reference"
    }
    assert all(float(row["tokens"]) > 0 for row in rows)


def test_sha256_file(tmp_path):
    path = tmp_path / "sample.txt"
    content = b"Tokenizer statistics fixture"

    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(
        content
    ).hexdigest()


def test_build_tokenizer_provenance(tmp_path):
    raw_path = tmp_path / "dev.jsonl.gz"
    tokenizer_path = tmp_path / "tokenizer.json"

    raw_path.write_bytes(b"synthetic raw split")
    tokenizer_path.write_bytes(b"synthetic tokenizer")

    result = build_tokenizer_provenance(
        raw_path,
        tokenizer_path,
        "it_dev",
    )

    assert result["source_role"] == "it_dev"
    assert result["raw_sha256"] == sha256_file(raw_path)
    assert result["tokenizer_sha256"] == sha256_file(
        tokenizer_path
    )
    assert result["sampling"]["document_limit"] is None


def test_rejects_unknown_provenance_role(tmp_path):
    with pytest.raises(ValueError, match="Unknown source role"):
        build_tokenizer_provenance(
            tmp_path / "raw.jsonl.gz",
            tmp_path / "tokenizer.json",
            "it_test",
        )

def test_export_tokenizer_provenance(tmp_path):
    provenance = {
        "it_dev": {
            "source_role": "it_dev",
            "raw_sha256": "a" * 64,
            "tokenizer_sha256": "b" * 64,
        },
        "en_reference": {
            "source_role": "en_reference",
            "raw_sha256": "c" * 64,
            "tokenizer_sha256": "b" * 64,
        },
    }

    output_path = export_tokenizer_provenance(
        provenance,
        tmp_path / "output",
    )

    assert output_path.is_file()

    with output_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert saved == provenance


def test_load_italian_dataset_provenance(tmp_path):
    raw_path = tmp_path / "dev.jsonl.gz"
    raw_path.write_bytes(b"synthetic Italian raw data")

    expected_hash = sha256_file(raw_path)

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({
            "dataset": {
                "id": "synthetic-it",
                "revision": "fixed-test-revision",
            },
            "seed": 1337,
            "shuffle": {"seed": 1338},
            "raw": {
                "file_sha256": {
                    "dev.jsonl.gz": expected_hash,
                },
            },
        }),
        encoding="utf-8",
    )

    result = load_dataset_provenance(
        metadata_path,
        raw_path,
        "it_dev",
    )

    assert result["dataset"]["id"] == "synthetic-it"
    assert result["seed"] == 1337
    assert result["raw_sha256"] == expected_hash
    assert result["metadata_sha256"] == sha256_file(metadata_path)


def test_english_raw_hash_does_not_use_binary_reference_hash(tmp_path):
    raw_path = tmp_path / "reference.jsonl.gz"
    raw_path.write_bytes(b"synthetic English raw data")

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({
            "dataset": {"id": "synthetic-en"},
            "seed": 1337,
            "shuffle": {"seed": 1338},
            "english_frozen_reference": {
                "sha256": "a" * 64,
            },
        }),
        encoding="utf-8",
    )

    result = load_dataset_provenance(
        metadata_path,
        raw_path,
        "en_reference",
    )

    assert result["raw_sha256"] == sha256_file(raw_path)
    assert result["raw_sha256"] != "a" * 64
    assert (
        result["hash_verification"]
        == "computed_only_not_independently_verified"
    )

def test_english_provenance_marks_unverified_raw_hash(tmp_path):
    raw_path = tmp_path / "reference.jsonl.gz"
    raw_path.write_bytes(b"synthetic English raw data")

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({
            "dataset": {
                "id": "synthetic-en",
                "revision": "fixed-test-revision",
            },
            "seed": 1337,
            "shuffle": {"seed": 1338},
            "english_frozen_reference": {
                "sha256": "a" * 64,
            },
        }),
        encoding="utf-8",
    )

    result = load_dataset_provenance(
        metadata_path,
        raw_path,
        "en_reference",
    )

    assert result["raw_sha256"] == sha256_file(raw_path)
    assert (
        result["hash_verification"]
        == "computed_only_not_independently_verified"
    )

def test_rejects_mismatched_metadata_tokenizer(tmp_path):
    raw_path = tmp_path / "dev.jsonl.gz"
    tokenizer_path = tmp_path / "tokenizer.json"
    metadata_path = tmp_path / "metadata.json"

    raw_path.write_bytes(b"synthetic raw data")
    tokenizer_path.write_bytes(b"synthetic tokenizer")

    metadata_path.write_text(
        json.dumps({
            "dataset": {"id": "synthetic-it"},
            "seed": 1337,
            "shuffle": {"seed": 1338},
            "tokenizer": {
                "sha256": "a" * 64
            },
            "raw": {
                "file_sha256": {
                    "dev.jsonl.gz": sha256_file(raw_path)
                }
            },
        }),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Tokenizer SHA256 mismatch",
    ):
        load_dataset_provenance(
            metadata_path,
            raw_path,
            "it_dev",
            tokenizer_path=tokenizer_path,
        )

def test_byte_fallback_not_applicable(tokenizer):
    result = inspect_byte_fallback(tokenizer)

    assert result["share"] is None
    assert result["status"] == "not_applicable"

    stats = calculate_tokenizer_stats(
        [{"text": "Caffè, perché? 🌍"}],
        tokenizer,
    )

    assert stats["byte_fallback_token_share"] is None
    assert stats["byte_fallback_status"] == "not_applicable"



def test_rejects_unverified_byte_fallback_configuration():
    from tokenizers import Tokenizer, models

    synthetic_tokenizer = Tokenizer(
        models.WordLevel(
            vocab={"a": 0},
            unk_token="a",
        )
    )

    with pytest.raises(
        ValueError,
        match="Unsupported or unverified tokenizer",
    ):
        inspect_byte_fallback(synthetic_tokenizer)


@pytest.mark.parametrize(
    "language,role,raw_folder,raw_name",
    [
        ("it", "it_dev", "raw", "dev.jsonl.gz"),
        (
            "en",
            "en_reference",
            "reference",
            "reference.jsonl.gz",
        ),
    ],
)
def test_accepts_valid_dataset_layout(
    tmp_path, language, role, raw_folder, raw_name
):
    root = tmp_path / language
    metadata_path = root / "tokens" / "metadata.json"
    raw_path = root / raw_folder / raw_name

    metadata_path.parent.mkdir(parents=True)
    raw_path.parent.mkdir(parents=True)

    metadata_path.write_text("{}", encoding="utf-8")
    raw_path.write_bytes(b"synthetic data")

    validate_raw_metadata_layout(
        metadata_path,
        raw_path,
        role,
    )

def test_rejects_mismatched_dataset_layout(tmp_path):
    metadata_path = (
        tmp_path / "it" / "tokens" / "metadata.json"
    )
    raw_path = (
        tmp_path / "other" / "raw" / "dev.jsonl.gz"
    )

    metadata_path.parent.mkdir(parents=True)
    raw_path.parent.mkdir(parents=True)

    metadata_path.write_text("{}", encoding="utf-8")
    raw_path.write_bytes(b"synthetic data")

    with pytest.raises(
        ValueError,
        match="Raw split path does not match metadata layout",
    ):
        validate_raw_metadata_layout(
            metadata_path,
            raw_path,
            "it_dev",
        )
