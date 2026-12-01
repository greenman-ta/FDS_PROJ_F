from datasets import IterableDataset
from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq

from pathlib import Path

from tokenizer_utils import load_fixed_nanochat_tokenizer
from validation_reference import verify_tokenizer_reference

import json
from importlib.metadata import version
from prepare_data import _shuffle, pack_stream_across_targets, sha256_file

import argparse


DATASET_ID = "epfml/FineWeb2-HQ"
DATASET_CONFIG = "ita_Latn"
TEXT_FIELD = "text"
DATASET_REVISION = "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e"

SEED = 1337
SHUFFLE_BUFFER = 20_000

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "baselines/validation/tokenizer.json"
ENCODE_BATCH_SIZE = 128

def read_parquet_files(files: list[str]):
    """Yield text documents while explicitly closing remote readers."""
    fs = HfFileSystem()

    for path in files:
        with fs.open(path, "rb", block_size=65536) as remote:
            with pq.ParquetFile(
                remote,
                pre_buffer=False,
                buffer_size=65536,
            ) as parquet:
                batches = parquet.iter_batches(
                    batch_size=2000,
                    columns=[TEXT_FIELD],
                    use_threads=False,
                )
                try:
                    for batch in batches:
                        yield from batch.to_pylist()
                finally:
                    batches.close()


def load_italian_stream(revision: str = DATASET_REVISION):
    """Build a stream from the Italian shards at a fixed revision."""
    repo_files = HfApi().list_repo_files(
        DATASET_ID,
        repo_type="dataset",
        revision=revision,
    )

    files = [
        f"datasets/{DATASET_ID}@{revision}/{name}"
        for name in sorted(repo_files)
        if name.startswith(f"{DATASET_CONFIG}/")
        and name.endswith(".parquet")
    ]

    if not files:
        raise RuntimeError("No Italian Parquet files found.")

    dataset = IterableDataset.from_generator(
        read_parquet_files,
        gen_kwargs={"files": files},
    )

    # Follow the original English stream's seed convention.
    return _shuffle(
        dataset,
        seed=SEED + 1,
        buffer_size=SHUFFLE_BUFFER,
    )

def prepare_italian_data(
    output_dir: Path,
    train_tokens: int,
    val_tokens: int,
) -> dict[str, int]:
    """Prepare disjoint validation and training token streams."""
    if train_tokens <= 0 or val_tokens <= 0:
        raise ValueError("Training and validation token budgets must be positive.")

    # Validate the original tokenizer before accessing the dataset.
    tokenizer_sha256 = verify_tokenizer_reference(TOKENIZER_PATH)

    # Require a new directory to avoid overwriting prepared data.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    tokenizer, _ = load_fixed_nanochat_tokenizer(
        output_dir,
        local_json=TOKENIZER_PATH,
    )

    dataset = load_italian_stream()

    # One extra token is needed to construct next-token targets.
    targets = [
        (output_dir / "val_it.bin", val_tokens + 1),
        (output_dir / "train_it.bin", train_tokens + 1),
    ]

    counts =  pack_stream_across_targets(
        ds=dataset,
        tok=tokenizer,
        text_field=TEXT_FIELD,
        targets=targets,
        encode_batch_size=ENCODE_BATCH_SIZE,
        description="FineWeb2-HQ Italian",
    )
    
    metadata = {
        "dataset": {
            "id": DATASET_ID,
            "config": DATASET_CONFIG,
            "revision": DATASET_REVISION,
            "source_split": "train",
            "text_field": TEXT_FIELD,
        },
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
            "document_delimiter": "<|bos|>",
            "split_order": ["validation", "train"],
            "split_documents_across_output_files": False,
            "extra_next_token_label": True,
        },
        "requested_tokens": {
            "train": train_tokens,
            "validation": val_tokens,
        },
        "files": counts,
        "file_sha256": {
            name: sha256_file(output_dir / name)
            for name in counts
        },
        "packages": {
            name: version(name)
            for name in (
                "datasets", "numpy", "tokenizers",
                "huggingface-hub", "pyarrow", "fsspec",
            )
        },
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    return counts

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Italian training and validation token files."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-tokens", type=int, required=True)
    parser.add_argument("--val-tokens", type=int, default=5_000_000)
    args = parser.parse_args()

    output_dir = args.out_dir.expanduser().resolve()

    print(f"Dataset: {DATASET_ID}")
    print(f"Revision: {DATASET_REVISION}")
    print(f"Shuffle seed: {SEED + 1}")
    print(f"Output directory: {output_dir}", flush=True)

    counts = prepare_italian_data(
        output_dir=output_dir,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
    )

    print("Preparation completed.")
    print(json.dumps(counts, indent=2))

if __name__ == "__main__":
    main()