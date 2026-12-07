from experiments.evaluate.validation_cache import (
    cached_validation_files,
    clear_validation_cache,
)

def test_validation_cache(tmp_path):
    clear_validation_cache()

    for name in ("metadata.json", "tokenizer.json", "val_it.bin"):
        (tmp_path / name).write_bytes(b"initial")

    calls = []

    def validator(path):
        calls.append(path)
        return path / "val_it.bin", "fake-sha"

    #validation.
    first = cached_validation_files(
        tmp_path, validator, "val_it.bin"
    )
    assert len(calls) == 1

    #reuse the cached result
    second = cached_validation_files(
        tmp_path, validator, "val_it.bin"
    )
    assert len(calls) == 1
    assert first == second

    (tmp_path / "val_it.bin").write_bytes(b"modified-content")

    cached_validation_files(
        tmp_path, validator, "val_it.bin"
    )
    assert len(calls) == 2

    clear_validation_cache()