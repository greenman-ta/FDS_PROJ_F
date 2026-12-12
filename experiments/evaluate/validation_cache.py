from pathlib import Path

_CACHE = {}


def cached_validation_files(data_dir, validator, validation_filename):
    data_dir = Path(data_dir).resolve()

    watched = [
        data_dir / "metadata.json",
        data_dir / "tokenizer.json",
        data_dir / validation_filename,
    ]

    signature = tuple(
        (
            str(path),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in watched
    )

    key = (str(data_dir), validation_filename, validator)

    if key in _CACHE:
        old_signature, result = _CACHE[key]
        if old_signature == signature:
            return result

    result = validator(data_dir)
    _CACHE[key] = (signature, result)
    return result


def clear_validation_cache():
    _CACHE.clear()
