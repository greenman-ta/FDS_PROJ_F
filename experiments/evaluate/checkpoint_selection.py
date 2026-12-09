import math
from collections.abc import Mapping

def select_best_checkpoint(records):
    if not records:
        raise ValueError("No monitoring records provided")

    candidates = []

    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Invalid monitoring record")

        checkpoint = record.get("checkpoint")

        #observations without saved weights are not selectable
        if checkpoint is None:
            continue

        step_tokens = record.get("step_tokens")
        loss = record.get("it_dev_loss")

        if (
            not isinstance(step_tokens, int)
            or isinstance(step_tokens, bool)
            or step_tokens < 0
        ):
            raise ValueError("Invalid step_tokens")

        if (
            not isinstance(loss, (int, float))
            or isinstance(loss, bool)
            or not math.isfinite(loss)
        ):
            raise ValueError("Invalid it_dev_loss")

        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("Invalid checkpoint path")

        candidates.append(record)

    if not candidates:
        raise ValueError("No saved checkpoints available")

    return min(
        candidates,
        key=lambda r: (r["it_dev_loss"], r["step_tokens"]),
    )
