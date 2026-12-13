import torch

from lm_eval.tasks import TaskManager
from validation_reference import verify_tokenizer_reference

from pathlib import Path

from lm_eval import simple_evaluate
from scripts.evaluate import MiniPLEHarness

from lm_eval.tasks._yaml_loader import load_yaml, _import_fun_from_str

TASKS_DIR = Path(__file__).resolve().parent / "tasks"

DATASET_REVISIONS = {
    "evalitahf/faq": "c78458ff3e660c06db8175550183cbe3febc39ae",
    "RiTA-nlp/hellaswag_ita":
        "dfe58f10e1b4de94ae95fd86b02385027b938ad2",
    "RiTA-nlp/ai2_arc_ita":
        "e1987bacf2849d530138e6719966af7a1e6d6750",
    "sapienzanlp/piqa_italian":
        "1dbbd187f34703f017dd99fbe61ab2696913dd3b",
}

def load_task_config(relative_path: str) -> dict:
    config = load_yaml(
        TASKS_DIR / relative_path,
        resolve_func=False,
    )

    if isinstance(config.get("process_docs"), str):
        config["process_docs"] = _import_fun_from_str(
            config["process_docs"]
        )

    return config

def load_task_configs() -> list[dict]:
    task_files = [
        "ita_eval/hellaswag/hellaswag_ita.yaml",
        "ita_eval/arc/arc_easy.yaml",
        "ita_eval/arc/arc_challenge.yaml",
        "ita_bench/piqa/it-x/piqa_it-it.yaml",
    ]

    configs = []

    for task_file in task_files:
        config = load_task_config(task_file)
        dataset_path = config["dataset_path"]

        dataset_kwargs = dict(config.get("dataset_kwargs") or {})
        dataset_kwargs["revision"] = DATASET_REVISIONS[dataset_path]
        config["dataset_kwargs"] = dataset_kwargs

        configs.append(config)

    # Reuse the six unchanged YAML prompts and helpers from the pinned harness.
    import lm_eval
    faq_dir = Path(lm_eval.__file__).parent / "tasks/evalita_llm"
    for number in range(1, 7):
        config = load_yaml(faq_dir / f"_evalita-mp_faq_p{number}.yaml", resolve_func=True)
        config["dataset_kwargs"] = {**(config.get("dataset_kwargs") or {}),
                                    "revision": DATASET_REVISIONS["evalitahf/faq"]}
        configs.append(config)
    return configs

def evaluate_italian(
    checkpoint: Path,
    data_dir: Path,
    batch_size: int = 1,
    limit: int | None = None,
) -> dict:
    checkpoint = Path(checkpoint)
    data_dir = Path(data_dir)

    if batch_size < 1:
        raise ValueError("batch_size deve essere positivo")

    if limit is not None and limit < 1:
        raise ValueError("limit deve essere positivo oppure None")

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    verify_tokenizer_reference(data_dir / "tokenizer.json")

    configs = load_task_configs()

    torch.set_float32_matmul_precision("high")

    model = MiniPLEHarness(
        checkpoint=checkpoint,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    result = simple_evaluate(
        model=model,
        tasks=configs,
        task_manager=TaskManager(),
        num_fewshot=0,
        batch_size=batch_size,
        limit=limit,
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
        log_samples=True,
    )

    if result is None:
        raise RuntimeError("Il valutatore non ha restituito risultati")

    return {
        "checkpoint": str(checkpoint),
        "step": model.step,
        "zero_shot": True,
        "limit": limit,
        "dataset_revisions": {
            config["dataset_path"]: config["dataset_kwargs"]["revision"]
            for config in configs
        },
        "truncated_requests": model.truncated,
        "results": result["results"],
        "raw_results": result,
    }

if __name__ == "__main__":
    for config in load_task_configs():
        print(
            config["task"],
            "->",
            config["dataset_kwargs"]["revision"],
        )