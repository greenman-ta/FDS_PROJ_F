"""One post-hoc MultiBLiMP-ita job: reuse the course harness, checkpoint registry and report tools.

This analysis is exploratory and declared after the FAQ diagnostic
(docs/TRACK_F_POSTHOC_MULTIBLIMP.md). It never changes the pre-registered
protocol, the primary criterion or the native FAQ benchmark.
"""

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

from experiments.track_f.jobs import selected_checkpoint
from experiments.track_f.ledger import atomic_json, read_json

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "experiments/evaluate/configs/posthoc_multiblimp.json"
PHASE_PREFIX = "posthoc_multiblimp_"
SUMMARY_PHASE = PHASE_PREFIX + "summary"
OUTPUT = Path("results/track_f/post_hoc/multiblimp_ita")


def load_config(path=CONFIG):
    config = read_json(path)
    if config.get("label") != "post_hoc_exploratory" or config.get("evaluation_kind") != "exploratory":
        raise ValueError("MultiBLiMP-ita must stay labelled as a post-hoc exploratory analysis")
    if not re.fullmatch(r"[0-9a-f]{40}", str(config.get("revision", ""))):
        raise ValueError("Pin the MultiBLiMP dataset revision before running")
    if config.get("primary_metric") != "acc":
        raise ValueError("The declared primary metric is acc")
    return config


def task_config(config):
    """Load the pinned harness YAML unchanged, adding only the declared dataset revision."""
    import lm_eval
    from lm_eval.tasks._yaml_loader import load_yaml
    task = load_yaml(Path(lm_eval.__file__).parent / "tasks" / config["harness_task_yaml"], resolve_func=True)
    declared = {"task": config["task"], "dataset_path": config["dataset"],
                "dataset_name": config["dataset_name"], "test_split": config["split"]}
    if any(task.get(key) != value for key, value in declared.items()):
        raise ValueError("Pinned harness task differs from the declared specification")
    task["dataset_kwargs"] = {**(task.get("dataset_kwargs") or {}), "revision": config["revision"]}
    return task


def run_lm_eval(checkpoint, data_dir, config, *, limit=None):
    """Same harness, batch size and seeds as experiments.evaluate.italian_benchmarks."""
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from scripts.evaluate import MiniPLEHarness
    from validation_reference import verify_tokenizer_reference
    verify_tokenizer_reference(Path(data_dir) / "tokenizer.json")
    torch.set_float32_matmul_precision("high")
    model = MiniPLEHarness(checkpoint=Path(checkpoint), data_dir=Path(data_dir), batch_size=config["batch_size"])
    result = simple_evaluate(model=model, tasks=[task_config(config)], task_manager=TaskManager(),
                             num_fewshot=config["num_fewshot"], batch_size=config["batch_size"],
                             limit=limit, **config["seeds"])
    if result is None:
        raise RuntimeError("The harness returned no results")
    return result, model.truncated, model.step


def build_report(*, experiment_id, run_id, checkpoint, checkpoint_sha256, config, config_sha256,
                 result, truncated, step, seconds):
    """Evaluation JSON in the shape collect_benchmarks already reads (English section empty)."""
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "protocol_id": "",
        "evaluation_kind": config["evaluation_kind"],
        "analysis": config["label"],
        "declaration": config["declaration"],
        "posthoc_config_sha256": config_sha256,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "dataset": config["dataset"],
        "dataset_name": config["dataset_name"],
        "dataset_revision": config["revision"],
        "split": config["split"],
        "seconds": seconds,
        "en": {"results": {}},
        "it": {
            "step": step,
            "zero_shot": True,
            "limit": None,
            "truncated_requests": truncated,
            "results": result["results"],
            "raw_results": {key: result.get(key) for key in ("n-samples", "configs", "versions", "n-shot")},
        },
    }


def evaluate_checkpoint(spec):
    from validation_reference import sha256_file
    config_path = Path(spec.get("config", CONFIG))
    config = load_config(config_path)
    work, attempt, role = Path(spec["work"]), Path(spec["attempt"]), spec["role"]
    checkpoint = selected_checkpoint(work, role, spec.get("milestone"))
    digest = sha256_file(checkpoint)
    started = time.perf_counter()
    result, truncated, step = run_lm_eval(checkpoint, Path(spec["repo"]) / "baselines/validation", config)
    seconds = time.perf_counter() - started
    metrics = result["results"][config["task"]]
    report = build_report(experiment_id=spec["plan"]["experiment_ids"][role], run_id=attempt.name,
                          checkpoint=checkpoint, checkpoint_sha256=digest, config=config,
                          config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                          result=result, truncated=truncated, step=step, seconds=seconds)
    output = attempt / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "evaluation.json", json.loads(json.dumps(report, default=str)))
    return {"evaluation_path": str(output / "evaluation.json"), "role": role,
            "milestone": spec.get("milestone"), "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
            "acc": metrics.get("acc,none"), "acc_stderr": metrics.get("acc_stderr,none"),
            "acc_norm": metrics.get("acc_norm,none"), "acc_norm_stderr": metrics.get("acc_norm_stderr,none"),
            "truncated_requests": truncated, "seconds": seconds, "analysis": config["label"]}


def plot_curves(rows, output_dir, *, chance, labels):
    """Accuracy against CPT targets; the original model is the shared 0-token point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outputs = {}
    for metric in sorted({row["metric"] for row in rows}):
        selected = [row for row in rows if row["metric"] == metric]
        baseline = [row for row in selected if row["position_source"] == "original_baseline"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for experiment, label in labels.items():
            points = sorted(((int(row["cpt_tokens_total"]), float(row["value"]),
                              float(row["stderr"]) if row["stderr"] not in (None, "") else 0.0)
                             for row in baseline + [r for r in selected if r["training_experiment_id"] == experiment]))
            if len(points) > len(baseline):
                ax.errorbar([p[0] / 1e6 for p in points], [p[1] for p in points], yerr=[p[2] for p in points],
                            marker="o", capsize=3, label=label)
        ax.axhline(chance, color="grey", linestyle="--", linewidth=1, label=f"chance ({chance:g})")
        ax.set_title(f"MultiBLiMP-ita {metric} (post hoc, exploratory)")
        ax.set_xlabel("CPT targets (M)")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        path = Path(output_dir) / f"curve_{metric}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        outputs[metric] = str(path)
    return outputs


def summarize(spec):
    """Collect every completed post-hoc evaluation with existing analysis code, then plot curves."""
    from experiments.evaluate.analysis.collect_benchmarks import collect_benchmarks
    from experiments.evaluate.analysis.plot_benchmarks import plot_benchmarks
    from experiments.evaluate.analysis.track_f_bundle import write_checksums
    repo, work, plan = Path(spec["repo"]), Path(spec["work"]), spec["plan"]
    config_path = Path(spec.get("config", CONFIG))
    config = load_config(config_path)
    state = read_json(work / "state.json")
    phases = {name: entry for name, entry in state["phases"].items()
              if name.startswith(PHASE_PREFIX) and name != SUMMARY_PHASE}
    if any(entry.get("status") != "completed" for entry in phases.values()) or PHASE_PREFIX + "baseline" not in phases:
        raise ValueError("Every post-hoc evaluation must be completed before the summary")
    results = {name: read_json(entry["result_path"]) for name, entry in phases.items()}
    output = repo / OUTPUT
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    csv_path = output / "multiblimp_ita.csv"
    rows = collect_benchmarks([r["evaluation_path"] for r in results.values()], csv_path,
                              training_dirs=[work / "training" / role for role in ("run_a", "run_b")],
                              baseline_evaluation=results[PHASE_PREFIX + "baseline"]["evaluation_path"])
    plot_benchmarks(csv_path, output / "bars")
    evaluations = output / "evaluations"
    evaluations.mkdir()
    for name, result in results.items():
        shutil.copyfile(result["evaluation_path"], evaluations / f"{name.removeprefix(PHASE_PREFIX)}.json")
    ids = plan["experiment_ids"]
    curves = plot_curves(rows, output, chance=config["chance"],
                         labels={ids["run_a"]: "A: IT 100%", ids["run_b"]: "B: IT 75% / EN 25%"})
    table = sorted(({"role": r["role"], "milestone": r["milestone"], "acc": r["acc"], "acc_stderr": r["acc_stderr"],
                     "acc_norm": r["acc_norm"], "acc_norm_stderr": r["acc_norm_stderr"],
                     "truncated_requests": r["truncated_requests"]} for r in results.values()),
                   key=lambda r: (r["role"] != "baseline", r["role"], r["milestone"] or 0))
    base = results[PHASE_PREFIX + "baseline"]["acc"]
    finals = {role: max((r for r in table if r["role"] == role), key=lambda r: r["milestone"] or 0)
              for role in ("run_a", "run_b") if any(r["role"] == role for r in table)}
    summary = {"analysis": config["label"], "declaration": config["declaration"], "task": config["task"],
               "dataset": config["dataset"], "dataset_revision": config["revision"],
               "primary_metric": config["primary_metric"], "chance": config["chance"],
               "baseline_acc": base,
               "final_acc_minus_baseline": {role: round(row["acc"] - base, 6) for role, row in finals.items()},
               "rows": table, "csv": csv_path.name, "curves": {k: Path(v).name for k, v in curves.items()},
               "note": "Post hoc and exploratory; does not change the primary criterion or the pre-registered FAQ benchmark."}
    atomic_json(output / "summary.json", summary)
    shutil.copyfile(repo / config["declaration"], output / Path(config["declaration"]).name)
    shutil.copyfile(config_path, output / config_path.name)
    write_checksums(output)
    return {"results_dir": str(output), "csv": str(csv_path), "summary": str(output / "summary.json")}


def execute(spec):
    if spec.get("action") == "summary":
        return summarize(spec)
    return evaluate_checkpoint(spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    atomic_json(Path(spec["attempt"]) / "result.json", execute(spec))


if __name__ == "__main__":
    main()
