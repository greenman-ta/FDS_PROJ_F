"""Complete the existing report from saved evidence; never rerun model evaluation."""

import csv
import json
import shutil
from pathlib import Path

from validation_reference import sha256_file
from experiments.evaluate.analysis.build_loss_summary import build_loss_summary
from experiments.evaluate.analysis.collect_benchmarks import collect_benchmarks
from experiments.evaluate.analysis.collect_status import collect_status
from experiments.evaluate.analysis.collect_training_curves import collect_training_curves
from experiments.evaluate.analysis.generate_report import generate_track_f_report
from experiments.evaluate.analysis.plot_training_curves import plot_training_curves, format_curve_coverage
from experiments.evaluate.analysis.training_evidence import export_training_objectives


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_bundle(repo, work, plan):
    repo, work = Path(repo), Path(work)
    output = repo / "results/track_f"
    tables, plots = output / "tables", output / "plots"
    tables.mkdir(parents=True, exist_ok=True); plots.mkdir(parents=True, exist_ok=True)
    state = load(work / "state.json")
    original_work = Path(state.get("work_root", str(work)))
    def local_path(value):
        path = Path(value)
        try:
            return work / path.relative_to(original_work)
        except ValueError:
            return path
    phases = {name: load(local_path(item["result_path"])) for name, item in state["phases"].items()
              if item["status"] == "completed"}
    for result in phases.values():
        for key in ("evaluation_dir", "corpus_dir", "output_dir", "generations_path"):
            if key in result:
                result[key] = str(local_path(result[key]))
    training_dirs = {role: work / "training" / role for role in ("run_a", "run_b")}
    budgets = {load(directory / "resolved_config.json")["final_budget"] for directory in training_dirs.values()}
    if len(budgets) != 1:
        raise ValueError("A/B final budgets differ")
    budget = budgets.pop()
    sources = {"baseline": Path(phases["eval_baseline"]["evaluation_dir"]),
               **{role: Path(phases[f"eval_{role}_{budget}"]["evaluation_dir"]) for role in training_dirs}}
    summary_path = tables / "summary.json"
    summary = build_loss_summary(sources, summary_path, training_dirs=list(training_dirs.values()))
    evaluation_paths = [Path(value["evaluation_dir"]) / "evaluation.json"
                        for name, value in phases.items() if name == "eval_baseline" or name.startswith(("eval_run_a_", "eval_run_b_"))]
    bench_csv = tables / "benchmark_metrics.csv"
    bench_rows = collect_benchmarks(evaluation_paths, bench_csv, training_dirs=list(training_dirs.values()),
                                    baseline_evaluation=sources["baseline"] / "evaluation.json")
    all_attempts = sorted({path.parent for path in (work / "attempts").rglob("run.json")})
    status_csv = tables / "evaluation_status.csv"
    collect_status(all_attempts, status_csv)
    tokenizer_dir = Path(phases["tokenizer"]["output_dir"])
    result = generate_track_f_report(summary_path, bench_csv, tokenizer_dir / "tokenizer_stats.json",
                                    output, status_csv=status_csv,
                                    tokenizer_provenance_json=tokenizer_dir / "tokenizer_provenance.json")
    curves = tables / "training_curves.csv"
    collect_training_curves(summary_path, training_dirs, curves)
    curve_images = plot_training_curves(curves, plots)
    evidence = export_training_objectives(training_dirs, tables)
    shutil.copyfile(tables / "training_objectives.png", plots / "training_objectives.png")
    shutil.copyfile(work / "ledger.csv", output / "ledger.csv")
    with (work / "ledger.csv").open(newline="", encoding="utf-8") as file:
        ledger = list(csv.DictReader(file))
    known_gpu_hours = sum(float(row["allocated_gpu_hours"]) for row in ledger if row["allocated_gpu_hours"] != "")
    unknown_costs = [row["attempt_id"] for row in ledger if row["allocated_gpu_hours"] == ""]
    extra = ["", "## Recorded experiment evidence", "", "Single seed 1337: preliminary descriptive results.",
             "For declared methods, reproduction commands and interpretation requirements see [proposal](PROPOSAL.md) and docs/TRACK_F_RUNBOOK.md. No primary success threshold is claimed.",
             "Both CPT runs independently start from the original 50B checkpoint; inherited targets: 49,999,872,000.",
             "Total = trainable = deployed parameters: 146,496,016; auxiliary parameters: 0.",
             "Active unique scalars per full-vocabulary forward token: 108,748,432, counting the dense tied head in full and one PLE row (total − 37,748,736 + 1,152). All PLE rows still count toward total size and VRAM.", "",
             "### Cost accounting", "",
             f"Recorded allocated-GPU hours across ledger attempts: {known_gpu_hours:.6f}.",
             f"Attempts with unknown duration: {unknown_costs or 'none'}.",
             "Allocation time includes CPU preparation while the GPU is reserved; it is not GPU kernel time. "
             "Training-loop segment durations below are diagnostics, already contained in process-level ledger costs.", "",
             "| Run | CPT targets | Replayed targets | Replayed updates | Loop seconds | Peak allocated GiB | Peak reserved GiB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for role, item in evidence.items():
        extra.append(f"| {role} | {item['consumed_targets']} | {item['replayed_targets']} | {item['replayed_updates']} | "
                     f"{item['recorded_loop_seconds']:.3f} | {item['peak_allocated_gib'] if item['peak_allocated_gib'] is not None else 'not recorded'} | "
                     f"{item['peak_reserved_gib'] if item['peak_reserved_gib'] is not None else 'not recorded'} |")
    extra.extend(["", "Environment and segment details: [training evidence](tables/training_evidence.json).",
                  "Open segments carry incomplete timing; see the ledger and raw logs.", "", "### Corpus and filtering", ""])
    corpus = Path(phases["corpus"]["corpus_dir"])
    corpus_evidence = {}
    for language in ("it", "en"):
        metadata = load(corpus / language / "tokens/metadata.json")
        screening = load(corpus / language / "screening.json")
        exact_path = corpus / language / "exact_overlap.json"
        exact = load(exact_path) if exact_path.exists() else None
        corpus_evidence[language] = {"metadata": metadata, "screening": screening, "exact_overlap": exact}
        benchmark = screening.get("benchmark", {})
        screening_summary = {key: screening.get(key) for key in
                             ("status", "near_duplicate", "train_documents_checked", "train_documents_excluded")}
        screening_summary["benchmark"] = {key: benchmark.get(key) for key in ("enabled", "method", "ngram_words")}
        screening_summary["benchmark"]["texts_by_task"] = {name: details.get("texts") for name, details in benchmark.get("tasks", {}).items()}
        extra.extend([f"#### {language.upper()}", "", "```json", json.dumps({"source": metadata["dataset"],
                      "requested_targets": metadata["requested_tokens"], "screening": screening_summary,
                      "exact_overlap": exact}, indent=2), "```", ""])
    cross_language = corpus / "cross_language_overlap.json"
    corpus_evidence["cross_language_exact_overlap"] = load(cross_language) if cross_language.exists() else None
    (tables / "corpus_evidence.json").write_text(json.dumps(corpus_evidence, indent=2) + "\n")
    extra.extend([f"Run A: {budget:,} IT targets. Run B: {budget - budget // 4:,} IT + {budget // 4:,} EN targets.",
                  "", "### Reserved Italian test (separate from dev)", "",
                  "| Checkpoint | CE | Perplexity | Evaluated targets |", "|---|---:|---:|---:|"])
    test_reports = {}
    for role in ("baseline", "run_a", "run_b"):
        test_reports[role] = load(Path(phases[f"test_{role}"]["evaluation_dir"]) / "italian_test_loss.json")
        report = test_reports[role]
        if report["checkpoint_sha256"] != summary[role]["checkpoint_sha256"]:
            raise ValueError("Reserved test belongs to a different checkpoint")
        extra.append(f"| {role} | {report['loss']:.6f} | {report['perplexity']:.6f} | {report['evaluated_targets']} |")
    (tables / "italian_test.json").write_text(json.dumps(test_reports, indent=2) + "\n")
    extra.extend(format_curve_coverage(curves))
    extra.extend(["", "### Validation and training objectives", ""])
    for path in curve_images + [plots / "training_objectives.png"]:
        extra.append(f"![{path.stem}]({path.relative_to(output).as_posix()})")
    extra.extend(["", "Training objectives and held-out CE are distinct. Replay is retained in the CSV and costs, "
                  "but is not plotted as an independent scientific trajectory.", "", "### Fixed-prompt demonstration", ""])
    demo_dir = output / "demo"; demo_dir.mkdir(exist_ok=True)
    demo = load(phases["demo"]["generations_path"])
    (demo_dir / "generations.json").write_text(json.dumps(demo, indent=2, ensure_ascii=False) + "\n")
    for item in demo:
        extra.extend([f"**{item['run_role']} — {item['prompt']}**", "", "```text",
                      "\n".join(item["continuations"]), "```", ""])
    extra.extend(["Failure case and interpretation: **requires human review of these saved outputs**. "
                  "Select a meaningful failure, explain it, and propose the next experiment; no automatic success claim is made."])
    from experiments.evaluate.analysis.faq_summary import summarize_faq
    faq_rows = summarize_faq(bench_rows, tables / "faq_by_checkpoint.csv")
    if faq_rows:
        extra.extend(["", "### Evalita-LLM FAQ by checkpoint and answer format", "",
                      "Prompts 1, 2, 5, 6 score complete text answers (cloze/text-answer group); "
                      "prompts 3, 4 score answer letters. All original prompts are unchanged. "
                      "The overall mean weights each of the six prompts equally, not each group equally. These are correlated prompt variants on the same examples, not independent samples.", "",
                      "| Experiment / hash | P1 | P2 | P3 | P4 | P5 | P6 | All six | Text answers | Letters |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in faq_rows:
            values = [row[f"prompt_{i}"] for i in range(1, 7)] + [row["mean_all_six"], row["mean_text_answers_1_2_5_6"], row["mean_letters_3_4"]]
            extra.append(f"| {row['experiment_id']} [{row['checkpoint_sha256'][:12]}] | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    else:
        extra.extend(["", "Italian benchmarks here are translated tasks; their scores do not establish broad Italian ability."])
    checkpoint_lines = ["# Checkpoint artifacts", "", "| Role | CPT targets | SHA256 | File |", "|---|---:|---|---|"]
    seen_checkpoints = set()
    for entry in bench_rows:
        key = (entry['experiment_id'], entry['checkpoint_sha256'])
        if key in seen_checkpoints:
            continue
        seen_checkpoints.add(key)
        checkpoint_lines.append(f"| {entry['experiment_id']} | {entry.get('cpt_tokens_total', 0)} | {entry['checkpoint_sha256']} | {entry['checkpoint']} |")
    for role, directory in training_dirs.items():
        best = directory / "checkpoints/best.pt"
        if best.exists():
            checkpoint_lines.append(f"| {role} best (dev-selected) | see cpt_metadata | {sha256_file(best)} | {best} |")
    checkpoint_lines.extend(["", "Load only trusted project checkpoints:", "", "```python", "import torch",
                            "from model import MiniPLE, MiniPLEConfig", "from validation_reference import sha256_file",
                            "assert sha256_file(checkpoint_path) == expected_sha256",
                            "state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)",
                            "model = MiniPLE(MiniPLEConfig.from_checkpoint(state['model_config']))",
                            "model.load_state_dict(state['model'], strict=True)", "model.eval()", "```",
                            "", "For inference reuse scripts/generate.py; for metrics reuse experiments/run_evaluation.py."])
    (output / "checkpoints.md").write_text("\n".join(checkpoint_lines) + "\n")
    report_path = Path(result["report"])
    text = report_path.read_text()
    text = text.replace("To be completed", "See recorded evidence below").replace("to be completed.", "see recorded evidence below.")
    report_path.write_text(text + "\n" + "\n".join(extra) + "\n")
    draft = load(repo / "templates/result.json")
    draft.update(status="draft_preliminary_interpretation_pending", track="F", run_name="IT-only versus IT/EN replay",
                 hypothesis=plan.get("hypothesis"), seed=1337, starting_condition="continued_pretraining",
                 base_checkpoint_sha256=summary["baseline"]["checkpoint_sha256"], inherited_training_tokens=49_999_872_000,
                 code_revision_or_patch=[r['code_revision'] for r in ledger], command="See ledger.csv")
    draft["parameters"].update(unique_total_during_training=146_496_016, trainable=146_496_016,
                               deployed=146_496_016, auxiliary=0, active_per_token=108_748_432)
    draft["training"].update(eval_grid_tokens=50_000_000, all_attempts_gpu_hours=known_gpu_hours if not unknown_costs else None,
                              effective_batch_tokens=163840, context_length=2048, precision="FP32 master + BF16 autocast",
                              optimizer_and_schedule={role: load(directory / "resolved_config.json") for role, directory in training_dirs.items()})
    draft["data"].update(manifest="tables/corpus_evidence.json", replayed_tokens={role: e['replayed_targets'] for role,e in evidence.items()},
                         nonpadding_token_exposures={role:e['consumed_targets']+e['replayed_targets'] for role,e in evidence.items()})
    draft["evaluation"].update(target_ce=None, target_reached=None, actual_evaluation_token_positions=sorted({row["cpt_tokens_total"] for row in bench_rows}),
                               benchmark_outputs=[str(p) for p in evaluation_paths], task_specific_outputs=["tables/italian_test.json", "demo/generations.json"],
                               test_set_status="reserved test evaluated only after scientific training")
    draft["timing"].update(definition="ledger allocated process wall time; segments are nested diagnostics",
                            segments_and_interruptions={role:e['segment_records'] for role,e in evidence.items()})
    draft["data"].update(tokenizer_sha256=summary["baseline"]["tokenizer_sha256"],
                         validation_sha256={language: summary["baseline"][language]["data_sha256"] for language in ("it", "en")},
                         sources_and_revisions=[corpus_evidence[language]["metadata"]["dataset"] for language in ("it", "en")],
                         mixture_by_token_count={"run_a": {"it": 1.0, "en": 0.0}, "run_b": {"it": .75, "en": .25}})
    draft["evaluation"].update(final_ce={role: {language: result[language]["loss"] for language in ("it", "en")} for role, result in summary.items()},
                               checkpoint_sha256={role: result["checkpoint_sha256"] for role, result in summary.items()})
    draft["timing"].update(peak_allocated_gib={role: item["peak_allocated_gib"] for role,item in evidence.items()},
                           peak_reserved_gib={role: item["peak_reserved_gib"] for role,item in evidence.items()})
    draft["environment"]["per_training_run"] = {role: item["environment"] for role,item in evidence.items()}
    draft["limitations"] = ["Single seed: preliminary", "Interpretation and failure case require human review",
                             "Active count uses a full-vocabulary forward/one-PLE-row convention", *(["Some attempt costs unknown"] if unknown_costs else [])]
    (output / "result.draft.json").write_text(json.dumps(draft, indent=2) + "\n")
    inventory = ["# Track F results", "", f"Raw evidence: {work}", "Regenerate with: python -m experiments.run_track_f report --plan results/track_f/plan.json", "",
                 "REPORT.md: metrics and interpretation placeholders; result.draft.json: structured evidence; ledger.csv: all attempts.",
                 "tables/: machine-readable inputs; plots/: curves; demo/: fixed prompts and outputs; checkpoints.md: artifacts and loading.", "",
                 "| Phase | Evidence |", "|---|---|"]
    inventory += [f"| {name} | {item.get('result_path', item['status'])} |" for name,item in state['phases'].items()]
    (output / "README.md").write_text("\n".join(inventory) + "\n")
    write_checksums(output)
    return output


def write_checksums(directory):
    directory = Path(directory)
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (directory / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(directory).as_posix()}\n" for p in files))
