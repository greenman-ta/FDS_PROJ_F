"""Complete the existing report from saved evidence; never rerun model evaluation."""

import csv
import json
import shutil
from pathlib import Path
from functools import lru_cache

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


DEVELOPMENT_LIMITATION = (
    "EN frozen L2 is the public development set. The Italian test is a document-disjoint "
    "split reserved by the team and evaluated only in the final stage, once per original/final A/final B "
    "checkpoint, without tuning on its results. No instructor-held-out test set was supplied; "
    "conclusions are labelled development-set results."
)


def primary_criterion(summary, italian_test):
    """Apply the prespecified strict point-estimate comparisons, without rounding."""
    import math
    it = {role: italian_test[role]['loss'] for role in ('baseline', 'run_a', 'run_b')}
    en = {role: summary[role]['en']['loss'] for role in it}
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in [*it.values(), *en.values()]):
        raise ValueError('Primary criterion requires finite nonnegative CE measurements')
    delta_en = {role: en[role] - en['baseline'] for role in ('run_a', 'run_b')}
    if any(italian_test[role].get('evaluated_targets') != 5_000_000 for role in it):
        raise ValueError('Primary criterion requires the full 5,000,000-target Italian test')
    a_improves = it['run_a'] < it['baseline']
    b_improves = it['run_b'] < it['baseline']
    b_retains = delta_en['run_b'] < delta_en['run_a']
    return {
        'status': 'preliminary_single_seed', 'seed': 1337,
        'primary_metric': 'full-vocabulary Italian reserved-test CE, nats/target',
        'italian_test_targets': 5_000_000, 'english_frozen_targets': 262_144,
        'it_test_ce': it, 'en_frozen_ce': en, 'en_delta_from_original': delta_en,
        'a_succeeds': a_improves, 'b_improves_italian': b_improves,
        'b_loses_less_english_than_a': b_retains, 'replay_useful': b_retains and b_improves,
        'replay_hypothesis_rejected': not (b_retains and b_improves),
        'rule': 'A: IT(A) < IT(original). Replay: delta_EN(B) < delta_EN(A) AND IT(B) < IT(original). Equality fails.',
        'secondary_metrics': 'All benchmarks, including FAQ, are descriptive and secondary.',
    }


def segment_downtime(records):
    """Measure gaps between logged segment boundaries; missing endpoints stay unknown."""
    from datetime import datetime
    starts = [row for row in records if row.get('event') == 'segment_start']
    ends = {row['segment_id']: row for row in records if row.get('event') == 'segment_end'}
    gaps = []
    for previous, following in zip(starts, starts[1:]):
        end = ends.get(previous['segment_id'], {})
        seconds, reason = None, None
        try:
            end_time = datetime.fromisoformat(end['utc'].replace('Z', '+00:00'))
            next_time = datetime.fromisoformat(following['utc'].replace('Z', '+00:00'))
            if end_time.utcoffset() is None or next_time.utcoffset() is None:
                raise ValueError('UTC offset missing')
            seconds = (next_time - end_time).total_seconds()
            if seconds < 0:
                raise ValueError('Non-monotonic wall clock')
        except (KeyError, ValueError, TypeError) as exc:
            seconds, reason = None, str(exc)
        gaps.append({'previous_segment': previous['segment_id'], 'next_segment': following['segment_id'],
                     'previous_end_utc': end.get('utc'), 'next_start_utc': following.get('utc'),
                     'seconds': seconds, 'unknown_reason': reason})
    unknown = sum(row['seconds'] is None for row in gaps)
    known = sum(row['seconds'] for row in gaps if row['seconds'] is not None)
    return {'downtime_seconds': None if unknown else known, 'known_gap_seconds': known,
            'unknown_gaps': unknown, 'gaps': gaps,
            'scope': 'Gap between training-loop segment boundaries, including any restart setup; distinct from ledger process time.'}


@lru_cache(maxsize=1)
def model_buffer_inventory():
    """Count every default-model buffer instance without allocating model weights."""
    import torch
    from model import MiniPLE
    with torch.device('meta'):
        model = MiniPLE()
    items = []
    for module_name, module in model.named_modules():
        for name, value in module._buffers.items():
            if value is not None:
                items.append({'name': '.'.join(filter(None, (module_name, name))),
                              'shape': list(value.shape), 'dtype': str(value.dtype),
                              'bytes': value.numel() * value.element_size(),
                              'persistent': name not in module._non_persistent_buffers_set})
    return {'default_model_buffer_bytes': sum(item['bytes'] for item in items),
            'buffer_instances': len(items), 'buffers': items,
            'scope': 'Default MiniPLE FP32 buffers; includes all RoPE cos/sin instances and local_mask, excludes activations/KV/optimizer memory.'}


def resource_rows(summary, italian_test, evidence, faq_rows, ledger, criterion):
    """Fill template rows using only measured run-attributed ledger costs."""
    rows = []
    for role, label in (('baseline', 'Control (original)'), ('run_a', 'Candidate (A)'), ('run_b', 'Ablation (B)')):
        prefixes = ('resolve_' + role, 'train_' + role, 'test_' + role)
        eval_prefix = 'eval_baseline' if role == 'baseline' else 'eval_' + role + '_'
        attempts = [item for item in ledger if item['phase'] in prefixes or
                    (item['phase'] == eval_prefix if role == 'baseline' else item['phase'].startswith(eval_prefix))]
        known_hours = sum(float(item['allocated_gpu_hours']) for item in attempts if item['allocated_gpu_hours'] != '')
        missing_hours = [item['attempt_id'] for item in attempts if item['allocated_gpu_hours'] == '']
        known_seconds = sum(float(item['wall_seconds']) for item in attempts if item.get('wall_seconds') not in ('', None))
        missing_seconds = [item['attempt_id'] for item in attempts if item.get('wall_seconds') in ('', None)]
        matching = [item for item in faq_rows if item['checkpoint_sha256'] == summary[role]['checkpoint_sha256']]
        if len(matching) > 1:
            raise ValueError('Ambiguous final FAQ checkpoint')
        run = evidence.get(role, {})
        rows.append({'configuration': label, 'role': role, 'total_params': 146_496_016, 'trainable_params': 146_496_016,
                     'consumed_tokens': run.get('consumed_targets', 0) + run.get('replayed_targets', 0),
                     'logical_cpt_tokens': run.get('consumed_targets', 0), 'replayed_tokens': run.get('replayed_targets', 0),
                     'fixed_ce_en': summary[role]['en']['loss'], 'it_test_ce': italian_test[role]['loss'],
                     'it_dev_ce': summary[role]['it']['loss'], 'faq_mean_six': matching[0]['mean_all_six'] if matching else None,
                     'target_reached': None if role == 'baseline' else criterion['a_succeeds' if role == 'run_a' else 'replay_useful'],
                     'time_to_target': 'n/a: Track F',
                     'gpu_hours': known_hours if attempts and not missing_hours else None,
                     'known_gpu_hours': known_hours, 'unknown_cost_attempts': missing_hours,
                     'process_wall_seconds': known_seconds if attempts and not missing_seconds else None,
                     'known_process_wall_seconds': known_seconds,
                     'peak_allocated_gib': run.get('peak_allocated_gib'), 'peak_reserved_gib': run.get('peak_reserved_gib'),
                     'peak_scope': 'training segments, including setup; evaluation allocator peaks not recorded',
                     'downtime': segment_downtime(run.get('segment_records', []))})
    return rows


def environment_fields(evidence, configs, tables):
    """Project existing segment records onto the official result-template fields."""
    fields = {name: {} for name in ('gpu_model_and_uuid', 'driver_cuda_pytorch', 'cpu_ram_storage', 'compile_and_thread_settings')}
    saved = {}
    for role, run in evidence.items():
        starts = [item for item in run['segment_records'] if item.get('event') == 'segment_start']
        saved[role] = []
        for item in starts:
            env = item.get('environment') or {}
            runtime = item.get('runtime') or {}
            gpu = env.get('gpu') or {}
            saved[role].append({'segment_id': item['segment_id'], 'environment': env, 'runtime': runtime})
            projections = {
                'gpu_model_and_uuid': {'model': gpu.get('model'), 'uuid': gpu.get('uuid')},
                'driver_cuda_pytorch': {'driver': gpu.get('driver'), 'cuda': env.get('cuda_version'), 'pytorch': env.get('torch_version')},
                'cpu_ram_storage': {key: env.get(key) for key in ('cpu', 'cpu_count', 'ram_bytes', 'storage_path', 'storage_total_bytes', 'storage_free_bytes')},
                'compile_and_thread_settings': {'compile': runtime.get('compile'), 'compile_mode': runtime.get('compile_mode'), 'dtype': runtime.get('dtype', configs[role].get('dtype')),
                                                'master_dtype': runtime.get('master_dtype'), 'torch_threads': env.get('torch_threads'),
                                                'torch_interop_threads': env.get('torch_interop_threads')},
            }
            for name, value in projections.items():
                fields[name].setdefault(role, []).append({'segment_id': item['segment_id'], **value})
    (Path(tables) / 'environment.json').write_text(json.dumps(saved, indent=2) + '\n')
    fields['package_versions_file'] = 'tables/environment.json'
    fields['gpu_power_clock_policy'] = 'not recorded'
    return fields


def correctness_evidence(ledger, work):
    checks = [{'check': 'preflight CPU suites, starter and frozen references', 'status': row['status'],
               'attempt_id': row['attempt_id'], 'log_path': row['log_path'], 'command': row['command']}
              for row in ledger if row['phase'] == 'environment']
    if not checks:
        checks.append({'check': 'preflight', 'status': 'not recorded'})
    marker = Path(work) / 'pilot_resume_verified.json'
    if marker.is_file():
        measured = load(marker)
        checks.append({'check': 'pilot interruption/resume', 'status': 'passed' if measured.get('segments', 0) >= 2 and measured.get('replayed_targets', 0) > 0 else 'failed',
                       'source': str(marker), **measured})
    else:
        checks.append({'check': 'pilot interruption/resume', 'status': 'not recorded'})
    return checks


def format_primary_criterion(criterion):
    yes_no = lambda value: 'yes' if value else 'no'
    it, en = criterion['it_test_ce'], criterion['en_frozen_ce']
    lines = ['## Primary criterion', '', 'Prespecified comparisons; seed 1337, preliminary point-estimate results. Equality does not meet a strict improvement criterion.', '',
             '| Checkpoint | IT reserved-test CE | EN frozen CE | EN change from original |', '|---|---:|---:|---:|']
    for role in ('baseline', 'run_a', 'run_b'):
        lines.append(f"| {role} | {it[role]!r} | {en[role]!r} | {en[role] - en['baseline']!r} |")
    lines.extend(['', f"A succeeds: **{yes_no(criterion['a_succeeds'])}**; IT(A) < IT(original).",
                  f"Replay is useful: **{yes_no(criterion['replay_useful'])}**; delta_EN(B) < delta_EN(A) AND IT(B) < IT(original).",
                  f"B loses less English than A: **{yes_no(criterion['b_loses_less_english_than_a'])}**. B improves Italian over the original: **{yes_no(criterion['b_improves_italian'])}**.",
                  f"Replay hypothesis rejected under this criterion: **{yes_no(criterion['replay_hypothesis_rejected'])}**.",
                  'All benchmarks, including FAQ, are descriptive secondary outcomes. No statistical significance or multi-seed robustness is inferred.', ''])
    return '\n'.join(lines)


def format_resource_table(rows):
    def number(value):
        return 'not recorded' if value is None else f'{value:.8g}'
    lines = ['### Training and resource measurements', '',
             '| Configuration | Total / trainable params | Consumed tokens | Fixed CE (EN) | Target reached? | Time to target | GPU-hours | Peak VRAM allocated / reserved GiB | IT test CE | IT dev CE | FAQ mean (six) |',
             '|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|']
    for row in rows:
        target = 'n/a: reference' if row['target_reached'] is None else ('yes' if row['target_reached'] else 'no')
        lines.append(f"| {row['configuration']} | {row['total_params']} / {row['trainable_params']} | {row['consumed_tokens']} | "
                     f"{number(row['fixed_ce_en'])} | {target} | {row['time_to_target']} | {number(row['gpu_hours'])} | "
                     f"{number(row['peak_allocated_gib'])} / {number(row['peak_reserved_gib'])} | {number(row['it_test_ce'])} | "
                     f"{number(row['it_dev_ce'])} | {number(row['faq_mean_six'])} |")
    lines.extend(['', 'Consumed tokens include additional CPT targets plus replay exposures; logical checkpoint positions and replay are also saved separately. Inherited pretraining is 49,999,872,000 targets.',
                  'GPU-hours include configuration resolution and every training and evaluation attempt attributable to that row, including failures and final test. Preparation, pilot, shared demo and packaging remain in the all-attempt ledger total, not arbitrarily split between rows.',
                  'Peak VRAM is the observed training peak, including setup; evaluation allocator peaks and the original model peak are not recorded. Missing costs remain unknown. A uses the Italian criterion; B uses the joint replay criterion.', ''])
    return '\n'.join(lines)


def format_method(configs, buffers):
    lines = ['## Method', '', 'Both CPT conditions independently initialize the supplied 50B weights with fresh optimizer/schedule state. A uses IT-only targets; B uses IT75/EN25 at equal total budget. Architecture and tokenizer remain fixed.', '',
             '| Run | Objective | AdamW / Muon peak LR | Muon WD / AdamW WD | Warmup / cooldown targets | Update cap / microbatch | Precision |',
             '|---|---|---|---|---|---|---|']
    for role, config in configs.items():
        optimizer = config['optimizer']
        lines.append(f"| {role} | {config['training_objective']} | {optimizer['lr']} / {optimizer['muon_lr']} | {optimizer['weight_decay']} / 0 (original helper groups) | "
                     f"{config['warmup_targets']} / {config['cooldown_targets']} | {config['max_update_targets']} / {config['micro_batch_size']} | FP32 master + {config['dtype']} compute |")
    lines.extend(['', 'The scientific peaks 0.0006/0.0008 are unchanged from the original. Full-vocabulary loss throughout CPT deliberately differs from the original sampled-softmax-to-full curriculum. Training loss is plotted separately from held-out CE.',
                  'Use actual non-padding targets; final budgets and mixture boundaries are exact, partial updates are counted, recovery replay adds exposures and cost. Dev IT (2M) / frozen EN (262,144) monitoring every 50M, recovery every 10M, permanents every 150M; best-dev is distinct from the final equal-budget comparison.',
                  'Final reserved IT test: 5M targets on original/final A/final B only. Benchmark evaluation is zero-shot, full coverage, batch 8, unchanged original prompts and pinned revisions. FAQ six-prompt means are secondary; context is 2048 and tokenizer vocabulary 32,768.',
                  f"Parameter-free buffers of the default FP32 model: **{buffers['default_model_buffer_bytes']:,} bytes** across **{buffers['buffer_instances']} instances**. All repeated RoPE cos/sin tables and local_mask are counted. These bytes exclude activations, KV cache and optimizer state; see tables/model_buffers.json.",
                  'Total/trainable/deployed parameters: 146,496,016; active unique forward scalars: 108,748,432 under the full-head/one-PLE-row convention; auxiliary: 0.', ''])
    return '\n'.join(lines)


def format_reproduction(summary, corpus, plan, ledger, checks):
    import shlex
    lines = ['## Reproduction', '', 'From the repository root with the archived plan and evidence:', '', '```bash']
    for mode in ('prepare', 'pilot', 'full', 'report'):
        lines.append(f'bash experiments/run_track_f.sh {mode} --plan results/track_f/plan.json')
    lines.extend(['```', '', 'Resume by rerunning the same mode/plan command. Completed phases are skipped; existing training uses its recovery checkpoint. Full requires the completed pilot and approved common benchmark grid.', ''])
    for role in ('baseline', 'run_a', 'run_b'):
        checkpoint = summary[role]['checkpoint']
        experiment_id = plan.get('experiment_ids', {}).get(role, role)
        evaluation = ['python', '-m', 'experiments.run_evaluation', '--experiment-id', experiment_id, '--checkpoint', checkpoint,
                      '--data-dir', 'baselines/validation', '--italian-data-dir', str(corpus / 'it/tokens'), '--full', '--scientific',
                      '--batch-size', '8', '--loss-batch-size', '4', '--loss-device', 'cuda', '--loss-dtype', 'bf16', '--italian-target-count', '2000000']
        lines.extend([f'Equivalent full development evaluation for {role} (creates a fresh attempt):', '', '```bash', shlex.join(evaluation), '```', ''])
    lines.extend(['Fixed greedy demonstration commands (preserve all settings and prompts):', '', '```bash'])
    for role in ('baseline', 'run_a', 'run_b'):
        for prompt in plan.get('demo_prompts', []):
            lines.append(shlex.join(['python', 'scripts/generate.py', '--checkpoint', summary[role]['checkpoint'], '--data-dir', 'baselines/validation',
                                    '--prompt', prompt, '--temperature', '0', '--top-k', '0', '--top-p', '1', '--seed', '1337', '--max-new-tokens', '96', '--no-compile', '--no-cuda-graph']))
    lines.extend(['```', '', 'Recorded code revisions: ' + ', '.join(sorted({row['code_revision'] for row in ledger if row.get('code_revision')})),
                  'Exact executed subprocess commands, source snapshots/patch hashes, times and paths: ledger.csv. Model/data identities: checkpoints.md and tables/corpus_evidence.json. Package versions and device/driver/CPU/RAM/storage/thread evidence: tables/environment.json.', '',
                  'Correctness evidence (recorded outcomes, not inferred test scores):', '', '```json', json.dumps(checks, indent=2), '```', ''])
    return '\n'.join(lines)


def replace_section(text, heading, body):
    """Replace an existing second-level section while preserving adjacent sections."""
    start = text.index('## ' + heading + '\n')
    end = text.find('\n## ', start + 3)
    return text[:start] + body.rstrip() + '\n' + (text[end:] if end != -1 else '')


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
    configs = {role: load(directory / "resolved_config.json") for role, directory in training_dirs.items()}
    budgets = {config["final_budget"] for config in configs.values()}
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
             "For declared methods, reproduction commands and interpretation requirements see [proposal](PROPOSAL.md) and docs/TRACK_F_RUNBOOK.md.",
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
                  "Select a meaningful failure, explain it, and propose the next experiment; numerical criteria below remain preliminary."])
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
    criterion = primary_criterion(summary, test_reports)
    resources = resource_rows(summary, test_reports, evidence, faq_rows, ledger, criterion)
    buffers = model_buffer_inventory()
    environment = environment_fields(evidence, configs, tables)
    checks = correctness_evidence(ledger, work)
    for check in checks:
        if 'log_path' in check:
            source = local_path(check['log_path'])
            check['log_available'] = source.is_file()
            if source.is_file():
                destination = output / 'checks' / f"preflight_{check['attempt_id']}.log"
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, destination)
                check['log_path'] = destination.relative_to(output).as_posix()
    for name, value in (('model_buffers', buffers), ('resource_results', resources), ('correctness_checks', checks)):
        (tables / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n')
    with (tables / 'resource_results.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=[key for key in resources[0] if key != 'downtime'])
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != 'downtime'} for row in resources)
    report_path = Path(result["report"])
    text = report_path.read_text()
    text = replace_section(text, 'Method', format_method(configs, buffers))
    text = replace_section(text, 'Reproduction', format_reproduction(summary, corpus, plan, ledger, checks))
    begin = text.index('### Training and resource measurements')
    end = text.index('## Interpretation', begin)
    text = text[:begin] + format_resource_table(resources) + '\n' + text[end:]
    text = text.replace('## Method\n', format_primary_criterion(criterion) + '\n## Method\n', 1)
    cost_lines = ['## Cost and limitations', '', DEVELOPMENT_LIMITATION, '',
                  f'Known all-attempt allocated GPU-hours: {known_gpu_hours:.8g}; unknown-cost attempts: {unknown_costs or "none"}.',
                  'Process-level wall time below includes attributable training/evaluation attempts; loop-boundary gaps are separate diagnostics and are not added as GPU compute.', '',
                  '| Run | Process wall seconds | Gap seconds | Unknown gaps |', '|---|---:|---:|---:|']
    for row in resources:
        cost_lines.append(f"| {row['configuration']} | {row['process_wall_seconds'] if row['process_wall_seconds'] is not None else 'not recorded'} | "
                          f"{row['downtime']['downtime_seconds'] if row['downtime']['downtime_seconds'] is not None else 'not recorded'} | {row['downtime']['unknown_gaps']} |")
    cost_lines.extend(['', 'A gap includes downtime and any setup before the next training-loop start. An abrupt kill without a segment_end leaves the gap unknown. See resource_results.json and raw segment records.',
                       'Single seed: preliminary. Interpret effect sizes and representative failures, retain failed attempts, and propose the next experiment. Benchmark scores are secondary.', ''])
    text = replace_section(text, 'Cost and limitations', '\n'.join(cost_lines))
    text = text.replace('Conclusions: pending actual experimental results.',
                        'Primary and replay criteria are calculated below from saved final measurements; broader conclusions require interpretation.')
    text = text.replace('Checkpoint hashes, run logs, training configurations and dataset provenance: to be completed.',
                        'Checkpoint hashes/loading: checkpoints.md; raw logs/configurations: ledger.csv and the work directory; data provenance: tables/corpus_evidence.json.')
    report_path.write_text(text + "\n" + "\n".join(extra) + "\n")
    draft = load(repo / "templates/result.json")
    draft.update(status="draft_preliminary_interpretation_pending", track="F", run_name="IT-only versus IT/EN replay",
                 hypothesis=plan.get("hypothesis"), seed=1337, starting_condition="continued_pretraining",
                 base_checkpoint_sha256=summary["baseline"]["checkpoint_sha256"], inherited_training_tokens=49_999_872_000,
                 code_revision_or_patch=[r['code_revision'] for r in ledger], command="See ledger.csv")
    draft["parameters"].update(unique_total_during_training=146_496_016, trainable=146_496_016,
                               deployed=146_496_016, auxiliary=0, active_per_token=108_748_432,
                               parameter_free_buffer_bytes=buffers["default_model_buffer_bytes"], buffer_inventory="tables/model_buffers.json")
    draft["training"].update(eval_grid_tokens=50_000_000, all_attempts_gpu_hours=known_gpu_hours if not unknown_costs else None,
                              effective_batch_tokens={role: config["max_update_targets"] for role, config in configs.items()}, context_length=2048,
                              precision="FP32 master; compute: " + ", ".join(f"{role}={config['dtype']}" for role, config in configs.items()),
                              optimizer_and_schedule=configs)
    draft["data"].update(manifest="tables/corpus_evidence.json", replayed_tokens={role: e['replayed_targets'] for role,e in evidence.items()},
                         nonpadding_token_exposures={role:e['consumed_targets']+e['replayed_targets'] for role,e in evidence.items()})
    draft["evaluation"].update(target_ce=None, target_reached={"run_a": criterion["a_succeeds"], "run_b": criterion["replay_useful"]},
                               primary_criterion=criterion, resource_results=resources, actual_evaluation_token_positions=sorted({row["cpt_tokens_total"] for row in bench_rows}),
                               benchmark_outputs=[str(p) for p in evaluation_paths], task_specific_outputs=["tables/italian_test.json", "demo/generations.json"],
                               test_set_status=DEVELOPMENT_LIMITATION)
    draft["timing"].update(definition="ledger allocated process wall time; segments are nested diagnostics",
                            compile_cache_policy={
                                "per_training_run": {
                                    role: [{key: item[key] for key in ("segment_id", "compile", "compile_mode")}
                                           for item in records]
                                    for role, records in environment["compile_and_thread_settings"].items()
                                },
                                "cache_state": "not recorded",
                                "timing": "Model compilation and first-update autotuning are included in training segments, including resumes. Evaluation/generation settings remain in recorded commands.",
                            },
                            segments_and_interruptions={row["role"]: {"records": evidence[row["role"]]["segment_records"], **row["downtime"]} for row in resources if row["role"] in evidence})
    draft["data"].update(tokenizer_sha256=summary["baseline"]["tokenizer_sha256"],
                         validation_sha256={language: summary["baseline"][language]["data_sha256"] for language in ("it", "en")},
                         sources_and_revisions=[corpus_evidence[language]["metadata"]["dataset"] for language in ("it", "en")],
                         mixture_by_token_count={"run_a": {"it": 1.0, "en": 0.0}, "run_b": {"it": .75, "en": .25}})
    draft["evaluation"].update(final_ce={role: {language: result[language]["loss"] for language in ("it", "en")} for role, result in summary.items()},
                               checkpoint_sha256={role: result["checkpoint_sha256"] for role, result in summary.items()})
    draft["timing"].update(peak_allocated_gib={role: item["peak_allocated_gib"] for role,item in evidence.items()},
                           peak_reserved_gib={role: item["peak_reserved_gib"] for role,item in evidence.items()})
    draft["environment"].update(environment)
    draft["correctness_checks"] = checks
    draft["environment"]["per_training_run"] = {role: item["environment"] for role,item in evidence.items()}
    draft["limitations"] = [DEVELOPMENT_LIMITATION, "Single seed: preliminary", "Interpretation and failure case require human review",
                             "Active count uses a full-vocabulary forward/one-PLE-row convention", *(["Some attempt costs unknown"] if unknown_costs else [])]
    (output / "result.draft.json").write_text(json.dumps(draft, indent=2) + "\n")
    inventory = ["# Track F results", "", f"Raw evidence: {work}", "Regenerate with: python -m experiments.run_track_f report --plan results/track_f/plan.json", "",
                 "TECHNICAL_REPORT.md: metrics and interpretation placeholders; result.draft.json: structured evidence; ledger.csv: all attempts.",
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
